#!/usr/bin/env python
"""Inkling-2-Mini's recompute CUDA graphs on CPU, through the first pass's stand-in backend and a stand-in for the
device's memory: replays from the second step in the knob-off bits, no capture beside the first pass's, no tensor of a
first pass kept, the first pass's counts unchanged, draws, failed captures and bindings, odd forward orders, shapes and
layouts, the relative-attention kernel's masks (on a CPU stand-in of the kernel), the memory check and its readings,
the walk both knobs off skip, and the state going with its model. The CUDA graphs themselves run on the GPU tier."""

import copy
import functools
import gc
import logging
import re
import sys
import weakref
from collections import Counter

import pytest
import torch
import torch.nn as nn
from peft import LoraConfig, get_peft_model
from peft.tuners.lora import LoraLayer
from torch.nn.attention import flex_attention as flex_attention_module
from torch.nn.attention.flex_attention import flex_attention
from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from halo.models.attention import inkling2_relative_flex as flex
from halo.models.families import inkling2_first_pass_graphs as fpg
from halo.models.families import inkling2_recompute_graphs as rcg
from halo.models.families.inkling2 import apply_inkling2_patches
from halo.models.gradient_checkpointing import enable_scoped_gradient_checkpointing
from tests.common.flex_sliding import no_device_check
from tests.common.inkling2 import TINY_INKLING2_LOOP_TEXT, excite_messages
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model
from tests.cpu.models.first_pass_graph_backend import FakeGraphBackend

KNOB = "HALO_INKLING2_RECOMPUTE_GRAPHS"
FIRST_PASS_KNOB = "HALO_INKLING2_FIRST_PASS_GRAPHS"
MINI = "inkling2_loop_text"
LORA_TARGETS = r".*layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|o_proj)\.linear"
# The tiny Mini: two layers, four looped three times, two more.
CALLS = 16
GIB = 1 << 30


class FakeMemory:
    """The device as the memory check reads it: a large device by default, one private pool (``pool_key``) holding
    ``held`` allocated bytes, and the allocated bytes and their peak as a test sets them."""

    def __init__(self, *, total=1000 * GIB, held=0, pools=2 * GIB):
        self.total = total
        self.held = held
        self.pool_reserved = pools
        self.pool_key = ("fake",)
        self.allocated_now = 10 * GIB
        self.peak = 10 * GIB

    def allocated(self) -> int:
        return self.allocated_now

    def peak_allocated(self) -> int:
        return max(self.peak, self.allocated_now)

    def reserved(self) -> int:
        return 20 * GIB

    def pools(self) -> dict:
        return {self.pool_key: (self.pool_reserved, self.held)}

    def device(self) -> tuple[int, int]:
        return self.total - 21 * GIB, self.total


def _model(*, dropout=0.0, every_n_layers=None):
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_FAMILIES[MINI]).to(torch.bfloat16)
    excite_messages(model)
    model = get_peft_model(model, LoraConfig(r=4, lora_alpha=8, lora_dropout=dropout, target_modules=LORA_TARGETS))
    kwargs = {"use_reentrant": True, **({"every_n_layers": every_n_layers} if every_n_layers else {})}
    enable_scoped_gradient_checkpointing(model, gradient_checkpointing_kwargs=kwargs)
    model.train()
    return model


def _states(model, *, backend=None, memory=None):
    backend = backend or FakeGraphBackend()
    first = fpg.apply_first_pass_graphs(model, backend=backend, verified_device=lambda hidden: True)
    state = rcg.apply_recompute_graphs(model, memory=memory or FakeMemory())
    return first, state


def _batch(step: int, *, rows=2, length=11) -> dict:
    vocab = TINY_INKLING2_LOOP_TEXT["vocab_size"]
    ids = torch.randint(0, vocab, (rows, length), generator=torch.Generator().manual_seed(step))
    return {"input_ids": ids, "use_cache": False}


def _train(model, steps: int, *, batch=None, micro: int = 1, between=None):
    """Each optimizer step's loss and every gradient, an SGD step between, over ``micro`` forwards each."""
    optimizer = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=0.1)
    losses, grads = [], []
    for step in range(steps):
        if between is not None:
            between(step, model)
        total = None
        for index in range(micro):
            logits = model(**(batch(step * micro + index) if batch else _batch(step * micro + index))).logits
            loss = logits.float().square().mean()
            loss.backward()
            total = loss.detach() if total is None else total + loss.detach()
        losses.append(total)
        grads.append({n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None})
        optimizer.step()
        optimizer.zero_grad()
    return losses, grads


def _same_bits(run, reference) -> None:
    (losses, grads), (want_losses, want_grads) = run, reference
    assert len(losses) == len(want_losses)
    assert all(torch.equal(a, b) for a, b in zip(losses, want_losses, strict=True))
    for got, want in zip(grads, want_grads, strict=True):
        assert got.keys() == want.keys() and got
        assert all(torch.equal(got[n], want[n]) for n in got), [n for n in got if not torch.equal(got[n], want[n])]


def _forwards(state) -> list[dict]:
    """Each finished forward's counts; a forward's replays and eager reasons count in its backward."""
    return state.counts()["forwards"]


@pytest.fixture(autouse=True)
def _knobs_on(monkeypatch):
    monkeypatch.setenv(KNOB, "1")
    monkeypatch.setenv(FIRST_PASS_KNOB, "1")


@pytest.fixture(autouse=True)
def _own_run_summaries(monkeypatch):
    """A table of exit summaries per test: a load step registers its state in it for the process's exit."""
    monkeypatch.setattr(fpg, "_run_summaries", {})


@pytest.fixture
def reference(monkeypatch):
    """The recompute knob-off run of a scenario (the first pass's graphs on in both), by its arguments."""

    def run(steps: int = 5, **train_options):
        monkeypatch.setenv(KNOB, "0")
        model = _model()
        _states(model)
        result = _train(model, steps, **train_options)
        monkeypatch.setenv(KNOB, "1")
        return result

    return run


def _no_shape_rule(monkeypatch) -> None:
    """The rule that keeps one shape's pools at a time, off in both tiers: row lengths stand in for structures, so a
    test reaches the per-structure rules beneath it."""
    monkeypatch.setattr(fpg.FirstPassGraphs, "_follow_shape", lambda self, shape: None)
    monkeypatch.setattr(rcg.RecomputeGraphs, "_follow_shape", lambda self, shape: None)


def test_steps_replay_every_recompute_from_the_second_step_in_the_knob_off_bits(reference):
    """Step 1 recomputes eager (its first sight) and notes each call's gradient layouts; step 2's forward captures
    every structure at its start and its backward replays all of them, as every later one does; five steps' losses and
    every adapter gradient equal the knob-off run's. Red if a replay reads stale inputs, routes a gradient to the wrong
    input, hands out a static buffer the next replay overwrites, or captures before an eager sight."""
    want = reference()
    model = _model()
    _, state = _states(model)
    _same_bits(_train(model, 5), want)
    forwards = _forwards(state)
    assert forwards[0]["replays"] == 0 and forwards[0]["eager"] == {fpg.FIRST_SIGHT: CALLS}, forwards[0]
    assert forwards[1]["captures"] == CALLS and all(f["replays"] == CALLS and not f["eager"] for f in forwards[1:])


# The recompute's status line, its counts in order: recomputes replayed, recomputes, plans held.
_WHOLE_REPLAY = re.compile(
    r"recompute graphs replay a whole backward: (\d+) of (\d+) layer recomputes replayed, (\d+) plans"
)


def _whole_replays(caplog) -> list[tuple[int, int, int]]:
    return [tuple(map(int, m.groups())) for r in caplog.records if (m := _WHOLE_REPLAY.search(r.getMessage()))]


def test_the_first_backward_that_replays_every_recompute_is_told_once_per_shape(caplog):
    """Two shapes, four steps each: each shape's first backward whose sixteen recomputes all replay plans captured
    before its forward (its third, after a first sight and the capturing forward) is told once, at the next forward's
    start, with its counts and the plans held; later backwards are not told again. Red if a backward that captured or
    recomputed eager is told, or the line repeats."""
    caplog.set_level("INFO", logger=rcg.__name__)
    model = _model()
    _, state = _states(model)
    told = []
    _train(
        model,
        9,
        batch=lambda step: _batch(step, length=11 if step < 4 else 13),
        between=lambda step, model: told.append(len(_whole_replays(caplog))),
    )
    assert _whole_replays(caplog) == [(CALLS, CALLS, CALLS), (CALLS, CALLS, CALLS)], caplog.text
    # Told at the fourth and the eighth forward's start: after each shape's third backward, its first whole replay.
    assert told == [0, 0, 0, 0, 1, 1, 1, 1, 2], told
    assert len(state.whole_calls) == 2


def test_no_backward_is_told_once_the_graphs_stopped(caplog):
    """Three steps, the third backward a whole replay, then the graphs turned off before the fourth forward, which
    would tell it: no line goes out, then or later. Red if a stopped tier still tells a whole replay."""
    caplog.set_level("INFO", logger=rcg.__name__)
    model = _model()
    _, state = _states(model)
    _train(model, 3)
    assert [f["replays"] for f in _every_forward(state)] == [0, CALLS, CALLS], _every_forward(state)
    state.disable("stopped for the test")
    _train(model, 3)
    assert not _whole_replays(caplog), caplog.text


@pytest.mark.parametrize("held", ["knob off", "hook", "disabled", "one layer draws"])
def test_no_backward_that_recomputes_eager_is_told(monkeypatch, caplog, held):
    """The knob off, a hook on a submodule from the first step, the graphs turned off before training, or the fourth
    layer's MLP drawing random numbers (its recomputes refused, every other one replaying): no backward replays every
    recompute, and no status line is written. Red if the line goes out for a backward the graphs did not run whole."""
    caplog.set_level("INFO", logger=rcg.__name__)
    if held == "knob off":
        monkeypatch.setenv(KNOB, "0")
    model = _model()
    if held == "hook":
        _decoder_layers(model)[3].mlp.register_forward_hook(lambda module, args, out: None)
    if held == "one layer draws":
        _decoder_layers(model)[3].mlp = _Noisy(_decoder_layers(model)[3].mlp)
    _, state = _states(model)
    if held == "disabled":
        state.disable("stopped for the test")
    _train(model, 5)
    assert not _whole_replays(caplog) and not state.whole_calls, caplog.text


def _tally(state) -> tuple:
    """The run's passes, whole replays, captured, eager, refused, the first whole replay's number."""
    tally = state.tally.resolve_with_open_pass()
    return tuple(getattr(tally, name) for name in ("passes", "whole", "captured", "eager", "refused", "first_whole"))


def _log_summaries(first, state) -> list[str]:
    """Both tiers' summary lines as the exit logs them."""
    fpg.register_run_summary(first.tally, "first-pass graphs", "forward", fpg.logger)
    fpg.register_run_summary(state.tally, "recompute graphs", "backward", rcg.logger)
    lines = []
    handler = logging.Handler()
    handler.emit = lambda record: lines.append(record.getMessage())
    for name in (fpg.__name__, rcg.__name__):
        logging.getLogger(name).addHandler(handler)
    try:
        fpg._log_run_summaries()
    finally:
        for name in (fpg.__name__, rcg.__name__):
            logging.getLogger(name).removeHandler(handler)
    return sorted(line for line in lines if "over this run" in line)


def _lost(caplog) -> list[str]:
    return [r.getMessage() for r in caplog.records if "no longer replay a whole" in r.getMessage()]


def test_a_setting_changed_after_whole_replays_warns_in_each_tier_and_counts_in_the_tally(monkeypatch, caplog):
    """Nine steps of one shape, a ``HALO_`` setting the calls' keys hold changed before the sixth forward: that
    forward's calls and recomputes are new structures, so both tiers run it eager and capture at the seventh. Each tier
    warns once that a shape it replayed whole no longer is, naming the sixth pass with none of its sixteen replayed,
    and each tally counts two eager passes, two captures and five whole replays. Red if a tier stops replaying after
    its first whole replay in silence."""
    caplog.set_level("INFO", logger=fpg.__name__)
    caplog.set_level("INFO", logger=rcg.__name__)
    model = _model()
    first, state = _states(model)

    def between(step, model):
        monkeypatch.setenv("HALO_TEST_RECOMPUTE_SETTING", "b" if step >= 5 else "a")

    _train(model, 9, between=between)
    lost = _lost(caplog)
    assert len(lost) == 2, lost
    assert any(f"forward 6, 0 of {CALLS} layer calls replayed" in line for line in lost), lost
    assert any(f"backward 6, 0 of {CALLS} layer recomputes replayed over 1 forwards" in line for line in lost), lost
    assert _tally(first) == _tally(state) == (9, 5, 2, 2, 0, 3), (
        _tally(first),
        _tally(state),
    )


def test_a_run_tallies_its_backwards(caplog):
    """Four steps of one shape: the first backward recomputes eager, the second replays plans its forward's start
    captured, the third and fourth replay whole; no warning. Red if a backward is miscounted."""
    caplog.set_level("INFO", logger=rcg.__name__)
    model = _model()
    _, state = _states(model)
    _train(model, 4)
    assert _tally(state) == (4, 2, 1, 1, 0, 3), _tally(state)
    assert not _lost(caplog), caplog.text


def test_two_shapes_in_turns_of_two_steps_log_what_each_tier_replays(monkeypatch, caplog):
    """Shapes A, A, B, B and so on for eighteen steps. Each shape change retires the first pass's pools and drops the
    recompute's plans, so in each pair the first forward captures and the second replays whole in the first pass,
    while the recompute's first backward runs eager and its second replays what its forward's start captured: it never
    replays a whole backward. The first pass tells A at its sixth forward and B at its eighth, then warns once for
    each, at their next pair; the change at the seventeenth forward spends both tiers' budgets and they stop, so the
    last two forwards are refused. The summaries read so. Red if alternating shapes change any of these lines or
    counts."""
    monkeypatch.setattr(fpg, "_warned", set())
    monkeypatch.setattr(rcg, "_warned", set())
    caplog.set_level("INFO", logger=fpg.__name__)
    caplog.set_level("INFO", logger=rcg.__name__)
    model = _model()
    first, state = _states(model)
    _train(model, 18, batch=lambda step: _batch(step, length=11 if step // 2 % 2 == 0 else 13))
    told = [r.getMessage() for r in caplog.records if "graphs replay a whole" in r.getMessage()]
    assert len(told) == 2 and all(line.startswith("Inkling-2-Mini's first-pass graphs") for line in told), told
    lost = _lost(caplog)
    assert len(lost) == 2 and all(line.startswith("Inkling-2-Mini's first-pass graphs") for line in lost), lost
    assert "forward 9, " in lost[0] and "forward 11, " in lost[1], lost
    stops = [r.getMessage() for r in caplog.records if "stops replaying graphs" in r.getMessage()]
    assert len(stops) == 2, stops
    assert _tally(first) == (18, 6, 8, 2, 2, 6), _tally(first)
    assert _tally(state) == (18, 0, 8, 8, 2, None), _tally(state)
    summaries = _log_summaries(first, state)
    assert summaries == [
        "Inkling-2-Mini's first-pass graphs over this run: forwards 18, whole replays 6, captured 8, eager 2, "
        "refused 2, first whole replay at forward 6.",
        "Inkling-2-Mini's recompute graphs over this run: backwards 18, whole replays 0, captured 8, eager 8, "
        "refused 2, first whole replay at backward none.",
    ], summaries


def test_two_forwards_before_one_backward_count_as_one_backward(caplog):
    """Two forwards of one shape before each backward, four steps. The recompute counts each backward once, with both
    forwards' recomputes: eager, captured, then two whole replays of thirty-two, told once and never warned. The first
    pass replays only the first forward of each pair from the second step: the second's first call finds the first's
    graph outputs alive and runs eager, and its later calls with it, which it warns once. Red if a forward without its
    backward yet counts as a backward."""
    caplog.set_level("INFO", logger=fpg.__name__)
    caplog.set_level("INFO", logger=rcg.__name__)
    model = _model()
    first, state = _states(model)
    for step in range(4):
        one = model(**_batch(2 * step)).logits.float().square().mean()
        two = model(**_batch(2 * step + 1)).logits.float().square().mean()
        (one + 2 * two).backward()
        model.zero_grad()
    assert _tally(state) == (4, 2, 1, 1, 0, 3), _tally(state)
    assert _whole_replays(caplog) == [(2 * CALLS, 2 * CALLS, CALLS)], caplog.text
    assert _tally(first) == (8, 3, 1, 4, 0, 3), _tally(first)
    lost = _lost(caplog)
    assert len(lost) == 1 and f"forward 4, 0 of {CALLS} layer calls replayed" in lost[0], lost
    assert f"{CALLS} eager (1 while a graph's output lived)" in lost[0], lost


def test_one_then_two_forwards_per_backward_compare_per_forward(caplog):
    """Four steps of one forward and its backward, then three of two forwards before one backward, one shape. The
    recompute's first whole replay ran one forward's sixteen recomputes; each later backward runs two forwards'
    thirty-two, which match it per forward: seven backwards, five whole, no recompute warning. Red if a backward's
    forwards are miscounted, which would turn every later backward into a lost one."""
    caplog.set_level("INFO", logger=rcg.__name__)
    model = _model()
    _, state = _states(model)
    for step in range(7):
        loss = model(**_batch(2 * step)).logits.float().square().mean()
        if step >= 4:
            loss = loss + model(**_batch(2 * step + 1)).logits.float().square().mean()
        loss.backward()
        model.zero_grad()
    assert not [line for line in _lost(caplog) if "recompute graphs" in line], _lost(caplog)
    assert _tally(state) == (7, 5, 1, 1, 0, 3), _tally(state)


class _Opaque:
    """A keyword value no graph can stand for."""


def _first_pass_record(replays: int) -> dict:
    return {"replays": replays, "captures": 0, "eager": 0, "eager_live": 0, "reason": None, "structure": None}


def _recompute_record(replays: int) -> dict:
    return {"replays": replays, "eager": Counter(), "captures": 0, "reused_inputs": 0, "reason": None}


def test_a_whole_replay_of_other_calls_than_the_first_counts_eager_and_warns_per_forward(caplog):
    """Closed passes of one shape, every counted call replayed: sixteen, then (the recompute) two forwards' thirty-two
    in one backward, then fifteen. Only the last is no whole replay in each tier, counted eager and warned: fewer calls
    than the first means a call reached no counter, while two forwards' recomputes in one backward are compared per
    forward. Red if a pass that lost a call counts as whole or goes unwarned, or two forwards before one backward do."""
    caplog.set_level("INFO", logger=fpg.__name__)
    caplog.set_level("INFO", logger=rcg.__name__)
    first, state = _states(_model())
    first._close_pass(_first_pass_record(CALLS))
    first._close_pass(_first_pass_record(CALLS - 1))
    for forwards, replays in (({1}, CALLS), (set(), 0), ({2, 3}, 2 * CALLS), ({4}, CALLS - 1)):
        state._recomputed = forwards
        state._close_pass(_recompute_record(replays))
    lost = _lost(caplog)
    assert len(lost) == 2, lost
    assert f"forward 2, {CALLS - 1} of {CALLS - 1} layer calls replayed ({CALLS} at its first" in lost[0], lost
    assert (
        f"backward 3, {CALLS - 1} of {CALLS - 1} layer recomputes replayed over 1 forwards ({CALLS} over 1" in lost[1]
    )
    assert _tally(first) == (2, 1, 0, 1, 0, 1) and _tally(state) == (3, 2, 0, 1, 0, 1), (_tally(first), _tally(state))


@pytest.mark.parametrize("step", [5, 8])
def test_a_call_that_reaches_no_counter_is_no_whole_replay_on_any_step(monkeypatch, caplog, step):
    """Nine steps; at one step alone the last decoder layer reaches neither tier's state (as a later layer fed other
    position ids would), so its first pass and recompute run upstream, uncounted, and fifteen of sixteen calls replay.
    That pass counts as eager in both summaries, which read six whole replays, whether it is a middle step, which also
    warns in each tier, or the last, which no later forward's start judges. Red if a pass with a call missing counts
    as a whole replay."""
    caplog.set_level("INFO", logger=fpg.__name__)
    caplog.set_level("INFO", logger=rcg.__name__)
    model = _model()
    first, state = _states(model)
    last = _decoder_layers(model)[-1]
    bypass = {"on": False}
    for module, name in ((fpg, "_state_of_call"), (rcg, "_state_of_first_pass")):
        lookup = getattr(module, name)
        monkeypatch.setattr(
            module, name, lambda layer, kwargs, f=lookup: None if bypass["on"] and layer is last else f(layer, kwargs)
        )

    def between(at, model):
        bypass["on"] = at == step

    _train(model, 9, between=between)
    lost = _lost(caplog)
    assert len(lost) == (2 if step < 8 else 0) and all(f"{CALLS - 1} of {CALLS - 1}" in line for line in lost), lost
    assert _log_summaries(first, state) == [
        "Inkling-2-Mini's first-pass graphs over this run: forwards 9, whole replays 6, captured 1, eager 2, "
        "refused 0, first whole replay at forward 3.",
        "Inkling-2-Mini's recompute graphs over this run: backwards 9, whole replays 6, captured 1, eager 2, "
        "refused 0, first whole replay at backward 3.",
    ]


@pytest.mark.parametrize("step", [2, 5])
def test_a_forward_without_its_backward_counts_no_backward_and_warns_nothing(caplog, step):
    """Nine forwards, one of them, before or after the first whole replay, left without a backward. The recompute
    counts eight backwards, the forward that waited joining the next one, whose recomputes ran for one forward: no
    backward is compared as two, so none warns, and six replay whole. The first pass counts its nine forwards. Red if
    a forward whose recomputes never ran counts toward a backward's forwards."""
    caplog.set_level("INFO", logger=fpg.__name__)
    caplog.set_level("INFO", logger=rcg.__name__)
    model = _model()
    first, state = _states(model)
    for at in range(9):
        loss = model(**_batch(at)).logits.float().square().mean()
        if at != step:
            loss.backward()
        del loss
    assert not _lost(caplog), _lost(caplog)
    assert _tally(first) == (9, 7, 1, 1, 0, 3) and _tally(state) == (8, 6, 1, 1, 0, 3), (_tally(first), _tally(state))


def test_a_recompute_of_a_call_no_graph_supports_counts_eager():
    """A keyword no graph supports reaches every layer call: the first pass runs them eager, and the recompute counts
    each of their recomputes eager under that reason, so every backward is counted and none is whole. Red if such a
    recompute runs uncounted, which would leave its backward waiting for one that never comes."""
    model = _model()
    first, state = _states(model)
    _train(model, 3, batch=lambda step: {**_batch(step), "opaque": _Opaque()})
    assert _tally(first) == _tally(state) == (3, 0, 0, 3, 0, None)
    assert all(f["eager"] == {"opaque is a _Opaque": CALLS} for f in _every_forward(state)), _every_forward(state)


def test_anomaly_detection_runs_every_recompute_eager_and_warns_once(monkeypatch, caplog):
    """Three steps under anomaly detection: no forward qualifies, nothing captures or replays, every forward gives the
    reason, and the recompute warns once. Red if anomaly detection falls back without a word, or warns every step."""
    monkeypatch.setattr(rcg, "_warned", set())
    caplog.set_level("WARNING", logger=rcg.__name__)
    model = _model()
    _, state = _states(model)
    with torch.autograd.set_detect_anomaly(True):
        _train(model, 3)
    forwards = _every_forward(state)
    assert all(not f["replays"] and not f["captures"] and f["reason"] == "under anomaly detection" for f in forwards)
    warned = [record.getMessage() for record in caplog.records if "anomaly detection" in record.getMessage()]
    assert len(warned) == 1 and "runs eager" in warned[0], warned


def test_the_knob_off_runs_upstreams_recompute_and_both_passes_take_their_slots(monkeypatch, reference):
    """Off, nothing is recorded or captured. Switched between a step's first pass and its recompute, either way, the
    slots of both passes still match: a recompute that takes a slot its first pass did not raises. Red if the knob is
    ignored, or the slot is taken only where the knob is on."""
    want = reference(3)
    monkeypatch.setenv(KNOB, "0")
    model = _model()
    _, state = _states(model)
    _same_bits(_train(model, 3), want)
    assert not state.plans and not state.records and all(f["replays"] == 0 for f in _forwards(state))
    model = _model()
    _states(model)
    for step, (forward, backward) in enumerate((("0", "1"), ("1", "0"), ("0", "1"), ("1", "1"), ("0", "1"))):
        monkeypatch.setenv(KNOB, forward)
        loss = model(**_batch(step)).logits.float().square().mean()
        monkeypatch.setenv(KNOB, backward)
        loss.backward()
        model.zero_grad()


def test_handed_out_gradients_own_their_memory():
    """The gradients the node hands the engine are copies: no adapter's ``.grad`` lies in a static buffer a later
    replay writes. Red if the node hands out the statics themselves."""
    model = _model()
    _, state = _states(model)
    _train(model, 3)
    logits = model(**_batch(9)).logits
    logits.float().square().mean().backward()
    spans = [
        (buffer.data_ptr(), buffer.data_ptr() + buffer.numel() * buffer.element_size())
        for buffer in state.statics.buffers.values()
    ] + [
        (grad.data_ptr(), grad.data_ptr() + grad.numel() * grad.element_size())
        for plan in state.plans.values()
        for grad in plan.grads
    ]
    assert state.plans and spans
    for param in model.parameters():
        if param.grad is not None:
            start = param.grad.data_ptr()
            assert not any(low <= start < high for low, high in spans)


class _Noisy(nn.Module):
    """A module no gate knows: its MLP's output plus the generator's noise."""

    def __init__(self, inner: nn.Module):
        super().__init__()
        self.inner = inner

    def forward(self, *args, **kwargs):
        out = self.inner(*args, **kwargs)
        return out + 1e-2 * torch.randn_like(out)


def test_a_recompute_that_draws_random_numbers_is_never_captured(monkeypatch):
    """Each call draws in its MLP: refused at its first recompute, never captured, the run in the knob-off bits with
    the draws. Red if the draw guard is gone."""

    def run(knob: str):
        monkeypatch.setenv(KNOB, knob)
        model = _model()
        for layer in model.base_model.model.model.layers:
            layer.mlp = _Noisy(layer.mlp)
        _, state = _states(model)
        torch.manual_seed(1)
        return _train(model, 3), state

    want, _ = run("0")
    got, state = run("1")
    _same_bits(got, want)
    assert not state.plans and state.refused and all(r == rcg._DRAWS for r in state.refused.values())


def test_a_capture_out_of_memory_turns_the_recompute_graphs_off_in_the_knob_off_bits(reference):
    """The first recompute capture runs out of memory: no later backward replays, the first pass's graphs go on, the
    failed capture's pool is returned in that forward, before its head, and the bits stay the knob-off run's. Red if
    a failed capture is kept, its pool waits a forward, or the run is left broken."""
    want = reference(4)
    model = _model()
    backend = FakeGraphBackend(oom_captures={0})
    first, state = _states(model, backend=backend)
    at_head = []
    model.get_output_embeddings().register_forward_pre_hook(lambda module, args: at_head.append(backend.returned()))
    _same_bits(_train(model, 4), want)
    assert state.disabled and "out of memory" in state.disabled
    assert all(f["replays"] == 0 for f in _forwards(state)) and not first.disabled
    # The recompute's pool is the first made, at the second forward's start.
    assert at_head[1] == {("pool", 1)} and backend.dropped_pool_releases == {("pool", 1): 1}, at_head


def test_a_failed_memory_check_releases_the_recompute_pool_before_the_head_and_the_first_pass_pool_after_the_backward(
    reference,
):
    """The check after the captures fails at the capturing forward's last call: the recompute's pool, in which nothing
    lives between captures, is returned there, before the head; the first pass's, whose outputs and lent masks that
    forward handed on, at a later forward's start, once they are dead; each by one release, in the knob-off bits. Red
    if the first pass's pool is released around what it handed on, or the recompute's waits."""
    want = reference(4)
    model = _model()
    backend = FakeGraphBackend()
    first, state = _states(model, backend=backend, memory=FakeMemory(total=33 * GIB, pools=30 * GIB))
    at_head = []
    model.get_output_embeddings().register_forward_pre_hook(lambda module, args: at_head.append(backend.returned()))
    _same_bits(_train(model, 4), want)
    assert state.disabled and first.disabled
    # The recompute captures first, at the forward's start: its pool is the first made.
    recompute_pool, first_pass_pool = sorted(backend.uses, key=lambda pool: pool[1])
    assert at_head[1] == {recompute_pool} and at_head[-1] == {recompute_pool, first_pass_pool}, at_head
    assert not first.retired and first.released == 2
    assert backend.dropped_pool_releases == {recompute_pool: 1, first_pass_pool: 1}, backend.dropped_pool_releases


def test_a_failed_memory_check_after_the_first_pass_stopped_returns_the_recompute_pool_before_the_head(monkeypatch):
    """The first pass's first capture runs out of memory, then the check at that forward's last call fails: the first
    pass has stopped already, so the recompute's own stop releases its pool, before the head. Red if the recompute's
    pool waits for the next forward's start."""
    monkeypatch.setenv(KNOB, "1")
    monkeypatch.setenv(FIRST_PASS_KNOB, "1")
    model = _model()
    backend = FakeGraphBackend()
    first, state = _states(model, backend=backend, memory=FakeMemory(total=33 * GIB, pools=30 * GIB))
    capture = backend.capture

    def failing_first_pass(body, pool):
        if not backend.oom_captures and any(own.handle == pool for own in first.pools):
            backend.oom_captures = {backend.captures}
        return capture(body, pool)

    monkeypatch.setattr(backend, "capture", failing_first_pass)
    at_head = []
    model.get_output_embeddings().register_forward_pre_hook(lambda module, args: at_head.append(backend.returned()))
    _train(model, 3)
    assert "out of memory" in first.disabled and state.disabled and "GiB" in state.disabled, state.disabled
    # The recompute's pool is the first made, at the second forward's start; the first pass's is the second.
    assert at_head[1] == {("pool", 1), ("pool", 2)}, at_head
    assert backend.dropped_pool_releases == {("pool", 1): 1, ("pool", 2): 1}, backend.dropped_pool_releases


def test_the_recompute_pool_retires_with_its_last_plan_only(monkeypatch):
    """Plans leave one by one: the shared pool stays while any plan holds it, and retires with the last, after which a
    capture opens a new pool. Red if the pool retires while a plan still replays from it."""
    monkeypatch.setenv(FIRST_PASS_KNOB, "0")
    model = _model()
    first, state = _states(model)
    _train(model, 3)
    pool, keys = state.pool, list(state.plans)
    assert pool is not None and len(keys) > 1, state.counts()
    for key in keys[:-1]:
        state._refuse(key, "a test lets it go")
        assert state.pool == pool and not first.retired, (state.pool, first.retired)
    state._refuse(keys[-1], "a test lets it go")
    assert state.pool is None and [entry[0] for entry in first.retired] == [tuple(pool)]


def test_a_recompute_pool_a_tool_keeps_a_tensor_of_waits_for_it(monkeypatch):
    """A capture leaves a tensor of the recompute's pool held past it (a debugger or a sampler keeping the main thread's
    frames): the recompute's graphs go off, and its pool, held with its graphs while the tensor lives (a release of the
    cache from outside meanwhile leaves it alone), is released once the tensor dies, at the next forward's start. Red
    if the drop lets the pool's graphs go, or releases it, around the live tensor."""
    backend = FakeGraphBackend()
    memory = FakeMemory(held=1)
    # The recompute's pool is the first made, at the second forward's start.
    memory.pool_key = ("pool", 1)
    stash = []
    capture = backend.capture

    def kept(body, pool):
        graph, outputs, error, end_error = capture(body, pool)
        if not stash:
            stash.append(outputs.detach())
        return graph, outputs, error, end_error

    monkeypatch.setattr(backend, "capture", kept)
    model = _model()
    first, state = _states(model, backend=backend, memory=memory)
    returned = []

    def between(step, model):
        returned.append(backend.returned())
        if step == 2:
            # A release of the cache from outside (transformers' ``torch_empty_cache_steps``) while the tensor lives.
            backend.release()
        if step == 3:
            stash.clear()

    _train(model, 5, between=between)
    assert state.disabled and "allocated bytes" in state.disabled, state.disabled
    assert ("pool", 1) not in returned[3] and ("pool", 1) in returned[4], returned
    assert backend.dropped_pool_releases[("pool", 1)] == 1
    assert not first.retired and first.released == 1


@pytest.mark.parametrize(("savers_off", "knob"), [(True, "1"), (False, "1"), (True, "0")])
def test_the_warmup_warns_once_where_a_memory_saver_is_off(monkeypatch, caplog, savers_off, knob):
    """The recompute's warm-up on a single Hopper process: with a kernel that frees the pools' memory off and the
    recompute's graphs on, it warns, naming the knobs; with the kernels on, or the recompute's knob off, it does not.
    Red if the warning is gone, or it warns where nothing is off."""
    monkeypatch.setenv(KNOB, knob)
    monkeypatch.setattr(rcg, "find_process_refusal", lambda: None)
    monkeypatch.setattr(rcg, "CudaGraphBackend", FakeGraphBackend)
    # The warm-up's device-thread work runs on the backend's capture stream, which the stand-in has none of.
    monkeypatch.setattr(FakeGraphBackend, "stream", None, raising=False)
    monkeypatch.setattr(rcg, "_warm_device_thread", lambda stream: None)
    off = ["HALO_INKLING2_LOGIT_SOFTCAP_KERNELS", "HALO_ATTENTION_RESIDUAL_SHARED_MESSAGE_NORM"] if savers_off else []
    monkeypatch.setattr(rcg, "memory_savers_off", lambda head: off)
    caplog.set_level("INFO", logger=rcg.__name__)
    model = tiny_family_model(TINY_MOE_FAMILIES[MINI]).to(torch.bfloat16)
    rcg.warm_recompute_graphs(model)
    assert isinstance(rcg.find_recompute_graphs(model), rcg.RecomputeGraphs)
    warned = [record.getMessage() for record in caplog.records if record.levelname == "WARNING"]
    if savers_off and knob == "1":
        assert len(warned) == 1 and all(name in warned[0] for name in off) and KNOB in warned[0], warned
    else:
        assert not warned, warned


def test_a_changed_halo_setting_keys_every_recompute_anew(monkeypatch):
    """A ``HALO_`` setting changes before the fourth step: every structure's key moves with it, so that step's
    recomputes run eager and record, the next step's start captures them, and no plan captured under the old setting
    replays. Red if the key leaves the settings out."""
    monkeypatch.setenv(FIRST_PASS_KNOB, "0")
    model = _model()
    _, state = _states(model)

    def between(step, model):
        if step == 3:
            monkeypatch.setenv("HALO_TEST_SETTING_PROBE", "1")

    _train(model, 6, between=between)
    forwards = _every_forward(state)
    assert [f["replays"] for f in forwards] == [0, CALLS, CALLS, 0, CALLS, CALLS], forwards
    assert forwards[3]["eager"] == {fpg.FIRST_SIGHT: CALLS}, forwards[3]


def test_two_forwards_of_other_padding_before_one_backward_refill_each_ones_masks(monkeypatch):
    """On the kernel's masks, two forwards of one shape but other padding before one backward: each recompute refills
    the staged masks from its own forward's, so every gradient equals the knob-off run's. Red if a refill is skipped
    for a key the other forward's masks filled."""

    def run(knob: str):
        monkeypatch.setenv(KNOB, knob)
        monkeypatch.setenv(FIRST_PASS_KNOB, "0")
        model = _model()
        _on_the_kernel(monkeypatch, model)
        _, state = _states(model)
        grads = []
        for step in range(5):
            first = model(**_padded(2 * step)).logits.float().square().mean()
            second = model(**_padded(2 * step + 1)).logits.float().square().mean()
            (first + 2 * second).backward()
            grads.append({n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None})
            model.zero_grad()
        return grads, state

    want, _ = run("0")
    grads, state = run("1")
    assert all(
        g.keys() == w.keys() and all(torch.equal(g[n], w[n]) for n in w) for g, w in zip(grads, want, strict=True)
    )
    assert sum(f["replays"] for f in _every_forward(state)) >= CALLS, _every_forward(state)


def test_two_forwards_before_one_backward_defer_the_capture(monkeypatch):
    """Two forwards before one backward: at the second forward's start the first's records have no gradient layout yet,
    so nothing captures then; the bits equal the knob-off run's. Red if a record without its backward captures."""

    def run(knob: str):
        monkeypatch.setenv(KNOB, knob)
        model = _model()
        _, state = _states(model)
        grads = []
        for step in range(4):
            first = model(**_batch(step)).logits.float().square().mean()
            second = model(**_batch(100 + step)).logits.float().square().mean()
            (first + 2 * second).backward()
            grads.append({n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None})
            model.zero_grad()
        return grads, state

    want, _ = run("0")
    grads, state = run("1")
    assert all(all(torch.equal(g[n], w[n]) for n in g) for g, w in zip(grads, want, strict=True))
    # Each step's records got their layouts in its backward and captured at the next step's first forward.
    assert state.plans and any(f["replays"] for f in _forwards(state))


def test_an_evaluation_forward_records_nothing(reference):
    """A no-grad evaluation forward between steps takes no slot work, no record and no capture; the training bits are
    the knob-off run's. Red if an evaluation forward records a call."""
    want = reference(4, between=lambda step, model: _evaluate(model))
    model = _model()
    _, state = _states(model)
    seen = []

    def evaluate(step, model):
        before = dict(state.records)
        _evaluate(model)
        seen.append(state.records == before)

    _same_bits(_train(model, 4, between=evaluate), want)
    assert all(seen)


def _evaluate(model):
    model.eval()
    with torch.no_grad():
        model(**_batch(1000))
    model.train()


def test_a_longer_row_drops_every_plan_and_captures_again(reference):
    """A longer row needs longer statics: every plan goes and each structure captures again; the bits stay the
    knob-off run's. Red if a plan keeps reading a buffer that moved."""
    lengths = [11, 11, 11, 17, 17, 17, 11, 11]

    def batch(step):
        return _batch(step, length=lengths[step])

    want = reference(len(lengths), batch=batch)
    model = _model()
    _, state = _states(model)
    _same_bits(_train(model, len(lengths), batch=batch), want)
    assert state.recaptures >= 1 and state.plans


def test_gradient_accumulation_keeps_the_bits(reference):
    want = reference(3, micro=2)
    model = _model()
    _, state = _states(model)
    _same_bits(_train(model, 3, micro=2), want)
    assert any(f["replays"] for f in _forwards(state))


def test_an_upstream_gradient_in_another_layout_runs_that_local_backward_eager_and_captures_again(reference):
    """Every captured structure's upstream gradient in another layout than the one captured, at the fourth step: the
    node runs each local backward eager from its statics and drops the plan, the structures record and capture again,
    the backward's drops counted once against the recapture budget, and replay from the sixth step; the bits stay the
    knob-off run's. Red if B replays on a gradient whose layout its kernels were not captured for, the structures stay
    eager for good, or one switch spends the budget."""
    want = reference(7)
    model = _model()
    _, state = _states(model)

    def skew(step, model):
        if step == 3:
            for plan in state.plans.values():
                shape, stride, *rest = plan.layouts["grad_out"]
                plan.layouts["grad_out"] = (shape, tuple(reversed(stride)), *rest)

    _same_bits(_train(model, 7, between=skew), want)
    forwards = _every_forward(state)
    assert forwards[3]["eager"] == {rcg._GRAD_LAYOUT: CALLS} and forwards[4]["eager"] == {fpg.FIRST_SIGHT: CALLS}
    # The fourth step's forward graphs replay; its local backwards run eager.
    assert [f["replays"] for f in forwards] == [0, CALLS, CALLS, CALLS, 0, CALLS, CALLS], forwards
    assert not state.refused and state.recaptures == 1 and not state.frozen


def test_the_recompute_keeps_one_shapes_plans_and_records(monkeypatch):
    """Two shapes, two steps each: at each change the plans of the last shape go with their pool (freed once at that
    forward's start) and their records too, so no pool holds plans of two shapes and each change counts once; a fixed
    shape drops nothing. Red if a change keeps the last shape's plans or records."""
    monkeypatch.setenv(FIRST_PASS_KNOB, "0")
    model = _model()
    backend = FakeGraphBackend()
    _, state = _states(model, backend=backend)
    pools = []

    def between(step, model):
        pools.append(state.pool)

    _train(model, 9, batch=lambda step: _batch(step, length=(11, 13)[(step // 3) % 2]), between=between)
    # Each shape records at its first step and replays from its second; the changes come at steps 3 and 6.
    assert [f["replays"] for f in _every_forward(state)] == [0, CALLS, CALLS] * 3, _every_forward(state)
    assert state.recaptures == 2 and len({pool for pool in pools if pool is not None}) == 3, (state.counts(), pools)
    assert backend.dropped_pool_releases == {("pool", 1): 1, ("pool", 2): 1}, backend.dropped_pool_releases


def test_a_shape_change_every_step_drops_its_records_and_spends_the_budget(monkeypatch, reference):
    """Two shapes every other step: each forward's start finds the records of the other shape, which go with the
    change, so nothing captures and no pool is made; each such change counts against the recapture budget, and the
    graphs go off once it is spent. The recomputes of a shape whose records went say so, in the knob-off bits. Red if a
    forward captures the last shape's records, or a change that drops only records goes uncounted."""
    monkeypatch.setattr(rcg, "RECAPTURE_BUDGET", 4)
    monkeypatch.setenv(FIRST_PASS_KNOB, "0")

    def batch(step):
        return _batch(step, length=(11, 13)[step % 2])

    want = reference(7, batch=batch)
    monkeypatch.setenv(FIRST_PASS_KNOB, "0")
    model = _model()
    backend = FakeGraphBackend()
    _, state = _states(model, backend=backend)
    _same_bits(_train(model, 7, batch=batch), want)
    assert backend.made == 0 and not state.plans and state.recaptures == 3, state.counts()
    assert "shape changed" in state.disabled and not state.frozen, state.counts()
    forwards = _every_forward(state)
    first, lost = {fpg.FIRST_SIGHT: CALLS}, {rcg._SHAPE_RECORDS: CALLS}
    # The fifth forward's start, the fourth change with records, spends the budget: no later forward qualifies.
    assert [f["eager"] for f in forwards[:4]] == [first, first, lost, lost], forwards
    assert all(not f["eager"] and not f["replays"] and not f["captures"] for f in forwards[4:]), forwards


def test_shapes_in_turn_spend_the_recompute_budget_and_turn_its_graphs_off(monkeypatch, reference):
    """Two shapes, two steps each: every change drops the plans and counts once, and the change that would reach the
    budget turns the graphs off for the run instead of freezing them; later forwards capture and replay nothing, in the
    knob-off bits. Red if a spent budget only freezes the recompute's graphs."""
    monkeypatch.setattr(rcg, "RECAPTURE_BUDGET", 3)
    monkeypatch.setenv(FIRST_PASS_KNOB, "0")

    def batch(step):
        return _batch(step, length=(11, 13)[(step // 2) % 2])

    want = reference(9, batch=batch)
    monkeypatch.setenv(FIRST_PASS_KNOB, "0")
    model = _model()
    _, state = _states(model)
    _same_bits(_train(model, 9, batch=batch), want)
    forwards = _every_forward(state)
    assert [f["replays"] for f in forwards] == [0, CALLS] * 3 + [0] * 3, forwards
    assert "shape changed" in state.disabled and state.recaptures == 2 and not state.frozen, state.counts()


def test_a_change_of_shape_frees_both_tiers_pools_with_one_release(monkeypatch):
    """Both tiers on, two shapes, three steps each: at each change the recompute drops its plans and their pool, has
    no record left to capture and so releases nothing itself, and the first pass's start frees both tiers' pools with
    one release of the cache. Red if the recompute releases at a start with nothing ready to capture."""
    model = _model()
    backend = FakeGraphBackend()
    _, state = _states(model, backend=backend)
    releases = []
    _train(
        model,
        9,
        batch=lambda step: _batch(step, length=(11, 13)[(step // 3) % 2]),
        between=lambda step, model: releases.append(backend.releases),
    )
    assert releases == [0, 0, 0, 0, 1, 1, 1, 2, 2] and backend.releases == 2, (releases, backend.releases)
    assert state.recaptures == 2 and not state.deferred, state.counts()


def test_a_pool_kept_for_good_spends_the_recompute_budget(monkeypatch, reference):
    """A caller keeps a first-pass output of the last forward of one shape for good; the next forwards are of another.
    Each tier counts the change and each start or forward it holds back, and the one that would spend the budget (3
    here) turns its graphs off for the run: the recompute at the sixth step's start, the first pass in that forward;
    in the knob-off bits. Red if a held-back start costs the recompute's budget nothing."""
    monkeypatch.setattr(rcg, "RECAPTURE_BUDGET", 3)
    monkeypatch.setattr(fpg, "RECAPTURE_BUDGET", 3)

    def batch(step):
        return _batch(step, length=11 if step < 3 else 13)

    want = reference(8, batch=batch)
    model = _model()
    first, state = _states(model)
    kept, replay = [], first._replay

    def keeping(graph, key, inputs):
        out = replay(graph, key, inputs)
        if first.forward_index == 3 and not kept:
            kept.append(out)
        return out

    monkeypatch.setattr(first, "_replay", keeping)
    _same_bits(_train(model, 8, batch=batch), want)
    for tier in (state, first):
        assert "recapture budget" in (tier.disabled or "") and tier.deferred == 2, tier.counts()
    assert state.recaptures == 2 and first.recaptures == 2, (state.counts(), first.counts())


def _decoder_layers(model) -> list[nn.Module]:
    return list(model.base_model.model.model.layers)


def _base_weight(model) -> nn.Parameter:
    return next(m for m in _decoder_layers(model)[3].modules() if isinstance(m, LoraLayer)).get_base_layer().weight


# Each a refusal whose capture ran under the state it refuses, put on before a step and taken off before the next:
# gates no survey records (the merged adapter one of the fourth layer's, so the step still trains the others), a
# survey's own reason, autocast. Put on, then take off.
_GATES = {
    "a submodule hook": (
        lambda model: _decoder_layers(model)[3].mlp.register_forward_hook(lambda module, args, out: out * 2.0),
        lambda model, handle: handle.remove(),
    ),
    "a global module hook": (
        lambda model: nn.modules.module.register_module_forward_hook(lambda module, args, out: out),
        lambda model, handle: handle.remove(),
    ),
    "a merged adapter": (
        lambda model: next(m for m in _decoder_layers(model)[3].modules() if isinstance(m, LoraLayer)).merge(),
        lambda model, handle: next(
            m for m in _decoder_layers(model)[3].modules() if isinstance(m, LoraLayer)
        ).unmerge(),
    ),
    "a trained base weight": (
        lambda model: _base_weight(model).requires_grad_(True),
        lambda model, handle: _base_weight(model).requires_grad_(False),
    ),
    "autocast": (
        lambda model: torch.set_autocast_enabled("cpu", True),
        lambda model, handle: torch.set_autocast_enabled("cpu", False),
    ),
}


@pytest.mark.parametrize("gate", list(_GATES))
def test_a_refused_forward_keeps_no_plan_captured_at_its_start(gate, reference):
    """A change of shape at the fourth step leaves records of the new shape ready; a refusal of the modules' state is
    put on before the fifth step, whose start captures them, and taken off before the sixth: the fifth step's plans
    go with it (counted once more), the sixth records again and the seventh captures and replays, in the knob-off
    bits. Red if a plan captured under such a refusal outlives it: the stand-in recomputes against the live modules,
    so only the plans' presence, not a stale replay, is seen here."""
    put_on, take_off = _GATES[gate]
    held, plans = [], []

    def between(step, model):
        if step == 4:
            held.append(put_on(model))
        if step == 5:
            if rcg.uses_recompute_graphs():
                plans.append(len(rcg.find_recompute_graphs(model).plans))
            take_off(model, held.pop())

    def batch(step):
        return _batch(step, length=11 if step < 3 else 13)

    want = reference(7, between=between, batch=batch)
    model = _model()
    _, state = _states(model)
    _same_bits(_train(model, 7, between=between, batch=batch), want)
    forwards = _every_forward(state)
    assert [f["captures"] for f in forwards] == [0, CALLS, 0, 0, CALLS, 0, CALLS], forwards
    assert [f["replays"] for f in forwards] == [0, CALLS, CALLS, 0, 0, 0, CALLS], forwards
    assert forwards[4]["reason"] is not None and plans == [0] and state.recaptures == 2, (plans, state.counts())


def test_a_raised_lora_dropout_keeps_no_plan_captured_at_its_start():
    """LoRA dropout built at 0.05 and held at 0 (no draw), raised for the fifth step alone, after a change of shape
    whose records the fifth step's start captures: those plans go before its backward, so none replays the captured
    draws; the sixth step records again and the seventh captures and replays. Counts only: the stand-in's capture runs
    the body on the CPU generator, where a CUDA capture's draws take the graph's own offsets until a replay."""
    model = _model(dropout=0.05)
    dropouts = [module for module in model.modules() if isinstance(module, nn.Dropout)]
    _, state = _states(model)

    def between(step, model):
        for module in dropouts:
            module.p = 0.05 if step == 4 else 0.0

    _train(model, 7, between=between, batch=lambda step: _batch(step, length=11 if step < 3 else 13))
    forwards = _every_forward(state)
    assert dropouts and [f["captures"] for f in forwards] == [0, CALLS, 0, 0, CALLS, 0, CALLS], forwards
    assert [f["replays"] for f in forwards] == [0, CALLS, CALLS, 0, 0, 0, CALLS], forwards
    assert "Dropout of p=0.05" in forwards[4]["reason"] and state.recaptures == 2 and state.disabled is None


def test_a_setting_changed_while_records_wait_keeps_no_plan_captured_under_it(monkeypatch, reference):
    """A ``HALO_`` setting changed before the second step and back before the third: each of those steps' starts
    captures the last step's records under the other setting, so those plans go (counted twice), and the fourth step,
    the setting unchanged since its last record, captures and replays; in the knob-off bits. Red if a plan captured
    under one setting stays under the key of another, which a numeric setting (TF32) would replay wrong."""

    def between(step, model):
        monkeypatch.setenv("HALO_TEST_RECOMPUTE_SETTING", "b" if step == 1 else "a")

    want = reference(5, between=between)
    model = _model()
    _, state = _states(model)
    _same_bits(_train(model, 5, between=between), want)
    forwards = _every_forward(state)
    assert [f["captures"] for f in forwards] == [0, CALLS, CALLS, CALLS, 0], forwards
    assert [f["replays"] for f in forwards] == [0, 0, 0, CALLS, CALLS], forwards
    assert state.recaptures == 2 and state.disabled is None, state.counts()


# An attention implementation with eager's attention and mask under another name: switching to it moves only a key.
_EAGER_TWIN = "halo_test_eager_twin"


def test_an_attention_implementation_switched_while_records_wait_keeps_no_plan_captured_under_it(
    monkeypatch, reference
):
    """The attention implementation renamed for the second step alone (eager's attention and mask under another name,
    so the forward's shape stays): its start captures the first step's records under the new name and the third
    step's start the second step's under eager, so both go (counted twice), and the fourth step captures and replays;
    in the knob-off bits. Red if a plan's key is checked against the step's settings alone: no survey reads the
    config's attention implementation, so a plan captured under one would replay under the other's key."""
    modeling = sys.modules[type(_decoder_layers(_model())[0].self_attn).__module__]
    monkeypatch.setitem(type(ALL_ATTENTION_FUNCTIONS)._global_mapping, _EAGER_TWIN, modeling.eager_attention_forward)
    monkeypatch.setitem(
        type(ALL_MASK_ATTENTION_FUNCTIONS)._global_mapping, _EAGER_TWIN, ALL_MASK_ATTENTION_FUNCTIONS["eager"]
    )

    def between(step, model):
        _decoder_layers(model)[0].self_attn.config._attn_implementation = _EAGER_TWIN if step == 1 else "eager"

    want = reference(5, between=between)
    model = _model()
    _, state = _states(model)
    _same_bits(_train(model, 5, between=between), want)
    forwards = _every_forward(state)
    assert [f["captures"] for f in forwards] == [0, CALLS, CALLS, CALLS, 0], forwards
    assert [f["replays"] for f in forwards] == [0, 0, 0, CALLS, CALLS], forwards
    assert state.recaptures == 2 and state.disabled is None, state.counts()


def _one_row(step: int, *, length: int = 12, documents: int = 1) -> dict:
    """One row of ``length`` tokens holding ``documents`` documents (two: a packed row), its position ids given."""
    positions = torch.arange(length) if documents == 1 else torch.cat([torch.arange(5), torch.arange(length - 5)])
    return {**_batch(step, rows=1, length=length), "position_ids": positions[None]}


def _packed_fifth_step(step: int) -> dict:
    """Rows of 12 tokens for three steps, then 13 (a first sight, whose records wait), the fifth step's packing two
    documents. The first pass's survey moves once at the second step (the first forward marks the value norms), so a
    plan kept only until then would be dropped by it, whatever the check under test did."""
    return _one_row(step, length=12 if step < 3 else 13, documents=2 if step == 4 else 1)


def test_a_packed_forward_keeps_the_plans_its_start_captured(reference):
    """The fifth step's row packs two documents, so its start captures the fourth step's records and its position ids
    refuse it before any walk of the modules: walked then, they hold nothing against graphs, so the plans stay and the
    sixth step replays them, with no recapture past the change of shape; in the knob-off bits. Red if a refusal by
    the position ids alone drops what the forward's start captured (a recipe mixing packed and single-document rows
    would spend the budget and freeze the tier)."""
    want = reference(7, batch=_packed_fifth_step)
    model = _model()
    _, state = _states(model)
    _same_bits(_train(model, 7, batch=_packed_fifth_step), want)
    forwards = _every_forward(state)
    assert forwards[4]["reason"] == "a row holds more than one document", forwards[4]
    assert [f["captures"] for f in forwards] == [0, CALLS, 0, 0, CALLS, 0, 0], forwards
    assert [f["replays"] for f in forwards] == [0, CALLS, CALLS, 0, 0, CALLS, CALLS], forwards
    assert state.recaptures == 1, state.counts()


def test_a_packed_forward_under_a_gate_drops_the_plans_its_start_captured(reference):
    """As above, with a hook doubling the fourth layer's MLP output for the packed step alone: the walk its position
    ids skipped finds the hook, so the plans go before any replay, the sixth step records again and the seventh
    captures and replays; in the knob-off bits. Red if a refusal by the position ids alone keeps captures it never
    walked the modules for: the sixth step would replay plans captured under the hook."""
    held = []

    def between(step, model):
        if step == 4:
            held.append(_decoder_layers(model)[3].mlp.register_forward_hook(lambda module, args, out: out * 2.0))
        if step == 5:
            held.pop().remove()

    want = reference(7, batch=_packed_fifth_step, between=between)
    model = _model()
    _, state = _states(model)
    _same_bits(_train(model, 7, batch=_packed_fifth_step, between=between), want)
    forwards = _every_forward(state)
    assert forwards[4]["reason"] == "a row holds more than one document", forwards[4]
    assert [f["captures"] for f in forwards] == [0, CALLS, 0, 0, CALLS, 0, CALLS], forwards
    assert [f["replays"] for f in forwards] == [0, CALLS, CALLS, 0, 0, 0, CALLS], forwards
    assert state.recaptures == 2, state.counts()


def test_a_forward_refused_before_its_walk_after_a_packed_one_drops_what_it_captured():
    """Past a change of shape, two forwards before one backward: the first of 13 tokens (its records wait after the
    backward), the second packed, which captures nothing and is refused by its position ids before any walk. The next
    forward, under autocast, captures those records at its start and is refused before its position ids: its captures
    go, the next forward records again and the one after captures and replays. Red if a forward start leaves the last
    forward's position-ids refusal standing, so that this one's walk would find the modules clean and keep captures
    made under autocast."""
    model = _model()
    _, state = _states(model)
    _train(model, 3, batch=lambda step: _one_row(step))

    def loss(step: int, documents: int = 1):
        return model(**_one_row(step, length=13, documents=documents)).logits.float().square().mean()

    (loss(3) + loss(4, documents=2)).backward()
    torch.set_autocast_enabled("cpu", True)
    try:
        loss(5).backward()
    finally:
        torch.set_autocast_enabled("cpu", False)
    for step in (6, 7):
        loss(step).backward()
    forwards = _every_forward(state)[3:]
    assert "autocast" in forwards[2]["reason"], forwards[2]
    assert [f["captures"] for f in forwards] == [0, 0, CALLS, 0, CALLS], forwards
    assert [f["replays"] for f in forwards] == [0, 0, 0, 0, CALLS], forwards
    assert state.recaptures == 2, state.counts()


def test_a_hook_reading_a_layers_output_keeps_the_plans_its_start_captured(reference):
    """A forward hook on the fourth decoder layer itself for the second step: the recompute runs that step eager, but
    a capture calls the layer's forward, not the layer, so the plans its start captured ran no hook and stay, and the
    third step replays them, with no recapture; in the knob-off bits. Red if such a refusal drops them."""
    held = []

    def between(step, model):
        if step == 1:
            held.append(_decoder_layers(model)[3].register_forward_hook(lambda module, args, out: None))
        if step == 2:
            held.pop().remove()

    want = reference(4, between=between)
    model = _model()
    _, state = _states(model)
    _same_bits(_train(model, 4, between=between), want)
    forwards = _every_forward(state)
    assert forwards[1]["reason"] == rcg._LAYER_HOOK, forwards[1]
    assert [f["captures"] for f in forwards] == [0, CALLS, 0, 0], forwards
    assert [f["replays"] for f in forwards] == [0, 0, CALLS, CALLS], forwards
    assert state.recaptures == 0, state.counts()


def test_the_knob_off_captures_nothing_at_a_forward_start(monkeypatch, reference):
    """The knob off for the second step alone, the first step's records waiting at its start: nothing is captured
    there (the records go unused), the third step records again and the fourth captures. Red if a forward start
    captures with the knob off."""

    def between(step, model):
        monkeypatch.setenv(KNOB, "0" if step == 1 else "1")

    want = reference(5, between=between)
    monkeypatch.setenv(KNOB, "1")
    model = _model()
    _, state = _states(model)
    _same_bits(_train(model, 5, between=between), want)
    forwards = _every_forward(state)
    assert [f["captures"] for f in forwards] == [0, 0, 0, CALLS, 0], forwards
    assert state.recaptures == 0, state.counts()


def test_a_forward_that_raises_after_its_start_captured_leaves_no_plan_unchecked(reference):
    """Records of a new shape wait at the fifth step's start, which captures them; that step's first layer then raises
    before their check, and the trainer goes on: the next start drops those plans (counted once more), that step
    records again and the one after captures and replays. Red if plans no check passed outlive the forward that
    captured them."""
    model = _model()
    _, state = _states(model)
    _train(model, 4, batch=lambda step: _batch(step, length=11 if step < 3 else 13))
    qualify = state.qualify

    def raising(*args):
        raise RuntimeError("a layer's forward raised")

    state.qualify = raising
    with pytest.raises(RuntimeError, match="raised"):
        model(**_batch(4, length=13))
    state.qualify = qualify
    assert state.captured_now, state.counts()
    model.zero_grad()
    _train(model, 3, batch=lambda step: _batch(5 + step, length=13))
    forwards = _every_forward(state)[-3:]
    assert [f["captures"] for f in forwards] == [0, CALLS, 0], forwards
    assert [f["replays"] for f in forwards] == [0, CALLS, CALLS], forwards
    assert state.recaptures == 2, state.counts()


@pytest.mark.parametrize("reused", [False, True])
def test_a_copy_fed_the_same_position_ids_takes_no_key_of_the_recompute(monkeypatch, reused):
    """A deep copy of the model trained beside it, after it in each step and fed the same position ids tensor: the
    copy's layers are none of the state's, so every key the state records, captures or replays under names one of its
    own model's layers, its steps replay as alone, and every gradient of both models matches the knob-off run's. With
    ``reused``, the state's index also maps a copy's layer's id to the third layer, as when a layer of the model went
    away and the copy's took its id: the copy's layer is still none of the state's. Red if another model's layer
    reaches the recompute, under the key with no layer index all such layers would share, or under the index of a
    layer whose id it reuses: a plan of one layer replays in another's recompute."""

    def run(knob: str):
        monkeypatch.setenv(KNOB, knob)
        model = _model()
        _, state = _states(model)
        twin = copy.deepcopy(model)
        if reused:
            state._index[id(_decoder_layers(twin)[2])] = 2
        positions = torch.arange(11).expand(2, 11)
        keys, grads = set(), []
        for step in range(4):
            rows = {**_batch(step), "position_ids": positions}
            loss = model(**rows).logits.float().square().mean() + twin(**rows).logits.float().square().mean()
            keys.update(state.records)
            loss.backward()
            keys.update(state.records, state.plans)
            grads.append(
                {
                    f"{tag}.{name}": parameter.grad.clone()
                    for tag, part in (("model", model), ("twin", twin))
                    for name, parameter in part.named_parameters()
                    if parameter.grad is not None
                }
            )
            model.zero_grad()
            twin.zero_grad()
        return keys, grads, state

    _, want, _ = run("0")
    keys, got, state = run("1")
    assert keys and all(key[0] is not None for key in keys), sorted(key[0] for key in keys if key[0] is None)
    assert [f["replays"] for f in _every_forward(state)] == [0, CALLS, CALLS, CALLS], _every_forward(state)
    for step, (a, b) in enumerate(zip(got, want, strict=True)):
        assert a.keys() == b.keys() and a, step
        moved = [name for name in a if not torch.equal(a[name], b[name])]
        assert not moved, (step, moved)


def test_a_parameter_replaced_over_its_own_storage_drops_the_plans(reference):
    """Before the third step a LoRA weight of the fourth layer is replaced by another parameter over the same storage,
    as a wrapper re-registering parameters would: that layer's survey sees another object, the plans go there, and
    the recompute hands the gradient to the live parameter; in the knob-off bits (the optimizer, built on the old
    object, moves that weight in neither run). The calls from the fourth layer's on record in that step and replay
    from the next; the three before it, which found their plans in place, a step later. Red if a plan keeps handing
    the gradient to the parameter it captured."""

    def between(step, model):
        if step == 2:
            lora = next(module for module in _decoder_layers(model)[3].modules() if isinstance(module, LoraLayer))
            lora.lora_A["default"].weight = nn.Parameter(lora.lora_A["default"].weight.data)

    want = reference(5, between=between)
    model = _model()
    _, state = _states(model)
    _same_bits(_train(model, 5, between=between), want)
    assert [f["replays"] for f in _every_forward(state)] == [0, CALLS, 0, CALLS - 3, CALLS], _every_forward(state)
    assert state.recaptures == 1, state.counts()


@pytest.mark.parametrize(
    ("start", "captures", "replays"),
    [(0, [0, 3, 0, 0], [0, 3, 3, 3]), (2, [0, CALLS, 0, 0], [0, CALLS, 0, 0])],
)
def test_a_gradient_hook_on_a_parameter_runs_its_layer_eager(reference, start, captures, replays):
    """A hook doubling a LoRA weight's gradient on the fourth layer, from the first step or, after the graphs were
    captured, from the third: that layer's survey finds it, so from its first call on both tiers run upstream's path
    and the hook runs once per accumulation, as with the knob off, and the gradients match; the three calls before it
    capture and replay (from the third step on, the graphs dropped there first come back a step later). Red if the
    recompute captures or replays the hooked layer: its capture runs the hook on the gradient it hands out, and the
    accumulation runs it again."""

    def between(step, model):
        if step == start:
            weight = next(p for n, p in model.named_parameters() if ".layers.3." in n and "lora_A" in n)
            weight.register_hook(lambda grad: grad * 2)

    want = reference(4, between=between)
    model = _model()
    _, state = _states(model)
    _same_bits(_train(model, 4, between=between), want)
    forwards = _every_forward(state)
    assert all("a gradient hook on weight" in (f["reason"] or "") for f in forwards[start:]), forwards
    assert [f["captures"] for f in forwards] == captures and [f["replays"] for f in forwards] == replays, forwards


def test_a_post_accumulate_hook_on_a_parameter_keeps_the_graphs(reference):
    """A post-accumulate hook doubling a LoRA weight's gradient in place on the fourth layer, from the first step: it is
    no gate (it runs once per accumulation, after the gradient lands, however the recompute computed it), so both tiers
    capture and replay as without it, and the hook runs as often as with the knob off, in the knob-off bits. Red if a
    hook that runs once either way holds the graphs back."""
    calls = []

    def double(parameter):
        calls.append(1)
        parameter.grad.mul_(2)

    def between(step, model):
        if step == 0:
            weight = next(p for n, p in model.named_parameters() if ".layers.3." in n and "lora_A" in n)
            weight.register_post_accumulate_grad_hook(double)

    want = reference(4, between=between)
    calls_off = len(calls)
    model = _model()
    _, state = _states(model)
    _same_bits(_train(model, 4, between=between), want)
    assert [f["replays"] for f in _every_forward(state)] == [0, CALLS, CALLS, CALLS], _every_forward(state)
    assert calls_off and len(calls) == 2 * calls_off, (calls_off, len(calls))


def test_a_layer_hook_and_a_later_gate_drop_the_plans_the_start_captured(reference):
    """Records of a new shape wait at the fifth step's start, which captures them. For that step alone a hook on the
    first decoder layer itself reads its output, which holds the forward out of the recompute but keeps what its start
    captured (no capture calls the layer), and a hook doubling the fourth layer's MLP output is a gate the first pass
    finds at that layer: the recompute follows it all the same and drops those plans, so the sixth step records
    again and the seventh captures and replays; in the knob-off bits. Red if the recompute stops following the first
    pass once it holds a forward out: the sixth step would replay plans captured under the doubling."""
    held = []

    def between(step, model):
        if step == 4:
            held.append(_decoder_layers(model)[0].register_forward_hook(lambda module, args, out: None))
            held.append(_decoder_layers(model)[3].mlp.register_forward_hook(lambda module, args, out: out * 2.0))
        if step == 5:
            for handle in held:
                handle.remove()

    def batch(step):
        return _batch(step, length=11 if step < 3 else 13)

    want = reference(7, between=between, batch=batch)
    model = _model()
    _, state = _states(model)
    _same_bits(_train(model, 7, between=between, batch=batch), want)
    forwards = _every_forward(state)
    assert forwards[4]["reason"] == rcg._LAYER_HOOK, forwards[4]
    assert [f["captures"] for f in forwards] == [0, CALLS, 0, 0, CALLS, 0, CALLS], forwards
    assert [f["replays"] for f in forwards] == [0, CALLS, CALLS, 0, 0, 0, CALLS], forwards
    assert state.recaptures == 2, state.counts()


def test_training_through_the_backbone_alone_keeps_its_captures(monkeypatch):
    """Training on the backbone's hidden states, as the trainers that score them do (GRPO's log-probs, chunked DPO),
    so the model's head never runs: the second step captures every structure and each later one replays it, with no
    recapture, in the knob-off bits. Red if a capture counts as checked only once the forward reaches the head: each
    start would drop the last start's captures as unchecked and spend the budget."""

    def run(knob: str):
        monkeypatch.setenv(KNOB, knob)
        model = _model()
        _, state = _states(model)
        backbone = model.base_model.model.model
        optimizer = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=0.1)
        losses, grads = [], []
        for step in range(6):
            rows = _batch(step)
            hidden = backbone(
                input_ids=rows["input_ids"], position_ids=torch.arange(11).expand(2, 11), use_cache=False
            )
            loss = hidden.last_hidden_state.float().square().mean()
            loss.backward()
            losses.append(loss.detach())
            grads.append({n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None})
            optimizer.step()
            optimizer.zero_grad()
        return (losses, grads), state

    want, _ = run("0")
    got, state = run("1")
    _same_bits(got, want)
    forwards = _every_forward(state)
    assert [f["captures"] for f in forwards] == [0, CALLS, 0, 0, 0, 0], forwards
    assert [f["replays"] for f in forwards] == [0, CALLS, CALLS, CALLS, CALLS, CALLS], forwards
    assert state.recaptures == 0, state.counts()


def test_a_refused_forward_that_captured_nothing_keeps_the_plans(reference):
    """A submodule hook on the fourth layer for the fourth step alone, every structure captured before it: that step's
    calls from the fourth layer's on run eager and its start captured nothing, so the plans stay and the fifth step
    replays them, with no recapture. Red if every refused forward drops the plans."""
    put_on, take_off = _GATES["a submodule hook"]
    held = []

    def between(step, model):
        if step == 3:
            held.append(put_on(model))
        if step == 4:
            take_off(model, held.pop())

    want = reference(6, between=between)
    model = _model()
    _, state = _states(model)
    _same_bits(_train(model, 6, between=between), want)
    assert [f["replays"] for f in _every_forward(state)] == [0, CALLS, CALLS, 3, CALLS, CALLS], _every_forward(state)
    assert state.recaptures == 0, state.counts()


def test_a_retired_pool_holding_a_kept_output_holds_the_recompute_captures_back(monkeypatch, reference):
    """A caller keeps a first-pass output of the last forward of one shape: at the next shape's second forward the
    first pass's pool still waits, so neither tier captures there, each counts it, and the recomputes say why; once the
    caller lets go, the next forward's start frees the pool and both capture, in the knob-off bits. Red if the recompute
    captures beside the waiting pool."""

    def batch(step):
        return _batch(step, length=(11, 11, 11, 13, 13, 13, 13)[step])

    want = reference(7, batch=batch)
    model = _model()
    first, state = _states(model)
    kept, replay = [], first._replay

    def keeping(graph, key, inputs):
        out = replay(graph, key, inputs)
        if first.forward_index == 3 and not kept:
            kept.append(out)
        return out

    def between(step, model):
        if step == 5:
            kept.clear()

    monkeypatch.setattr(first, "_replay", keeping)
    _same_bits(_train(model, 7, batch=batch, between=between), want)
    forwards = _every_forward(state)
    assert [f["captures"] for f in forwards] == [0, CALLS, 0, 0, 0, CALLS, 0], forwards
    assert forwards[4]["eager"] == {fpg.RETIRED_POOL_WAITS: CALLS}, forwards[4]
    assert state.deferred == 1 and first.deferred == 1, (state.counts(), first.counts())
    # Each tier counts the change of shape once and the start it held back once.
    assert state.recaptures == 2 and first.recaptures == 2, (state.counts(), first.counts())
    assert [f["captures"] for f in _every_forward(first)] == [0, CALLS, 0, 0, 0, CALLS, 0], _every_forward(first)


def test_a_capture_the_allocator_will_not_begin_turns_the_recompute_graphs_off(monkeypatch, reference):
    """With the pool left to the plans that leave it (as before the plans' last graphs took their pool with them), the
    next capture goes into a pool whose graphs are all gone and the allocator refuses to begin it: the recompute's
    graphs go off for the run and its recomputes run eager, in the knob-off bits, the forward never raising. Red if a
    refused begin escapes the capture."""
    want = reference(7)
    monkeypatch.setattr(rcg.RecomputeGraphs, "_let_go", lambda self, graphs: None)
    model = _model()
    backend = FakeGraphBackend()
    _, state = _states(model, backend=backend)

    def skew(step, model):
        if step == 3:
            for plan in state.plans.values():
                shape, stride, *rest = plan.layouts["grad_out"]
                plan.layouts["grad_out"] = (shape, tuple(reversed(stride)), *rest)

    _same_bits(_train(model, 7, between=skew), want)
    assert backend.refused_begins == 1 and "did not begin" in state.disabled, (backend.refused_begins, state.disabled)
    assert all(f["replays"] == 0 for f in _every_forward(state)[5:]), _every_forward(state)


@pytest.mark.parametrize(
    ("where", "untaken"), [("positional", False), ("keyword", True), ("nested", True), ("none", False)]
)
def test_a_record_tells_a_gradient_outside_the_positional_tensors(where, untaken):
    """A record takes the positional tensors that carry a gradient and marks one carried anywhere else, a keyword or a
    tensor nested in a container, which the node would not hand back. Red if a keyword's or a nested tensor's
    gradient goes unmarked, or a positional one is marked."""
    hidden = torch.ones(2, 3, requires_grad=where == "positional")
    extra = torch.ones(3, requires_grad=where in ("keyword", "nested"))
    args = (hidden, [extra]) if where == "nested" else (hidden,)
    kwargs = {"bias": extra} if where == "keyword" else {}
    record = rcg._Record(nn.Linear(3, 3), lambda layer, *a, **k: None, fpg.CallInputs(args, kwargs))
    assert record.untaken is untaken and record.taking == (["arg0"] if where == "positional" else []), record.taking


def test_a_structure_whose_keyword_tensor_takes_a_gradient_is_refused(monkeypatch, reference):
    """A call whose tensor outside its positional arguments takes a gradient (a keyword, a nested one), which the node
    would not hand back: the structure is refused at its eager recompute, counted, and runs eager, in the knob-off
    bits. Red if it captures and drops that gradient. The tiny Mini passes none, so a call's keyword tensor is made to
    take one by its record."""
    want = reference(4)
    record = rcg._Record.__init__

    def untaken(self, *args, **kwargs):
        record(self, *args, **kwargs)
        self.untaken = True

    monkeypatch.setattr(rcg._Record, "__init__", untaken)
    model = _model()
    _, state = _states(model)
    _same_bits(_train(model, 4), want)
    assert set(state.counts()["refused"]) == {rcg._UNTAKEN} and not state.plans, state.counts()
    assert all(f["replays"] == 0 for f in _forwards(state)), _forwards(state)


def test_statics_that_run_out_of_memory_growing_turn_the_recompute_graphs_off(monkeypatch, reference):
    """The statics run out of memory as they grow at a forward's start: the recompute's graphs go off for the run
    and every recompute runs eager, in the knob-off bits, the forward never raising. Red if the error escapes."""
    want = reference(4)

    def no_room(self, need):
        raise torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 64.00 MiB")

    monkeypatch.setattr(rcg._Statics, "grow", no_room)
    model = _model()
    _, state = _states(model)
    _same_bits(_train(model, 4), want)
    assert "growing the statics ran out of memory" in state.disabled and not state.plans, state.disabled


@pytest.mark.parametrize("new_peak", [True, False])
def test_the_tail_comes_from_a_forward_without_first_pass_graphs_to_its_peak(new_peak):
    """The check's tail is read in the first step alone (its first pass runs no graph): from before the head to the
    step's peak where that passed the process's earlier peak, else to the head. Red if a forward with first-pass graphs
    updates it, or the head stands in for a higher peak the step set."""
    model = _model()
    memory = FakeMemory()
    _, state = _states(model, memory=memory)
    growth = [(7, 3), (9, 4), (11, 5), (13, 6)]
    step = {}

    def start(index, model):
        step["index"] = index
        memory.allocated_now = 10 * GIB
        memory.peak = 10 * GIB if new_peak else 100 * GIB

    def at_head(module, args):
        to_head, past = growth[step["index"]]
        memory.allocated_now = (10 + to_head) * GIB
        if new_peak:
            memory.peak = (10 + to_head + past) * GIB

    model.get_output_embeddings().register_forward_pre_hook(at_head)
    _train(model, 4, between=start)
    assert state.free_tail == (10 if new_peak else 7) * GIB, state.free_tail


def test_the_memory_check_turns_both_tiers_off_where_the_pools_pass_the_device(reference):
    """After the captures, the default pool's bytes before the head plus the tail of a forward without first-pass
    graphs, every pool and the bytes outside the allocator pass the device: both tiers turn off at once, and the bits
    stay the knob-off run's. Red if the check is gone or spares the first pass."""
    want = reference(4)
    model = _model()
    first, state = _states(model, memory=FakeMemory(total=33 * GIB, pools=30 * GIB))
    _same_bits(_train(model, 4), want)
    assert state.disabled and "of the device's" in state.disabled
    assert first.disabled == state.disabled


def test_the_memory_check_counts_what_the_default_pool_holds_after_the_captures(reference):
    """The default pool holding nearly the device when the captures are done (the growth and the pools as small as in
    any run): both tiers turn off. Red if the check reads only the earlier forward's head and the pools."""
    want = reference(4)
    model = _model()
    memory = FakeMemory()
    first, state = _states(model, memory=memory)

    def resident(step, model):
        if step == 1:
            memory.allocated_now = 999 * GIB

    _same_bits(_train(model, 4, between=resident), want)
    assert state.disabled and "of the device's" in state.disabled and first.disabled == state.disabled


def test_without_a_head_reading_the_check_skips_and_both_tiers_go_on():
    """A backbone trained without its head (as a scorer of hidden states would be): no forward notes a reading, so the
    check after the captures checks nothing, counts it and leaves both tiers on, which replay. Red if a missing reading
    turns the first pass off."""
    model = _model()
    first, state = _states(model)
    backbone = model.base_model.model.model
    optimizer = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=0.1)
    for step in range(5):
        backbone(**_batch(step)).last_hidden_state.float().square().mean().backward()
        optimizer.step()
        optimizer.zero_grad()
    assert first.disabled is None and state.disabled is None and state.unchecked >= 1, state.unchecked
    assert _forwards(first)[-1]["replays"] == CALLS and _forwards(state)[-1]["replays"] == CALLS


ALTERNATING = [11, 17] * 7
ROTATING = [11, 14, 17] * 8


def _run_lengths(monkeypatch, knob: str, lengths: list[int], *, backend=None, memory=None, between=None):
    monkeypatch.setenv(KNOB, knob)
    model = _model()
    first, state = _states(model, backend=backend, memory=memory)
    result = _train(model, len(lengths), batch=lambda step: _batch(step, length=lengths[step]), between=between)
    return result, first, state


def _every_forward(state) -> list[dict]:
    """Each forward's counts, the latest one included."""
    return [*_forwards(state), state.current]


def _first_pass_triples(first) -> list[tuple]:
    return [(f["captures"], f["replays"], f["eager"], f["eager_live"]) for f in _every_forward(first)]


def test_alternating_row_lengths_capture_each_structure_once_in_the_knob_off_bits(monkeypatch):
    """Rows of 11 and 17 tokens in turn, 14 forwards: the recompute captures 11 at the second forward, drops it for
    17's longer statics at the third, captures 11 again at the fourth, and replays every call from there; the first
    pass counts the same as with the recompute's knob off; the bits are the knob-off run's. Red if a plan or record
    keeps a first pass's tensor (the first pass then sees its outputs live), or the plans churn."""
    _no_shape_rule(monkeypatch)
    want, first_off, _ = _run_lengths(monkeypatch, "0", ALTERNATING)
    got, first_on, state = _run_lengths(monkeypatch, "1", ALTERNATING)
    _same_bits(got, want)
    assert _first_pass_triples(first_on) == _first_pass_triples(first_off)
    forwards = _every_forward(state)
    assert [f["captures"] for f in forwards] == [0, CALLS, CALLS, CALLS] + [0] * 10, forwards
    assert [f["replays"] for f in forwards] == [0, 0, 0] + [CALLS] * 11, forwards
    assert state.recaptures == 1 and len(state.plans) == 2 * CALLS and not state.frozen


def test_three_rotating_row_lengths_settle_while_the_first_pass_freezes(monkeypatch):
    """Rows of 11, 14 and 17 tokens in turn, 24 forwards: the first pass evicts until its budget freezes it; the
    recompute captures each structure (dropping twice for longer statics), never freezes, and from the sixth forward
    replays every call and captures nothing; the first pass counts the same as with the recompute's knob off; the bits
    are the knob-off run's. Red if the recompute churns where the first pass does, or a replay reads stale inputs."""
    _no_shape_rule(monkeypatch)
    want, first_off, _ = _run_lengths(monkeypatch, "0", ROTATING)
    got, first_on, state = _run_lengths(monkeypatch, "1", ROTATING)
    _same_bits(got, want)
    assert _first_pass_triples(first_on) == _first_pass_triples(first_off)
    assert first_on.planner.frozen and not state.frozen
    forwards = _every_forward(state)
    assert [f["captures"] for f in forwards] == [0] + [CALLS] * 5 + [0] * 18, forwards
    assert [f["replays"] for f in forwards] == [0] * 5 + [CALLS] * 19, forwards
    assert state.recaptures == 2 and len(state.plans) == 3 * CALLS


def test_the_memory_check_runs_once_every_pool_of_its_forward_is_in_place(monkeypatch):
    """Rows of 11 and 17 tokens in turn, where the first pass captures inside forwards in which the recompute captured
    at the start: each forward that captured in either tier checks once, after its last capture. Red if the check runs
    at the forward's start, before the first pass's captures of that forward."""
    backend = FakeGraphBackend()
    seen, ends = [], {}

    class Watched(FakeMemory):
        def device(self):
            seen.append((state_box["first"].forward_index, backend.captures))
            return super().device()

    state_box = {}
    memory = Watched()

    def mark(step, model):
        ends[step] = backend.captures

    monkeypatch.setenv(KNOB, "1")
    model = _model()
    state_box["first"], state = _states(model, backend=backend, memory=memory)
    _train(model, len(ALTERNATING), batch=lambda step: _batch(step, length=ALTERNATING[step]), between=mark)
    ends[len(ALTERNATING)] = backend.captures
    pairs = zip(_every_forward(state_box["first"]), _every_forward(state), strict=True)
    capturing = [index + 1 for index, (a, b) in enumerate(pairs) if a["captures"] or b["captures"]]
    assert [forward for forward, _ in seen] == capturing and state.checks == len(capturing), (seen, capturing)
    assert all(captures == ends[forward] for forward, captures in seen), (seen, ends)


def test_the_memory_check_adds_the_default_pool_the_tail_every_pool_and_the_bytes_outside():
    """The check's terms at the second forward's last layer, the first pass's newest pool holding 1 GiB allocated of 2
    reserved and the allocated bytes raised from 10 to 12 GiB just before the last layer: the default pool (12 less
    the pool's 1), the first forward's tail (7 GiB from after its last layer to its head, no new peak), the pool's 2 GiB
    and the 1 GiB outside the allocator. Red if a term goes, the first pass's pool is taken off the tail, or the tail
    is measured from the forward's start."""
    memory = FakeMemory(held=1 * GIB)
    model = _model()
    first, state = _states(model, memory=memory)

    def start(step, model):
        memory.allocated_now = 10 * GIB
        memory.peak = 100 * GIB

    def before_last(module, args):
        memory.allocated_now = 12 * GIB
        if first.pools:
            memory.pool_key = tuple(first.pools[-1].handle)

    def at_head(module, args):
        memory.allocated_now = 19 * GIB

    model.base_model.model.model.layers[-1].register_forward_pre_hook(before_last)
    model.get_output_embeddings().register_forward_pre_hook(at_head)
    _train(model, 2, between=start)
    assert memory.pool_key != ("fake",), "premise: the first pass opened a pool"
    assert state.last_check == {
        "default_now": 11 * GIB,
        "tail": 7 * GIB,
        "private_reserved": 2 * GIB,
        "outside": 1 * GIB,
        "need": 21 * GIB,
        "total": 1000 * GIB,
    }, state.last_check


def test_with_every_other_layer_checkpointed_the_check_runs_at_the_last_checkpointed_call(monkeypatch):
    """``every_n_layers=2``: the last layer takes no checkpoint (no first pass, no recompute, so neither tier stands
    behind it); the forward where both tiers capture checks once, at its last checkpointed call, and the bits are the
    knob-off run's. Red if the check waits for a layer that never comes."""

    def run(knob: str):
        monkeypatch.setenv(KNOB, knob)
        model = _model(every_n_layers=2)
        first, state = _states(model)
        return _train(model, 4), model, first, state

    want, _, _, _ = run("0")
    got, model, first, state = run("1")
    _same_bits(got, want)
    assert not model.base_model.model.model.layers[-1].gradient_checkpointing, "premise: the last layer takes none"
    assert state.checks == 1 and state.unchecked == 0 and state.last_check, state.counts()
    assert _every_forward(state)[-1]["replays"] > 0 and _every_forward(first)[-1]["replays"] > 0


def test_a_forward_that_captures_past_its_check_is_counted_at_its_head(monkeypatch):
    """Every layer checkpointed in the first and third steps, every other one in the second: the third forward runs
    more checkpointed calls than the second, so its check comes at the second's count, before the first pass's last
    captures (of the first forward's calls, seen a second time); its head counts it unchecked and warns, and the bits
    are the knob-off run's. Red if a forward that captured after its check goes unnoticed."""

    def run(knob: str):
        monkeypatch.setenv(KNOB, knob)
        model = _model()
        _, state = _states(model)

        def every_other(step, model):
            for index, layer in enumerate(model.base_model.model.model.layers):
                layer.gradient_checkpointing = step != 1 or index % 2 == 0

        return _train(model, 4, between=every_other), state

    want, _ = run("0")
    got, state = run("1")
    _same_bits(got, want)
    assert state.unchecked >= 1, state.counts()


def test_a_tensor_several_calls_take_is_copied_once_per_backward(reference):
    """The attention mask and relative distances every call takes, and the block states two calls of a block take,
    are copied into their statics once in a backward, in the knob-off bits; what a backward loaded is forgotten by the
    next forward, whose tensors may take the same addresses. Red if a reused static is stale (the bits move), nothing
    is reused, or a load outlives its backward."""
    want = reference(4)
    model = _model()
    _, state = _states(model)
    at_forward = []

    def first_pass(module, args):
        # A decoder layer's hooks run once a forward, around its checkpoint, after the first layer opened the forward.
        at_forward.append(len(state.statics.loaded))

    model.base_model.model.model.layers[1].register_forward_pre_hook(first_pass)
    _same_bits(_train(model, 4), want)
    assert all(f["reused_inputs"] > 0 for f in _every_forward(state)[1:]), _every_forward(state)
    assert state.statics.loaded and at_forward and not any(at_forward), at_forward


class _Rebinding(nn.Module):
    """A module whose forward rebinds a tensor attribute: a copy of its last output's sum."""

    def __init__(self, inner: nn.Module):
        super().__init__()
        self.inner = inner
        self.last = torch.zeros(1)

    def forward(self, *args, **kwargs):
        out = self.inner(*args, **kwargs)
        self.last = out.detach().float().sum().reshape(1)
        return out


def test_a_call_that_rebinds_a_tensor_attribute_is_never_captured(monkeypatch):
    """Each MLP rebinds a tensor attribute in its forward, an effect no replay makes: every structure is refused at its
    first recompute, and the bits are the knob-off run's. Red if such a call is captured."""

    def run(knob: str):
        monkeypatch.setenv(KNOB, knob)
        model = _model()
        for layer in model.base_model.model.model.layers:
            layer.mlp = _Rebinding(layer.mlp)
        _, state = _states(model)
        return _train(model, 3), state

    want, _ = run("0")
    got, state = run("1")
    _same_bits(got, want)
    assert not state.plans and state.refused and all(r == rcg._REBINDS for r in state.refused.values())


def _writing(forward):
    """An attention forward that writes the call's position ids in place (their values unchanged) before it runs."""

    @functools.wraps(forward)
    def wrapped(self, *args, **kwargs):
        with torch.no_grad():
            kwargs["position_ids"].add_(0)
        return forward(self, *args, **kwargs)

    return wrapped


def test_a_call_that_writes_its_input_in_place_is_never_captured(monkeypatch):
    """Every attention module writes the layer call's position ids in place, a write a replay would make on the static
    copy alone: every structure is refused at its first recompute, and the bits are the knob-off run's. Red if such a
    call is captured."""
    for attention in {type(layer.self_attn) for layer in _model().base_model.model.model.layers}:
        monkeypatch.setattr(attention, "forward", _writing(attention.forward))

    def run(knob: str):
        monkeypatch.setenv(KNOB, knob)
        model = _model()
        _, state = _states(model)
        return _train(model, 3), state

    want, _ = run("0")
    got, state = run("1")
    _same_bits(got, want)
    assert not state.plans and state.refused and all(r == rcg._WRITES_INPUTS for r in state.refused.values())


def test_a_tensor_changed_in_place_since_its_load_is_copied_again(monkeypatch):
    """A replay's leaves loaded twice copy nothing the second time; the attention mask then written in place (its
    address and layout unchanged, its version moved) is copied again, and its static holds the new values. Red if a
    load takes a tensor for the one its static holds without comparing versions."""
    model = _model()
    _, state = _states(model)
    taken = []
    replay = state.replay_forward
    monkeypatch.setattr(
        state, "replay_forward", lambda plan, leaves: taken.append((plan, leaves)) or replay(plan, leaves)
    )
    _train(model, 2)
    plan, leaves = taken[-1]
    tensors = sum(key is not None for key in plan.static_keys)
    state.statics.loaded.clear()
    assert plan.load(leaves) == 0 and plan.load(leaves) == tensors
    index = plan.roles.index("attention_mask")
    with torch.no_grad():
        leaves[index].add_(1)
    assert plan.load(leaves) == tensors - 1
    assert torch.equal(plan.leaves[index], leaves[index])


def test_a_plan_that_fails_to_bind_leaves_its_structure_eager(monkeypatch, reference):
    """Staging the block masks raises in every plan's binding, as an entry the staging could not read once did: no
    training step breaks, each structure is refused with the error and runs eager, and the bits are the knob-off run's.
    Red if a binding's failure escapes the capture."""
    want = reference(4)

    def broken(*args):
        raise ValueError("not enough values to unpack (expected 3, got 2)")

    monkeypatch.setattr(rcg, "stage_block_masks", broken)
    model = _model()
    _, state = _states(model)
    _same_bits(_train(model, 4), want)
    assert not state.plans and len(state.refused) == CALLS and state.disabled is None
    assert all(reason.startswith("binding its statics failed: ValueError") for reason in state.refused.values())
    assert all(f["replays"] == 0 for f in _every_forward(state))


def _noisy_mlps(model, monkeypatch) -> None:
    for layer in model.base_model.model.model.layers:
        layer.mlp = _Noisy(layer.mlp)


def _failing_bindings(model, monkeypatch) -> None:
    def broken(*args):
        raise ValueError("not enough values to unpack (expected 3, got 2)")

    monkeypatch.setattr(rcg, "stage_block_masks", broken)


# How a test brings a refusal about: the model's change, the stand-in backend's failing captures, and the start of the
# one reason every refused structure takes (None: the failure turns the graphs off and refuses nothing).
REFUSALS = {
    "draws": (_noisy_mlps, {}, rcg._DRAWS),
    "a failed capture": (None, {"failing_captures": {0}}, "capture of F failed: RuntimeError"),
    "a failed binding": (_failing_bindings, {}, "binding its statics failed: ValueError"),
    "a capture out of memory": (None, {"oom_captures": {0}}, None),
}


@pytest.mark.parametrize("name", REFUSALS)
def test_a_refused_call_structure_warns_its_reason_once(monkeypatch, caplog, name):
    """Structures refused at their eager recompute, their capture or their binding over four steps, one or many for one
    reason: rank 0 warns once, at WARNING, naming the reason; a capture out of memory turns the graphs off, whose own
    warning names it, and warns no refusal. Red if a refusal says nothing, logs below WARNING or warns per structure."""
    monkeypatch.setattr(rcg, "_warned", set())
    caplog.set_level("INFO", logger=rcg.__name__)
    change, failure, reason = REFUSALS[name]
    model = _model()
    if change is not None:
        change(model, monkeypatch)
    _, state = _states(model, backend=FakeGraphBackend(**failure))
    _train(model, 4)
    lines = [(record.levelname, record.getMessage()) for record in caplog.records]
    refusals = [(level, message) for level, message in lines if "recompute refuses a call structure" in message]
    if reason is None:
        stops = [message for _, message in lines if "recompute stops replaying graphs: a capture ran out" in message]
        assert not state.refused and not refusals and len(stops) == 1, (state.refused, refusals, stops)
        return
    reasons = set(state.refused.values())
    assert len(reasons) == 1 and next(iter(reasons)).startswith(reason), state.refused
    message = f"Inkling-2-Mini's recompute refuses a call structure: {next(iter(reasons))}."
    assert refusals == [("WARNING", message)], refusals


def test_a_forward_whose_check_ran_before_its_last_checkpointed_call_is_counted_at_its_head(monkeypatch):
    """Every other layer checkpointed in the first step, every layer from the second, the first pass eager: the second
    forward captures the first's structures at its start and checks at the first forward's count of calls, half its
    own, so the layers past that call go unchecked; its head counts it and warns, while the third forward's check
    passes. The bits are the knob-off run's. Red if a check that saw part of the forward's calls passes for a whole
    one."""
    monkeypatch.setenv(FIRST_PASS_KNOB, "0")

    def run(knob: str):
        monkeypatch.setenv(KNOB, knob)
        model = _model()
        _, state = _states(model)

        def checkpointed(step, model):
            for index, layer in enumerate(model.base_model.model.model.layers):
                layer.gradient_checkpointing = step != 0 or index % 2 == 0

        return _train(model, 3, between=checkpointed), state

    want, _ = run("0")
    got, state = run("1")
    _same_bits(got, want)
    assert [f["captures"] for f in _every_forward(state)] == [0, CALLS // 2, CALLS // 2], _every_forward(state)
    assert state.checks == 2 and state.unchecked == 1, state.counts()


def _padded(step: int) -> dict:
    """Two rows, the second's last one to four tokens padding, as many as moves each step."""
    mask = torch.ones(2, 11, dtype=torch.long)
    mask[1, 10 - step % 4 :] = 0
    return {**_batch(step), "attention_mask": mask}


def _relative_attention_on_cpu(note):
    """The relative-attention kernel's CPU stand-in: the attention its masks admit, from the bounds and, at block
    granularity, the block lists, in dense fp32; ``note`` takes each call's launch arguments first. It takes the forward
    tiles and the far-block loop's switch and computes alike under each: it holds the attention's values, not the
    kernel's rounding."""

    def attention(query, key, value, bias, masks, scale, *, forward_config, far_loop):
        note(query, key, bias, masks.block_mask, (masks.first, masks.valid), scale)
        rows, heads, length, _ = query.shape
        groups = heads // key.shape[1]
        keys, values = (t.float().repeat_interleave(groups, dim=1) for t in (key, value))
        scores = query.float() @ keys.transpose(-1, -2) * scale
        index = torch.arange(length)
        distance = index[:, None] - index[None, :]
        at = distance.clamp(0, bias.shape[-1] - 1).expand(rows, heads, length, length)
        relative = bias.float().permute(0, 2, 1, 3).gather(-1, at)
        scores = torch.where(distance < bias.shape[-1], scores + relative, scores)
        reach = (distance >= 0) & (index >= masks.first[:, :, None]) & (masks.valid[:, None, :] > 0)
        tile = flex._TILE
        blocks = masks.block_mask.to_dense().repeat_interleave(tile, -2).repeat_interleave(tile, -1)
        keep = reach[:, None] & blocks[..., :length, :length].bool()
        scores = scores.masked_fill(~keep, float("-inf"))
        return (torch.softmax(scores, dim=-1) @ values).to(query.dtype), torch.logsumexp(scores, dim=-1)

    return attention


def _flex_on_cpu(note):
    """FlexAttention compiled on a backend a CPU runs; ``note`` takes each call's launch arguments first, its bounds
    read off the mask function's closure."""
    compiled = torch.compile(flex_attention, dynamic=True, backend="aot_eager")

    def attention(query, key, value, *, block_mask, scale, **kwargs):
        cells = block_mask.mask_mod.__closure__
        bounds = tuple(cell.cell_contents for cell in cells if isinstance(cell.cell_contents, torch.Tensor))
        note(query, key, None, block_mask, bounds, scale)
        return compiled(query, key, value, block_mask=block_mask, scale=scale, **kwargs)

    return attention


@pytest.mark.parametrize("path", ["kernel", "flex"])
def test_the_attention_reads_staged_masks_refilled_once_a_backward_in_the_knob_off_bits(monkeypatch, path):
    """Mini's attention on the relative-attention kernel (a CPU stand-in that reads the bounds and the block lists) or
    on FlexAttention, the first pass eager, the padding moving each step: every recompute replays from the second step
    in the knob-off bits; F's attention reads the staged copies, the kernel's under their tagged keys; at every replay
    it takes the arguments its capture took (shapes, scale, the bounds' and the block lists' addresses), so a graph
    that keeps them reads this step's masks; each mask is refilled once a backward, and its notes go at each forward.
    Red if a refill leaves a mask behind or binds another tensor, a key is copied at every call, or the notes outlive
    their backward."""
    apply_inkling2_patches()
    flex.register_inkling2_relative_flex()
    monkeypatch.setenv(FIRST_PASS_KNOB, "0")
    monkeypatch.setattr(flex, "_uses_relative_attention_kernel", lambda *args: path == "kernel")
    monkeypatch.setattr(flex_attention_module, "_validate_device", no_device_check)
    phase, launches = {}, []

    def note(query, key, bias, block_mask, bounds, scale):
        tables = (t for t in block_mask.as_tuple() if isinstance(t, torch.Tensor))
        shapes = tuple(tuple(t.shape) for t in (query, key) + (() if bias is None else (bias,)))
        pointers = tuple(t.data_ptr() for t in (*bounds, *tables))
        launches.append((phase.get("graph"), phase.get("kind"), (shapes, scale, pointers)))

    monkeypatch.setattr(flex, "relative_attention", _relative_attention_on_cpu(note))
    monkeypatch.setattr(flex, "_compiled_flex", _flex_on_cpu(note))

    def run(knob: str):
        monkeypatch.setenv(KNOB, knob)
        model = _model()
        model.config._attn_implementation = flex.INKLING2_RELATIVE_FLEX
        backend = FakeGraphBackend()
        capture, replay = backend.capture, backend.replay

        def captured(body, pool):
            phase.update(graph=body, kind="capture")
            try:
                return capture(body, pool)
            finally:
                phase.clear()

        def replayed(graph):
            phase.update(graph=graph.body, kind="replay")
            try:
                replay(graph)
            finally:
                phase.clear()

        backend.capture, backend.replay = captured, replayed
        _, state = _states(model, backend=backend)
        return state, model

    state, model = run("0")
    want = _train(model, 5, batch=_padded)
    launches.clear()
    state, model = run("1")
    begin, versions, cleared = state.begin_forward, [], []

    def copies_so_far():
        # Every copy into a staged bound moves its version.
        return sum(call.first._version for own in state.statics.masks.values() for call in own)

    def begun(*args):
        versions.append(copies_so_far())
        begin(*args)
        cleared.append(not state.statics.copied)

    monkeypatch.setattr(state, "begin_forward", begun)
    _same_bits(_train(model, 5, batch=_padded), want)
    versions.append(copies_so_far())
    copies = [after - before for before, after in zip(versions[:-1], versions[1:], strict=True)]
    assert [f["replays"] for f in _every_forward(state)] == [0] + [CALLS] * 4, _every_forward(state)
    keys = {key for plan in state.plans.values() for key in plan.mask_keys}
    assert keys and all(plan.mask_keys for plan in state.plans.values())
    assert all((key[0] == flex._KERNEL_MASKS) == (path == "kernel") for key in keys), keys
    # One copy per staged call: FlexAttention's calls are one per row, the kernel's one over the batch.
    staged_calls = sum(len(own) for own in state.statics.masks.values())
    assert all(cleared) and copies[1:] == [staged_calls] * 4, copies
    staged = {
        t.data_ptr()
        for own in state.statics.masks.values()
        for call in own
        for t in flex._call_tensors(call)
        if t is not None
    }
    by_graph = {}
    for graph, kind, arguments in launches:
        if graph is not None:
            by_graph.setdefault(graph, []).append((kind, arguments))
    assert len(by_graph) == CALLS
    for seen in by_graph.values():
        # The capture's launches, then each replay's in their order: the kernel launches once a layer call,
        # FlexAttention once a row.
        captured = [arguments for kind, arguments in seen if kind == "capture"]
        assert captured and all(set(arguments[2]) <= staged for arguments in captured)
        assert (
            seen
            == [("capture", arguments) for arguments in captured]
            + [("replay", arguments) for arguments in captured] * 4
        )


def _on_the_kernel(monkeypatch, model) -> None:
    """Mini's attention on the relative-attention kernel's CPU stand-in, whose masks the first pass's graphs build in
    their pool and lend to the forward's position ids."""
    apply_inkling2_patches()
    flex.register_inkling2_relative_flex()
    monkeypatch.setattr(flex, "_uses_relative_attention_kernel", lambda *args: True)
    monkeypatch.setattr(flex_attention_module, "_validate_device", no_device_check)
    monkeypatch.setattr(flex, "relative_attention", _relative_attention_on_cpu(lambda *args: None))
    model.config._attn_implementation = flex.INKLING2_RELATIVE_FLEX


def _each_dropped_pool_returned_once(first, state, backend) -> None:
    """Every pool no tier holds any more, returned whole by exactly one release, and none left waiting. The stand-in
    raises at a release that finds a pool's graphs gone while a storage a capture allocated in it lives."""
    first.release_retired()
    held = {tuple(pool.handle) for pool in first.pools} | ({tuple(state.pool)} if state.pool is not None else set())
    dropped = set(backend.uses) - held
    assert dropped and not first.retired and backend.returned() == dropped, (dropped, backend.allocated)
    assert backend.dropped_pool_releases == dict.fromkeys(dropped, 1), backend.dropped_pool_releases


def test_a_structure_change_releases_neither_tiers_pool_around_the_masks_it_lent(monkeypatch):
    """On the kernel's masks, a LoRA weight stops taking a gradient before the third step: the first pass drops its
    graphs at that forward's start, while the masks they lent to the last step's position ids live on in that step's
    checkpoints, and the recompute drops its plans in the same forward and releases the cache there. That release
    leaves the first pass's pool alone; each dropped pool is returned whole by one release once nothing it handed out
    lives. Red if a release reaches the first pass's pool around those masks."""
    monkeypatch.setenv(KNOB, "1")
    monkeypatch.setenv(FIRST_PASS_KNOB, "1")
    model = _model()
    _on_the_kernel(monkeypatch, model)
    backend = FakeGraphBackend()
    first, state = _states(model, backend=backend)

    def between(step, model):
        if step == 2:
            next(p for n, p in model.named_parameters() if "lora_A" in n).requires_grad_(False)

    _train(model, 6, between=between)
    assert first.recaptures and state.recaptures, (first.counts(), state.counts())
    _each_dropped_pool_returned_once(first, state, backend)


@pytest.mark.parametrize("failure", ["oom_captures", "invalidated_captures"])
def test_a_first_pass_pool_dropped_mid_forward_waits_for_its_lent_masks(monkeypatch, failure):
    """On the kernel's masks, the first pass's sixth capture fails in its capturing forward: the earlier calls' outputs
    and the masks they lent live on in that step's checkpoints, so neither tier's release reaches that pool before
    they die, and it is returned whole by one release after. Red if a release reaches it around them."""
    monkeypatch.setenv(KNOB, "1")
    monkeypatch.setenv(FIRST_PASS_KNOB, "1")
    model = _model()
    _on_the_kernel(monkeypatch, model)
    backend = FakeGraphBackend()
    first, state = _states(model, backend=backend)
    capture = backend.capture

    def counted(body, pool):
        # The recompute captures first, at the forward's start: the failure is counted from the first pass's first.
        if not getattr(backend, failure) and any(own.handle == pool for own in first.pools):
            setattr(backend, failure, {backend.captures + 5})
        return capture(body, pool)

    monkeypatch.setattr(backend, "capture", counted)
    _train(model, 5)
    assert first.disabled and not state.disabled
    _each_dropped_pool_returned_once(first, state, backend)


@pytest.mark.parametrize(("lengths", "kept"), [([17, 11, 11, 11], 9), ([11, 17, 11, 17], 5)])
def test_the_tail_is_the_largest_since_the_plans_were_last_dropped(monkeypatch, lengths, kept):
    """Two forwards without first-pass graphs, tails of 9 then 5 GiB: the check keeps the larger, unless the plans were
    dropped since (17 after 11 needs longer statics), which starts again from the latest. Red if it keeps the latest
    alone, or never lets go of a tail from before a drop."""
    _no_shape_rule(monkeypatch)
    memory = FakeMemory()
    model = _model()
    _, state = _states(model, memory=memory)
    tails = [9, 5, 0, 0]
    step = {}

    def start(index, model):
        step["index"] = index
        memory.allocated_now = 10 * GIB
        memory.peak = 100 * GIB

    def at_head(module, args):
        memory.allocated_now = (10 + tails[step["index"]]) * GIB

    model.get_output_embeddings().register_forward_pre_hook(at_head)
    _train(model, len(lengths), batch=lambda index: _batch(index, length=lengths[index]), between=start)
    assert state.free_tail == kept * GIB, state.free_tail


def test_a_parameter_no_call_uses_gets_no_gradient_in_the_knob_off_bits(monkeypatch):
    """An adapter parameter no call uses, under AdamW with weight decay: it keeps no gradient (None, as autograd leaves
    it), so the optimizer skips it as with the knob off; gradients and parameters match after three steps. Red if the
    node hands a zero gradient for it."""

    def run(knob: str):
        monkeypatch.setenv(KNOB, knob)
        model = _model()
        lora = next(module for module in model.modules() if "merged_adapters" in module.__dict__)
        lora.idle = nn.Parameter(torch.zeros(4, dtype=torch.bfloat16))
        _, state = _states(model)
        params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(params, lr=0.1, weight_decay=0.1)
        grads = []
        for step in range(3):
            model(**_batch(step)).logits.float().square().mean().backward()
            grads.append(
                {
                    n: p.grad if p.grad is None else p.grad.clone()
                    for n, p in model.named_parameters()
                    if p.requires_grad
                }
            )
            optimizer.step()
            optimizer.zero_grad()
        return grads, [p.detach().clone() for p in params], state

    want, want_params, _ = run("0")
    got, got_params, state = run("1")
    assert any(f["replays"] for f in _forwards(state))
    for g, w in zip(got, want, strict=True):
        assert g.keys() == w.keys()
        assert all((g[n] is None and w[n] is None) or torch.equal(g[n], w[n]) for n in g), [
            n for n in g if (g[n] is None) != (w[n] is None)
        ]
    assert any(name.endswith("idle") and grad is None for name, grad in got[-1].items())
    assert all(torch.equal(a, b) for a, b in zip(got_params, want_params, strict=True))


def test_a_hook_that_reads_a_decoder_layers_output_keeps_the_recompute_eager(monkeypatch):
    """A forward hook on a decoder layer, which reads what each call returns: the recompute runs eager, so the hook
    sees the values it sees with the knob off; the first pass, whose replays write real outputs, still replays. Red if
    the recompute hands the hook its node's unwritten output."""

    def run(knob: str):
        monkeypatch.setenv(KNOB, knob)
        model = _model()
        first, state = _states(model)
        seen = []
        model.base_model.model.model.layers[1].register_forward_hook(
            lambda module, args, output: seen.append(output.detach().float().sum())
        )
        return _train(model, 3), seen, first, state

    want, seen_off, _, _ = run("0")
    got, seen_on, first, state = run("1")
    _same_bits(got, want)
    assert torch.equal(torch.stack(seen_on), torch.stack(seen_off))
    assert all(f["replays"] == 0 for f in _every_forward(state)) and state.current["reason"] == rcg._LAYER_HOOK
    assert _every_forward(first)[-1]["replays"] == CALLS


# How many calls run before each layer's first in a forward: two layers, four looped three times, two more.
_FIRST_CALL = (0, 1, 2, 3, 4, 5, 14, 15)


@pytest.mark.parametrize("layer", [3, 6, 7])
def test_a_gate_on_a_later_layer_keeps_the_recompute_replays_before_it(monkeypatch, reference, layer):
    """A hook on a submodule of the fourth, seventh or last layer from the fourth step: the first pass finds it at that
    layer's first call, so the recompute's calls before it keep replaying and the calls from there run upstream's
    recompute, in the knob-off bits. Red if the recompute reads the first pass's verdict only at the first layer (it
    would replay the hooked layer), a layer is never checked, or the calls before it are dropped. The control is the
    GPU tier's: a recompute that takes the verdict as judged at the first layer replays every call from the second step
    on, the hooked layer's included. Red there if that blind also leaves the plans each start captured unchecked, as
    blanking the whole follow does: every other start drops them."""
    want = reference(6)
    model = _model()
    _, state = _states(model)

    def hook(step, model):
        if step == 3:
            _decoder_layers(model)[layer].mlp.register_forward_hook(lambda module, args, out: None)

    _same_bits(_train(model, 6, between=hook), want)
    before = _FIRST_CALL[layer]
    assert [f["replays"] for f in _every_forward(state)] == [0, CALLS, CALLS, before, before, before], _every_forward(
        state
    )
    assert all("a hook on" in f["reason"] for f in _every_forward(state)[3:]), _every_forward(state)
    follow = rcg.RecomputeGraphs.follow_first_pass

    def first_layer_only(self):
        self._refusal_followed = True
        follow(self)

    monkeypatch.setattr(rcg.RecomputeGraphs, "follow_first_pass", first_layer_only)
    model = _model()
    _, blind_state = _states(model)
    _train(model, 6, between=hook)
    assert [f["replays"] for f in _every_forward(blind_state)] == [0] + [CALLS] * 5, _every_forward(blind_state)


def test_a_gate_found_at_a_later_layer_drops_the_plans_its_forward_start_captured(reference):
    """Records of a new shape wait at the fifth step's start, which captures them; a hook on a submodule of the fourth
    layer, on for that step alone, is found only at that layer's first call, after the forward qualified: the plans
    captured at its start go there, before any replay, and the seventh step captures again; in the knob-off bits. Red
    if a layer's refusal leaves the plans its forward's start captured under the hook."""
    held = []

    def between(step, model):
        if step == 4:
            held.append(_decoder_layers(model)[3].mlp.register_forward_hook(lambda module, args, out: out * 2.0))
        if step == 5:
            held.pop().remove()

    def batch(step):
        return _batch(step, length=11 if step < 3 else 13)

    want = reference(7, between=between, batch=batch)
    model = _model()
    _, state = _states(model)
    _same_bits(_train(model, 7, between=between, batch=batch), want)
    forwards = _every_forward(state)
    assert [f["captures"] for f in forwards] == [0, CALLS, 0, 0, CALLS, 0, CALLS], forwards
    assert [f["replays"] for f in forwards] == [0, CALLS, CALLS, 0, 0, 0, CALLS], forwards
    assert "a hook on" in forwards[4]["reason"] and state.recaptures == 2, state.counts()


@pytest.mark.parametrize("change", ["rebind", "unfreeze"])
def test_a_change_the_first_pass_surveys_drops_the_plans(monkeypatch, change):
    """At the fourth step an adapter tensor is rebound to a copy, or a frozen adapter is set to train: the first pass
    surveys the change and drops its graphs, and the recompute drops its plans with them, records again and captures
    again at the fifth step's start, the pools both drops retired freed there first; the bits are the knob-off run's.
    Red if a plan replays the old address or parameter set, or the retired pools hold the capture back a step."""

    def run(knob: str):
        monkeypatch.setenv(KNOB, knob)
        model = _model()
        lora = [p for n, p in model.named_parameters() if "lora_A" in n]
        if change == "unfreeze":
            lora[0].requires_grad_(False)
        _, state = _states(model)

        def alter(step, model):
            if step == 3 and change == "rebind":
                lora[1].data = lora[1].data.clone()
            elif step == 3:
                lora[0].requires_grad_(True)

        return _train(model, 6, between=alter), state

    want, _ = run("0")
    got, state = run("1")
    _same_bits(got, want)
    assert state.recaptures >= 1 and state.plans and not state.deferred, state.counts()
    assert [f["replays"] for f in _every_forward(state)] == [0, CALLS, CALLS, 0, CALLS, CALLS], _every_forward(state)


def test_no_tensor_of_a_first_pass_outlives_its_step(monkeypatch):
    """With the first pass eager (its knob off, so the recompute captures at the second step), every tensor the first
    two steps' layer calls took is gone after four steps: no record or plan keeps one. Red if a plan or a record holds
    the call it was recorded from."""
    monkeypatch.setenv(FIRST_PASS_KNOB, "0")
    model = _model()
    _, state = _states(model)
    kept = []
    note = rcg.RecomputeGraphs.note_first_pass

    def watched(self, layer, upstream, args, kwargs, slot):
        if self.first_pass.forward_index <= 2:
            leaves = fpg.CallInputs(args, kwargs).leaves
            kept.extend(weakref.ref(leaf) for leaf in leaves if isinstance(leaf, torch.Tensor))
        return note(self, layer, upstream, args, kwargs, slot)

    monkeypatch.setattr(rcg.RecomputeGraphs, "note_first_pass", watched)
    _train(model, 4)
    gc.collect()
    assert state.plans and kept
    assert not [ref for ref in kept if ref() is not None]


def test_with_both_knobs_off_no_forward_walks_the_layers(monkeypatch):
    """Both knobs off: no forward walks the layers' modules, as the first pass's own knob-off path never did; the
    recompute's knob on makes every forward walk them again, for its verdict. Red if the walk runs where no tier reads
    it."""
    walks = []
    walk = fpg.FirstPassGraphs._structure_of_forward

    def counted(self, *args):
        walks.append(1)
        return walk(self, *args)

    monkeypatch.setattr(fpg.FirstPassGraphs, "_structure_of_forward", counted)
    monkeypatch.setenv(KNOB, "0")
    monkeypatch.setenv(FIRST_PASS_KNOB, "0")
    model = _model()
    _states(model)
    _train(model, 3)
    assert walks == []
    monkeypatch.setenv(KNOB, "1")
    _train(model, 2)
    assert len(walks) == 2


def test_the_state_goes_with_its_model():
    """Deleting the model frees both states, the layers and every graph the recompute held. Red if a thread or a plan
    keeps the state."""
    model = _model()
    backend = FakeGraphBackend()
    first, state = _states(model, backend=backend)
    assert rcg.find_recompute_graphs(model) is state
    assert copy.deepcopy(state) is None
    _train(model, 4)
    assert state.plans
    refs = [weakref.ref(state), weakref.ref(first), weakref.ref(model.base_model.model.model.layers[0])]
    del model, first, state
    gc.collect()
    assert all(ref() is None for ref in refs)
    assert all(uses == 0 for uses in backend.uses.values()), backend.uses


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
