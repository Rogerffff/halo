#!/usr/bin/env python
"""Inkling-2-Mini's first-pass CUDA graphs on CPU, through a stand-in backend: the tiny Mini's training steps replaying
every first-pass call from the third forward in the knob-off bits, the liveness guard under two forwards before one
backward, every gate that runs a forward eager, the structure fingerprint, pools and their budget, the capture-failure
fallback, block masks lent and withdrawn, and the state's lifetime. The CUDA graphs themselves run on the GPU tier."""

import ast
import contextlib
import copy
import functools
import gc
import os
import pathlib
import re
import subprocess
import sys
import textwrap
import types
import weakref

import pytest
import torch
import torch.nn as nn
from peft import LoraConfig, get_peft_model
from torch.utils.checkpoint import checkpoint

from halo.models.attention.inkling2_relative_flex import BlockMaskCache, block_mask_cache, block_mask_capture
from halo.models.families import inkling2_first_pass_graphs as fpg
from halo.models.families import inkling2_logit_softcap as softcap
from halo.models.families.inkling2_short_convolution import carry_position_caches, crossing_taps, has_restart
from halo.models.gradient_checkpointing import enable_scoped_gradient_checkpointing, scoped_checkpoint_func
from halo.models.moe.balancing import BALANCING_BIASES_ATTR
from tests.common.inkling2 import TINY_INKLING2_LOOP_TEXT, excite_messages
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model
from tests.cpu.models.first_pass_graph_backend import RECORDED_KERNELS, FakeGraphBackend

KNOB = "HALO_INKLING2_FIRST_PASS_GRAPHS"
MINI = "inkling2_loop_text"
LORA_TARGETS = r".*layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|o_proj)\.linear"
# The tiny Mini: two layers, four looped three times, two more.
CALLS = 16
REPO = pathlib.Path(__file__).resolve().parents[3]
# Every call site in halo/ of the recompute scope and its slots, reviewed: none stores into a slot in Mini's
# single-process first pass (routing replay is refused for Mini's family, DeepEP needs more than one process,
# gradient_checkpointing and this module only read the scope, the rest are other families).
REVIEWED_SCOPE_USERS = {
    ("halo/distributed/expert_parallel/moe_layer/routing.py", "_apply_routing_replay", "active_recompute_scope"),
    ("halo/distributed/expert_parallel/moe_layer/routing.py", "_apply_routing_replay", "slot"),
    ("halo/distributed/expert_parallel/deepep/dispatcher.py", "dispatch", "active_recompute_scope"),
    ("halo/distributed/expert_parallel/deepep/dispatcher.py", "dispatch", "slot"),
    ("halo/distributed/expert_parallel/deepep/dispatcher.py", "combine", "active_recompute_scope"),
    ("halo/distributed/expert_parallel/deepep/dispatcher.py", "combine", "slot"),
    ("halo/models/families/qwen4_exp/ngram_table.py", "forward", "active_recompute_scope"),
    ("halo/models/families/qwen4_exp/ngram_table.py", "forward", "slot"),
    ("halo/models/families/qwen4_exp/sparse_attention.py", "select_qsa_keys", "active_recompute_scope"),
    ("halo/models/families/qwen4_exp/sparse_attention.py", "select_qsa_keys", "slot"),
    ("halo/models/gradient_checkpointing.py", "counts_toward_expert_load", "active_recompute_scope"),
    ("halo/models/families/inkling2_first_pass_graphs.py", "_state_of_call", "active_recompute_scope"),
    # The recompute's graphs store into their slot in Mini's first pass, from a wrapper outside the first pass's, which
    # runs whether or not that call replays.
    ("halo/models/families/inkling2_recompute_graphs.py", "_state_of_first_pass", "active_recompute_scope"),
    ("halo/models/families/inkling2_recompute_graphs.py", "build_recompute_graph_forward", "active_recompute_scope"),
    ("halo/models/families/inkling2_recompute_graphs.py", "build_recompute_graph_forward", "slot"),
    ("halo/models/families/inkling2_recompute_graphs.py", "forward", "active_recompute_scope"),
    ("halo/models/families/inkling2_recompute_graphs.py", "forward", "slot"),
}


def _model(*, dtype=torch.bfloat16, dropout=0.0, scopes=True):
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_FAMILIES[MINI]).to(dtype)
    excite_messages(model)
    model = get_peft_model(model, LoraConfig(r=4, lora_alpha=8, lora_dropout=dropout, target_modules=LORA_TARGETS))
    kwargs = {"use_reentrant": True}
    if scopes:
        enable_scoped_gradient_checkpointing(model, gradient_checkpointing_kwargs=kwargs)
    else:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs=kwargs)
    model.train()
    return model


def _state(model, backend=None, **seams):
    seams.setdefault("verified_device", lambda hidden: True)
    return fpg.apply_first_pass_graphs(model, backend=backend or FakeGraphBackend(), **seams)


def _batch(step: int, *, rows=2, length=11, **extra) -> dict:
    vocab = TINY_INKLING2_LOOP_TEXT["vocab_size"]
    ids = torch.randint(0, vocab, (rows, length), generator=torch.Generator().manual_seed(step))
    return {"input_ids": ids, "use_cache": False, **extra}


def _train(model, steps: int, *, batch=None, before_step=None):
    """Each step's loss and every gradient, an SGD step between: the adapters move in place, as AdamWBF16's do."""
    optimizer = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=0.1)
    losses, grads = [], []
    for step in range(steps):
        if before_step is not None:
            before_step(step)
        logits = model(**(batch(step) if batch else _batch(step))).logits
        loss = logits.float().square().mean()
        loss.backward()
        losses.append(loss.detach())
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
    return state.counts()["forwards"]


# Whether ``_Noisy`` draws, outside every module so no survey reads it.
_NOISE = {"on": True}


class _Noisy(nn.Module):
    """A module no gate knows: its MLP's output plus the generator's noise, while ``_NOISE`` says so."""

    def __init__(self, inner: nn.Module):
        super().__init__()
        self.inner = inner

    def forward(self, *args, **kwargs):
        out = self.inner(*args, **kwargs)
        return out + 1e-2 * torch.randn_like(out) if _NOISE["on"] else out


def _noisy(model):
    for layer in model.base_model.model.model.layers:
        layer.mlp = _Noisy(layer.mlp)
    return model


@pytest.fixture
def reference(monkeypatch):
    """The knob-off run of a scenario, by its arguments."""

    def run(steps: int = 5, **model_options):
        monkeypatch.setenv(KNOB, "0")
        model = _model(**model_options)
        _state(model)
        result = _train(model, steps)
        monkeypatch.setenv(KNOB, "1")
        return result

    return run


@pytest.fixture(autouse=True)
def _knob_on(monkeypatch):
    monkeypatch.setenv(KNOB, "1")


@pytest.fixture(autouse=True)
def _own_run_summaries(monkeypatch):
    """A table of exit summaries per test: a load step registers its state in it for the process's exit."""
    monkeypatch.setattr(fpg, "_run_summaries", {})


def _no_shape_rule(monkeypatch) -> None:
    """The rule that keeps one shape's pools at a time, off: row lengths stand in for structures, so a test reaches
    the eviction and recapture rules beneath it, which a run reaches within one shape (a recapture after a drop)."""
    monkeypatch.setattr(fpg.FirstPassGraphs, "_follow_shape", lambda self, shape: None)


def test_training_steps_replay_every_call_from_the_third_forward_in_the_knob_off_bits(reference):
    """The first forward runs eager (every kernel compiles there), the second captures each call, every later one
    replays all of them and none runs eager for a live output; five steps' losses and every adapter gradient equal the
    knob-off run's. Red if a replay reads stale inputs, a capture comes at the first sight, or the guard is too
    strict."""
    want = reference()
    model = _model()
    state = _state(model)
    _same_bits(_train(model, 5), want)
    forwards = _forwards(state)
    assert forwards[0] == {
        "replays": 0,
        "captures": 0,
        "eager": CALLS,
        "eager_live": 0,
        "reason": None,
        "structure": None,
    }
    assert (forwards[1]["captures"], forwards[1]["replays"]) == (CALLS, CALLS)
    assert all(f["replays"] == CALLS and f["eager"] == 0 and f["eager_live"] == 0 for f in forwards[2:])


# The first pass's status line, its counts in order: calls replayed, calls, graphs held.
_WHOLE_REPLAY = re.compile(
    r"first-pass graphs replay a whole forward: (\d+) of (\d+) layer calls replayed, (\d+) graphs"
)


def _whole_replays(caplog) -> list[tuple[int, int, int]]:
    return [tuple(map(int, m.groups())) for r in caplog.records if (m := _WHOLE_REPLAY.search(r.getMessage()))]


def test_the_first_forward_that_replays_every_call_is_told_once_per_shape(monkeypatch, caplog):
    """Two shapes, four steps each: each shape's first forward whose sixteen calls all replay graphs held before it
    (its third, after a first sight and a capture) is told once, at the next forward's start, with its counts and the
    graphs held; later forwards that replay every call are not told again. Red if a forward that captured or ran a call
    eager is told, or the line repeats."""
    caplog.set_level("INFO", logger=fpg.__name__)
    model = _model()
    state = _state(model)
    told = []
    _train(
        model,
        9,
        batch=lambda step: _batch(step, length=11 if step < 4 else 13),
        before_step=lambda step: told.append(len(_whole_replays(caplog))),
    )
    assert _whole_replays(caplog) == [(CALLS, CALLS, CALLS), (CALLS, CALLS, CALLS)], caplog.text
    # Told at the fourth and the eighth forward's start: after each shape's third forward, its first whole replay.
    assert told == [0, 0, 0, 0, 1, 1, 1, 1, 2], told
    assert len(state.whole_calls) == 2


@pytest.mark.parametrize("held", ["knob off", "dropout", "disabled", "one layer draws"])
def test_no_forward_that_runs_a_call_eager_is_told(monkeypatch, caplog, held):
    """The knob off, LoRA dropout on from the first step, the graphs turned off by a capture out of memory, or the
    fourth layer's MLP drawing random numbers (its calls refused, every other call replaying): no forward replays
    every call, and no status line is written. Red if the line goes out for a forward the graphs did not run whole."""
    caplog.set_level("INFO", logger=fpg.__name__)
    if held == "knob off":
        monkeypatch.setenv(KNOB, "0")
    backend = FakeGraphBackend(oom_captures={0}) if held == "disabled" else None
    model = _model(dropout=0.1 if held == "dropout" else 0.0)
    if held == "one layer draws":
        _NOISE["on"] = True
        _layers(model)[3].mlp = _Noisy(_layers(model)[3].mlp)
    state = _state(model, backend)
    _train(model, 5)
    assert not _whole_replays(caplog) and not state.whole_calls, caplog.text


def test_no_forward_is_told_once_the_graphs_stopped(caplog):
    """Three steps, the third forward a whole replay, then the graphs turned off before the fourth forward, which
    would tell it: no line goes out, then or later. Red if a stopped tier still tells a whole replay."""
    caplog.set_level("INFO", logger=fpg.__name__)
    model = _model()
    state = _state(model)
    _train(model, 3)
    assert [f["replays"] for f in _forwards(state)][-1:] == [CALLS], _forwards(state)
    state.disable("stopped for the test")
    _train(model, 3)
    assert not _whole_replays(caplog), caplog.text


# The run summary's line, its counts by name, in this order.
_SUMMARY = re.compile(
    r"Inkling-2-Mini's (?P<tier>first-pass|recompute) graphs over this run: (?P<unit>forward|backward)s "
    r"(?P<passes>\d+), whole replays (?P<whole>\d+), captured (?P<captured>\d+), eager (?P<eager>\d+), "
    r"refused (?P<refused>\d+), "
    r"first whole replay at (?:forward|backward) (?P<first>\d+|none)\."
)


def _tally(state) -> tuple:
    """The run's passes, whole replays, captured, eager, refused, the first whole replay's number."""
    tally = state.tally.resolve_with_open_pass()
    return tuple(getattr(tally, name) for name in ("passes", "whole", "captured", "eager", "refused", "first_whole"))


def _summaries(text: str) -> list[tuple]:
    return [match.groups() for match in _SUMMARY.finditer(text)]


def _log_summary(state) -> None:
    fpg.register_run_summary(state.tally, "first-pass graphs", "forward", fpg.logger)
    fpg._log_run_summaries()


def test_a_run_tallies_its_forwards_and_logs_them_at_exit(caplog):
    """Four steps of one shape: the first forward runs every call eager, the second captures, the third and fourth
    (still open, as at the run's end) replay whole. The summary the exit hook logs reads the same, the first whole
    replay at the third forward. Red if the open forward goes uncounted, or a kind is miscounted."""
    caplog.set_level("INFO", logger=fpg.__name__)
    model = _model()
    state = _state(model)
    _train(model, 4)
    assert _tally(state) == (4, 2, 1, 1, 0, 3) and state.tally.passes == 3, _tally(state)
    _log_summary(state)
    assert _summaries(caplog.text) == [("first-pass", "forward", "4", "2", "1", "1", "0", "3")], caplog.text


def test_a_run_with_no_whole_replay_yet_reads_none(caplog):
    """Two steps: no whole replay yet, and the summary reads it as ``none``."""
    caplog.set_level("INFO", logger=fpg.__name__)
    model = _model()
    state = _state(model)
    _train(model, 2)
    _log_summary(state)
    assert _summaries(caplog.text) == [("first-pass", "forward", "2", "0", "1", "1", "0", "none")], caplog.text


def test_the_whole_replay_line_counts_the_graphs_held_apart_from_the_calls(monkeypatch, caplog):
    """A ``HALO_`` setting the calls' keys hold changed before the third forward: that forward's calls are new
    structures (eager), the fourth captures them, the fifth replays whole with both settings' graphs held. Its line
    reads sixteen calls of sixteen replayed and thirty-two graphs. Red if the line puts any other count in a slot."""
    caplog.set_level("INFO", logger=fpg.__name__)
    model = _model()
    state = _state(model)

    def before_step(step):
        monkeypatch.setenv("HALO_TEST_FIRST_PASS_SETTING", "b" if step >= 2 else "a")

    _train(model, 6, before_step=before_step)
    assert _whole_replays(caplog) == [(CALLS, CALLS, 2 * CALLS)], caplog.text
    assert _tally(state) == (6, 2, 2, 2, 0, 5), _tally(state)


def test_a_shape_back_after_another_warns_once_that_it_no_longer_replays_whole(caplog):
    """Shape A for four steps, B for three, A again for three: A replayed whole before, and its first forward after
    B captures again (its pools went with the change), so one warning names it, with that forward's counts; the
    tally counts both captures. Red if a forward of a shape that replayed whole can stop doing so in silence."""
    caplog.set_level("INFO", logger=fpg.__name__)
    model = _model()
    state = _state(model)
    _train(model, 10, batch=lambda step: _batch(step, length=13 if 4 <= step < 7 else 11))
    lost = [r.getMessage() for r in caplog.records if "no longer replay a whole forward" in r.getMessage()]
    assert len(lost) == 1 and f"forward 8, {CALLS} of {CALLS} layer calls replayed ({CALLS} at its first" in lost[0]
    assert f"{CALLS} captured" in lost[0], lost
    assert _tally(state) == (10, 5, 3, 2, 0, 3), _tally(state)


def test_a_run_summary_is_registered_once_per_tally(caplog):
    """The same tally registered twice holds one entry, two states' two, each logging its own line; a state gone still
    logs every forward, the one in progress counted in, and raises nothing. Red if a reload doubles a state's line, or
    the line needs the state alive."""
    caplog.set_level("INFO", logger=fpg.__name__)
    model, other = _model(), _model()
    first, second = _state(model), _state(other)
    _train(model, 4)
    for state in (first, first, second):
        fpg.register_run_summary(state.tally, "first-pass graphs", "forward", fpg.logger)
    assert len(fpg._run_summaries) == 2, fpg._run_summaries
    fpg._log_run_summaries()
    assert sorted(_summaries(caplog.text)) == [
        ("first-pass", "forward", "0", "0", "0", "0", "0", "none"),
        ("first-pass", "forward", "4", "2", "1", "1", "0", "3"),
    ], caplog.text
    caplog.clear()
    gone = weakref.ref(first)
    del model, first
    gc.collect()
    assert gone() is None
    fpg._log_run_summaries()
    assert sorted(_summaries(caplog.text)) == [
        ("first-pass", "forward", "0", "0", "0", "0", "0", "none"),
        ("first-pass", "forward", "4", "2", "1", "1", "0", "3"),
    ], caplog.text


_EXIT_SCRIPT = """
import gc, logging, sys, weakref
logging.basicConfig(level=logging.INFO, stream=sys.stderr, format="%(message)s")
from halo.models.families import inkling2_first_pass_graphs as fpg
from halo.models.families import inkling2_recompute_graphs as rcg
from tests.cpu.models import test_inkling2_recompute_graphs as t
case, kept = sys.argv[1], []
def run_trainer(model):
    t._train(model, 4)
    if case == "raises":
        raise RuntimeError("training failed")
def main():
    model = t._model()
    first, state = t._states(model)
    fpg.register_run_summary(first.tally, "first-pass graphs", "forward", fpg.logger)
    fpg.register_run_summary(state.tally, "recompute graphs", "backward", rcg.logger)
    run_trainer(model)
    if case == "broken":
        first.tally.open = lambda tally: 1 / 0
    if case == "kept":
        kept.append((model, first, state))
    if case == "deleted":
        refs = [weakref.ref(first), weakref.ref(state)]
        del model, first, state
        gc.collect()
        print("states collected:", all(ref() is None for ref in refs), file=sys.stderr)
main()
"""


@pytest.mark.parametrize("case", ["scoped", "deleted", "kept", "raises", "broken"])
def test_the_run_summary_is_logged_when_the_process_exits(case):
    """A process trains four steps inside a function, as an entry script's main does through its trainer, and exits.
    Each tier logs its summary on the way out, the pass in progress counted in, the same six numbers whether the
    states went with the function (``scoped``), were deleted and collected first (``deleted``) or stood to the end
    (``kept``), and whether training ended normally (exit 0) or raised (exit 1, after the traceback). A tally that
    raises logs a warning in place of its line, with no traceback, and the other tier's line stands. Red if a line
    needs its state alive, misses the pass in progress, or a failure in it changes the exit code."""
    root = pathlib.Path(fpg.__file__).resolve().parents[3]
    path = [str(root), *(entry for entry in sys.path if entry)]
    run = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(_EXIT_SCRIPT), case],
        capture_output=True,
        text=True,
        timeout=600,
        cwd=str(root),
        env={
            **os.environ,
            "PYTHONPATH": os.pathsep.join(path),
            KNOB: "1",
            "HALO_INKLING2_RECOMPUTE_GRAPHS": "1",
        },
    )
    err = run.stderr[-3000:]
    assert run.returncode == (1 if case == "raises" else 0), err
    assert ("Traceback" in run.stderr) == (case == "raises"), err
    whole = ("4", "2", "1", "1", "0", "3")
    want = [("first-pass", "forward", *whole), ("recompute", "backward", *whole)]
    if case == "broken":
        want = want[1:]
        assert "logged no run summary: ZeroDivisionError" in run.stderr, err
    assert _summaries(run.stderr) == want, err
    if case == "deleted":
        assert "states collected: True" in run.stderr, err


def test_two_forwards_before_one_backward_keep_their_bits(monkeypatch):
    """A forward while the last one's outputs still wait for their backward runs eager from its first call: a replay
    would overwrite what that backward reads, without a version bump autograd could see. The control, the liveness
    count blinded, moves a gradient."""

    def run(knob: str):
        monkeypatch.setenv(KNOB, knob)
        model = _model()
        state = _state(model)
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
    live = [f["eager_live"] for f in _forwards(state)]
    assert sum(live) >= 2 and all(f["replays"] in (0, CALLS) for f in _forwards(state))
    monkeypatch.setattr(fpg, "_storage_count", lambda tensor: 0)
    blind, _ = run("1")
    assert any(not torch.equal(g[n], w[n]) for g, w in zip(blind, want, strict=True) for n in g)


def test_a_call_that_draws_random_numbers_is_never_captured(monkeypatch):
    """Each call draws through a module no gate knows: each is refused at its first sight in a forward no gate turned
    eager, never captures, and the run keeps the knob-off bits, the draws included. Red if the draw guard is gone."""

    def run(knob: str):
        monkeypatch.setenv(KNOB, knob)
        _NOISE["on"] = True
        model = _noisy(_model())
        state = _state(model)
        return _train(model, 4), state

    want, _ = run("0")
    got, state = run("1")
    _same_bits(got, want)
    assert all(not f["captures"] and not f["replays"] for f in _forwards(state)), _forwards(state)
    assert state.counts()["refused"] == {fpg._DRAWS: CALLS}


def test_a_call_that_starts_drawing_at_its_capture_turns_the_graphs_off(monkeypatch):
    """Its eager sight drew nothing and its capture's first replay draws: the graphs go off for the process and every
    later forward runs eager. Red if the check after a capture's first replay is gone."""
    _NOISE["on"] = False
    model = _noisy(_model())
    state = _state(model)
    _train(model, 4, before_step=lambda step: _NOISE.update(on=step >= 1))
    _NOISE["on"] = True
    assert state.disabled and "draws random numbers" in state.disabled, state.disabled
    assert all(not f["replays"] for f in _forwards(state)[2:]), _forwards(state)


# Settings outside the HALO_ knobs that pick a kernel (and so the numbers), each with the call that sets it.
_KERNEL_SETTINGS = {
    "tf32": (
        lambda: torch.backends.cuda.matmul.allow_tf32,
        lambda v: setattr(torch.backends.cuda.matmul, "allow_tf32", v),
    ),
    "math_sdp": (torch.backends.cuda.math_sdp_enabled, torch.backends.cuda.enable_math_sdp),
    "flash_sdp": (torch.backends.cuda.flash_sdp_enabled, torch.backends.cuda.enable_flash_sdp),
    "mem_efficient_sdp": (torch.backends.cuda.mem_efficient_sdp_enabled, torch.backends.cuda.enable_mem_efficient_sdp),
    "cudnn_sdp": (torch.backends.cuda.cudnn_sdp_enabled, torch.backends.cuda.enable_cudnn_sdp),
    "cudnn": (lambda: torch.backends.cudnn.enabled, lambda v: setattr(torch.backends.cudnn, "enabled", v)),
}


def test_the_preferred_blas_library_moves_the_step_key(monkeypatch):
    """Another preferred BLAS library gives another step key (stubbed: a host without CUDA cannot set one). Red if the
    key leaves out the library cuBLAS's GEMMs are taken from."""
    before = fpg._numeric_settings()
    monkeypatch.setattr(torch.backends.cuda, "preferred_blas_library", lambda *args, **kwargs: "another library")
    assert fpg._numeric_settings() != before


@pytest.mark.parametrize("name", [*_KERNEL_SETTINGS, "default_dtype"])
def test_a_setting_that_picks_a_kernel_moves_the_step_key(name):
    """Each setting a kernel's choice reads, flipped, gives another step key, so a call under it takes a key of its
    own. Red if a setting that changes the numbers is left out of the key."""
    before = fpg._numeric_settings()
    if name == "default_dtype":
        previous = torch.get_default_dtype()
        torch.set_default_dtype(torch.float64)
        try:
            assert fpg._numeric_settings() != before
        finally:
            torch.set_default_dtype(previous)
        return
    read, write = _KERNEL_SETTINGS[name]
    value = read()
    write(not value)
    try:
        assert fpg._numeric_settings() != before
    finally:
        write(value)
    assert fpg._numeric_settings() == before


class _HalvesItsInput(nn.Module):
    """A module that halves its first input in place in a no-grad pass: in a decoder layer's attention input, one of
    the layer call's own tensors."""

    def __init__(self, inner: nn.Module):
        super().__init__()
        self.inner = inner

    def forward(self, first, *args, **kwargs):
        if not torch.is_grad_enabled():
            first.mul_(0.5)
        return self.inner(first, *args, **kwargs)


def test_a_call_whose_forward_writes_its_input_is_never_captured(monkeypatch):
    """The last layer's attention input halves the call's block states in place in the first pass: that layer's call
    writes one of its inputs, so it is refused at its first sight and runs eager in every step, while every other call
    replays from the third forward; in the knob-off bits. Red if the call captures: its replay would halve the static
    copy, not the caller's tensor."""

    def run(knob: str):
        monkeypatch.setenv(KNOB, knob)
        model = _model()
        layer = _layers(model)[7]
        layer.attention_input = _HalvesItsInput(layer.attention_input)
        state = _state(model)
        return _train(model, 4), state

    want, _ = run("0")
    got, state = run("1")
    _same_bits(got, want)
    assert state.counts()["refused"] == {fpg._WRITES_INPUTS: 1}, state.counts()["refused"]
    assert [f["replays"] for f in _forwards(state)][2:] == [CALLS - 1], _forwards(state)


def test_a_dropout_gate_refuses_no_call_for_its_draws(monkeypatch):
    """LoRA dropout turns its forwards eager by its gate, before any call reaches the state, so their draws refuse no
    call: once the dropout is 0, the calls capture."""
    model = _model(dropout=0.1)
    state = _state(model)

    def no_dropout_from_step_2(step):
        if step == 2:
            for module in model.modules():
                if isinstance(module, nn.Dropout):
                    module.p = 0.0

    _train(model, 5, before_step=no_dropout_from_step_2)
    forwards = _forwards(state)
    assert all("Dropout of p=0.1" in f["reason"] for f in forwards[:2]), forwards[:2]
    assert fpg._DRAWS not in state.counts()["refused"] and any(f["captures"] for f in forwards[2:]), forwards


def test_a_packed_row_runs_eager_in_the_knob_off_bits(monkeypatch):
    """A row of two documents: its convolutions' crossing taps are read on the device, which no graph can, so every
    forward runs upstream's path."""
    positions = torch.cat([torch.arange(4), torch.arange(7)])[None]

    def batch(step):
        return _batch(step, rows=1, position_ids=positions.clone())

    monkeypatch.setenv(KNOB, "0")
    model = _model()
    _state(model)
    want = _train(model, 4, batch=batch)
    monkeypatch.setenv(KNOB, "1")
    model = _model()
    state = _state(model)
    _same_bits(_train(model, 4, batch=batch), want)
    assert all(f["reason"] == "a row holds more than one document" and not f["replays"] for f in _forwards(state))


def test_padded_rows_and_shifted_positions_replay_in_the_knob_off_bits(monkeypatch):
    """Left-padded rows (a mask the key holds) and, on a second structure, rows whose positions start past zero and move
    each step: each structure captures at its second sight and replays its values, not its capture's."""

    def batch(step):
        if step < 4:
            mask = torch.ones(3, 11, dtype=torch.long)
            mask[1, :3] = 0
            mask[2, :6] = 0
            return _batch(step, rows=3, attention_mask=mask)
        positions = torch.stack([torch.arange(11) + 3 + 5 * row + step for row in range(3)])
        return _batch(step, rows=3, position_ids=positions)

    monkeypatch.setenv(KNOB, "0")
    model = _model()
    _state(model)
    want = _train(model, 8, batch=batch)
    monkeypatch.setenv(KNOB, "1")
    model = _model()
    state = _state(model)
    _same_bits(_train(model, 8, batch=batch), want)
    replays = [f["replays"] for f in _forwards(state)]
    assert replays == [0, CALLS, CALLS, CALLS, 0, CALLS, CALLS], replays


def _hook_a_submodule(model):
    model.base_model.model.model.layers[3].mlp.register_forward_hook(lambda module, args, out: None)


def _rebinding_family(model):
    module = model.base_model.model.model.layers[1].mlp
    family = types.SimpleNamespace(supports_routing_replay=True)
    module.__class__ = type("RoutingReplayable", (type(module),), {"FAMILY": family})


GATES = {
    "knob off": (lambda model, mp: mp.setenv(KNOB, "0"), {}, f"{KNOB}=0"),
    "off a verified GPU": (None, {"verified_device": lambda hidden: False}, "off a Hopper GPU"),
    "more than one process": (lambda model, mp: mp.setattr(fpg, "get_global_world_size", lambda: 2), {}, "process"),
    "a submodule hook": (lambda model, mp: _hook_a_submodule(model), {}, "a hook on"),
    "a global hook": (
        lambda model, mp: mp.setattr(torch.nn.modules.module, "_global_forward_hooks", {0: lambda *a: None}),
        {},
        "global module hook",
    ),
    "bias balancing": (
        lambda model, mp: setattr(model.base_model.model.model.layers[2].mlp, BALANCING_BIASES_ATTR, torch.zeros(4)),
        {},
        "balancing",
    ),
    "a routing-replay family": (lambda model, mp: _rebinding_family(model), {}, "routing replay"),
    "full-parameter training": (
        lambda model, mp: model.base_model.model.model.layers[4].mlp.requires_grad_(True),
        {},
        "outside the LoRA adapters",
    ),
    "a merged adapter": (lambda model, mp: model.merge_adapter(), {}, "merged or disabled adapter"),
    "attention dropout": (
        lambda model, mp: setattr(model.base_model.model.model.layers[1].self_attn, "attention_dropout", 0.1),
        {},
        "attention dropout",
    ),
}


# The layer a gate of one layer sits on, which is also how many of a forward's calls come before that layer's first
# (layers 0 and 1, then 2 to 5 looped): those capture and replay, the rest run eager. Any other gate holds the forward.
GATED_LAYER = {
    "a submodule hook": 3,
    "bias balancing": 2,
    "a routing-replay family": 1,
    "full-parameter training": 4,
    "attention dropout": 1,
}


@pytest.mark.parametrize("name", GATES)
def test_each_gate_runs_every_forward_eager_from_its_layer(monkeypatch, name):
    """A forward a replay could get wrong, or that runs off what is verified, captures and replays nothing from the
    gated layer's first call on, and says why; the calls before it, whose layers the gate does not touch, capture at
    the second forward and replay from there. A gate on the whole forward holds every call. Red if a gated layer's
    call is captured or replayed, or the layers before it lose their graphs."""
    change, seams, reason = GATES[name]
    model = _model()
    if change is not None:
        change(model, monkeypatch)
    state = _state(model, **seams)
    _train(model, 4)
    forwards = _forwards(state)
    before = GATED_LAYER.get(name, 0)
    assert [(f["captures"], f["replays"]) for f in forwards] == [(0, 0), (before, before), (0, before)], forwards
    assert all(reason in (f["reason"] or "") for f in forwards), forwards


def test_dropout_runs_every_forward_eager_in_the_knob_off_bits(reference):
    """LoRA dropout draws random numbers no replay would draw the same way: eager, the draws as knob-off's."""
    want = reference(3, dropout=0.1)
    model = _model(dropout=0.1)
    state = _state(model)
    _same_bits(_train(model, 3), want)
    assert all("Dropout" in f["reason"] for f in _forwards(state))


def test_fp32_and_autocast_run_eager(monkeypatch):
    model = _model(dtype=torch.float32)
    state = _state(model)
    _train(model, 2)
    assert all(f["reason"] == "hidden states not bf16" for f in _forwards(state))
    model = _model()
    state = _state(model)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        _train(model, 2)
    assert all(f["reason"] == "under autocast" for f in _forwards(state))


def test_without_a_recompute_scope_no_forward_opens():
    """The first pass is told apart by the scope Halo's checkpointing installs; without it the layers run upstream's
    forward and the state sees nothing."""
    model = _model(scopes=False)
    state = _state(model)
    _train(model, 3)
    assert _forwards(state) == [] and state.current is None


def test_a_first_layer_left_unchecked_opens_no_forward():
    """``every_n_layers`` may leave the first layer unchecked: no forward opens, and no later layer runs graphs off the
    last forward its first layer opened, even when the batch hands every forward the same position ids object."""
    model = _model()
    state = _state(model)
    model.base_model.model.model.layers[0].gradient_checkpointing = False
    _train(model, 3)
    assert state.current is None and not state.planner.graphs
    fixed = _batch(0, position_ids=torch.arange(11).repeat(2, 1))
    model = _model()
    state = _state(model)
    _train(model, 3, batch=lambda step: fixed)
    model.base_model.model.model.layers[0].gradient_checkpointing = False
    last = dict(state.current)
    _train(model, 2, batch=lambda step: fixed)
    assert state.current == last and len(state.finished) == 2


def test_a_later_layer_takes_the_forward_only_with_the_first_layers_position_ids(monkeypatch):
    """Inside a first pass, a later layer runs under the forward its first layer opened only when it gets that forward's
    own position ids object; any other, or a forward its first layer did not open, runs upstream's."""
    model = _model()
    state = _state(model)
    _train(model, 2)
    layers = model.base_model.model.model.layers
    positions = torch.arange(11)[None]
    monkeypatch.setattr(
        fpg, "active_recompute_scope", lambda: types.SimpleNamespace(is_recompute=False, grad_enabled=True)
    )
    with torch.no_grad():
        assert fpg._state_of_call(layers[0], {"position_ids": positions}) is state
        state.begin_forward(layers[0], (torch.zeros(2, 11, 128, dtype=torch.bfloat16),), {"position_ids": positions})
        assert fpg._state_of_call(layers[5], {"position_ids": positions}) is state
        assert fpg._state_of_call(layers[5], {"position_ids": positions.clone()}) is None
        monkeypatch.setattr(fpg._forward, "current", None)
        assert fpg._state_of_call(layers[5], {"position_ids": positions}) is None
    assert fpg._state_of_call(layers[5], {"position_ids": positions}) is None


def test_an_eval_forward_between_steps_runs_eager_and_training_keeps_replaying(reference):
    want = reference(5)
    model = _model()
    state = _state(model)

    def evaluate(step):
        if step == 3:
            model.eval()
            with torch.no_grad():
                model(**_batch(50))
            model.train()

    _same_bits(_train(model, 5, before_step=evaluate), want)
    assert [f["replays"] for f in _forwards(state)] == [0, CALLS, CALLS, CALLS]


def test_the_same_batch_object_fed_again_opens_a_new_forward_each_time(monkeypatch):
    """A batch whose tensors are the same objects each step (a benchmark loop's): each forward counts its calls from
    the first, so its keys repeat and the planner's table stays at one forward's calls."""
    fixed = _batch(0)
    monkeypatch.setenv(KNOB, "0")
    model = _model()
    _state(model)
    want = _train(model, 5, batch=lambda step: fixed)
    monkeypatch.setenv(KNOB, "1")
    model = _model()
    state = _state(model)
    _same_bits(_train(model, 5, batch=lambda step: fixed), want)
    assert [f["replays"] for f in _forwards(state)] == [0, CALLS, CALLS, CALLS]
    assert len(state.planner.seen) == CALLS


def test_a_parameter_moved_after_capture_drops_the_graphs(reference):
    """An adapter weight rebound to new storage: the fingerprint drops every graph, the next forwards capture again,
    and the bits stay knob-off's. Red if a replay read the old address."""
    want = reference(6)
    model = _model()
    state = _state(model)
    adapter = next(p for n, p in model.named_parameters() if "lora_A" in n)

    def move(step):
        if step == 3:
            adapter.data = adapter.data.clone()

    _same_bits(_train(model, 6, before_step=move), want)
    assert [f["replays"] for f in _forwards(state)] == [0, CALLS, CALLS, 0, CALLS]
    assert state.recaptures == 1


def _layers(model):
    return model.base_model.model.model.layers


def _lora_parameter(model, part: str, adapter: str = "default"):
    return next(p for n, p in model.named_parameters() if f"{part}.{adapter}." in n)


def _switch_adapter(model):
    """The other adapter active, each adapter's grad flags as before, so only the active adapter moves."""
    flags = {name: parameter.requires_grad for name, parameter in model.named_parameters()}
    model.base_model.set_adapter("other")
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(flags[name])


def _lora_layer(model):
    return _layers(model)[3].self_attn.q_proj.linear


def _subclassed(module):
    """``module`` on a class of its own, so a test can patch that class's ``forward`` alone."""
    module.__class__ = type("Repatchable", (type(module),), {})


def _patch_class_forward(module):
    upstream = type(module).forward

    @functools.wraps(upstream)
    def forward(self, *args, **kwargs):
        return upstream(self, *args, **kwargs)

    type(module).forward = forward


def _instance_forward(module):
    module.forward = types.MethodType(type(module).forward, module)


def _checkpointing_installed(model, function):
    """``function`` as every checkpointed module's checkpoint function, as transformers' enable installs one."""
    for module in model.modules():
        if "_gradient_checkpointing_func" in module.__dict__:
            module._gradient_checkpointing_func = function


def _reenable_as_trl_does(model):
    """``trl.models.utils.disable_gradient_checkpointing`` around a reference forward: off, then on again."""
    model.gradient_checkpointing_disable()
    model.gradient_checkpointing_enable({"use_reentrant": True})


def _other_checkpoint(function, *args, **kwargs):
    return checkpoint(function, *args, **kwargs)


def _offloading(device_type: str):
    """The shape of transformers' ``offload=True`` checkpoint function: a closure built anew at each enable, its cell
    the device type (here a stand-in that offloads nothing, as the CPU host has no device to offload from)."""

    def checkpoint_func(function, *args, **kwargs):
        with contextlib.nullcontext(device_type):
            return checkpoint(function, *args, **kwargs)

    return checkpoint_func


def _another_checkpoint_wrapper(model):
    scoped = _layers(model)[0]._gradient_checkpointing_func

    def delegating(function, *args, **kwargs):
        return scoped(function, *args, **kwargs)

    _checkpointing_installed(model, delegating)


def _helper(value):
    def helper(x, scale=2, *, shift=0):
        return x * scale + shift + value

    return helper


def _another_helper(value):
    def helper(x, scale=2, *, shift=0):
        return x * scale - shift + value

    return helper


def _scale(x, y, by):
    return x * y * by


def _scale_again(x, y, by):
    return x * y / by


def _holder(model):
    """A module of a layer holding the function attributes below; no forward reads them."""
    return _layers(model)[2].mlp


def _second_adapter(model):
    """A second adapter, trained too, so a switch moves no grad flag."""
    model.add_adapter("other", LoraConfig(r=4, lora_alpha=8, lora_dropout=0.0, target_modules=LORA_TARGETS))
    model.base_model.set_adapter("default")
    for name, parameter in model.named_parameters():
        if ".other." in name:
            parameter.requires_grad_(True)


# Each change after the graphs are captured: (before the first step, at the fourth). The per-forward checks keep a
# survey of the layers' modules; every change must still reach it.
def _gate(model) -> nn.Module:
    """The fourth layer's router, whose one buffer is the only buffer a tiny Mini layer holds."""
    return _layers(model)[3].mlp.gate


def _strided(tensor: torch.Tensor) -> torch.Tensor:
    """``tensor``'s values in a new buffer every other element of another, so the strides differ."""
    out = torch.empty(tensor.numel() * 2, dtype=tensor.dtype)[::2]
    return out.copy_(tensor)


CHANGES = {
    "a submodule replaced": (
        None,
        lambda model: setattr(
            _layers(model)[3], "post_mlp_convolution", copy.deepcopy(_layers(model)[3].post_mlp_convolution)
        ),
    ),
    "a submodule swapped for a copy sharing its tensors": (
        None,
        lambda model: setattr(
            _layers(model)[3], "post_mlp_convolution", copy.copy(_layers(model)[3].post_mlp_convolution)
        ),
    ),
    "a submodule added": (None, lambda model: setattr(_layers(model)[3], "added", nn.Identity())),
    "a class swapped": (
        None,
        lambda model: setattr(
            _layers(model)[3].post_mlp_convolution,
            "__class__",
            type("Swapped", (type(_layers(model)[3].post_mlp_convolution),), {}),
        ),
    ),
    "a parameter rebound": (
        None,
        lambda model: setattr(
            _layers(model)[3].self_attn.sink_proj,
            "weight",
            nn.Parameter(_layers(model)[3].self_attn.sink_proj.weight.detach().clone(), requires_grad=False),
        ),
    ),
    "a tensor attribute rebound": (
        lambda model: setattr(_layers(model)[2].mlp, "side_table", torch.zeros(3)),
        lambda model: setattr(_layers(model)[2].mlp, "side_table", torch.zeros(3)),
    ),
    "a tensor attribute added": (None, lambda model: setattr(_layers(model)[2].mlp, "side_table", torch.zeros(3))),
    "an attribute turned into a tensor": (
        lambda model: setattr(_layers(model)[2].mlp, "side_table", None),
        lambda model: setattr(_layers(model)[2].mlp, "side_table", torch.zeros(3)),
    ),
    "a tensor reshaped at its address": (
        lambda model: setattr(_layers(model)[2].mlp, "side_table", torch.zeros(4)),
        lambda model: setattr(
            _layers(model)[2].mlp.side_table, "data", _layers(model)[2].mlp.side_table.data.view(2, 2)
        ),
    ),
    "a tensor of another dtype at its address": (
        lambda model: setattr(_layers(model)[2].mlp, "side_table", torch.zeros(4)),
        lambda model: setattr(
            _layers(model)[2].mlp.side_table, "data", _layers(model)[2].mlp.side_table.data.view(torch.int32)
        ),
    ),
    "a LoRA scaling value changed": (None, lambda model: _lora_layer(model).scaling.__setitem__("default", 3.0)),
    "a module's scalar changed": (
        None,
        lambda model: setattr(_layers(model)[3].input_layernorm, "variance_epsilon", 1e-3),
    ),
    "a buffer replaced": (
        None,
        lambda model: setattr(_gate(model), "e_score_correction_bias", _gate(model).e_score_correction_bias.clone()),
    ),
    "a buffer relaid out": (
        None,
        lambda model: setattr(_gate(model), "e_score_correction_bias", _strided(_gate(model).e_score_correction_bias)),
    ),
    "a tensor in a list attribute swapped": (
        lambda model: setattr(_layers(model)[2].mlp, "side_tables", [torch.zeros(3)]),
        lambda model: _layers(model)[2].mlp.side_tables.__setitem__(0, torch.zeros(3)),
    ),
    "the class forward patched again": (
        lambda model: _subclassed(_layers(model)[3].post_mlp_convolution),
        lambda model: _patch_class_forward(_layers(model)[3].post_mlp_convolution),
    ),
    "a forward set on an instance": (None, lambda model: _instance_forward(_layers(model)[3].post_mlp_convolution)),
    "an instance forward replaced": (
        lambda model: _instance_forward(_layers(model)[3].post_mlp_convolution),
        lambda model: _instance_forward(_layers(model)[3].post_mlp_convolution),
    ),
    "a submodule switched to eval": (None, lambda model: _layers(model)[3].post_mlp_convolution.eval()),
    "another checkpoint wrapper": (None, _another_checkpoint_wrapper),
    "a checkpoint keyword changed": (
        None,
        lambda model: _checkpointing_installed(
            model,
            scoped_checkpoint_func(functools.partial(checkpoint, use_reentrant=True, preserve_rng_state=False)),
        ),
    ),
    "the checkpoint partial wraps another function": (
        None,
        lambda model: _checkpointing_installed(
            model, scoped_checkpoint_func(functools.partial(_other_checkpoint, use_reentrant=True))
        ),
    ),
    "an offload-shaped checkpoint function for another device": (
        lambda model: _checkpointing_installed(
            model, scoped_checkpoint_func(functools.partial(_offloading("cpu"), use_reentrant=True))
        ),
        lambda model: _checkpointing_installed(
            model, scoped_checkpoint_func(functools.partial(_offloading("meta"), use_reentrant=True))
        ),
    ),
    "a function attribute's code changed": (
        lambda model: setattr(_holder(model), "helper", _helper(1)),
        lambda model: setattr(_holder(model), "helper", _another_helper(1)),
    ),
    "a function attribute's defaults changed": (
        lambda model: setattr(_holder(model), "helper", _helper(1)),
        lambda model: setattr(_holder(model).helper, "__defaults__", (3,)),
    ),
    "a function attribute's keyword defaults changed": (
        lambda model: setattr(_holder(model), "helper", _helper(1)),
        lambda model: setattr(_holder(model).helper, "__kwdefaults__", {"shift": 1}),
    ),
    "a function attribute's own scalar changed": (
        lambda model: (setattr(_holder(model), "helper", _helper(1)), setattr(_holder(model).helper, "flag", 1)),
        lambda model: setattr(_holder(model).helper, "flag", 2),
    ),
    "a function attribute's closure changed": (
        lambda model: setattr(_holder(model), "helper", _helper(1)),
        lambda model: setattr(_holder(model), "helper", _helper(2)),
    ),
    "a partial attribute's function changed": (
        lambda model: setattr(_holder(model), "scaled", functools.partial(_scale, 1, by=2)),
        lambda model: setattr(_holder(model), "scaled", functools.partial(_scale_again, 1, by=2)),
    ),
    "a partial attribute's argument changed": (
        lambda model: setattr(_holder(model), "scaled", functools.partial(_scale, 1, by=2)),
        lambda model: setattr(_holder(model), "scaled", functools.partial(_scale, 3, by=2)),
    ),
    "a partial attribute's keyword changed": (
        lambda model: setattr(_holder(model), "scaled", functools.partial(_scale, 1, by=2)),
        lambda model: setattr(_holder(model), "scaled", functools.partial(_scale, 1, by=5)),
    ),
    "every tensor moved, as .to() moves them": (None, lambda model: model._apply(lambda tensor: tensor.clone())),
    "the active adapter switched": (_second_adapter, _switch_adapter),
    "a grad flag flipped": (None, lambda model: _lora_parameter(model, "lora_A").requires_grad_(False)),
}


# How many calls run before each layer's first in a forward: two layers, four looped three times, two more.
_FIRST_CALL = (0, 1, 2, 3, 4, 5, 14, 15)


def _layer_fingerprints(model) -> list:
    return [fpg._Survey(fpg._modules_under([layer])).fingerprint for layer in _layers(model)]


@pytest.mark.parametrize("name", CHANGES)
def test_a_change_after_capture_drops_the_graphs(monkeypatch, name):
    """The changed layer's first call in the next forward drops every graph: the calls before it replayed, it and
    every later call run eager, and the forward after captures again, in the bits of a knob-off run with the same
    change. Red when the survey a layer compares with misses the change."""
    prepare, change = CHANGES[name]

    def run(knob: str):
        monkeypatch.setenv(KNOB, knob)
        model = _model()
        if prepare is not None:
            prepare(model)
        state = _state(model)
        changed = []

        def before(step):
            if step == 3:
                prints = _layer_fingerprints(model)
                change(model)
                changed.extend(
                    i for i, (a, b) in enumerate(zip(prints, _layer_fingerprints(model), strict=True)) if a != b
                )

        return _train(model, 6, before_step=before), state, changed

    want, _, _ = run("0")
    got, state, changed = run("1")
    _same_bits(got, want)
    forwards = _forwards(state)
    assert [f["replays"] for f in forwards[:3] + forwards[4:]] == [0, CALLS, CALLS, CALLS], forwards
    # The calls before the first changed layer's first call replay; it and every later call run eager.
    assert changed, "no layer's survey sees the change"
    before = _FIRST_CALL[changed[0]]
    assert (forwards[3]["replays"], forwards[3]["eager"]) == (before, CALLS - before), (changed, forwards[3])
    assert state.recaptures == 1


def test_each_layers_graph_reads_only_its_own_modules():
    """The premise each layer's own check rests on, on the tiny Mini, whose layers are the release's classes: no
    module, parameter or buffer belongs to two decoder layers, and no module of a layer holds a module outside that
    layer's tree, directly or in a list, tuple or dict. Red if a layer could read another layer's state that only the
    other layer's check, later in the forward, would see change."""
    owners: dict[int, int] = {}
    for index, layer in enumerate(_layers(_model())):
        modules = fpg._modules_under([layer])
        tree = {id(module) for module in modules}
        for module in modules:
            for member in (module, *module._parameters.values(), *module._buffers.values()):
                if member is not None:
                    assert owners.setdefault(id(member), index) == index, (index, type(module).__name__)
            for name, value in module.__dict__.items():
                values = (
                    value.values()
                    if isinstance(value, dict)
                    else value
                    if isinstance(value, list | tuple)
                    else [value]
                )
                outside = [type(v).__name__ for v in values if isinstance(v, nn.Module) and id(v) not in tree]
                assert not outside, (index, type(module).__name__, name, outside)


@pytest.mark.parametrize("layer", [3, 6, 7])
def test_a_change_to_a_later_layer_keeps_the_replays_before_it(monkeypatch, layer):
    """A submodule of the fourth, seventh or last layer replaced before the fourth step: that step's calls before the
    layer's first, of layers the change does not touch, still replay; that call drops every graph and the rest run
    eager; the next step captures all sixteen again. Red if the layers are checked as one, a layer is never checked,
    or the drop leaves the calls that replayed before it a sight short."""
    model = _model()
    state = _state(model)

    def change(step):
        if step == 3:
            _layers(model)[layer].post_mlp_convolution = copy.deepcopy(_layers(model)[layer].post_mlp_convolution)

    _train(model, 6, before_step=change)
    forwards = _forwards(state)
    before = _FIRST_CALL[layer]
    assert [(f["replays"], f["eager"]) for f in forwards[3:]] == [(before, CALLS - before), (CALLS, 0)], forwards
    assert forwards[4]["captures"] == CALLS and state.recaptures == 1


def _raise_dropout(model):
    for module in model.modules():
        if isinstance(module, nn.Dropout):
            module.p = 0.1


# What turns on after the graphs are captured, the reason every later forward gives, and how many of its calls come
# before the first gated layer's (these keep replaying).
TURNED_ON = {
    "LoRA dropout": (_raise_dropout, "Dropout of p=0.1", 0),
    "attention dropout": (
        lambda model: setattr(_layers(model)[1].self_attn, "attention_dropout", 0.1),
        "attention dropout",
        1,
    ),
    "bias balancing": (
        lambda model: setattr(_layers(model)[2].mlp, BALANCING_BIASES_ATTR, torch.zeros(4)),
        "balancing",
        2,
    ),
}


@pytest.mark.parametrize("name", TURNED_ON)
def test_a_gate_turned_on_after_capture_runs_every_later_forward_eager(name):
    """The gates are read at every forward: dropout raised from 0 (LoRA's, built with p=0.1 and set to 0 before the
    first step), attention dropout or bias balancing turned on after the graphs are captured sends every later
    forward to upstream's path from the gated layer on, the calls before it replaying. Red when a gate is read only
    when the modules are surveyed."""
    turn_on, reason, before = TURNED_ON[name]
    model = _model(dropout=0.1)
    for module in model.modules():
        if isinstance(module, nn.Dropout):
            module.p = 0.0
    state = _state(model)
    _train(model, 3)
    assert [f["replays"] for f in _forwards(state)] == [0, CALLS]
    turn_on(model)
    _train(model, 3)
    later = _forwards(state)[3:]
    assert all(reason in (f["reason"] or "") and f["replays"] == before for f in later), _forwards(state)
    assert reason in (state.current["reason"] or "")


# Each change that builds new objects of the same contents: (before the first step, at the fourth). None of them may
# drop the graphs; the first is what DPO, KTO, GRPO and RLOO do around every reference forward.
SAME_CONTENTS = {
    "checkpointing re-enabled as TRL does": (None, _reenable_as_trl_does),
    "an offload-shaped checkpoint function rebuilt": (
        lambda model: _checkpointing_installed(
            model, scoped_checkpoint_func(functools.partial(_offloading("cpu"), use_reentrant=True))
        ),
        lambda model: _checkpointing_installed(
            model, scoped_checkpoint_func(functools.partial(_offloading("cpu"), use_reentrant=True))
        ),
    ),
    "a function attribute rebuilt": (
        lambda model: setattr(_holder(model), "helper", _helper(1)),
        lambda model: setattr(_holder(model), "helper", _helper(1)),
    ),
    "a function attribute's __wrapped__ replaced": (
        lambda model: (
            setattr(_holder(model), "helper", _helper(1)),
            setattr(_holder(model).helper, "__wrapped__", []),
        ),
        lambda model: setattr(_holder(model).helper, "__wrapped__", []),
    ),
    "a partial attribute rebuilt": (
        lambda model: setattr(_holder(model), "scaled", functools.partial(_scale, 1, by=2)),
        lambda model: setattr(_holder(model), "scaled", functools.partial(_scale, 1, by=2)),
    ),
}


@pytest.mark.parametrize("name", SAME_CONTENTS)
def test_a_rebuild_of_the_same_contents_keeps_the_graphs(monkeypatch, name):
    """Functions and partials compare by their contents: rebuilt with the same code, defaults, scalars, cells and
    arguments, at every step, the graphs keep replaying with no new survey. Red when one compares by identity, the
    regression that dropped the graphs at every other step under a trainer that re-enables checkpointing."""
    prepare, change = SAME_CONTENTS[name]

    def run(knob: str):
        monkeypatch.setenv(KNOB, knob)
        model = _model()
        if prepare is not None:
            prepare(model)
        state = _state(model)
        result = _train(model, 7, before_step=lambda step: change(model) if step >= 2 else None)
        return result, state

    want, _ = run("0")
    got, state = run("1")
    _same_bits(got, want)
    assert [f["replays"] for f in _forwards(state)] == [0, CALLS, CALLS, CALLS, CALLS, CALLS], _forwards(state)
    assert state.recaptures == 0 and state.surveys <= 2


def test_non_reentrant_checkpointing_opens_no_forward_in_the_knob_off_bits(monkeypatch):
    """Under a non-reentrant checkpoint the first pass runs with grad on, so no forward is told a first pass: every
    layer runs upstream's forward, in knob-off's bits (TRL re-enabling with no kwargs lands here)."""

    def run(knob: str):
        monkeypatch.setenv(KNOB, knob)
        model = _model()
        model.gradient_checkpointing_enable({"use_reentrant": False})
        state = _state(model)
        return _train(model, 3), state

    want, _ = run("0")
    got, state = run("1")
    _same_bits(got, want)
    assert _forwards(state) == [] and state.current is None


def test_an_adapter_merged_after_capture_runs_every_later_forward_eager(reference):
    """Merging writes the base weights in place and keeps every address, so the adapters' state is read live."""
    model = _model()
    state = _state(model)
    _train(model, 3)
    model.merge_adapter()
    _train(model, 2)
    assert all("merged or disabled adapter" in f["reason"] for f in _forwards(state)[3:])


def test_a_steady_run_surveys_the_modules_once_they_settle():
    """The modules are surveyed at the first forward and again at the second (the first eager forward adds the
    layers' marks), then compared each forward without a new survey."""
    model = _model()
    state = _state(model)
    _train(model, 3)
    settled = state.surveys
    _train(model, 4)
    assert settled <= 2 and state.surveys == settled


def test_a_packed_row_is_refused_before_the_module_walk(monkeypatch):
    """A packed row, once the convolutions' kernel sizes are known, is refused on its positions alone."""
    model = _model()
    state = _state(model)
    _train(model, 1)
    monkeypatch.setattr(state, "_layer_reason", lambda index: pytest.fail("a layer's module walk ran"))
    packed = torch.cat([torch.arange(4), torch.arange(7)])[None]
    _train(model, 2, batch=lambda step: _batch(step, rows=1, position_ids=packed.clone()))
    assert [f["reason"] for f in _forwards(state)[1:]] == ["a row holds more than one document"]


def test_packed_rows_warn_once_that_the_graphs_stand_aside(monkeypatch, caplog):
    """Three steps of packed rows: each forward is refused on its positions, and the refusal is logged once, naming
    the reason, not at every forward. Red if a packed recipe falls back to upstream's path without a word, or warns
    at every step."""
    monkeypatch.setattr(fpg, "_warned", set())
    caplog.set_level("WARNING", logger=fpg.__name__)
    model = _model()
    state = _state(model)
    _train(model, 1)
    packed = torch.cat([torch.arange(4), torch.arange(7)])[None]
    _train(model, 3, batch=lambda step: _batch(step, rows=1, position_ids=packed.clone()))
    assert [f["reason"] for f in _forwards(state)[1:]] == ["a row holds more than one document"] * 2
    logged = [
        record.getMessage() for record in caplog.records if "a row holds more than one document" in record.message
    ]
    assert len(logged) == 1 and "upstream's path" in logged[0], logged


def test_a_halo_knob_or_numeric_setting_changed_between_steps_captures_anew(monkeypatch, reference):
    """Any ``HALO_`` variable and the numeric settings (here cuDNN's benchmark flag) are part of each call's key: a
    change runs the next forward eager, the one after captures, in knob-off's bits."""
    want = reference(8)
    model = _model()
    state = _state(model)

    def change(step):
        if step == 3:
            monkeypatch.setenv("HALO_TEST_FIRST_PASS_KNOB", "1")
        if step == 6:
            monkeypatch.setattr(torch.backends.cudnn, "benchmark", not torch.backends.cudnn.benchmark)

    _same_bits(_train(model, 8, before_step=change), want)
    assert [f["replays"] for f in _forwards(state)] == [0, CALLS, CALLS, 0, CALLS, CALLS, 0]


def test_a_layer_refusal_warns_once(monkeypatch, caplog):
    """A hook on a submodule of the fourth layer from the start: every forward is refused at that layer's first call,
    and the refusal is warned about once, naming it. Red if a refusal found at a layer's call says nothing."""
    monkeypatch.setattr(fpg, "_warned", set())
    caplog.set_level("WARNING", logger=fpg.__name__)
    model = _model()
    _hook_a_submodule(model)
    state = _state(model)
    _train(model, 3)
    assert all("a hook on" in (f["reason"] or "") for f in _forwards(state)), _forwards(state)
    warned = [record.getMessage() for record in caplog.records if "a hook on" in record.getMessage()]
    assert len(warned) == 1 and "upstream's path" in warned[0], warned


def test_a_hook_added_after_capture_sends_every_forward_eager():
    """transformers installs its output-capturing hooks at the first request, after any capture: each forward reads the
    hooks anew, at each layer's first call, so the hooked layer and every call after it run eager while the three
    calls before it replay."""
    model = _model()
    state = _state(model)

    def hook(step):
        if step == 3:
            _hook_a_submodule(model)

    _train(model, 5, before_step=hook)
    assert [f["replays"] for f in _forwards(state)] == [0, CALLS, CALLS, 3]
    assert "a hook on" in _forwards(state)[-1]["reason"]


def test_a_forward_rebinding_a_tensor_attribute_is_never_captured(reference):
    """A module that rebinds a tensor attribute in its forward has a Python effect a replay would skip: its call is
    refused at its eager sight and the forward runs eager from there."""
    want = reference(4)
    model = _model()
    module = model.base_model.model.model.layers[3].post_mlp_convolution
    forward = type(module).forward

    def rebinding(self, *args, **kwargs):
        self.last_input = torch.zeros(1)
        return forward(self, *args, **kwargs)

    module.__class__ = type("Rebinding", (type(module),), {"forward": rebinding})
    state = _state(model)
    _same_bits(_train(model, 4), want)
    assert state.planner.refused and all(r.startswith("its forward rebinds") for r in state.planner.refused.values())
    assert all(f["replays"] < CALLS for f in _forwards(state))


def test_a_capture_out_of_memory_turns_graphs_off_after_freeing_what_it_allocated(reference):
    """Out of memory inside a capture: every later forward runs eager in knob-off's bits, and the release that follows
    finds the failed capture's tensors gone (its traceback's frames cleared first)."""
    want = reference(4)
    model = _model()
    backend = FakeGraphBackend(oom_captures={0})
    state = _state(model, backend)
    _same_bits(_train(model, 4), want)
    assert state.disabled and "out of memory" in state.disabled
    assert all(not f["replays"] for f in _forwards(state))
    assert backend.live_at_release and backend.live_at_release[0] == 0


def test_a_capture_the_allocator_will_not_begin_turns_the_first_pass_graphs_off(monkeypatch, reference):
    """The allocator refuses to begin the first pass's first capture: the backend reports no graph and the refusal, the
    graphs go off for the process with that reason, and every forward runs eager in the knob-off bits. Red if a
    refused begin reads as a capture that did not end."""
    want = reference(4)
    model = _model()
    backend = FakeGraphBackend()
    state = _state(model, backend)
    capture, refused = backend.capture, []

    def refusing(body, pool):
        if not refused:
            refused.append(pool)
            return None, None, None, RuntimeError("it->second->use_count > 0 INTERNAL ASSERT FAILED")
        return capture(body, pool)

    monkeypatch.setattr(backend, "capture", refusing)
    _same_bits(_train(model, 4), want)
    assert refused and "did not begin" in state.disabled, state.disabled
    assert all(not f["replays"] for f in _forwards(state)), _forwards(state)


def test_a_capture_that_does_not_end_cleanly_turns_graphs_off(reference):
    """``capture_end`` raising (CUDA invalidated the capture, a host read inside it) stops every later capture and
    replay in the process: the same read sits in the other calls of its layer class, and the stream's state after it
    is not one the graphs are verified on. Every forward after it runs eager, in knob-off's bits."""
    want = reference(4)
    model = _model()
    state = _state(model, FakeGraphBackend(invalidated_captures={3}))
    _same_bits(_train(model, 4), want)
    assert "did not end cleanly" in state.disabled
    assert all(not f["replays"] for f in _forwards(state)[2:])


def test_a_failed_capture_stays_held_by_its_pool(reference):
    """A capture failing after its body ran: its graph stays held by the pool, which the allocator then never sees
    emptied of graphs while its slots live, and the failed call stays eager in knob-off's bits."""
    want = reference(4)
    model = _model()
    backend = FakeGraphBackend(failing_captures={1})
    state = _state(model, backend)
    _same_bits(_train(model, 4), want)
    assert len(state.planner.refused) == 1 and len(state.pools) == 1
    assert len(state.pools[0].held) == 2 and backend.uses[state.pools[0].handle] == 2


def _drawing(model):
    _NOISE["on"] = True
    return _noisy(model)


def _writing_an_input(model):
    layer = _layers(model)[7]
    layer.attention_input = _HalvesItsInput(layer.attention_input)
    return model


def _rebinding_an_attribute(model):
    module = _layers(model)[3].post_mlp_convolution
    forward = type(module).forward

    def rebinding(self, *args, **kwargs):
        self.last_input = torch.zeros(1)
        return forward(self, *args, **kwargs)

    module.__class__ = type("Rebinding", (type(module),), {"forward": rebinding})
    return model


# Each reason an eager sight refuses a call for: the model's change, the reason, and the structures it refuses (every
# call's, the last layer's, the fourth layer's three passes').
EAGER_REFUSALS = {
    "draws": (_drawing, fpg._DRAWS, CALLS),
    "writes an input": (_writing_an_input, fpg._WRITES_INPUTS, 1),
    "rebinds an attribute": (_rebinding_an_attribute, "its forward rebinds a module's tensor attribute", 3),
}


def _refusal_warnings(caplog) -> list[tuple[str, str]]:
    """The first pass's refusal lines, each record's level and message."""
    lines = [(record.levelname, record.getMessage()) for record in caplog.records]
    return [(level, message) for level, message in lines if "first pass refuses a call structure" in message]


@pytest.mark.parametrize("name", EAGER_REFUSALS)
def test_a_refused_call_structure_warns_its_reason_once(monkeypatch, caplog, name):
    """Calls refused at their eager sight over four steps, one or several structures for one reason: rank 0 warns once,
    at WARNING, naming the reason. Red if a refusal says nothing, logs below WARNING or warns per structure."""
    monkeypatch.setattr(fpg, "_warned", set())
    caplog.set_level("INFO", logger=fpg.__name__)
    change, reason, structures = EAGER_REFUSALS[name]
    model = change(_model())
    state = _state(model)
    _train(model, 4)
    assert state.counts()["refused"] == {reason: structures}, state.counts()["refused"]
    warned = _refusal_warnings(caplog)
    assert len(warned) == 1 and warned[0][0] == "WARNING" and warned[0][1].endswith(f": {reason}."), warned


@pytest.mark.parametrize(
    ("failure", "reasons"),
    [
        (
            {"failing_captures": {1}},
            ["capture failed: RuntimeError: operation not permitted when stream is capturing"],
        ),
        ({"oom_captures": {0}}, []),
    ],
)
def test_a_failed_capture_warns_its_refusal_unless_the_graphs_stop(monkeypatch, caplog, failure, reasons):
    """A capture whose body raises refuses its structure, and rank 0 warns once with the error; one that runs out of
    memory turns the graphs off, whose own warning names it, with no refusal warning beside it. Red if the first refusal
    says nothing, or the second is warned twice."""
    monkeypatch.setattr(fpg, "_warned", set())
    caplog.set_level("INFO", logger=fpg.__name__)
    model = _model()
    state = _state(model, FakeGraphBackend(**failure))
    _train(model, 4)
    assert len(state.planner.refused) == 1, state.planner.refused
    warned = _refusal_warnings(caplog)
    assert len(warned) == len(reasons), warned
    for (level, message), reason in zip(warned, reasons, strict=True):
        assert level == "WARNING" and message.endswith(f": {reason}."), warned
    stops = [r.getMessage() for r in caplog.records if "first pass stops replaying graphs" in r.getMessage()]
    assert len(stops) == (0 if reasons else 1) and all("out of memory" in stop for stop in stops), stops


def _counts_of(state, backend) -> tuple:
    forwards = _forwards(state)
    return (
        state.recaptures,
        state.released,
        len(state.retired),
        backend.releases,
        backend.made,
        [f["captures"] for f in forwards],
        [f["replays"] for f in forwards],
    )


def test_a_fixed_shape_retires_releases_and_recaptures_what_it_did_before_shapes_were_followed():
    """Six steps of one shape: pools made, releases, recaptures and every forward's captures and replays are those of
    the same run with the shape not followed. Red if a forward of the same shape reads as another."""
    model = _model()
    backend = FakeGraphBackend()
    state = _state(model, backend)
    _train(model, 6)
    followed = _counts_of(state, backend)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(fpg.FirstPassGraphs, "_follow_shape", lambda self, shape: None)
        model = _model()
        backend = FakeGraphBackend()
        state = _state(model, backend)
        _train(model, 6)
    assert followed == _counts_of(state, backend), (followed, _counts_of(state, backend))
    assert followed[:5] == (0, 0, 0, 0, 1) and followed[6][2:] == [CALLS] * 3


@pytest.mark.parametrize("lengths", [(11, 13), (11, 13, 17)])
def test_one_shapes_pools_alone_stay_resident_and_the_budget_turns_the_graphs_off(monkeypatch, lengths):
    """Shapes in turn: at every forward's start the pools of one shape alone are resident (another's are retired and
    freed by that start, before its calls, nothing in them living), each change with pools counts once against the
    recapture budget, and when it is spent the graphs go off for the run, the forwards after it eager, in the knob-off
    bits. Red if a change keeps the last shape's pools, frees them a forward late, or is not counted."""
    monkeypatch.setattr(fpg, "RECAPTURE_BUDGET", 5)
    steps = 12

    def batch(step):
        return _batch(step, length=lengths[(step // 2) % len(lengths)])

    monkeypatch.setenv(KNOB, "0")
    want_model = _model()
    _state(want_model)
    want = _train(want_model, steps, batch=batch)
    monkeypatch.setenv(KNOB, "1")
    model = _model()
    backend = FakeGraphBackend()
    state = _state(model, backend)
    resident, begun, begin = [], [], state.begin_forward

    def begin_and_read(*args):
        opened = begin(*args)
        begun.append((len(state.retired), len(backend.returned())))
        return opened

    monkeypatch.setattr(state, "begin_forward", begin_and_read)
    got = _train(model, steps, batch=batch, before_step=lambda step: resident.append(len(state.pools)))
    _same_bits(got, want)
    assert max(resident) <= 1 and not state.retired, (resident, state.retired)
    # Each change's start has freed the last shape's pool when it hands the forward on: one more pool returned at each.
    assert all(retired == 0 for retired, _ in begun), begun
    assert [returned for _, returned in begun][1::2] == [0, 1, 2, 3, 4, 5], begun
    assert "shape changed" in state.disabled and state.recaptures == fpg.RECAPTURE_BUDGET - 1, state.counts()
    assert backend.dropped_pool_releases == dict.fromkeys(backend.uses, 1), backend.dropped_pool_releases
    # The fifth change, at the eleventh step, spends the budget.
    assert all(not f["captures"] and not f["replays"] for f in _forwards(state)[10:]), _forwards(state)


def test_a_shape_change_while_the_last_shapes_outputs_live_waits_for_them(monkeypatch, reference):
    """Two forwards of different shapes before one backward: the second forward's start finds the first's pool holding
    the outputs its backward reads, so the pool is retired and waits (no release reaches it) and the second forward,
    its shape seen twice, captures nothing beside it; the pool is freed once after the backward, and the next step's
    first forward captures into a new one, in the knob-off bits. Red if the change releases the pool around those
    outputs, or a new shape captures beside the waiting pool."""

    def run(knob: str):
        monkeypatch.setenv(KNOB, knob)
        model = _model()
        backend = FakeGraphBackend()
        state = _state(model, backend)
        grads = []
        for step in range(4):
            first = model(**_batch(step, length=11)).logits.float().square().mean()
            second = model(**_batch(100 + step, length=13)).logits.float().square().mean()
            (first + 2 * second).backward()
            grads.append({n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None})
            model.zero_grad()
        return grads, state, backend

    want, _, _ = run("0")
    grads, state, backend = run("1")
    assert all(all(torch.equal(g[n], w[n]) for n in w) for g, w in zip(grads, want, strict=True))
    # Each step after the first: its first forward captures into a new pool, its second captures nothing (the last
    # forward's counts close at a later start).
    assert [f["captures"] for f in _forwards(state)] == [0, 0, CALLS, 0, CALLS, 0, CALLS], _forwards(state)
    assert backend.made == 3 and state.deferred == 3, (backend.made, state.counts())
    state.disable("the test is over")
    _released_once(state, backend)


def test_a_shape_change_while_a_caller_keeps_a_first_pass_output_waits_for_it(monkeypatch):
    """A caller keeps a first-pass output of the last forward of one shape; the next forward is of another: its start
    retires the pool, which waits while the output lives, and the new shape, seen twice, captures nothing beside it.
    The pool is freed once at the first forward's start after the caller lets go, and that forward captures. Red if a
    shape change releases a pool around a kept output, or a new pool is made while it waits."""
    model = _model()
    backend = FakeGraphBackend()
    state = _state(model, backend)
    kept = []
    replay = state._replay

    def keeping(graph, key, inputs):
        out = replay(graph, key, inputs)
        if state.forward_index == 3 and not kept:
            kept.append(out)
        return out

    monkeypatch.setattr(state, "_replay", keeping)
    lengths = [11, 11, 11, 13, 13, 13]
    returned, made = [], []

    def before(step):
        returned.append(backend.returned())
        made.append(backend.made)
        if step == 5:
            kept.clear()

    _train(model, 7, batch=lambda step: _batch(step, length=(lengths + [13])[step]), before_step=before)
    assert returned[4:6] == [set(), set()] and backend.returned() == {("pool", 1)}, returned
    assert backend.dropped_pool_releases[("pool", 1)] == 1
    # The fifth forward, its shape seen twice, waits; the sixth, after the release, captures into the second pool.
    assert [f["captures"] for f in _forwards(state)] == [0, CALLS, 0, 0, 0, CALLS], _forwards(state)
    assert made[3:6] == [1, 1, 1] and backend.made == 2 and state.deferred == 1, (made, state.counts())


def test_a_pool_kept_for_good_spends_the_budget_and_its_releases_back_off(monkeypatch):
    """A caller keeps a first-pass output of the last forward of one shape and lets go only at the seventeenth step;
    the next forwards are of another shape. The change and each forward held back count against the budget (4 here),
    which the fourth such forward spends: the graphs go off for the run. From then on no tier may capture, so a
    release that frees nothing doubles the forward starts to the next try (one, two, four, eight skipped), and the pool
    is freed whole at the first try after the caller let go. Red if a kept tensor holds the graphs back for good,
    or every forward start pays a release once nothing can capture."""
    monkeypatch.setattr(fpg, "RECAPTURE_BUDGET", 4)
    model = _model()
    backend = FakeGraphBackend()
    state = _state(model, backend)
    kept, tries = [], []
    replay, release = state._replay, state.release_retired

    def keeping(graph, key, inputs):
        out = replay(graph, key, inputs)
        if state.forward_index == 3 and not kept:
            kept.append(out)
        return out

    def counted():
        tries.append(state.forward_index)
        return release()

    def before(step):
        if step == 16:
            kept.clear()

    monkeypatch.setattr(state, "_replay", keeping)
    monkeypatch.setattr(state, "release_retired", counted)
    _train(model, 26, batch=lambda step: _batch(step, length=11 if step < 3 else 13), before_step=before)
    assert "recapture budget" in (state.disabled or "") and fpg.RETIRED_POOL_WAITS in state.disabled, state.counts()
    assert state.deferred == 3 and state.recaptures == 3, state.counts()
    # By the forward index a start reads before counting its forward: the starts of steps 3 to 6 try while the graphs
    # may run, the stop in step 6 tries once more, then steps 7, 10, 15 and, after the caller let go before step 16,
    # step 24, which frees the pool.
    assert tries == [3, 4, 5, 6, 7, 7, 10, 15, 24], tries
    assert backend.dropped_pool_releases == {("pool", 1): 1} and not state.retired, backend.dropped_pool_releases


def test_a_pool_retired_after_the_releases_backed_off_is_tried_at_once(monkeypatch):
    """The knob off from the fourth step to the twelfth and from the sixteenth on, the shape changed at the fourth,
    thirteenth and sixteenth steps, and a caller keeping the last output before each of the two changes with a pool
    for a few steps: while nothing may capture the tries back off (steps 3, 6, 11), and the pool retired at the
    sixteenth step is tried at once and then two starts later, not at the interval the first pool left behind. Red if
    a newly retired pool waits out an older backoff."""
    model = _model()
    backend = FakeGraphBackend()
    state = _state(model, backend)
    kept, tries = [], []
    replay, release = state._replay, state.release_retired

    def keeping(graph, key, inputs):
        out = replay(graph, key, inputs)
        if state.forward_index in (3, 15) and not kept:
            kept.append(out)
        return out

    def counted():
        tries.append(state.forward_index)
        return release()

    def before(step):
        if step in (7, 16):
            kept.clear()
        monkeypatch.setenv(KNOB, "1" if step < 3 or 12 <= step < 15 else "0")

    monkeypatch.setattr(state, "_replay", keeping)
    monkeypatch.setattr(state, "release_retired", counted)
    _train(
        model,
        20,
        batch=lambda step: _batch(step, length=11 if step < 3 or 12 <= step < 15 else 13),
        before_step=before,
    )
    assert tries == [3, 6, 11, 15, 18], tries
    assert backend.dropped_pool_releases == {("pool", 1): 1, ("pool", 2): 1} and not state.retired, (
        backend.dropped_pool_releases
    )


def test_pools_evict_the_least_recently_run_and_the_budget_stops_new_captures(monkeypatch):
    """Three structures over two pools: a third evicts the one run longest ago, and past the budget no new structure
    captures while held graphs keep replaying. Neither rule reads a shape or a size."""
    _no_shape_rule(monkeypatch)
    monkeypatch.setattr(fpg, "RECAPTURE_BUDGET", 2)
    lengths = [11, 11, 11, 13, 13, 11, 17, 17, 17, 13, 13, 19, 19, 11]
    model = _model()
    state = _state(model)
    _train(model, len(lengths), batch=lambda step: _batch(step, length=lengths[step]))
    replays = [f["replays"] for f in _forwards(state)]
    assert replays[:6] == [0, CALLS, CALLS, 0, CALLS, CALLS]
    assert state.recaptures >= 2 and state.planner.frozen
    assert replays[-2:] == [0, 0]


def test_a_third_setting_of_one_shape_evicts_the_pool_run_longest_ago(monkeypatch):
    """One shape throughout, a ``HALO_`` setting changed before the fourth and the seventh steps: each setting's calls
    take keys of their own, so the third setting's capture evicts the pool run longest ago and frees it there, while
    the shape rule retires and counts nothing; in the knob-off bits. Red if a setting reads as a change of shape, or
    the eviction keeps its pool."""

    def run(knob: str):
        monkeypatch.setenv(KNOB, knob)
        monkeypatch.delenv("HALO_TEST_FIRST_PASS_KNOB", raising=False)
        model = _model()
        backend = FakeGraphBackend()
        state = _state(model, backend)

        def before(step):
            if step in (3, 6):
                monkeypatch.setenv("HALO_TEST_FIRST_PASS_KNOB", str(step))

        return _train(model, 9, before_step=before), state, backend

    want, _, _ = run("0")
    got, state, backend = run("1")
    _same_bits(got, want)
    assert [f["replays"] for f in _forwards(state)] == [0, CALLS, CALLS] * 2 + [0, CALLS], _forwards(state)
    assert state.recaptures == 1 and backend.returned() == {("pool", 1)}, (state.counts(), backend.returned())
    assert backend.dropped_pool_releases == {("pool", 1): 1} and not state.retired
    assert [pool.handle for pool in state.pools] == [("pool", 2), ("pool", 3)]


def test_an_evicted_pool_is_freed_in_the_forward_that_evicts_it(monkeypatch):
    """A third structure's capturing forward evicts a pool and frees it there, before its own capture, so three pools'
    segments are never held at once; the two live pools stay. Red if the release waits for the next forward's start,
    or a graph of the evicted pool outlives its eviction (the pool then stays in use through the release)."""
    _no_shape_rule(monkeypatch)
    lengths = [11, 11, 13, 13, 17, 17]
    model = _model()
    backend = FakeGraphBackend()
    state = _state(model, backend)
    returned = []
    evict = state._evict

    def watched(pool):
        evict(pool)
        returned.append(backend.returned())

    monkeypatch.setattr(state, "_evict", watched)
    _train(model, len(lengths), batch=lambda step: _batch(step, length=lengths[step]))
    assert returned == [{("pool", 1)}], returned
    assert backend.releases == 1 and backend.dropped_pool_releases == {("pool", 1): 1}
    assert state.released == 1 and not state.retired
    assert [pool.handle for pool in state.pools] == [("pool", 2), ("pool", 3)]


def test_a_pool_a_graph_of_which_is_held_elsewhere_through_its_release_goes_at_a_later_release(monkeypatch):
    """Something outside the state still holds a graph of the evicted pool (the graph alone, none of its tensors)
    through the eviction's release, so that release cannot free the pool: it stays retired and is returned whole at
    the next forward's start. Red if a release counts a pool as gone without reading that it went."""
    _no_shape_rule(monkeypatch)
    lengths = [11, 11, 13, 13, 17, 17, 17]
    model = _model()
    backend = FakeGraphBackend()
    state = _state(model, backend)
    evict, after = state._evict, []

    def holding(pool):
        held = [state.planner.graphs[key].graph for key in pool.keys if key in state.planner.graphs]
        evict(pool)
        after.append((backend.returned(), len(state.retired)))
        held.clear()

    monkeypatch.setattr(state, "_evict", holding)
    _train(model, len(lengths), batch=lambda step: _batch(step, length=lengths[step]))
    assert after == [(set(), 1)], after
    assert backend.returned() == {("pool", 1)} and backend.dropped_pool_releases == {("pool", 1): 1}
    assert state.released == 1 and not state.retired


def test_pools_evicted_while_their_forward_awaits_its_backward_wait_for_it(monkeypatch):
    """Four structures a step, four forwards before one backward: a capturing forward evicts a pool whose outputs the
    step's backward still reads. Each evicted pool waits with its graphs (a release of the cache from outside before
    the backward leaves it alone) and is returned whole by one release once they are dead, in the knob-off bits. Red
    if an eviction releases a pool around live outputs, or lets its graphs go before they are dead."""
    lengths = (11, 13, 17, 19)

    def step_of(model, backend, step: int) -> dict:
        losses = [
            model(**_batch(4 * step + i, length=n)).logits.float().square().mean() for i, n in enumerate(lengths)
        ]
        backend.release()
        sum(losses).backward()
        grads = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
        model.zero_grad()
        return grads

    def run(knob: str):
        monkeypatch.setenv(KNOB, knob)
        model = _model()
        backend = FakeGraphBackend()
        state = _state(model, backend)
        return [step_of(model, backend, step) for step in range(4)], state, backend

    want, _, _ = run("0")
    grads, state, backend = run("1")
    assert all(
        all(torch.equal(g[n], w[n]) for n in w) and g.keys() == w.keys() for g, w in zip(grads, want, strict=True)
    )
    assert state.recaptures >= 2 and backend.returned(), (state.counts(), backend.dropped_pool_releases)
    state.disable("the test is over")
    _released_once(state, backend)


def _released_once(state, backend) -> None:
    """Every pool a graph was captured into, returned whole by exactly one release by the end (the stand-in raises at a
    release that finds a pool's graphs gone while a storage a capture allocated in it lives), none left waiting."""
    state.release_retired()
    pools = set(backend.uses)
    assert pools and not state.retired and backend.returned() == pools, (pools, backend.allocated, state.retired)
    assert backend.dropped_pool_releases == dict.fromkeys(pools, 1), backend.dropped_pool_releases
    assert state.released == len(pools)


# Ways the graphs go off in the middle of the capturing forward (the second), after its earlier calls replayed and
# handed their outputs on to later layers, whose checkpoints keep them until the backward.
_MID_FORWARD_DROPS = {
    "a capture out of memory": ({"oom_captures": {5}}, "out of memory"),
    "a capture CUDA does not end": ({"invalidated_captures": {5}}, "did not end cleanly"),
    "a captured call that draws": ({}, "draws random numbers"),
}


@pytest.mark.parametrize("drop", list(_MID_FORWARD_DROPS))
def test_a_pool_dropped_mid_forward_is_released_once_after_its_backward(monkeypatch, drop):
    """The graphs go off in the middle of the capturing forward, its earlier replays' outputs alive: the step's other
    calls and its backward run eager with the pool unreleased, and one release frees it at the next forward's start.
    In the drawing case the last layer starts drawing at its capture, so the drop comes at the forward's last call;
    a capture's draws on the stand-in are not an eager call's, so only that case's bits go unchecked. Red if a release
    reaches the pool while those outputs live, the cache is released more than once, or the pool is never freed."""
    options, reason = _MID_FORWARD_DROPS[drop]
    draws = drop == "a captured call that draws"

    def run(knob: str):
        monkeypatch.setenv(KNOB, knob)
        _NOISE["on"] = False
        model = _model()
        if draws:
            layer = model.base_model.model.model.layers[-1]
            layer.mlp = _Noisy(layer.mlp)
        backend = FakeGraphBackend(**options)
        state = _state(model, backend)
        unreleased = []

        def before(step):
            _NOISE["on"] = draws and step >= 1
            if step == 2:
                # The drop's forward and its backward are done; a later forward's start releases the pool.
                unreleased.append((backend.releases, backend.returned()))

        return _train(model, 5, before_step=before), state, backend, unreleased

    want, _, _, _ = run("0")
    got, state, backend, unreleased = run("1")
    _NOISE["on"] = True
    if not draws:
        _same_bits(got, want)
    assert state.disabled and reason in state.disabled, state.disabled
    assert unreleased == [(0, set())], unreleased
    assert backend.releases == 1 and backend.returned() == {("pool", 1)}, (backend.releases, backend.allocated)
    _released_once(state, backend)


def test_a_release_while_a_dropped_pools_outputs_live_frees_nothing_of_it(monkeypatch):
    """A release of the cache by anyone (the allocator retrying an allocation, a caller's ``empty_cache``) between the
    drop and the backward: the dropped pool's graphs are still held, so it is not freed then, and goes once after the
    backward. Red if a dropped pool's graphs go before its outputs are dead."""
    backend = FakeGraphBackend(invalidated_captures={5})
    model = _model()
    state = _state(model, backend)
    disable = state.disable

    def disabled(reason):
        disable(reason)
        backend.release()

    monkeypatch.setattr(state, "disable", disabled)
    _train(model, 4)
    assert state.disabled
    _released_once(state, backend)


def test_a_dropped_pool_whose_output_a_caller_keeps_waits_for_the_caller(monkeypatch):
    """A caller keeps a first-pass output of the forward whose graphs went off past that step (as a forward that returns
    hidden states would): the forward starts that try find the pool live and leave it, backing off once no tier may
    capture (the third step's start tries, the next two do not), and the first try after the caller lets go (the sixth
    step's start) releases it once. Red if a forward's start releases a pool by the step alone, not by whether a
    tensor in it lives."""
    backend = FakeGraphBackend(invalidated_captures={5})
    model = _model()
    state = _state(model, backend)
    kept = []
    replay = state._replay

    def keeping(graph, key, inputs):
        out = replay(graph, key, inputs)
        if state.forward_index == 2 and not kept:
            kept.append(out)
        return out

    monkeypatch.setattr(state, "_replay", keeping)
    returned = []
    _train(model, 6, before_step=lambda step: kept.clear() if step == 4 else returned.append(backend.returned()))
    assert state.disabled and kept == []
    # Recorded before steps 0 to 3 and 5: the pool goes at the sixth step's start, after the last reading.
    assert returned[2:] == [set(), set(), set()] and backend.returned() == {("pool", 1)}, returned
    _released_once(state, backend)


def test_nothing_reads_free_memory_before_a_capture(monkeypatch, reference):
    """Whether a structure captures never depends on a memory reading."""
    source = pathlib.Path(fpg.__file__).read_text()
    for word in ("mem_get_info", "memory_reserved", "memory_allocated", "max_memory", "free_memory"):
        assert word not in source
    want = reference(3)
    for name in ("mem_get_info", "memory_reserved", "memory_allocated"):
        monkeypatch.setattr(torch.cuda, name, lambda *a, **k: pytest.fail("a memory reading"))
    model = _model()
    state = _state(model)
    _same_bits(_train(model, 3), want)
    assert _forwards(state)[1]["captures"] == CALLS


def test_the_liveness_baseline_is_the_states_own_reference():
    """After a step, each graph's outputs are referenced by the state alone: a later capture of the forward recorded
    its input's address, never a tensor, so no baseline is ever out of reach."""
    model = _model()
    state = _state(model)
    _train(model, 2)
    for graph in state.planner.graphs.values():
        for tensor, baseline in graph.watched:
            assert baseline == 1 + fpg._count_overhead()
            assert fpg._storage_count(tensor) == baseline
        assert all(isinstance(address, int) for _, address in graph.pointers)


def test_the_state_goes_with_its_model():
    model = _model()
    state = weakref.ref(_state(model))
    _train(model, 2)
    clone = copy.deepcopy(model)
    assert fpg.find_first_pass_graphs(clone) is None and fpg.find_first_pass_graphs(model) is state()
    del model, clone
    gc.collect()
    assert state() is None


# --- block masks, on toy layers (the CPU's attention builds none) -----------------------------------------------------


class _ToyLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = types.SimpleNamespace(config=types.SimpleNamespace(_attn_implementation="toy"))
        self.gradient_checkpointing = True


def _toy_mask(position_ids: torch.Tensor, window) -> torch.Tensor:
    """A block-mask stand-in cached as ``_block_masks`` caches: built from the position values, its rebuild recorded
    as the capture's kernel."""
    cache = block_mask_cache(position_ids)
    mask = cache.get(window)
    if mask is None:

        def build():
            return position_ids.float() * (2.0 if window else 3.0)

        mask = build()
        if RECORDED_KERNELS:
            RECORDED_KERNELS[-1].append(lambda: mask.copy_(build()))
        cache[window] = mask
    return mask


def _toy_forward(layer, hidden, *, position_ids, window, variant=0):
    return hidden * 1.5 + _toy_mask(position_ids, window).sum() + variant


# A sliding mask built by call 0 and read by call 1, a full mask built by call 2 and read by call 3.
TOY_WINDOWS = (2, 2, None, None)


def _toy_state(backend=None):
    layers = [_ToyLayer() for _ in TOY_WINDOWS]
    head = nn.Module()
    state = fpg.FirstPassGraphs(
        layers,
        head,
        backend=backend or FakeGraphBackend(),
        verified_device=lambda hidden: True,
    )
    return state, layers, head


def _toy_forward_pass(state, layers, positions, hidden, variants=(0, 0, 0, 0)):
    """One forward of the toy layers through the state, as the decoder layers' wrapper drives it."""
    with torch.no_grad():
        current = hidden.to(torch.bfloat16)
        for index, (layer, window) in enumerate(zip(layers, TOY_WINDOWS, strict=True)):
            kwargs = {"position_ids": positions, "window": window, "variant": variants[index]}
            if index == 0:
                state.begin_forward(layer, (current,), kwargs)
            if state.current["reason"] is not None:
                current = _toy_forward(layer, current, **kwargs)
            else:
                current = state.run(layer, _toy_forward, (current,), kwargs)
    return current


def _toy_reference(positions, hidden, variants=(0, 0, 0, 0)):
    current = hidden.to(torch.bfloat16)
    for index, window in enumerate(TOY_WINDOWS):
        current = _toy_forward(
            None, current.clone(), position_ids=positions.clone(), window=window, variant=variants[index]
        )
    return current


def test_a_mask_reader_replays_behind_its_builder_and_lent_masks_are_this_forwards():
    """Positions move every forward. When the builder of the full mask runs eager, its reader runs eager too, and an
    eager reader finds no stale mask lent from an earlier forward."""
    state, layers, _ = _toy_state()
    actions = []
    for step in range(1, 7):
        positions = torch.arange(8)[None] + step
        hidden = torch.randn(1, 8, generator=torch.Generator().manual_seed(step))
        variants = (0, 0, 1, 0) if step == 4 else (0, 0, 0, 0)
        got = _toy_forward_pass(state, layers, positions, hidden, variants)
        assert torch.equal(got, _toy_reference(positions, hidden, variants)), step
        # Held into the next forward, the last graph's output would keep its call eager there.
        del got
        actions.append(state.current["replays"])
    assert actions[2] == 4 and actions[3] < 4
    graphs = {key[0]: graph for key, graph in state.planner.graphs.items()}
    assert (len(graphs[0].produces), len(graphs[2].produces)) == (1, 1)
    assert graphs[3].depends == {next(k for k in state.planner.graphs if k[0] == 2)}


def test_a_caller_holding_an_output_runs_that_call_eager():
    """The last forward's output still held: the call whose graph wrote it runs eager, every other call replays, and
    the held output keeps the values it had."""
    state, layers, _ = _toy_state()
    held = None
    for step in range(1, 5):
        positions = torch.arange(8)[None] + step
        hidden = torch.randn(1, 8, generator=torch.Generator().manual_seed(step))
        out = _toy_forward_pass(state, layers, positions, hidden)
        if step == 3:
            held, kept = out, out.clone()
        del out
    assert torch.equal(held, kept)
    assert (state.current["replays"], state.current["eager_live"]) == (3, 1)


def test_a_builder_takes_back_its_lent_masks_before_rebuilding_them():
    """Position ids kept by the caller and fed again eager after later forwards replayed: the masks lent to them were
    taken back, so the eager forward builds its own from their values. The control, nothing taken back, reads the mask
    a later replay rebuilt."""
    for withdraw in (True, False):
        state, layers, _ = _toy_state()
        if not withdraw:
            state._withdraw_masks = lambda graph: None
        kept = torch.arange(8)[None] + 1
        for step in range(1, 5):
            positions = kept if step == 3 else torch.arange(8)[None] + step
            _toy_forward_pass(state, layers, positions, torch.zeros(1, 8))
        assert state.current["replays"] == 4
        eager = _toy_forward(None, torch.zeros(1, 8, dtype=torch.bfloat16), position_ids=kept, window=2)
        want = _toy_forward(None, torch.zeros(1, 8, dtype=torch.bfloat16), position_ids=kept.clone(), window=2)
        assert torch.equal(eager, want) is withdraw


def test_a_block_mask_has_one_builder_and_a_failed_capture_drops_its_own():
    cache = BlockMaskCache()
    with block_mask_capture("first"):
        cache["sliding"] = 1
        cache["sliding"] = 2
    with block_mask_capture("second"), pytest.raises(RuntimeError, match="built by capture 'first' already"):
        cache["sliding"] = 3
    with block_mask_capture("second"):
        cache["full"] = 4
        assert cache.get("sliding") == 2
    assert cache.builders_read_by("second") == {"first"} and cache.built_by("second") == {"full"}
    cache.drop_built_by("second")
    assert dict(cache) == {"sliding": 2} and cache.builders_read_by("second") == set()
    plain = BlockMaskCache()
    plain["x"] = 1
    assert plain.builders == {} and plain.get("x") == 1


def _open_toy_forward(state, layers, positions) -> None:
    state.begin_forward(layers[0], (torch.zeros(1, 8, dtype=torch.bfloat16),), {"position_ids": positions})


def test_an_input_read_in_place_that_moved_runs_eager(monkeypatch):
    """The full mask's builder reads the previous graph's output in place: given another tensor there, it runs eager
    in its own bits."""
    _no_shape_rule(monkeypatch)
    state, layers, _ = _toy_state()
    for step in range(1, 4):
        _toy_forward_pass(state, layers, torch.arange(8)[None] + step, torch.zeros(1, 8))
    graph = next(g for k, g in state.planner.graphs.items() if k[0] == 2)
    assert graph.pointers and not graph.depends
    positions = torch.arange(8)[None] + 9
    _open_toy_forward(state, layers, positions)
    state.planner.ordinal = 2
    moved = torch.ones(1, 8, dtype=torch.bfloat16)
    kwargs = {"position_ids": positions, "window": None, "variant": 0}
    key = next(k for k in state.planner.graphs if k[0] == 2)
    out = state.run(layers[2], _toy_forward, (moved,), kwargs)
    assert torch.equal(out, _toy_forward(None, moved, position_ids=positions.clone(), window=None))
    assert (state.current["eager"], state.current["replays"]) == (1, 0)
    # Its producer moved for good, so the graph goes, from its pool's keys too, and counts as a recapture.
    assert key not in state.planner.graphs and state.recaptures == 1
    assert all(key not in pool.keys for pool in state.pools)


def test_a_reader_whose_mask_builder_did_not_replay_runs_eager(monkeypatch):
    """The sliding mask's reader, its input in place, in a forward whose builder ran no graph: the mask in the pool is
    the last forward's, so the reader runs eager and builds its own from this forward's positions."""
    _no_shape_rule(monkeypatch)
    state, layers, _ = _toy_state()
    for step in range(1, 4):
        _toy_forward_pass(state, layers, torch.arange(8)[None] + step, torch.zeros(1, 8))
    builder = next(g for k, g in state.planner.graphs.items() if k[0] == 0)
    reader = next(g for k, g in state.planner.graphs.items() if k[0] == 1)
    assert reader.depends == {next(k for k in state.planner.graphs if k[0] == 0)}
    positions = torch.arange(8)[None] + 20
    _open_toy_forward(state, layers, positions)
    state.planner.ordinal = 1
    hidden = builder.outputs.detach()
    kwargs = {"position_ids": positions, "window": 2, "variant": 0}
    out = state.run(layers[1], _toy_forward, (hidden,), kwargs)
    assert torch.equal(out, _toy_forward(None, hidden.clone(), position_ids=positions.clone(), window=2))
    assert (state.current["eager"], state.current["replays"]) == (1, 0)


def test_the_knob_is_on_unless_set_off(monkeypatch):
    monkeypatch.delenv(KNOB, raising=False)
    assert fpg.uses_first_pass_graphs()
    monkeypatch.setenv(KNOB, "0")
    assert not fpg.uses_first_pass_graphs()


def _toy_call(state, layer, forward, hidden, **kwargs):
    """One forward of a single toy layer through the state."""
    with torch.no_grad():
        state.begin_forward(layer, (hidden,), kwargs)
        return state.run(layer, forward, (hidden,), kwargs)


def _biased(layer, hidden, *, position_ids, bias):
    return hidden.float() * 1.5 + bias


def test_an_input_object_fed_again_is_copied_again():
    """The same tensor object, its values changed without a version bump (as a new tensor at a freed one's id and
    address would be), is copied into its slot at each forward. Red when the slot's record of what it holds outlives
    its forward."""
    state, layers, _ = _toy_state()
    fixed = torch.zeros(1, 8, dtype=torch.bfloat16)
    bias = torch.ones(1, 8)
    for step in range(1, 6):
        fixed.data.copy_(torch.full((1, 8), float(step)))
        out = _toy_call(state, layers[0], _biased, fixed, position_ids=torch.arange(8)[None] + step, bias=bias)
        assert torch.equal(out, fixed.float() * 1.5 + bias), step
        del out
    assert state.current["replays"] == 1


def test_an_input_of_another_dtype_is_another_structure():
    """A tensor input's dtype is in the key: a slot of the old dtype would round the new input silently."""
    state, layers, _ = _toy_state()
    hidden = torch.ones(1, 8, dtype=torch.bfloat16)
    for step in range(1, 6):
        bias = torch.full((1, 8), 1 / 3, dtype=torch.float32 if step < 4 else torch.float64)
        out = _toy_call(state, layers[0], _biased, hidden, position_ids=torch.arange(8)[None] + step, bias=bias)
        want = hidden.float() * 1.5 + bias
        assert out.dtype == want.dtype and torch.equal(out, want), step
        del out
    assert [f["replays"] for f in _forwards(state)] == [0, 1, 1, 0]


def test_another_attention_implementation_is_another_structure():
    state, layers, _ = _toy_state()
    hidden = torch.ones(1, 8, dtype=torch.bfloat16)
    for step in range(1, 6):
        if step == 4:
            layers[0].self_attn.config._attn_implementation = "another"
        _toy_call(state, layers[0], _biased, hidden, position_ids=torch.arange(8)[None] + step, bias=torch.ones(1, 8))
    assert [f["replays"] for f in _forwards(state)] == [0, 1, 1, 0]


def test_keyword_inputs_in_another_order_are_another_structure():
    """The inputs are rebuilt by position, so the keywords' order is in the key: two keywords of one description
    swapped in order would otherwise read each other's values."""

    def paired(layer, hidden, *, position_ids, first, second):
        return hidden.float() + first * 2 + second

    state, layers, _ = _toy_state()
    hidden = torch.ones(1, 8, dtype=torch.bfloat16)
    for step in range(1, 6):
        first, second = torch.full((1, 8), float(step)), torch.full((1, 8), 10.0 * step)
        positions = torch.arange(8)[None] + step
        kwargs = {"position_ids": positions, "first": first, "second": second}
        if step >= 4:
            kwargs = {"position_ids": positions, "second": second, "first": first}
        with torch.no_grad():
            state.begin_forward(layers[0], (hidden,), kwargs)
            out = state.run(layers[0], paired, (hidden,), kwargs)
        assert torch.equal(out, hidden.float() + first * 2 + second), step
        del out
    assert [f["replays"] for f in _forwards(state)] == [0, 1, 1, 0] and state.current["captures"] == 1


def test_an_output_lying_in_an_input_slot_is_refused():
    def passthrough(layer, hidden, *, position_ids, window, variant=0):
        return hidden.view_as(hidden)

    state, layers, _ = _toy_state()
    for step in range(1, 4):
        positions = torch.arange(8)[None] + step
        state.begin_forward(layers[0], (torch.zeros(1, 8, dtype=torch.bfloat16),), {"position_ids": positions})
        hidden = torch.randn(1, 8).to(torch.bfloat16)
        out = state.run(layers[0], passthrough, (hidden,), {"position_ids": positions, "window": 2})
        assert torch.equal(out, hidden)
    assert any("input slot" in reason for reason in state.planner.refused.values())


# --- the pieces other modules expose for it ---------------------------------------------------------------------------


def test_a_kernel_that_frees_the_pools_memory_off_warns_and_keeps_the_graphs(monkeypatch, caplog, reference):
    """The head's softcap kernel off: every forward still captures and replays in the knob-off bits, and the warm-up
    warns with the knob that turns it back on. Red if the graphs still hang on the kernel, or the warning is gone."""
    monkeypatch.setattr(fpg, "is_head_softcap_on_kernel", lambda head: False)
    want = reference(3)
    model = _model()
    state = _state(model)
    _same_bits(_train(model, 3), want)
    assert (_forwards(state)[1]["captures"], _forwards(state)[1]["replays"]) == (CALLS, CALLS)
    caplog.set_level("INFO", logger=fpg.__name__)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(fpg, "is_hopper_process", lambda: True)
    monkeypatch.setattr(fpg, "CudaGraphBackend", FakeGraphBackend)
    fpg.warm_first_pass_graphs(tiny_family_model(TINY_MOE_FAMILIES[MINI]).to(torch.bfloat16))
    assert "HALO_INKLING2_LOGIT_SOFTCAP_KERNELS off" in caplog.text
    monkeypatch.setenv("HALO_ATTENTION_RESIDUAL_SHARED_MESSAGE_NORM", "0")
    assert fpg.memory_savers_off(model) == [
        "HALO_INKLING2_LOGIT_SOFTCAP_KERNELS",
        "HALO_ATTENTION_RESIDUAL_SHARED_MESSAGE_NORM",
    ]


def test_the_head_softcap_predicate_reads_the_knob_the_dtype_and_the_module(monkeypatch):
    model = tiny_family_model(TINY_MOE_FAMILIES[MINI]).to(torch.bfloat16)
    monkeypatch.setattr(softcap, "uses_head_copy", lambda m: True)
    assert softcap.is_head_softcap_on_kernel(model)
    model.logit_softcap.register_forward_hook(lambda *a: None)
    assert not softcap.is_head_softcap_on_kernel(model)
    monkeypatch.setattr(softcap, "uses_head_copy", lambda m: False)
    assert not softcap.is_head_softcap_on_kernel(tiny_family_model(TINY_MOE_FAMILIES[MINI]).to(torch.bfloat16))
    monkeypatch.setattr(softcap, "uses_head_copy", lambda m: True)
    assert not softcap.is_head_softcap_on_kernel(tiny_family_model(TINY_MOE_FAMILIES[MINI]))


def test_the_restart_check_and_the_carried_caches():
    restarting = torch.tensor([[0, 1, 2, 0, 1], [3, 4, 5, 6, 7]])
    assert has_restart(restarting) and not has_restart(torch.arange(10).view(2, 5) + 1)
    packed = torch.cat([torch.arange(3), torch.arange(4)])[None]
    taps = crossing_taps(packed, 4)
    view = packed.clone()
    carry_position_caches(packed, view)
    assert crossing_taps(view, 4) is taps
    carry_position_caches(torch.arange(5)[None], view)
    assert crossing_taps(view, 4) is taps


def test_the_warmup_sets_the_state_on_a_single_hopper_process_alone(monkeypatch, caplog):
    model = tiny_family_model(TINY_MOE_FAMILIES[MINI]).to(torch.bfloat16)
    caplog.set_level("INFO", logger=fpg.__name__)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    fpg.warm_first_pass_graphs(model)
    assert fpg.find_first_pass_graphs(model) is None and "no CUDA device" in caplog.text
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(fpg, "is_hopper_process", lambda: False)
    fpg.warm_first_pass_graphs(model)
    assert fpg.find_first_pass_graphs(model) is None and "other than Hopper" in caplog.text
    monkeypatch.setattr(fpg, "is_hopper_process", lambda: True)
    monkeypatch.setattr(fpg, "get_global_world_size", lambda: 2)
    fpg.warm_first_pass_graphs(model)
    assert fpg.find_first_pass_graphs(model) is None and "more than one process" in caplog.text
    monkeypatch.setattr(fpg, "get_global_world_size", lambda: 1)
    monkeypatch.setattr(fpg, "CudaGraphBackend", FakeGraphBackend)
    fpg.warm_first_pass_graphs(model)
    assert isinstance(fpg.find_first_pass_graphs(model), fpg.FirstPassGraphs)
    fpg.warm_first_pass_graphs(nn.Linear(2, 2))


def test_the_recompute_scope_users_are_the_reviewed_ones():
    """Every call site of the recompute scope and its slots under halo/: a new one is reviewed for whether it can run
    in Mini's first pass, where a replay would skip what it stores."""
    found = set()
    for path in sorted((REPO / "halo").rglob("*.py")):
        tree = ast.parse(path.read_text())
        for function in ast.walk(tree):
            if not isinstance(function, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            for node in ast.walk(function):
                if not isinstance(node, ast.Call):
                    continue
                func = node.func
                name = (
                    func.id if isinstance(func, ast.Name) else func.attr if isinstance(func, ast.Attribute) else None
                )
                receiver = (
                    func.value.id if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name) else None
                )
                if name == "active_recompute_scope" or (name == "slot" and receiver == "scope"):
                    found.add((str(path.relative_to(REPO)), function.name, name))
    assert found == REVIEWED_SCOPE_USERS, found ^ REVIEWED_SCOPE_USERS


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
