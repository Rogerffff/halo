#!/usr/bin/env python
"""Inkling-2-Mini's first pass as CUDA graphs, tiny Mini with LoRA under Halo's reentrant checkpointing, bit for bit
with the knob off. On Hopper: every call replayed from the third forward, row structures, two forwards per backward,
accumulation, evaluation, eager-only forwards, a moved parameter, an out-of-memory and an invalidated capture, a long
run of alternating shapes, CUDA draws around every step and a call that draws, with a stale input and blinded
liveness, survey and taps guards as controls that must move the bits. On any other GPU: the warm-up sets no state and
the knob changes nothing."""

import contextlib
import gc
import logging
import os
import re

import torch
from peft import LoraConfig, get_peft_model

from halo.hardware import is_hopper_gpu
from halo.models.attention.inkling2_relative_flex import register_inkling2_relative_flex
from halo.models.families import inkling2_first_pass_graphs as fpg
from halo.models.families.inkling2 import apply_inkling2_patches
from halo.models.gradient_checkpointing import enable_scoped_gradient_checkpointing
from tests.common.harness import gpu_test_main, record_check
from tests.common.inkling2 import TINY_INKLING2_LOOP_TEXT, excite_messages
from tests.common.rank_log import log
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

DEV = "cuda"
KNOB = "HALO_INKLING2_FIRST_PASS_GRAPHS"
MINI = "inkling2_loop_text"
LORA_TARGETS = r".*layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|o_proj)\.linear"
# Two layers, four looped three times, two more.
CALLS = 16
VOCAB = TINY_INKLING2_LOOP_TEXT["vocab_size"]


@contextlib.contextmanager
def _knob(value: str):
    previous = os.environ.get(KNOB)
    os.environ[KNOB] = value
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop(KNOB, None)
        else:
            os.environ[KNOB] = previous


def _model(*, attention: str = "eager", dropout: float = 0.0, full: bool = False, warm: bool = False):
    """Tiny Mini on the GPU with its state, built directly on Hopper, or by the load-time warm-up for ``warm``."""
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_FAMILIES[MINI]).to(device=DEV, dtype=torch.bfloat16)
    excite_messages(model)
    model.config._attn_implementation = attention
    if full:
        model.requires_grad_(True)
    else:
        model = get_peft_model(model, LoraConfig(r=4, lora_alpha=8, lora_dropout=dropout, target_modules=LORA_TARGETS))
    enable_scoped_gradient_checkpointing(model, gradient_checkpointing_kwargs={"use_reentrant": True})
    model.train()
    if warm:
        fpg.warm_first_pass_graphs(model)
        return model, fpg.find_first_pass_graphs(model), None
    backend = fpg.CudaGraphBackend()
    state = fpg.apply_first_pass_graphs(model, backend=backend)
    assert state is not None
    return model, state, backend


def _batch(step: int, *, rows: int = 2, length: int = 37, **extra) -> dict:
    ids = torch.randint(0, VOCAB, (rows, length), generator=torch.Generator().manual_seed(step)).to(DEV)
    return {"input_ids": ids, "use_cache": False, **extra}


def _train(model, steps: int, *, batch=None, micro: int = 1, between=None, draw: bool = False, keep: bool = True):
    """Each step's losses and every gradient: ``micro`` micro-batches, each its forward and backward, then an SGD step
    (the adapters move in place, as AdamWBF16's do). ``draw`` adds, among the losses, a CUDA draw before each step and
    one after the last: the default generator's stream around the forwards. ``keep`` off keeps no step's losses or
    gradients, so the run's device memory is the model's alone."""
    optimizer = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=0.1)
    losses, grads = [], []
    for step in range(steps):
        if between is not None:
            between(step)
        if draw:
            losses.append(torch.randn(16, device=DEV))
        for index in range(micro):
            source = batch(step * micro + index) if batch else _batch(step * micro + index)
            loss = model(**source).logits.float().square().mean() / micro
            loss.backward()
            if keep:
                losses.append(loss.detach())
        if keep:
            grads.append({n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None})
        optimizer.step()
        optimizer.zero_grad()
    if draw:
        losses.append(torch.randn(16, device=DEV))
    torch.cuda.synchronize()
    return losses, grads


def _assert_same_bits(run, reference) -> None:
    (losses, grads), (want_losses, want_grads) = run, reference
    assert all(torch.equal(a, b) for a, b in zip(losses, want_losses, strict=True)), "a loss moved"
    for got, want in zip(grads, want_grads, strict=True):
        assert got and got.keys() == want.keys()
        moved = [n for n in got if not torch.equal(got[n], want[n])]
        assert not moved, moved


def _compare(train, **model_options):
    """``train(model)`` with the knob off, then on: the knob-on result, its state and the off run's."""
    with _knob("0"):
        model, _, _ = _model(**model_options)
        want = train(model)
    with _knob("1"):
        model, state, backend = _model(**model_options)
        got = train(model)
    return got, want, state, backend


def _replays(state) -> list[int]:
    return [forward["replays"] for forward in state.counts()["forwards"]]


# Whether ``_Noisy`` draws, outside every module so no survey reads it.
_NOISE = {"on": True}


class _Noisy(torch.nn.Module):
    """A module no gate knows: its MLP's output plus CUDA noise, while ``_NOISE`` says so."""

    def __init__(self, inner: torch.nn.Module):
        super().__init__()
        self.inner = inner

    def forward(self, *args, **kwargs):
        out = self.inner(*args, **kwargs)
        return out + 1e-2 * torch.randn_like(out) if _NOISE["on"] else out


def _noisy_model(**options):
    model, state, backend = _model(**options)
    for layer in model.base_model.model.model.layers:
        layer.mlp = _Noisy(layer.mlp)
    return model, state, backend


def _private_segments(pools) -> list[dict]:
    """The snapshot's segments in any of ``pools``, once nothing holds a graph or a tensor of them."""
    gc.collect()
    torch.cuda.empty_cache()
    wanted = {tuple(pool) for pool in pools}
    return [segment for segment in torch.cuda.memory_snapshot() if tuple(segment["segment_pool_id"]) in wanted]


def _routes_to(pool) -> bool:
    """Whether the allocator still routes to ``pool``: ending the routing raises when nothing routes to it."""
    try:
        torch._C._cuda_endAllocateToPool(torch.cuda.current_device(), pool)
    except RuntimeError:
        return False
    return True


# The first pass's status line, its counts in order: calls replayed, calls, graphs held.
_WHOLE_REPLAY = re.compile(
    r"first-pass graphs replay a whole forward: (\d+) of (\d+) layer calls replayed, (\d+) graphs"
)


@contextlib.contextmanager
def _whole_replays():
    """The first pass's status lines written inside the block, as (replayed, calls, graphs)."""
    told = []
    handler = logging.Handler()
    handler.emit = lambda record: told.extend(
        tuple(map(int, m.groups())) for m in [_WHOLE_REPLAY.search(record.getMessage())] if m
    )
    logging.getLogger(fpg.__name__).addHandler(handler)
    try:
        yield told
    finally:
        logging.getLogger(fpg.__name__).removeHandler(handler)


@contextlib.contextmanager
def _refusal_warnings():
    """The first pass's refusal lines written inside the block, as (level, message), its warn-once table empty there."""
    warned, kept = [], fpg._warned
    handler = logging.Handler()

    def emit(record: logging.LogRecord) -> None:
        if "first pass refuses a call structure" in record.getMessage():
            warned.append((record.levelname, record.getMessage()))

    handler.emit = emit
    fpg._warned = set()
    logging.getLogger(fpg.__name__).addHandler(handler)
    try:
        yield warned
    finally:
        logging.getLogger(fpg.__name__).removeHandler(handler)
        fpg._warned = kept


def check_steps_replay_every_call_from_the_third_forward(attention: str) -> None:
    """Every call replayed from the third forward, in the knob-off bits; the status line goes out once, at the fourth
    forward's start, with sixteen calls of sixteen replayed and the graphs held, and the run's tally reads six forwards,
    four whole replays, one capture, one eager."""
    with _whole_replays() as told:
        got, want, state, _ = _compare(lambda model: _train(model, 6), attention=attention)
    _assert_same_bits(got, want)
    forwards = state.counts()["forwards"]
    assert forwards[1]["captures"] == CALLS, forwards
    assert all(f["replays"] == CALLS and f["eager"] == 0 and f["eager_live"] == 0 for f in forwards[2:]), forwards
    assert told == [(CALLS, CALLS, len(state.planner.graphs))], told
    tally = state.tally.resolve_with_open_pass()
    # Six forwards: the first eager, the second capturing, four whole replays from the third.
    counts = (tally.passes, tally.whole, tally.captured, tally.eager, tally.refused, tally.first_whole)
    assert counts == (6, 4, 1, 1, 0, 3), counts
    log(f"    {attention}: replays per forward {_replays(state)}")


def check_draws_around_replays_follow_the_knob_off_stream() -> None:
    """Building the backend draws nothing, and CUDA draws before every step and after the last, around captures and
    replays, are the knob-off draws bit for bit: neither the warm-up nor a capture nor a replay moves the default
    generator."""
    generator = torch.cuda.default_generators[torch.cuda.current_device()]
    offset = generator.get_offset()
    fpg.CudaGraphBackend()
    assert generator.get_offset() == offset, "the backend's warm-up drew"
    got, want, state, _ = _compare(lambda model: _train(model, 6, draw=True))
    _assert_same_bits(got, want)
    assert _replays(state)[2:] == [CALLS] * 3, _replays(state)


def check_a_call_that_draws_is_never_captured() -> None:
    """A module the gates do not know (it adds CUDA noise to each layer's MLP output) makes every call draw from the
    first step: each is refused at its first sight and runs eager, in the knob-off bits, draws included, and rank 0
    warns once, at WARNING, that the draw refuses them."""
    _NOISE["on"] = True
    with _knob("0"):
        model, _, _ = _noisy_model()
        want = _train(model, 4, draw=True)
    with _knob("1"), _refusal_warnings() as warned:
        model, state, _ = _noisy_model()
        got = _train(model, 4, draw=True)
    _assert_same_bits(got, want)
    forwards = state.counts()["forwards"]
    assert all(not f["captures"] and not f["replays"] for f in forwards), forwards
    assert state.counts()["refused"] == {fpg._DRAWS: CALLS}, state.counts()["refused"]
    assert len(warned) == 1 and warned[0][0] == "WARNING" and warned[0][1].endswith(f": {fpg._DRAWS}."), warned


def check_a_call_that_starts_drawing_at_its_capture_turns_the_graphs_off() -> None:
    """The noise starts at the second step, the capture's: the first call captures with its draw, its first replay
    draws as the eager call would and the graphs go off; losses, gradients and the draws around every step are the
    knob-off ones, so that replay and the recompute that restores its RNG state draw what the eager run draws."""
    try:
        with _knob("0"):
            model, _, _ = _noisy_model()
            want = _train(model, 5, between=lambda step: _NOISE.update(on=step >= 1), draw=True)
        with _knob("1"):
            model, state, _ = _noisy_model()
            got = _train(model, 5, between=lambda step: _NOISE.update(on=step >= 1), draw=True)
    finally:
        _NOISE["on"] = True
    _assert_same_bits(got, want)
    assert state.disabled and "draws random numbers" in state.disabled, state.disabled
    assert _replays(state) == [0, 1, 0, 0], _replays(state)


def check_a_graph_names_its_pool_only_once_its_capture_ended() -> None:
    """What the backend's undo reads, pinned on this torch: ``pool()`` answers for a capture that ended and raises for
    one CUDA invalidated. After the invalidated one nothing routes to its pool, the default generator draws, and once
    both graphs are gone neither pool keeps a segment, so its use was released once, not twice and not never."""
    backend = fpg.CudaGraphBackend()
    ended_pool, broken_pool = backend.new_pool(), backend.new_pool()
    source = torch.ones(1024, device=DEV)
    ended, outputs, error, end_error = backend.capture(lambda: source * 2, ended_pool)
    assert error is None and end_error is None, (error, end_error)
    assert tuple(ended.pool()) == tuple(ended_pool)

    def reading():
        out = source * 3
        out.sum().item()
        return out

    broken, _, error, end_error = backend.capture(reading, broken_pool)
    assert end_error is not None, "the host read left the capture valid"
    del error, end_error  # their tracebacks hold the capture's tensors
    try:
        broken.pool()
    except RuntimeError:
        pass
    else:
        raise AssertionError("pool() answered for a capture that never ended")
    assert not _routes_to(broken_pool), "the allocator still routes to the invalidated capture's pool"
    torch.randn(4, device=DEV)
    del ended, outputs, broken
    left = _private_segments([ended_pool, broken_pool])
    assert not left, [(s["segment_pool_id"], s["total_size"]) for s in left]


def check_changing_row_structures() -> None:
    """Left-padded rows, a packed row (eager), positions starting past zero and moving each step, three lengths: each
    structure captures at its second sight and replays its own values."""

    def batch(step):
        kind = step // 3
        if kind == 0:
            mask = torch.ones(3, 37, dtype=torch.long, device=DEV)
            mask[1, :5] = 0
            mask[2, :19] = 0
            return _batch(step, rows=3, attention_mask=mask)
        if kind == 1:
            positions = torch.cat([torch.arange(13), torch.arange(24)])[None].to(DEV)
            return _batch(step, rows=1, position_ids=positions)
        if kind == 2:
            positions = torch.stack([torch.arange(37) + 3 + 5 * row + step for row in range(3)]).to(DEV)
            return _batch(step, rows=3, position_ids=positions)
        return _batch(step, rows=2, length=(129, 200, 129)[step % 3])

    got, want, state, _ = _compare(lambda model: _train(model, 12, batch=batch), attention="inkling2_relative_flex")
    _assert_same_bits(got, want)
    forwards = state.counts()["forwards"]
    assert all(f["reason"] == "a row holds more than one document" for f in forwards[3:6]), forwards[3:6]
    assert _replays(state)[7:9] == [CALLS, CALLS], _replays(state)


def check_two_forwards_before_one_backward() -> None:
    """In the knob-off bits; the control, the liveness count blinded, moves a gradient."""

    def train(model):
        grads = []
        for step in range(4):
            first = model(**_batch(step)).logits.float().square().mean()
            second = model(**_batch(100 + step)).logits.float().square().mean()
            (first + 2 * second).backward()
            grads.append({n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None})
            model.zero_grad()
        return [], grads

    got, want, state, _ = _compare(train, attention="inkling2_relative_flex")
    _assert_same_bits(got, want)
    assert sum(f["eager_live"] for f in state.counts()["forwards"]) >= 2
    count = fpg._storage_count
    fpg._storage_count = lambda tensor: 0
    try:
        with _knob("1"):
            model, _, _ = _model(attention="inkling2_relative_flex")
            blind = train(model)
    finally:
        fpg._storage_count = count
    moved = [n for g, w in zip(blind[1], want[1], strict=True) for n in g if not torch.equal(g[n], w[n])]
    assert moved, "the blinded liveness guard left every gradient in place"


def check_gradient_accumulation() -> None:
    got, want, state, _ = _compare(lambda model: _train(model, 4, micro=4))
    _assert_same_bits(got, want)
    assert all(f["replays"] == CALLS and f["eager_live"] == 0 for f in state.counts()["forwards"][2:])


def check_an_evaluation_between_steps() -> None:
    def train(model):
        def evaluate(step):
            if step == 3:
                model.eval()
                with torch.no_grad():
                    model(**_batch(50))
                model.train()

        return _train(model, 6, between=evaluate)

    got, want, state, _ = _compare(train)
    _assert_same_bits(got, want)
    assert _replays(state)[2:] == [CALLS] * 3, _replays(state)


def check_forwards_that_run_eager() -> None:
    """LoRA dropout, full-parameter training and requested router logits (transformers' capture hooks) run every
    forward eager, in the knob-off bits."""
    for options in ({"dropout": 0.05}, {"full": True}):
        got, want, state, _ = _compare(lambda model: _train(model, 3), **options)
        _assert_same_bits(got, want)
        assert all(not f["replays"] and not f["captures"] for f in state.counts()["forwards"]), options

    def with_router_logits(model):
        losses, grads = [], []
        for step in range(3):
            out = model(**_batch(step), output_router_logits=True)
            assert out.router_logits is not None and len(out.router_logits) == CALLS
            loss = out.logits.float().square().mean()
            loss.backward()
            losses.append(loss.detach())
            grads.append({n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None})
            model.zero_grad()
        return losses, grads

    got, want, state, _ = _compare(with_router_logits)
    _assert_same_bits(got, want)
    assert all(not f["replays"] for f in state.counts()["forwards"][1:])


def check_a_capture_out_of_memory_falls_back() -> None:
    """The process capped at what it holds after the first step, so the first capture's pool cannot grow: the capture
    runs out of memory, the process keeps going and every later forward runs eager, in the knob-off bits, CUDA draws
    around the steps included."""
    with _knob("0"):
        model, _, _ = _model()
        want = _train(model, 4, draw=True)
    del model
    torch.cuda.empty_cache()
    total = torch.cuda.get_device_properties(0).total_memory

    def cap(step):
        if step == 1:
            torch.cuda.synchronize()
            torch.cuda.set_per_process_memory_fraction(torch.cuda.memory_reserved() / total)

    try:
        with _knob("1"):
            model, state, _ = _model()
            got = _train(model, 4, between=cap, draw=True)
    finally:
        torch.cuda.set_per_process_memory_fraction(1.0)
    _assert_same_bits(got, want)
    assert state.disabled and "out of memory" in state.disabled, state.disabled
    assert all(not f["replays"] for f in state.counts()["forwards"][1:])


def check_a_planted_stale_input_is_seen() -> None:
    """The control: a replay that skips staging the first call's hidden states reads the capture's and moves the
    bits, so the comparisons above can see a stale input."""
    with _knob("0"):
        model, _, _ = _model()
        want = _train(model, 4)
    with _knob("1"):
        model, state, _ = _model()
        stage = state._stage
        state._stage = (
            lambda graph, leaves: None if graph is next(iter(state.planner.graphs.values())) else stage(graph, leaves)
        )
        got = _train(model, 4)
    assert any(not torch.equal(a, b) for a, b in zip(got[0], want[0], strict=True)), "the planted stale input hid"


def check_a_moved_parameter_drops_the_graphs() -> None:
    """An adapter weight rebound to new storage holding other values after capture, as a restore does: the graphs go
    and are captured again, in the knob-off bits. The control, the survey blinded to the move, keeps replaying reads of
    the old storage, kept alive and unchanged here, so they read the old values: one added to every element of a
    LoRA B that multiplies the adapter's A x, which moves the attention and so the losses."""

    def train(model):
        adapter = next(p for n, p in model.named_parameters() if "lora_B" in n)
        kept = []

        def move(step):
            if step == 3:
                kept.append(adapter.data)
                adapter.data = adapter.data + 1.0

        return _train(model, 6, between=move)

    got, want, state, _ = _compare(train)
    _assert_same_bits(got, want)
    assert state.recaptures == 1 and _replays(state)[3:] == [0, CALLS], _replays(state)
    holds = fpg._Survey.holds
    fpg._Survey.holds = lambda survey, modules: True
    try:
        with _knob("1"):
            model, blind_state, _ = _model()
            blind = train(model)
    finally:
        fpg._Survey.holds = holds
    assert _replays(blind_state)[3:] == [CALLS, CALLS], _replays(blind_state)
    assert any(not torch.equal(a, b) for a, b in zip(blind[0], want[0], strict=True)), "the blinded survey hid"


def check_a_change_at_a_later_layer_keeps_the_replays_before_it() -> None:
    """A LoRA B of the fourth layer rebound to new storage holding other values before the fourth step: that step's
    first three calls, of the layers before it, replay; the fourth layer's first call drops every graph, and it and
    every later call run eager; the next step captures all sixteen again; in the knob-off bits. The control blinds
    that layer's survey alone: its graphs keep replaying reads of the old storage, kept alive and unchanged, and the
    losses move."""

    def train(model):
        adapter = next(p for n, p in model.named_parameters() if ".layers.3." in n and "lora_B" in n)
        kept = []

        def move(step):
            if step == 3:
                kept.append(adapter.data)
                adapter.data = adapter.data + 1.0

        return _train(model, 6, between=move)

    got, want, state, _ = _compare(train)
    _assert_same_bits(got, want)
    forwards = state.counts()["forwards"]
    assert [(f["replays"], f["eager"]) for f in forwards[3:5]] == [(3, CALLS - 3), (CALLS, 0)], forwards
    assert state.recaptures == 1, state.counts()
    holds = fpg._Survey.holds
    try:
        with _knob("1"):
            model, blind_state, _ = _model()
            fourth = model.base_model.model.model.layers[3]
            fpg._Survey.holds = lambda survey, modules: modules[0] is fourth or holds(survey, modules)
            blind = train(model)
    finally:
        fpg._Survey.holds = holds
    assert _replays(blind_state)[3:5] == [CALLS, CALLS], _replays(blind_state)
    assert any(not torch.equal(a, b) for a, b in zip(blind[0], want[0], strict=True)), "the blinded layer hid"


def _shifting_documents(step: int) -> dict:
    """One row of two documents whose boundary moves each step: one call structure, other convolution taps."""
    positions = torch.cat([torch.arange(10 + step), torch.arange(27 - step)])[None].to(DEV)
    return _batch(step, rows=1, position_ids=positions)


def check_packed_rows_need_the_taps_guard() -> None:
    """Packed rows whose document boundary moves run eager, in the knob-off bits. The control reports no crossing
    taps (it still reads them, so the capture finds them cached): the graphs replay the first boundary's taps and
    move the bits."""
    got, want, state, _ = _compare(
        lambda model: _train(model, 5, batch=_shifting_documents), attention="inkling2_relative_flex"
    )
    _assert_same_bits(got, want)
    assert all(f["reason"] == "a row holds more than one document" for f in state.counts()["forwards"])
    taps = fpg.crossing_taps
    fpg.crossing_taps = lambda positions, size: (taps(positions, size), [])[1]
    try:
        with _knob("1"):
            model, state, _ = _model(attention="inkling2_relative_flex")
            blind = _train(model, 5, batch=_shifting_documents)
    finally:
        fpg.crossing_taps = taps
    assert _replays(state)[2:] == [CALLS, CALLS], _replays(state)
    assert any(not torch.equal(a, b) for a, b in zip(blind[0], want[0], strict=True)), "the blinded taps guard hid"


def check_an_invalidated_capture_falls_back() -> None:
    """A host read inside the first capture (CUDA invalidates it, and torch's capture_end raises before it restores
    the generator and the allocator): the process keeps going with graphs off, every later forward eager, in the
    knob-off bits, CUDA draws around the steps included, so the generator left capture mode where it was; nothing
    routes to the capture's pool any more, and once the model is gone the pool keeps no segment."""
    with _knob("0"):
        model, _, _ = _model()
        want = _train(model, 4, draw=True)
    with _knob("1"):
        model, state, backend = _model()
        capture = backend.capture
        pools = []

        def reading(body, pool):
            def body_with_a_read():
                outputs = body()
                torch.ones(1, device=DEV).item()
                return outputs

            pools.append(pool)
            return capture(body_with_a_read, pool)

        backend.capture = reading
        got = _train(model, 4, draw=True)
    _assert_same_bits(got, want)
    assert state.disabled is not None, state.counts()
    log(f"    graphs off: {state.disabled}")
    assert all(not f["replays"] for f in state.counts()["forwards"][2:])
    assert pools and not any(_routes_to(pool) for pool in pools), "the allocator still routes to the capture's pool"
    del model, state, backend, got
    left = _private_segments(pools)
    assert not left, [(s["segment_pool_id"], s["total_size"]) for s in left]


def check_a_capture_the_allocator_will_not_begin_is_undone() -> None:
    """A capture into a pool whose every graph is gone, which the allocator refuses at ``capture_begin``: the backend
    returns no graph and the refusal, nothing routes to the pool, a CUDA draw outside any capture works (the generator
    left capture mode), and once released the pool keeps no segment."""
    backend = fpg.CudaGraphBackend()
    pool = backend.new_pool()
    first, kept, error, end_error = backend.capture(lambda: torch.ones(4, device="cuda") * 2, pool)
    assert first is not None and error is None and end_error is None, (error, end_error)
    # The graph and its output gone, the pool is held by none and holds nothing live.
    del first, kept
    gc.collect()
    graph, outputs, error, end_error = backend.capture(lambda: torch.ones(4, device="cuda") * 3, pool)
    assert graph is None and outputs is None and error is None, (graph, error)
    assert end_error is not None and "use_count" in str(end_error), end_error
    torch.randn(1, device="cuda")
    assert not _routes_to(pool)
    assert not _private_segments([pool])


def check_off_hopper_nothing_changes() -> None:
    """Off Hopper the warm-up sets no state, and the knob on gives the knob-off bits."""
    with _knob("1"):
        model, state, _ = _model(warm=True)
        assert state is None
        got = _train(model, 3)
    with _knob("0"):
        model, _, _ = _model(warm=True)
        want = _train(model, 3)
    _assert_same_bits(got, want)


def check_alternating_shapes_hold_one_shapes_pools_and_stop() -> None:
    """Two shapes alternating every step, no step's tensors kept past it: at every step's start the state holds the
    pool of one shape at most and none retired (the change freed the last shape's there, nothing in it living). From
    the third step each step captures its shape again, and each change with a pool counts one recapture, until the
    change that would spend the budget turns the graphs off for the run, at the eleventh step with a budget of 8; every
    later step runs eager, and no pool of the state keeps a segment, all in the knob-off bits."""
    lengths, steps = (61, 97), 16
    held, pools = [], set()

    def watch(step):
        held.append((step, len(state.pools), len(state.retired)))
        pools.update(tuple(pool.handle) for pool in state.pools)

    def batch(step):
        return _batch(step, length=lengths[step % 2])

    with _knob("0"):
        model, _, _ = _model()
        want = _train(model, steps, batch=batch)
    with _knob("1"):
        model, state, _ = _model()
        got = _train(model, steps, batch=batch, between=watch)
    _assert_same_bits(got, want)
    assert all(live <= 1 and not retired for _, live, retired in held), held
    budget = fpg.RECAPTURE_BUDGET
    forwards = state.counts()["forwards"]
    # Steps 1 and 2 are each shape's first sight; steps 3 to budget + 2 capture (their changes count budget - 1 times,
    # from step 4); the change at step budget + 3 stops the graphs.
    capturing = [0, 0] + [CALLS] * budget + [0] * (steps - budget - 3)
    assert [f["captures"] for f in forwards] == capturing and _replays(state) == capturing, forwards
    assert "shape changed" in (state.disabled or "") and state.counts()["recaptures"] == budget - 1, state.counts()
    assert pools and not _private_segments(pools), pools


@gpu_test_main(exact_world_size=1, prefix="inkling2_first_pass_graphs", partial_state=False)
def run(ctx) -> dict:
    apply_inkling2_patches()
    register_inkling2_relative_flex()
    checks: dict[str, bool] = {}
    if not is_hopper_gpu():
        log("  the graphs run on Hopper alone: off Hopper only the knob's no-op is checked")
        record_check(checks, "off_hopper", check_off_hopper_nothing_changes)
        return {"checks": checks}
    for attention in ("eager", "inkling2_relative_flex"):
        record_check(
            checks, f"steps[{attention}]", lambda: check_steps_replay_every_call_from_the_third_forward(attention)
        )
    record_check(checks, "draws_around_replays", check_draws_around_replays_follow_the_knob_off_stream)
    record_check(checks, "drawing_call", check_a_call_that_draws_is_never_captured)
    record_check(checks, "drawing_from_capture", check_a_call_that_starts_drawing_at_its_capture_turns_the_graphs_off)
    record_check(checks, "graph_pool_flag", check_a_graph_names_its_pool_only_once_its_capture_ended)
    record_check(checks, "row_structures", check_changing_row_structures)
    record_check(checks, "two_forwards", check_two_forwards_before_one_backward)
    record_check(checks, "gradient_accumulation", check_gradient_accumulation)
    record_check(checks, "evaluation_between_steps", check_an_evaluation_between_steps)
    record_check(checks, "eager_forwards", check_forwards_that_run_eager)
    record_check(checks, "capture_out_of_memory", check_a_capture_out_of_memory_falls_back)
    record_check(checks, "planted_stale_input", check_a_planted_stale_input_is_seen)
    record_check(checks, "moved_parameter", check_a_moved_parameter_drops_the_graphs)
    record_check(checks, "later_layer_change", check_a_change_at_a_later_layer_keeps_the_replays_before_it)
    record_check(checks, "taps_guard", check_packed_rows_need_the_taps_guard)
    record_check(checks, "invalidated_capture", check_an_invalidated_capture_falls_back)
    record_check(checks, "refused_begin", check_a_capture_the_allocator_will_not_begin_is_undone)
    record_check(checks, "alternating_shapes", check_alternating_shapes_hold_one_shapes_pools_and_stop)
    return {"checks": checks}


if __name__ == "__main__":
    run()
