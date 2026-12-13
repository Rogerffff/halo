#!/usr/bin/env python
"""Inkling-2-Mini's recompute as CUDA graphs, tiny Mini with LoRA under Halo's reentrant checkpointing, bit for bit
with the knob off. On Hopper: every recompute replayed from the second step under the eager attention, the
relative-attention kernel and FlexAttention, the padding moving each step, the kernels reading the first pass's masks
staged and refilled; no capture leaves a byte in the pool; a capture out of memory, a call that draws, and a memory
check that fails each fall back in the knob-off bits; a rebound adapter tensor drops the plans; a plan captured at
the start of a forward under a hook, a merged adapter, LoRA dropout or another numeric setting than its key's goes
before any replay; the pool goes with the model. On any other GPU: the knob changes nothing."""

import contextlib
import gc
import logging
import os
import re

import torch
from peft import LoraConfig, get_peft_model
from peft.tuners.lora import LoraLayer

from halo.hardware import is_hopper_gpu
from halo.models.attention.inkling2_relative_flex import register_inkling2_relative_flex
from halo.models.families import inkling2_first_pass_graphs as fpg
from halo.models.families import inkling2_recompute_graphs as rcg
from halo.models.families.inkling2 import apply_inkling2_patches
from halo.models.gradient_checkpointing import enable_scoped_gradient_checkpointing
from tests.common.harness import gpu_test_main, record_check
from tests.common.inkling2 import TINY_INKLING2_LOOP_TEXT, excite_messages
from tests.common.rank_log import log
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

DEV = "cuda"
KNOB = "HALO_INKLING2_RECOMPUTE_GRAPHS"
ATTENTION_KERNEL = "HALO_INKLING2_ATTENTION_KERNEL"
MINI = "inkling2_loop_text"
LORA_TARGETS = r".*layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|o_proj)\.linear"
# Two layers, four looped three times, two more.
CALLS = 16
VOCAB = TINY_INKLING2_LOOP_TEXT["vocab_size"]


@contextlib.contextmanager
def _knob(value: str, name: str = KNOB):
    previous = os.environ.get(name)
    os.environ[name] = value
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = previous


class _Resident(rcg.DeviceMemory):
    """The device with a whole device's worth more allocated in its default pool than it holds: every reading of the
    allocated bytes is the real one plus the device's total, so the memory check in the first forward that captures
    finds no room. It tests the wiring of a check that fails; its terms are the CPU tests'."""

    def allocated(self) -> int:
        return super().allocated() + torch.cuda.get_device_properties(0).total_memory


def _model(*, attention: str = "eager", memory=None, dropout: float = 0.0):
    """Tiny Mini on the GPU with both states."""
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_FAMILIES[MINI]).to(device=DEV, dtype=torch.bfloat16)
    excite_messages(model)
    model.config._attn_implementation = attention
    model = get_peft_model(model, LoraConfig(r=4, lora_alpha=8, lora_dropout=dropout, target_modules=LORA_TARGETS))
    enable_scoped_gradient_checkpointing(model, gradient_checkpointing_kwargs={"use_reentrant": True})
    model.train()
    backend = fpg.CudaGraphBackend()
    fpg.apply_first_pass_graphs(model, backend=backend)
    state = rcg.apply_recompute_graphs(model, backend=backend, memory=memory)
    rcg._warm_device_thread(backend.stream)
    return model, state


def _batch(step: int, *, rows: int = 2, length: int = 37, padded: bool = False) -> dict:
    """``padded``: the last row's last one to four tokens padding, as many as moves each step, so a step's block masks
    differ from the last one's."""
    ids = torch.randint(0, VOCAB, (rows, length), generator=torch.Generator().manual_seed(step)).to(DEV)
    if not padded:
        return {"input_ids": ids, "use_cache": False}
    mask = torch.ones(rows, length, dtype=torch.long, device=DEV)
    mask[-1, length - 1 - step % 4 :] = 0
    return {"input_ids": ids, "attention_mask": mask, "use_cache": False}


def _train(model, steps: int, *, between=None, draw: bool = False, padded: bool = False, length=None, batch=None):
    """Each step's loss and every gradient, an SGD step between. ``draw`` adds a CUDA draw before each step;
    ``length(step)``, each step's row length; ``batch(step)``, each step's rows whole."""
    optimizer = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=0.1)
    losses, grads = [], []
    for step in range(steps):
        if between is not None:
            between(step)
        if draw:
            losses.append(torch.randn(16, device=DEV))
        if batch is not None:
            rows = batch(step)
        elif length is not None:
            rows = _batch(step, padded=padded, length=length(step))
        else:
            rows = _batch(step, padded=padded)
        loss = model(**rows).logits.float().square().mean()
        loss.backward()
        losses.append(loss.detach())
        grads.append({n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None})
        optimizer.step()
        optimizer.zero_grad()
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
        model, _ = _model(**model_options)
        want = train(model)
    with _knob("1"):
        model, state = _model(**model_options)
        got = train(model)
    return got, want, state


def _replays(state) -> list[int]:
    return [forward["replays"] for forward in state.counts()["forwards"]]


def _every_forward(state) -> list[dict]:
    """Each forward's counts, the latest one included."""
    return [*state.counts()["forwards"], state.current]


def _pool(memory, handle) -> tuple[int, int]:
    return memory.pools().get(tuple(handle), (0, 0))


# The recompute's status line, its counts in order: recomputes replayed, recomputes, plans held.
_WHOLE_REPLAY = re.compile(
    r"recompute graphs replay a whole backward: (\d+) of (\d+) layer recomputes replayed, (\d+) plans"
)


@contextlib.contextmanager
def _whole_replays():
    """The recompute's status lines written inside the block, as (replayed, recomputes, plans)."""
    told = []
    handler = logging.Handler()
    handler.emit = lambda record: told.extend(
        tuple(map(int, m.groups())) for m in [_WHOLE_REPLAY.search(record.getMessage())] if m
    )
    logging.getLogger(rcg.__name__).addHandler(handler)
    try:
        yield told
    finally:
        logging.getLogger(rcg.__name__).removeHandler(handler)


@contextlib.contextmanager
def _refusal_warnings():
    """The recompute's refusal lines written inside the block, as (level, message), its warn-once table empty there."""
    warned, kept = [], rcg._warned
    handler = logging.Handler()

    def emit(record: logging.LogRecord) -> None:
        if "recompute refuses a call structure" in record.getMessage():
            warned.append((record.levelname, record.getMessage()))

    handler.emit = emit
    rcg._warned = set()
    logging.getLogger(rcg.__name__).addHandler(handler)
    try:
        yield warned
    finally:
        logging.getLogger(rcg.__name__).removeHandler(handler)
        rcg._warned = kept


def check_steps_replay_every_recompute(attention: str, kernel: str) -> None:
    """Every recompute replayed from the second step, in the knob-off bits, the padding moving each step, the status
    line told once with sixteen of sixteen replayed and the plans held, and the run's tally five backwards, three whole
    replays, one capture, one eager. Under the flex attention F reads the first pass's block masks staged and
    refilled, the relative-attention kernel's (its knob on) or FlexAttention's, and builds none of its own: one it
    built would stay in the pool and turn the graphs off. The captures leave no byte in the pool."""
    with _knob(kernel, ATTENTION_KERNEL), _whole_replays() as told:
        got, want, state = _compare(lambda model: _train(model, 5, padded=True), attention=attention)
    _assert_same_bits(got, want)
    assert state.disabled is None, state.disabled
    assert _replays(state)[1:] == [CALLS] * (len(_replays(state)) - 1), _replays(state)
    # Once, at the fourth forward's start: the third backward is the first whose plans were all captured before it.
    assert told == [(CALLS, CALLS, len(state.plans))], told
    tally = state.tally.resolve_with_open_pass()
    # Five backwards: the first eager, the second replaying plans its forward's start captured, three whole replays.
    counts = (tally.passes, tally.whole, tally.captured, tally.eager, tally.refused, tally.first_whole)
    assert counts == (5, 3, 1, 1, 0, 3), counts
    if attention == "inkling2_relative_flex":
        keys = [key for plan in state.plans.values() for key in plan.mask_keys]
        assert keys and all(plan.mask_keys for plan in state.plans.values()) and state.statics.masks
        assert all((key[0] == "relative_attention") == (kernel == "1") for key in keys), keys
    reserved, allocated = _pool(state.memory, state.pool)
    assert allocated == 0 and reserved > 0, (reserved, allocated)


def check_a_capture_out_of_memory_falls_back() -> None:
    """The process capped at what it holds after the first step: the recompute's first capture runs out of memory,
    its graphs turn off, and the run keeps the knob-off bits."""
    with _knob("0"):
        model, _ = _model()
        want = _train(model, 4)
    del model
    torch.cuda.empty_cache()
    total = torch.cuda.get_device_properties(0).total_memory

    def cap(step):
        if step == 1:
            torch.cuda.synchronize()
            torch.cuda.set_per_process_memory_fraction(torch.cuda.memory_reserved() / total)

    try:
        with _knob("1"):
            model, state = _model()
            got = _train(model, 4, between=cap)
    finally:
        torch.cuda.set_per_process_memory_fraction(1.0)
    _assert_same_bits(got, want)
    assert state.disabled and "out of memory" in state.disabled, state.disabled


class _Noisy(torch.nn.Module):
    def __init__(self, inner: torch.nn.Module):
        super().__init__()
        self.inner = inner

    def forward(self, *args, **kwargs):
        out = self.inner(*args, **kwargs)
        return out + 1e-2 * torch.randn_like(out)


def check_a_recompute_that_draws_is_never_captured() -> None:
    """Each MLP draws on the GPU: every structure refused at its first recompute, the bits and the draws the knob-off
    run's, and rank 0 warns once, at WARNING, that the draw refuses them."""

    def train(model):
        for layer in model.base_model.model.model.layers:
            layer.mlp = _Noisy(layer.mlp)
        torch.manual_seed(1)
        return _train(model, 3, draw=True)

    with _refusal_warnings() as warned:
        got, want, state = _compare(train)
    _assert_same_bits(got, want)
    assert state.refused and not state.plans and all(reason == rcg._DRAWS for reason in state.refused.values())
    assert warned == [("WARNING", f"Inkling-2-Mini's recompute refuses a call structure: {rcg._DRAWS}.")], warned


def check_the_memory_check_turns_both_tiers_off_where_the_step_cannot_fit() -> None:
    """A default pool already holding a device's worth: the check in the first forward that captures turns both tiers
    off before its head, and the bits stay the knob-off run's."""
    got, want, state = _compare(lambda model: _train(model, 4), memory=_Resident())
    _assert_same_bits(got, want)
    assert state.disabled and "of the device's" in state.disabled, state.disabled
    assert state.first_pass.disabled == state.disabled


def check_a_rebound_adapter_tensor_drops_the_plans() -> None:
    """At the fourth step an adapter weight is rebound to a copy and its old storage filled with NaN: the first pass's
    survey sees it, the plans go with its graphs and capture again, and the bits stay the knob-off run's. A plan that
    replayed the old address would read the NaN."""
    stale = []

    def train(model):
        weight = next(p for n, p in model.named_parameters() if "lora_A" in n)

        def rebind(step):
            if step == 3:
                stale.append(weight.data)
                weight.data = weight.data.clone()
                stale[-1].fill_(float("nan"))

        return _train(model, 6, between=rebind)

    got, want, state = _compare(train)
    _assert_same_bits(got, want)
    assert state.recaptures >= 1 and state.disabled is None and _replays(state)[-1] == CALLS, state.counts()


def _fourth_layer(model):
    return model.base_model.model.model.layers[3]


def _gated_at_the_fifth_step(put_on, take_off):
    """``train(model)`` for :func:`_compare`: rows of 37 tokens for three steps, then 53, a first sight whose records
    the fifth step's start captures; ``put_on(model)`` before the fifth step, ``take_off(model, held)`` before the
    sixth, seven steps."""

    def train(model):
        held = []

        def between(step):
            if step == 4:
                held.append(put_on(model))
            if step == 5:
                take_off(model, held.pop())

        return _train(model, 7, between=between, length=lambda step: 37 if step < 3 else 53)

    return train


def _assert_the_gated_starts_plans_went(state) -> None:
    """The fifth step's start captured the fourth step's records and its refusal dropped them before any replay; the
    sixth step recorded again and the seventh captured and replayed."""
    forwards = _every_forward(state)
    assert [f["captures"] for f in forwards] == [0, CALLS, 0, 0, CALLS, 0, CALLS], forwards
    assert [f["replays"] for f in forwards] == [0, CALLS, CALLS, 0, 0, 0, CALLS], forwards
    assert forwards[4]["reason"] is not None and state.recaptures == 2 and state.disabled is None, state.counts()


def check_plans_captured_under_a_hook_go_with_it() -> None:
    """A forward hook doubling the fourth layer's MLP output, on for the fifth step alone, whose start captures the
    fourth step's records: in the knob-off bits at every step. Without the drop the sixth and seventh steps replay
    graphs that double it, which the knob-off recompute no longer does."""
    got, want, state = _compare(
        _gated_at_the_fifth_step(
            lambda model: _fourth_layer(model).mlp.register_forward_hook(lambda module, args, out: out * 2),
            lambda model, handle: handle.remove(),
        )
    )
    _assert_same_bits(got, want)
    _assert_the_gated_starts_plans_went(state)


def check_plans_captured_under_a_merged_adapter_go_with_it() -> None:
    """One LoRA projection of the fourth layer merged for the fifth step alone, whose start captures the fourth step's
    records: in the knob-off bits at every step. Without the drop the sixth and seventh steps replay graphs that run
    the base projection alone, without the adapter the unmerge restored."""

    def lora(model):
        return next(module for module in _fourth_layer(model).modules() if isinstance(module, LoraLayer))

    got, want, state = _compare(
        _gated_at_the_fifth_step(lambda model: lora(model).merge(), lambda model, held: lora(model).unmerge())
    )
    _assert_same_bits(got, want)
    _assert_the_gated_starts_plans_went(state)


def check_lora_dropout_from_the_first_step_runs_eager() -> None:
    """LoRA dropout of 0.05 from the first step, six steps: the first pass refuses every forward, so the recompute
    qualifies none, records nothing and captures nothing; in the knob-off bits, the dropout masks included."""
    got, want, state = _compare(lambda model: _train(model, 6), dropout=0.05)
    _assert_same_bits(got, want)
    assert all(not f["captures"] and not f["replays"] for f in _every_forward(state)), _every_forward(state)
    assert not state.plans and not state.records and state.recaptures == 0, state.counts()


def check_plans_captured_under_a_raised_lora_dropout_go_with_it() -> None:
    """LoRA dropout built at 0.05 and held at 0 (no draw), raised for the fifth step alone, whose start captures the
    fourth step's records with the draws in them: in the knob-off bits at every step, the fifth step's masks
    included (a capture's draws take the graph's own offsets, not the generator's). Without the drop the sixth step
    replays graphs that apply a dropout mask the knob-off recompute, at 0, does not."""

    def dropouts(model):
        return [module for module in model.modules() if isinstance(module, torch.nn.Dropout)]

    def set_p(model, p):
        for module in dropouts(model):
            module.p = p

    def train(model):
        set_p(model, 0.0)
        return _gated_at_the_fifth_step(lambda model: set_p(model, 0.05), lambda model, held: set_p(model, 0.0))(model)

    got, want, state = _compare(train, dropout=0.05)
    _assert_same_bits(got, want)
    _assert_the_gated_starts_plans_went(state)


def check_plans_captured_under_another_setting_go() -> None:
    """The fp32 matmul precision at "medium" for the second step alone (the layers run fp32 matmuls), whose start
    captures the first step's records, keyed under "highest": those plans go, and so do the third step's, captured
    under "highest" from the second step's records; the fourth step captures and replays. In the knob-off bits at
    every step. Without the check the third step replays graphs captured at "medium" under its "highest" keys."""
    previous = torch.get_float32_matmul_precision()

    def train(model):
        def between(step):
            torch.set_float32_matmul_precision("medium" if step == 1 else previous)

        return _train(model, 5, between=between)

    try:
        got, want, state = _compare(train)
    finally:
        torch.set_float32_matmul_precision(previous)
    _assert_same_bits(got, want)
    forwards = _every_forward(state)
    assert [f["captures"] for f in forwards] == [0, CALLS, CALLS, CALLS, 0], forwards
    assert [f["replays"] for f in forwards] == [0, 0, 0, CALLS, CALLS], forwards
    assert state.recaptures == 2 and state.disabled is None, state.counts()


def check_a_gradient_hook_on_a_parameter_runs_eager() -> None:
    """A hook doubling a LoRA weight's gradient on the fourth layer from the first step: that layer's survey finds it,
    so from its first call on both tiers run upstream's path, while the three calls before it capture and replay; in
    the knob-off bits. Without the gate the recompute's capture runs the hook inside its backward graph and the
    accumulation runs it again, so the weight's gradient comes out doubled twice."""

    def train(model):
        weight = next(p for n, p in model.named_parameters() if ".layers.3." in n and "lora_A" in n)
        weight.register_hook(lambda grad: grad * 2)
        return _train(model, 4)

    got, want, state = _compare(train)
    _assert_same_bits(got, want)
    forwards = _every_forward(state)
    assert [f["captures"] for f in forwards] == [0, 3, 0, 0], forwards
    assert [f["replays"] for f in forwards] == [0, 3, 3, 3], forwards


def check_a_gate_at_a_later_layer_keeps_the_recompute_replays_before_it() -> None:
    """A forward hook doubling the fourth layer's MLP output from the fourth step: the first pass finds it at that
    layer's first call, so the recompute's first three calls keep replaying and every later one runs upstream's
    recompute, in the knob-off bits. The control lets the recompute ignore the first pass's verdict past the first
    layer: it replays the hooked layer's recompute without the doubling the first pass ran, and the gradients move."""

    def train(model):
        def hook(step):
            if step == 3:
                _fourth_layer(model).mlp.register_forward_hook(lambda module, args, out: out * 2)

        return _train(model, 6, between=hook)

    got, want, state = _compare(train)
    _assert_same_bits(got, want)
    assert [f["replays"] for f in _every_forward(state)] == [0, CALLS, CALLS, 3, 3, 3], _every_forward(state)
    follow = rcg.RecomputeGraphs.follow_first_pass

    def first_layer_only(self):
        # The forward's verdict taken as judged at its first layer, so the plans its start captured count as checked
        # there: blanking the whole follow would leave them unchecked, and every other start would drop them.
        self._refusal_followed = True
        follow(self)

    rcg.RecomputeGraphs.follow_first_pass = first_layer_only
    try:
        with _knob("1"):
            model, blind_state = _model()
            blind = train(model)
    finally:
        rcg.RecomputeGraphs.follow_first_pass = follow
    assert [f["replays"] for f in _every_forward(blind_state)][3:] == [CALLS] * 3, _every_forward(blind_state)
    moved = [n for g, w in zip(blind[1], want[1], strict=True) for n in g if not torch.equal(g[n], w[n])]
    assert moved, "the recompute blind past the first layer left every gradient in place"


def _packed_fifth_step(step: int) -> dict:
    """One row of 37 tokens for three steps, then 53 (a first sight, whose records wait), the fifth step's packing two
    documents, its position ids given. The first pass's survey moves once at the second step (the first forward marks
    the value norms), so a plan kept only until then would be dropped by it, whatever the check under test did."""
    length = 37 if step < 3 else 53
    ids = torch.randint(0, VOCAB, (1, length), generator=torch.Generator().manual_seed(step)).to(DEV)
    split = torch.cat([torch.arange(5), torch.arange(length - 5)]) if step == 4 else torch.arange(length)
    return {"input_ids": ids, "position_ids": split[None].to(DEV), "use_cache": False}


def check_a_packed_forward_keeps_the_plans_its_start_captured() -> None:
    """The fifth step packs two documents: its start captures the fourth step's records, its position ids refuse it,
    and the walk of the modules then finds nothing, so the plans stay and the sixth and seventh steps replay them, in
    the knob-off bits. The one path on which a refused forward keeps what its start captured, on real graphs."""
    got, want, state = _compare(lambda model: _train(model, 7, batch=_packed_fifth_step))
    _assert_same_bits(got, want)
    forwards = _every_forward(state)
    assert forwards[4]["reason"] == "a row holds more than one document", forwards[4]
    assert [f["captures"] for f in forwards] == [0, CALLS, 0, 0, CALLS, 0, 0], forwards
    assert [f["replays"] for f in forwards] == [0, CALLS, CALLS, 0, 0, CALLS, CALLS], forwards
    assert state.recaptures == 1, state.counts()


def check_a_packed_forward_under_a_gate_drops_the_plans_its_start_captured() -> None:
    """As above, with a hook doubling the fourth layer's MLP output for the packed step alone: the walk finds it, the
    plans go before any replay, the sixth step records again and the seventh captures and replays, in the knob-off
    bits. The control keeps every packed step's captures without the walk: the sixth step replays graphs that double
    that output, and the bits move."""

    def train(model):
        held = []

        def between(step):
            if step == 4:
                held.append(_fourth_layer(model).mlp.register_forward_hook(lambda module, args, out: out * 2))
            if step == 5:
                held.pop().remove()

        return _train(model, 7, batch=_packed_fifth_step, between=between)

    got, want, state = _compare(train)
    _assert_same_bits(got, want)
    forwards = _every_forward(state)
    assert [f["captures"] for f in forwards] == [0, CALLS, 0, 0, CALLS, 0, CALLS], forwards
    assert [f["replays"] for f in forwards] == [0, CALLS, CALLS, 0, 0, 0, CALLS], forwards
    assert state.recaptures == 2, state.counts()
    stand = fpg.FirstPassGraphs.modules_stand
    fpg.FirstPassGraphs.modules_stand = lambda self: True
    try:
        with _knob("1"):
            model, blind_state = _model()
            blind = train(model)
    finally:
        fpg.FirstPassGraphs.modules_stand = stand
    assert [f["replays"] for f in _every_forward(blind_state)][5] == CALLS, _every_forward(blind_state)
    moved = any(not torch.equal(a, b) for a, b in zip(blind[0], want[0], strict=True))
    assert moved, "the packed step kept its captures under the hook, and the bits did not move"


def check_the_pool_goes_with_the_model() -> None:
    """Deleting the model frees its state, its pool and its graphs: the pool's segments go back to the device."""
    with _knob("1"):
        model, state = _model()
        _train(model, 3)
        handle, memory = state.pool, state.memory
        assert _pool(memory, handle)[0] > 0
        del model, state
    gc.collect()
    torch.cuda.empty_cache()
    assert _pool(memory, handle) == (0, 0)


def check_off_hopper_nothing_changes() -> None:
    """Off Hopper the knob on gives the knob-off bits."""
    with _knob("1"):
        model, _ = _model()
        got = _train(model, 3)
    with _knob("0"):
        model, _ = _model()
        want = _train(model, 3)
    _assert_same_bits(got, want)


@gpu_test_main(exact_world_size=1, prefix="inkling2_recompute_graphs", partial_state=False)
def run(ctx) -> dict:
    apply_inkling2_patches()
    register_inkling2_relative_flex()
    checks: dict[str, bool] = {}
    if not is_hopper_gpu():
        log("  the graphs run on Hopper alone: off Hopper only the knob's no-op is checked")
        record_check(checks, "off_hopper", check_off_hopper_nothing_changes)
        return {"checks": checks}
    for attention, kernel, name in (
        ("eager", "1", "eager"),
        ("inkling2_relative_flex", "1", "flex,kernel"),
        ("inkling2_relative_flex", "0", "flex,flexattention"),
    ):
        record_check(checks, f"steps[{name}]", lambda a=attention, k=kernel: check_steps_replay_every_recompute(a, k))
    record_check(checks, "capture_out_of_memory", check_a_capture_out_of_memory_falls_back)
    record_check(checks, "drawing_recompute", check_a_recompute_that_draws_is_never_captured)
    record_check(checks, "memory_check", check_the_memory_check_turns_both_tiers_off_where_the_step_cannot_fit)
    record_check(checks, "rebound_tensor", check_a_rebound_adapter_tensor_drops_the_plans)
    record_check(checks, "hook_at_capture", check_plans_captured_under_a_hook_go_with_it)
    record_check(checks, "merged_at_capture", check_plans_captured_under_a_merged_adapter_go_with_it)
    record_check(checks, "dropout_from_the_start", check_lora_dropout_from_the_first_step_runs_eager)
    record_check(checks, "dropout_at_capture", check_plans_captured_under_a_raised_lora_dropout_go_with_it)
    record_check(checks, "setting_at_capture", check_plans_captured_under_another_setting_go)
    record_check(checks, "gradient_hook", check_a_gradient_hook_on_a_parameter_runs_eager)
    record_check(checks, "later_layer_gate", check_a_gate_at_a_later_layer_keeps_the_recompute_replays_before_it)
    record_check(checks, "packed_keeps", check_a_packed_forward_keeps_the_plans_its_start_captured)
    record_check(checks, "packed_gate_drops", check_a_packed_forward_under_a_gate_drops_the_plans_its_start_captured)
    record_check(checks, "pool_lifetime", check_the_pool_goes_with_the_model)
    return {"checks": checks}


if __name__ == "__main__":
    run()
