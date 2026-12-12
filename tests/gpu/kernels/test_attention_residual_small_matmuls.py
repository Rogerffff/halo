#!/usr/bin/env python
"""Halo's ordered matmul, the attention residual's matmuls of a small inner dimension, on Hopper (``--part checks``,
the default): operands built as Inkling-2-Mini's call sites build them at the scored points, in those layouts and in
the ones the host copies first, give the torch form's bits, shape and strides, the inputs untouched and no call site's
operand copied; fp32's special values reach every product and every add elementwise; a multiply and an add round
apart, never as one FMA; after the warm-up no call compiles; a call allocates what cuBLAS's does; and the tiny
Inkling-2-Mini model at the switch's default gives the bits of the model with the torch form in the kernel's place,
its sources read in place or stacked, and moves off the step at 0 only as reordered fp32 sums do. ``--part
timing``: each call kind's time on the kernel beside cuBLAS's at 1024x1's and 4096x5's shapes, and a step's sum by
Mini's roster."""

import argparse
import collections
import contextlib
import itertools
import os
import statistics
import sys
from unittest import mock

import torch

from halo.hardware import is_hopper_gpu
from halo.kernels import block_attention_residual as kernels
from halo.kernels.block_attention_residual import ordered_matmul, warm_ordered_matmul
from halo.models.families import inkling2_block_residual as residual_family
from halo.models.families.inkling2 import apply_inkling2_patches
from tests.common.harness import gpu_test_main, record_check
from tests.common.rank_log import log
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model
from tests.cpu.models.block_attention_residual_reference import torch_ordered_matmul
from tests.cpu.models.inkling2_excitation import excite_fused_paths

DEV = "cuda"
SWITCH = "HALO_ATTENTION_RESIDUAL_SMALL_MATMULS"
IN_PLACE = "HALO_ATTENTION_RESIDUAL_IN_PLACE_SOURCES"
MINI_WIDTH = 2304
# The scored points and the two edge points as a residual call's batch dimensions: (rows, tokens per row).
POINTS = (
    (1, 1024),
    (1, 2048),
    (1, 4096),
    (1, 8192),
    (16, 1024),
    (8, 2048),
    (2, 8192),
    (1, 16384),
    (5, 4096),
    (20, 1024),
    (10, 2048),
)
# Calls per step by (queries, sources): the forward's sum (a checkpointed layer's twice) and, for a call of several
# queries, the backward's two products. Lone queries: the attention input of the sliding layers and the MLP input,
# two forwards each, and the final input; three queries: the global layers' attention input; four: the message read.
FORWARD_CALLS = {
    (1, 2): 2 * (7 + 6),
    (1, 3): 2 * (15 + 18),
    (1, 4): 2 * (13 + 18),
    (1, 5): 2 * (4 + 6) + 1,
    (3, 2): 2 * 1,
    (3, 3): 2 * 3,
    (3, 4): 2 * 3,
    (3, 5): 2 * 1,
    (4, 2): 24,
}
BACKWARD_CALLS = {(3, 2): 1, (3, 3): 3, (3, 4): 3, (3, 5): 1, (4, 2): 24}
TIMED_POINTS = {"1024x1": (1, 1024), "4096x5": (5, 4096)}
# The inner dimensions Mini's calls take: its sources, two to five, and the backward's three or four queries.
MINI_INNER_DIMS = (2, 3, 4, 5)
# The step's outputs move by at most 6.6e-6 of their norm on CPU's reordered sums, and by 1.3 to 3.5 where a call
# site hands the kernel its weights in the wrong order: the bound sits between, far from both.
REORDERED_STEP_TOLERANCE = 1e-3
WARM_REPS, TIMED_REPS = 3, 20
_FP32_MAX = torch.finfo(torch.float32).max
_TINY = torch.finfo(torch.float32).tiny
# fp32's special values: both zeros, the smallest and largest subnormal, the smallest normal, the largest finite
# value of each sign, both infinities, NaN, and plain values.
SPECIALS = (
    0.0,
    -0.0,
    2.0**-149,
    -(2.0**-149),
    _TINY - 2.0**-149,
    _TINY,
    -_TINY,
    _FP32_MAX,
    -_FP32_MAX,
    float("inf"),
    float("-inf"),
    float("nan"),
    1.0,
    -1.0,
    0.5,
    3.0,
)


def _bits(t: torch.Tensor) -> torch.Tensor:
    """``t``'s bit patterns, under which a -0 and a +0 differ."""
    return t.contiguous().view({2: torch.int16, 4: torch.int32}[t.element_size()])


def _misses(got: torch.Tensor, want: torch.Tensor) -> str:
    """Empty when ``got`` holds ``want``'s shape, strides, dtype and bits, a NaN's payload aside; else what differs."""
    if got.shape != want.shape or got.dtype != want.dtype or got.stride() != want.stride():
        return f"{got.dtype} {tuple(got.shape)} {got.stride()} where {want.dtype} {tuple(want.shape)} {want.stride()}"
    differ = (_bits(got) != _bits(want)) & ~(got.isnan() & want.isnan())
    if not differ.any():
        return ""
    first = int(differ.reshape(-1).nonzero()[0])
    return (
        f"{int(differ.sum())} of {differ.numel()} elements differ, first at flat {first}: "
        f"{got.reshape(-1)[first].item()!r} vs {want.reshape(-1)[first].item()!r}"
    )


def _held(label: str, a: torch.Tensor, b: torch.Tensor, copies: list[str] | None = None) -> str:
    """The kernel's output against the torch form's on ``a`` and ``b``, and both inputs' bits after the call; each
    operand copy's reason goes to ``copies``."""
    before = (_bits(a).clone(), _bits(b).clone())
    got = ordered_matmul(a, b, on_copy=None if copies is None else copies.append)
    # Contiguous, as cuBLAS's output is; torch's elementwise ops may lay theirs out after a permuted operand.
    report = _misses(got, torch_ordered_matmul(a, b).contiguous())
    moved = [name for name, t, old in zip("ab", (a, b), before, strict=True) if not torch.equal(_bits(t), old)]
    if moved:
        report += f" wrote its input {moved}"
    return f"{label}: {report}" if report else ""


def _generator(seed: int) -> torch.Generator:
    return torch.Generator(device=DEV).manual_seed(seed)


def _scattered(shape, generator: torch.Generator) -> torch.Tensor:
    """Normal values each scaled by one of 1, 0, -0, 1e-30 and 1e30, so products underflow to subnormals and zero of
    either sign and sums cancel."""
    scales = torch.tensor([1.0, 1.0, 0.0, -0.0, 1e-30, 1e30], device=DEV)
    values = torch.randn(shape, device=DEV, generator=generator)
    return values * scales[torch.randint(0, len(scales), shape, device=DEV, generator=generator)]


def _weights(lead, n_sources: int, n_queries: int, generator: torch.Generator) -> torch.Tensor:
    """Softmax weights over the sources, ``[..., n, q]``, as ``_attend`` makes them, some underflowing to zero."""
    logits = torch.randn(*lead, n_sources, n_queries, device=DEV, generator=generator) * 40
    return logits.softmax(dim=-2)


def _site_operands(site: str, lead, n_queries: int, n_sources: int, width: int, seed: int):
    """One call site's operands as the family hands them: the forward's weights transposed over the normalized
    sources, the backward's weights over the output's gradient rows, and the logits' gradient over the queries."""
    generator = _generator(seed)
    tokens = lead[0] * lead[1]
    weights = _weights(lead, n_sources, n_queries, generator)
    if site == "forward":
        return weights.transpose(-1, -2), _scattered((*lead, n_sources, width), generator)
    if site == "output":
        attending = weights.transpose(-1, -2).reshape(tokens, n_queries, n_sources)
        return attending.transpose(1, 2), _scattered((tokens, n_queries, width), generator)
    grad_logits = torch.randn(*lead, n_sources, n_queries, device=DEV, generator=generator) * 1e-3
    return grad_logits.reshape(tokens * n_sources, n_queries), _scattered((n_queries, width), generator)


def check_every_mini_call_is_its_torch_form(metrics: dict) -> None:
    """Operands built as the call sites build them, at Mini's shapes (11 points by 19 call shapes: each (queries,
    sources) of the forward sum and, for several queries, of the backward's two products), not a model's call
    sequence: the kernel's output is the torch form's in every bit, shape and stride, neither input moves, and none
    is copied."""
    misses, calls, copies = [], 0, []
    for lead in POINTS:
        for (n_queries, n_sources), seed in zip(FORWARD_CALLS, itertools.count()):
            sites = ("forward", "output", "logits") if (n_queries, n_sources) in BACKWARD_CALLS else ("forward",)
            for site in sites:
                a, b = _site_operands(site, lead, n_queries, n_sources, MINI_WIDTH, seed)
                label = f"{lead} q{n_queries} n{n_sources} {site}"
                misses.append(_held(label, a, b, copies))
                calls += 1
        torch.cuda.empty_cache()
    misses = [miss for miss in misses if miss]
    metrics["mini_call_shapes"] = calls
    log(f"  {calls} call shapes, {len(misses)} off the torch form, {len(copies)} operands copied")
    assert not misses, "\n".join(misses[:10])
    assert not copies, f"an operand built as a call site builds it was copied: {sorted(set(copies))}"


def _layouts(seed: int) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """Operands in layouts beside the sites': contiguous, strided and permuted ``a``, ``b`` rows strided or off 16
    bytes (copied first), a width off the tile and off 16 elements, one token, one inner element, a ``b`` shared."""
    generator = _generator(seed)

    def randn(*shape):
        return torch.randn(*shape, device=DEV, generator=generator)

    return {
        "contiguous a": (randn(37, 3, 4), randn(37, 4, MINI_WIDTH)),
        "a strided": (randn(37, 3, 9)[..., ::2], randn(37, 5, MINI_WIDTH)),
        "a permuted": (randn(4, 37, 3).permute(1, 2, 0), randn(37, 4, MINI_WIDTH)),
        "a off 16 bytes": (randn(37 * 12 + 1)[1:].view(37, 3, 4), randn(37, 4, MINI_WIDTH)),
        "b rows strided": (randn(37, 3, 4), randn(37, 4, MINI_WIDTH + 48)[..., :MINI_WIDTH]),
        "b off 16 bytes": (randn(37, 3, 4), randn(37 * 4 * MINI_WIDTH + 1)[1:].view(37, 4, MINI_WIDTH)),
        "width off the tile": (randn(37, 3, 4), randn(37, 4, 1040)),
        "width off 16": (randn(37, 3, 4), randn(37, 4, 1001)),
        "one token": (randn(1, 4, 2), randn(1, 2, MINI_WIDTH)),
        # One inner element: the host's single product on torch, no kernel.
        "one inner": (randn(37, 2, 1), randn(37, 1, MINI_WIDTH)),
        "b shared, batch of two dimensions": (randn(2, 37, 5, 3), randn(3, MINI_WIDTH)),
        "batch of three dimensions": (randn(2, 3, 5, 4, 2), randn(2, 3, 5, 2, 64)),
    }


def check_every_layout_is_its_torch_form(metrics: dict) -> None:
    """Every layout ``_layouts`` names: the torch form's bits, shape and strides, and neither input moves."""
    misses = [_held(label, a, b) for label, (a, b) in _layouts(1).items()]
    misses = [miss for miss in misses if miss]
    metrics["layouts"] = len(_layouts(1))
    assert not misses, "\n".join(misses)


def _special_operands() -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """Specials laid out so each path is compared alone. One product: one inner element, ``a``'s rows each a special
    and ``b``'s columns each a special, every (row, column) one product (torch's multiply, the host's single-product
    branch). Products: the same pairs on the kernel, a second inner element of -0 times 1 added after each, an add
    that leaves every value, a zero's sign included, as it is. Adds: two inner elements whose ``a`` is 1, the columns
    holding every ordered pair of specials, so every column is one sum. Order: three inner elements summing to 1 left
    to right and 0 the other way."""
    specials = torch.tensor(SPECIALS, device=DEV)
    count = len(SPECIALS)
    one_product = (specials.view(1, count, 1), specials.view(1, 1, count))
    neutral = torch.full((1, count, 1), -0.0, device=DEV)
    products = (
        torch.cat([specials.view(1, count, 1), neutral], dim=-1),
        torch.stack([specials, torch.ones_like(specials)]).view(1, 2, count),
    )
    first, second = (t.reshape(-1) for t in torch.meshgrid(specials, specials, indexing="ij"))
    adds = (torch.ones(1, 1, 2, device=DEV), torch.stack([first, second]).view(1, 2, count * count))
    big = torch.tensor([1e30, -1e30, 1.0], device=DEV)
    order = (torch.ones(1, 1, 3, device=DEV), big.view(1, 3, 1).expand(1, 3, 16).contiguous())
    return {"one product": one_product, "products": products, "adds": adds, "order": order}


def check_special_values_take_ieee_paths(metrics: dict) -> None:
    """Every product of two of fp32's specials, on torch's multiply and on the kernel, and every sum of two, each in
    its own element, is the torch form's (a NaN's payload aside), and three terms sum left to right: (1e30 - 1e30) +
    1 = 1. Red when a subnormal flushes, a zero loses its sign, an infinity or NaN rule breaks, the first product
    takes a +0, or the order changes."""
    misses = [_held(label, a, b) for label, (a, b) in _special_operands().items()]
    misses = [miss for miss in misses if miss]
    ordered = ordered_matmul(*_special_operands()["order"])
    metrics["special_paths"] = len(SPECIALS) ** 2 * 3
    assert not misses, "\n".join(misses)
    assert torch.all(ordered == 1.0), f"three terms summed in another order: {ordered[0, 0, :4].tolist()}"


def check_a_multiply_and_an_add_round_apart() -> None:
    """``acc + a * b`` with ``acc = -(1 + 2^-11)`` and ``a = b = 1 + 2^-12``, whose exact product ``1 + 2^-11 + 2^-24``
    rounds to ``1 + 2^-11``: the multiply and the add each rounding give 0, one FMA would give 2^-24. Red when the
    compiler fuses them."""
    step = 1 + 2.0**-12
    a = torch.tensor([[[1.0, step]]], device=DEV)
    b = torch.tensor([[[-(1 + 2.0**-11)], [step]]], device=DEV).expand(1, 2, 16).contiguous()
    fused = torch.tensor(-(1 + 2.0**-11), dtype=torch.float64) + torch.tensor(step, dtype=torch.float64) ** 2
    assert fused.float().item() == 2.0**-24, "control: one rounding of the exact sum would not give 2^-24"
    got = ordered_matmul(a, b)
    assert torch.equal(_bits(got), _bits(torch.zeros_like(got))), f"a fused multiply-add: {got[0, 0, :2].tolist()}"
    assert torch.equal(_bits(got), _bits(torch_ordered_matmul(a, b)))


def _binaries() -> int:
    return len(kernels._ordered_matmul_kernel.device_caches[torch.cuda.current_device()][0])


def check_no_call_compiles_after_the_warm_up(metrics: dict) -> None:
    """After the warm-up of Mini's width over its inner dimensions, Mini's calls at four points and every layout of
    that width and those inner dimensions compile nothing. The control: an inner dimension the warm-up skipped
    compiles one binary."""
    kernels._ordered_matmul_kernel.device_caches.clear()
    for inner in MINI_INNER_DIMS:
        warm_ordered_matmul(torch.device(DEV), MINI_WIDTH, inner)
    warm = _binaries()
    for lead in (POINTS[0], POINTS[-3], (2, 37), (1, 1)):
        for (n_queries, n_sources), seed in zip(FORWARD_CALLS, itertools.count()):
            for site in ("forward", "output", "logits"):
                ordered_matmul(*_site_operands(site, lead, n_queries, n_sources, MINI_WIDTH, seed))
    for label, (a, b) in _layouts(2).items():
        if b.shape[-1] == MINI_WIDTH and a.shape[-1] in MINI_INNER_DIMS:
            ordered_matmul(a, b)
    compiled = _binaries() - warm
    ordered_matmul(torch.zeros(3, 1, 6, device=DEV), torch.zeros(3, 6, MINI_WIDTH, device=DEV))
    control = _binaries() - warm - compiled
    metrics["binaries_after_warm_up"] = compiled
    log(f"  the warm-up compiled {warm}; Mini's calls after it {compiled}; an unwarmed inner dimension {control}")
    assert warm == len(MINI_INNER_DIMS), f"the warm-up compiled {warm} binaries"
    assert control == 1, "control: an unwarmed inner dimension compiled nothing, so the count is blind"
    assert compiled == 0, f"{compiled} binaries compiled after the warm-up"


def _peak(op, *operands) -> int:
    """Bytes ``op`` allocates past what it returns and its operands hold, at its peak, after one run to warm it."""
    op(*operands)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    out = op(*operands)
    torch.cuda.synchronize()
    return torch.cuda.max_memory_allocated() - base - out.untyped_storage().nbytes()


def check_a_call_allocates_what_cublas_does(metrics: dict) -> None:
    """At 4096x5's widest calls, each site's kernel call allocates no more beyond its output than the cuBLAS call it
    replaces, so a point that fit fits."""
    library = {"forward": torch.matmul, "output": torch.bmm, "logits": torch.mm}
    worst = 0
    for (n_queries, n_sources), site in (
        ((1, 5), "forward"),
        ((3, 5), "forward"),
        ((3, 5), "output"),
        ((4, 2), "logits"),
    ):
        a, b = _site_operands(site, POINTS[8], n_queries, n_sources, MINI_WIDTH, 3)
        extra = _peak(ordered_matmul, a, b) - _peak(library[site], a, b)
        worst = max(worst, extra)
        log(f"  q{n_queries} n{n_sources} {site}: the kernel allocates {extra} bytes more than cuBLAS past its output")
    metrics["extra_bytes"] = worst
    assert worst <= 0, f"a kernel call allocates {worst} bytes more than cuBLAS's"


@contextlib.contextmanager
def _switch(value: str | None):
    """The small-matmul switch at ``value``, or unset, at its default, for ``None``."""
    with mock.patch.dict(os.environ):
        os.environ.pop(SWITCH, None)
        if value is not None:
            os.environ[SWITCH] = value
        yield


def _mini_step(model, input_ids: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    model.zero_grad(set_to_none=True)
    logits = model(input_ids=input_ids, use_cache=False).logits
    logits.float().square().mean().backward()
    return logits.detach(), {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}


def _step_misses(got, want) -> list[str]:
    misses = [f"logits: {_misses(got[0], want[0])}"] if _misses(got[0], want[0]) else []
    return misses + [
        f"{name}: {_misses(got[1][name], grad)}" for name, grad in want[1].items() if _misses(got[1][name], grad)
    ]


def check_tiny_mini_on_the_kernel_is_the_torch_form(metrics: dict) -> None:
    """The tiny Inkling-2-Mini model in bf16 with its queries frozen and reentrant checkpointing, the switch at its
    default: its logits and every gradient are the model's with the torch form in the kernel's place, its sources read
    in place and stacked, and the kernel runs; with the switch at 0 it never does. Red when a call site hands the
    kernel other operands than the torch form's, the default leaves the kernel, or the switch is not read. The
    control: two runs of the torch form agree, so the step's other kernels are deterministic and a difference is the
    kernel's."""
    apply_inkling2_patches()
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_FAMILIES["inkling2_loop_text"]).to(DEV, torch.bfloat16)
    excite_fused_paths(model)
    for name, param in model.named_parameters():
        param.requires_grad_(not name.endswith(".query"))
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
    model.train()
    input_ids = torch.randint(3, model.config.vocab_size, (2, 37), device=DEV, generator=_generator(5))
    launches, copies = [], []
    kernel = residual_family.ordered_matmul

    def counted(a, b, *, on_copy=None):
        # The site by its operands: the logits' product shares one b, the forward sum's a carries the batch's two
        # dimensions, the output's product a flattened batch.
        launches.append("logits" if b.dim() == 2 else "forward" if a.dim() == 4 else "output")
        return kernel(a, b, on_copy=copies.append)

    misses, repeats = [], []
    for in_place in ("1", "0"):
        with _switch(None), mock.patch.dict(os.environ, {IN_PLACE: in_place}):
            with mock.patch.object(residual_family, "ordered_matmul", counted):
                got = _mini_step(model, input_ids)
            with mock.patch.object(residual_family, "ordered_matmul", torch_ordered_matmul):
                want = _mini_step(model, input_ids)
                repeats += _step_misses(_mini_step(model, input_ids), want)
        misses += [f"in place {in_place}: {miss}" for miss in _step_misses(got, want)]
    on = len(launches)
    with _switch("0"), mock.patch.object(residual_family, "ordered_matmul", counted):
        _mini_step(model, input_ids)
    metrics["tiny_mini_launches"] = on
    log(f"  the kernel ran {on} times, by site {dict(collections.Counter(launches))}; {len(copies)} operands copied")
    assert not repeats, "control: two runs of the torch form differ: " + "\n".join(repeats[:5])
    assert set(launches) == {"forward", "output", "logits"}, f"a site never ran the kernel: {set(launches)}"
    assert len(launches) == on, f"the switch at 0 ran the kernel {len(launches) - on} times"
    assert not copies, f"a call site's operand was copied: {sorted(set(copies))}"
    assert not misses, "\n".join(misses[:10])


def _relative_moves(got, want) -> dict[str, float]:
    pairs = {"logits": (got[0], want[0]), **{name: (got[1][name], grad) for name, grad in want[1].items()}}
    return {
        name: float((g.double() - w.double()).norm() / w.double().norm().clamp_min(1e-30))
        for name, (g, w) in pairs.items()
    }


def check_the_switch_moves_tiny_mini_by_rounding_alone(metrics: dict) -> None:
    """The tiny Inkling-2-Mini model in fp32 with its queries frozen and reentrant checkpointing: a step with the
    switch at its default differs from the step with it at 0 only as reordered fp32 sums do, every output within
    ``REORDERED_STEP_TOLERANCE`` of its norm. Red when a call site hands the kernel other operands than cuBLAS's call
    takes, which moves the step by a share of its norm."""
    apply_inkling2_patches()
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_FAMILIES["inkling2_loop_text"]).to(DEV)
    excite_fused_paths(model)
    for name, param in model.named_parameters():
        param.requires_grad_(not name.endswith(".query"))
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
    model.train()
    input_ids = torch.randint(3, model.config.vocab_size, (2, 37), device=DEV, generator=_generator(6))
    with _switch(None):
        on = _mini_step(model, input_ids)
    with _switch("0"):
        off = _mini_step(model, input_ids)
    moves = _relative_moves(on, off)
    worst = max(moves, key=moves.get)
    metrics["worst_relative_move"] = moves[worst]
    largest = sorted(moves, key=moves.get, reverse=True)[:5]
    log(
        f"  the switch moved {worst} most, {moves[worst]:.2e} of its norm; the five largest: {[(name, f'{moves[name]:.2e}') for name in largest]}"
    )
    assert any(moves.values()), "control: the default moved nothing off the switch at 0, so the comparison is blind"
    assert moves[worst] <= REORDERED_STEP_TOLERANCE, f"{worst} moved {moves[worst]:.2e} of its norm"


def _milliseconds(op, *operands) -> float:
    times = []
    for rep in range(WARM_REPS + TIMED_REPS):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        op(*operands)
        end.record()
        torch.cuda.synchronize()
        if rep >= WARM_REPS:
            times.append(start.elapsed_time(end))
    return statistics.median(times)


def report_small_matmul_times(metrics: dict) -> None:
    """Median milliseconds of one call on cuBLAS (the op the site runs with the switch at 0) and on the kernel, per
    (queries, sources) and site at 1024x1's and 4096x5's shapes, and a step's sum by Mini's roster. Metrics, not
    bounds."""
    library = {"forward": torch.matmul, "output": torch.bmm, "logits": torch.mm}
    for inner in MINI_INNER_DIMS:
        warm_ordered_matmul(torch.device(DEV), MINI_WIDTH, inner)
    for point, lead in TIMED_POINTS.items():
        totals = {"cublas": 0.0, "kernel": 0.0}
        for (n_queries, n_sources), seed in zip(FORWARD_CALLS, itertools.count()):
            for site in ("forward", "output", "logits"):
                per_step = FORWARD_CALLS if site == "forward" else BACKWARD_CALLS
                count = per_step.get((n_queries, n_sources), 0)
                if not count:
                    continue
                a, b = _site_operands(site, lead, n_queries, n_sources, MINI_WIDTH, seed)
                cublas, kernel = _milliseconds(library[site], a, b), _milliseconds(ordered_matmul, a, b)
                totals["cublas"] += count * cublas
                totals["kernel"] += count * kernel
                key = f"{point}.q{n_queries}.n{n_sources}.{site}"
                metrics[f"ms.{key}.cublas"], metrics[f"ms.{key}.kernel"] = cublas, kernel
                log(f"  {key}: cuBLAS {cublas * 1e3:8.1f} us, kernel {kernel * 1e3:8.1f} us, x{count} per step")
            torch.cuda.empty_cache()
        metrics[f"ms_per_step.{point}.cublas"], metrics[f"ms_per_step.{point}.kernel"] = (
            totals["cublas"],
            totals["kernel"],
        )
        log(
            f"  {point} per step: cuBLAS {totals['cublas']:.2f} ms, kernel {totals['kernel']:.2f} ms, "
            f"saves {totals['cublas'] - totals['kernel']:.2f} ms"
        )


@gpu_test_main(exact_world_size=1, prefix="attention_residual_small_matmuls", partial_state=False)
def run(ctx) -> dict:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--part", choices=("checks", "timing"), default="checks")
    part = parser.parse_args().part
    if not is_hopper_gpu():
        # The launcher reads exit 0 with a SKIP line as a skip.
        log("SKIP: the attention residual's ordered matmul runs on Hopper alone")
        sys.exit(0)
    # Full fp32, as model loading pins it for a run.
    torch.backends.cuda.matmul.allow_tf32 = False
    checks: dict[str, bool] = {}
    metrics: dict = {}
    if part == "timing":
        record_check(checks, "small_matmul_times_reported", lambda: report_small_matmul_times(metrics))
        return {"checks": checks, "metrics": metrics}
    record_check(checks, "special_values_take_ieee_paths", lambda: check_special_values_take_ieee_paths(metrics))
    record_check(checks, "a_multiply_and_an_add_round_apart", check_a_multiply_and_an_add_round_apart)
    record_check(checks, "every_layout_is_its_torch_form", lambda: check_every_layout_is_its_torch_form(metrics))
    record_check(checks, "every_mini_call_is_its_torch_form", lambda: check_every_mini_call_is_its_torch_form(metrics))
    record_check(
        checks, "no_call_compiles_after_the_warm_up", lambda: check_no_call_compiles_after_the_warm_up(metrics)
    )
    record_check(checks, "a_call_allocates_what_cublas_does", lambda: check_a_call_allocates_what_cublas_does(metrics))
    record_check(
        checks,
        "the_switch_moves_tiny_mini_by_rounding_alone",
        lambda: check_the_switch_moves_tiny_mini_by_rounding_alone(metrics),
    )
    record_check(
        checks,
        "tiny_mini_on_the_kernel_is_the_torch_form",
        lambda: check_tiny_mini_on_the_kernel_is_the_torch_form(metrics),
    )
    return {"checks": checks, "metrics": metrics}


if __name__ == "__main__":
    run()
