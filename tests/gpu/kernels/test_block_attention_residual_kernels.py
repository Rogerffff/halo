#!/usr/bin/env python
"""The block attention residual's kernels on Hopper (``--part checks``, the default): the premises of the Hopper rules
(cuBLAS rounds a lone query's ``K = 1`` products over two sources or more once and makes every zero +0; the forward's
written-out norm gives the norm call's bits) and one source left to cuBLAS, each launch against its torch form bit for
bit, layouts included, the forward's sources read in place against the tensors the stacked path hands torch, no
compile after the warm-up, the default step's small matmuls included, and the predicate on CUDA tensors. Another GPU
skips: the kernels serve Hopper alone. ``--part timing`` prints
milliseconds per call at Inkling-2-Mini's call sites, kernel path against plain autograd, weighted by their count per
step, and a tile and warp sweep."""

import argparse
import contextlib
import functools
import itertools
import math
import os
import statistics
import sys
from types import SimpleNamespace
from typing import NamedTuple
from unittest import mock

import torch
from transformers.models.inkling2_loop.modeling_inkling2_loop import (
    Inkling2LoopBlockAttentionResidual,
    Inkling2LoopMessageAttentionResidual,
)
from triton.runtime.errors import OutOfResources

from halo.hardware import is_hopper_gpu
from halo.kernels import block_attention_residual as kernels
from halo.kernels.block_attention_residual import (
    OuterProductFactors,
    SplitSources,
    norm_gradient_products,
    source_gradients,
    source_products,
    split_sources_refusal,
    warm_block_attention_residual_kernels,
)
from halo.kernels.unweighted_rms_norm import row_rstd, rstd_of_squares
from halo.model_loading.finalization import finalize_loaded_model
from halo.models import kernel_warmups
from halo.models.families import inkling2_block_residual as residual_family
from halo.models.families.inkling2 import (
    _block_attention_residual_kernel_forward,
    _message_attention_residual_forward,
)
from halo.models.families.inkling2_block_residual import (
    attention_residual_backward,
    is_attention_residual_fusable,
    warm_attention_residuals,
)
from tests.common.harness import gpu_test_main, record_check
from tests.common.rank_log import log
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model
from tests.cpu.models.block_attention_residual_reference import TORCH_LAUNCH_FORMS
from tests.cpu.models.inkling2_excitation import excite_fused_paths

DEV = "cuda"
KNOB = "HALO_ATTENTION_RESIDUAL_KERNELS"
# (blocks, partial): the decoder's attention input, final residual and message read; its MLP input; an fp32 run; an
# fp16 run; fp32 blocks beside a bf16 partial block; and a pair whose promotion is neither's dtype.
DTYPE_PAIRS = (
    (torch.bfloat16, torch.bfloat16),
    (torch.bfloat16, torch.float32),
    (torch.float32, torch.float32),
    (torch.float16, torch.float16),
    (torch.float32, torch.bfloat16),
    (torch.bfloat16, torch.float16),
)
MINI_DTYPE_PAIRS = DTYPE_PAIRS[:2]
SOURCE_COUNTS = (1, 2, 3, 5, 9, 17)
# Widths on and off the kernels' column block (256) and a multiple of 16; the tiny models', Mini's and Small's.
WIDTHS = (64, 72, 128, 1000, 1001, 2304, 4608)
LEADS = ((1, 1), (2, 1), (3, 7), (5, 37), (2, 1000), (1, 4096))
# One token's lead, where a cast copy keeps the stack's strides on its size-1 dimensions.
ONE_TOKEN = (1, 1)
NEEDS = ((True, True), (True, False), (False, True))
# A factor's scales in the adversarial cases: zeros of either sign, products that underflow or land among the
# subnormals, and large values; ``PREMISE_LARGE`` keeps a product of two finite, ``LAUNCH_LARGE`` one of three.
PREMISE_LARGE, LAUNCH_LARGE = 1e18, 1e10
MINI_WIDTH, MINI_ROWS = 2304, (16, 1024)
# Token counts of the premise and of one source's check: the scoring points' (1,024 to 16,384) and counts off them.
PREMISE_TOKENS = (1, 2, 37, 1000, 1024, 2048, 3000, 4096, 8192, 16384)
# (tokens, sources, width) of the premise: the tiny model's calls, a message-read width, and at Mini's width one source,
# whose products stay in cuBLAS, and two to five, the counts Mini's calls read, at each of ``PREMISE_TOKENS``.
PREMISE_SHAPES = (
    (74, 3, 128),
    (74, 5, 128),
    (37, 4, 1000),
    *((tokens, sources, MINI_WIDTH) for sources in range(1, 6) for tokens in PREMISE_TOKENS),
)
# The call whose operand one ulp off is the premise's control.
PREMISE_NUDGED = (1024, 5, MINI_WIDTH)
# Mini's looped decoder layers, 6 to 17, and one of them by its index in that span.
MINI_LOOP_SPAN, MINI_LOOP_LAYER = (6, 18), 2
WARM_REPS, TIMED_REPS = 5, 20
SWEEP_BLOCK_ROWS = (4, 8, 16)
SWEEP_WARPS = (2, 4, 8)
_KERNEL_FUNCTIONS = (
    kernels._norm_products_kernel,
    kernels._source_gradients_kernel,
    kernels._source_rows_kernel,
    kernels._ordered_matmul_kernel,
)
IN_PLACE_KNOB = "HALO_ATTENTION_RESIDUAL_IN_PLACE_SOURCES"
SMALL_MATMUL_KNOB = "HALO_ATTENTION_RESIDUAL_SMALL_MATMULS"


class MiniCall(NamedTuple):
    """One kind of attention residual call in an Inkling-2-Mini step: its sources, queries and partial block dtype,
    forwards per step (a checkpointed decoder residual runs the no-grad pass and the recompute) and calls per forward.
    The message read takes its finished block as a slice of the previous pass's stack."""

    site: str
    sources: int
    queries: int
    partial_dtype: torch.dtype
    forwards: int
    count: int
    sliced: bool = False


MINI_CALLS = (
    *(MiniCall("attention_input", n, 1, torch.bfloat16, 2, c) for n, c in ((2, 7), (3, 15), (4, 13), (5, 4))),
    *(MiniCall("attention_input", n, 3, torch.bfloat16, 2, c) for n, c in ((2, 1), (3, 3), (4, 3), (5, 1))),
    *(MiniCall("mlp_input", n, 1, torch.float32, 2, c) for n, c in ((2, 6), (3, 18), (4, 18), (5, 6))),
    MiniCall("final_input", 5, 1, torch.bfloat16, 1, 1),
    MiniCall("message_input", 2, 4, torch.bfloat16, 1, 24, sliced=True),
)
# Mini's widest lone-query call and its widest call of three queries.
SWEEP_CALLS = (MINI_CALLS[3], MINI_CALLS[7])


def knob(value: str):
    """The kernels' knob at ``value``, the small matmuls on cuBLAS: their fixed order on Hopper leaves plain
    autograd's bits, which the checks here hold the kernel path to."""
    return mock.patch.dict(os.environ, {KNOB: value, SMALL_MATMUL_KNOB: "0"})


@contextlib.contextmanager
def defaults():
    """The kernels' knob on and the small matmuls at their default, on Halo's kernel: a default run's settings."""
    with mock.patch.dict(os.environ, {KNOB: "1"}):
        os.environ.pop(SMALL_MATMUL_KNOB, None)
        yield


def _bits(t: torch.Tensor) -> torch.Tensor:
    """``t``'s bit patterns, under which a -0 and a +0 differ, as ``torch.equal`` does not tell them."""
    return t.view({4: torch.int32, 2: torch.int16}[t.element_size()])


def _bit_report(got: torch.Tensor, want: torch.Tensor) -> str:
    """Empty when the two hold the same bits; else the share of elements that differ and the first one."""
    if got.dtype != want.dtype or got.shape != want.shape:
        return f"{got.dtype} {tuple(got.shape)} where {want.dtype} {tuple(want.shape)}"
    differ = (_bits(got) != _bits(want)).reshape(-1)
    if not differ.any():
        return ""
    first = int(differ.nonzero()[0])
    return (
        f"{differ.double().mean().item():.2e} of elements differ, first at flat {first}: "
        f"{got.reshape(-1)[first].item()!r} vs {want.reshape(-1)[first].item()!r}"
    )


def _scatter_scales(t: torch.Tensor, large: float, generator: torch.Generator, *extra: float) -> torch.Tensor:
    """``t`` with each element times one of 0, -0, 1e-22, 1e-19, ``large``, 1 or an ``extra`` scale."""
    scales = torch.tensor([0.0, -0.0, 1e-22, 1e-19, large, 1.0, *extra], device=DEV)
    return t * scales[torch.randint(0, len(scales), t.shape, generator=generator, device=DEV)]


def _training_factors(tokens: int, n_sources: int, width: int, seed: int) -> OuterProductFactors:
    """A lone query's backward factors as training meets them: softmax weights over logit gaps up to 110, some
    underflowing to zero, an output gradient with every tenth token's row zero, the logits' gradient through the
    softmax backward and a unit query."""
    generator = torch.Generator(device=DEV).manual_seed(seed)
    weights = (torch.rand(tokens, n_sources, 1, generator=generator, device=DEV) * 110).softmax(dim=-2)
    rows = torch.randn(tokens, 1, width, generator=generator, device=DEV)
    rows[::10] = 0
    grad_weights = torch.randn(tokens, n_sources, 1, generator=generator, device=DEV)
    logit_grads = torch._softmax_backward_data(grad_weights, weights, -2, torch.float32) * width**-0.5
    query = torch.randn(1, width, generator=generator, device=DEV)
    return OuterProductFactors(weights, rows, logit_grads, query)


def _adversarial(factors: OuterProductFactors, seed: int) -> OuterProductFactors:
    generator = torch.Generator(device=DEV).manual_seed(seed)
    return OuterProductFactors(*(_scatter_scales(t, PREMISE_LARGE, generator) for t in factors))


def _cublas_outer_products(factors: OuterProductFactors) -> dict[str, torch.Tensor]:
    """The ``K = 1`` matmuls a lone query's backward hands cuBLAS, on operands in the layouts it builds: the output's
    batched matmul (its gradient fresh or 4 bytes off an aligned buffer) and the logits' matmul."""
    weights, rows, logit_grads, query = factors
    tokens, n_sources = rows.shape[0], weights.shape[-2]
    attending = weights.transpose(-1, -2).reshape(tokens, 1, n_sources).transpose(1, 2)
    shifted = torch.empty(rows.numel() + 1, device=DEV)[1:].view(rows.shape).copy_(rows)
    return {
        "bmm": torch.bmm(attending, rows),
        "bmm_offset": torch.bmm(attending, shifted),
        "mm": torch.mm(logit_grads.reshape(tokens * n_sources, 1), query),
    }


def _rounding_rules(factors: OuterProductFactors) -> dict[str, dict[str, torch.Tensor]]:
    """Per matmul of ``_cublas_outer_products``, its products under each rule a ``K = 1`` kernel might round by:
    once (``mul``), once with every zero then +0 (``mul_plus_zero``, the kernels' rule), or once with only an exact
    zero +0 (``fma_plus_zero``, a fused multiply-add of +0). Two fp32 values multiply exactly in fp64."""
    weights, rows, logit_grads, query = factors

    def rules(a, b):
        exact = a.double() * b.double()
        rounded = exact.float()
        return {
            "mul": rounded,
            "mul_plus_zero": torch.where(rounded == 0, 0.0, rounded),
            "fma_plus_zero": torch.where(exact == 0, 0.0, rounded),
        }

    output = rules(weights, rows)
    return {"bmm": output, "bmm_offset": output, "mm": rules(logit_grads.reshape(-1, 1), query)}


def _nudged(factors: OuterProductFactors) -> OuterProductFactors:
    """``factors`` with the output's gradient and the query one ulp up."""
    weights, rows, logit_grads, query = factors
    up = torch.tensor(math.inf, device=DEV)
    return OuterProductFactors(weights, torch.nextafter(rows, up), logit_grads, torch.nextafter(query, up))


def _formed_on_hopper(n_sources: int) -> bool:
    """Whether the kernels form the outer products of a lone query's call over ``n_sources`` on Hopper."""
    with mock.patch.object(residual_family, "is_hopper_process", return_value=True):
        return residual_family._forms_outer_products(1, n_sources)


def test_cublas_rounds_a_lone_querys_outer_products_as_the_kernels_do():
    """P3, the premise of the Hopper rule: with fp32 matmuls at full precision, each ``K = 1`` matmul of a lone
    query's backward whose outer products the kernels form (two sources or more) rounds every product once and makes
    every zero +0, bit for bit, on training's factors and on adversarial ones, at the tiny model's shapes and at Mini's
    width over two to five sources and ``PREMISE_TOKENS``. Red when a cuBLAS build rounds otherwise, and the outer
    products must then go back to cuBLAS. One source's products stay in cuBLAS, so the rule its matmuls follow is
    logged, not asserted.
    The controls: across the adversarial cases the kernels form each other rule parts from theirs on each matmul, and
    an operand one ulp off moves the bits. Every case runs before the verdict."""
    misses, followed, parted, cases = [], {}, set(), {}
    for index, shape in enumerate(PREMISE_SHAPES):
        formed = _formed_on_hopper(shape[1])
        scope = "formed in the kernels" if formed else "left to cuBLAS"
        training = _training_factors(*shape, seed=index)
        for kind, factors in (("training", training), ("adversarial", _adversarial(training, seed=100 + index))):
            got, rules = _cublas_outer_products(factors), _rounding_rules(factors)
            for name, products in got.items():
                cases[(scope, name)] = cases.get((scope, name), 0) + 1
                for rule, want in rules[name].items():
                    if not _bit_report(products, want):
                        followed.setdefault((scope, name, rule), []).append(f"{kind} {shape}")
                    if formed and kind == "adversarial" and _bit_report(want, rules[name]["mul_plus_zero"]):
                        parted.add((name, rule))
                report = _bit_report(products, rules[name]["mul_plus_zero"])
                if formed and report:
                    misses.append(f"{name}, {kind} factors at (tokens, sources, width) {shape}: {report}")
            del got, rules
    training = _training_factors(*PREMISE_NUDGED, seed=len(PREMISE_SHAPES))
    nudged = _cublas_outer_products(_nudged(training))
    controls = [
        f"control: no adversarial case formed in the kernels parts {rule} from mul_plus_zero on {name}"
        for name in nudged
        for rule in ("mul", "fma_plus_zero")
        if (name, rule) not in parted
    ] + [
        f"control: {name} on an operand one ulp off keeps the bits"
        for name, products in nudged.items()
        if not _bit_report(products, _rounding_rules(training)[name]["mul_plus_zero"])
    ]
    for (scope, name, rule), shapes in sorted(followed.items()):
        log(f"  {scope}: {name} follows {rule} on {len(shapes)} of {cases[(scope, name)]} cases")
    failures = misses + controls
    assert not failures, (
        "cuBLAS rounds a lone query's outer products apart from the kernels, or a control fails:\n"
        + "\n".join(failures)
    )


def _written_out_norm_misses(module, blocks, partial, label: str) -> list[str]:
    """Where the forward's written-out norm parts from the module's norm call on one call's sources, read in place and
    off their fp32 stack: the normalized sources against the call's output, and the norm factor against the one
    autograd's product saves for its backward."""
    graph_input = residual_family._stacked_states(blocks, partial).requires_grad_()
    normed = module.norm(graph_input)
    readable = split_sources_refusal(SplitSources(blocks, partial)) is None
    misses = []
    for in_place in ("1", "0"):
        with (
            mock.patch.object(residual_family, "_saves_norm_factor", return_value=True),
            mock.patch.dict(os.environ, {IN_PLACE_KNOB: in_place}),
        ):
            sources = residual_family._normalized_sources(module, blocks, partial)
        read = sources.stacked is None
        assert read is (in_place == "1" and readable), f"{label}: in place {in_place} read the other way"
        misses += [
            f"{label}, in place {in_place}: {name} {report}"
            for name, got, want in (
                ("normalized sources", sources.normed, normed.detach()),
                ("norm factor", sources.rstd, normed.grad_fn._saved_other),
            )
            if (report := _bit_report(got, want))
        ]
    return misses


def test_the_written_out_norm_is_the_norm_calls_bits():
    """The premise of the saved norm factor and of the sources read in place: upstream's unweighted RMS norm written
    out as the forward runs it on Hopper (``row_rstd`` and the product on the fp32 stack, or the kernels' squares, their
    row mean in torch and the kernels' product on the sources read in place) gives the module call's normalized
    sources bit for bit, and its factor is the one autograd's product saves, on bf16 finished blocks beside an fp32 or
    bf16 partial block, at the tiny model's shapes and at Mini's width over one to five sources and
    ``PREMISE_TOKENS``, on training's values and on rows holding zeros of either sign, tiny and large values. Red
    when a torch build reduces the written-out ops apart from the norm's, or a kernel rounds a square or a product
    apart from torch's. The control: sources one ulp off move the bits."""
    module = _residual(1, MINI_WIDTH)
    misses, cases = [], 0
    for index, (tokens, sources, width) in enumerate(PREMISE_SHAPES):
        generator = torch.Generator(device=DEV).manual_seed(index)
        for partial_dtype in (torch.float32, torch.bfloat16):
            blocks = torch.randn(1, tokens, sources - 1, width, generator=generator, device=DEV)
            partial = torch.randn(1, tokens, width, generator=generator, device=DEV)
            for kind in ("training", "adversarial"):
                if kind == "adversarial":
                    blocks = _scatter_scales(blocks, LAUNCH_LARGE, generator)
                    partial = _scatter_scales(partial, LAUNCH_LARGE, generator)
                label = f"{kind}, {partial_dtype} partial at (tokens, sources, width) {(tokens, sources, width)}"
                misses += _written_out_norm_misses(module, blocks.to(torch.bfloat16), partial.to(partial_dtype), label)
                cases += 1
    blocks = torch.randn(1, 1024, 4, MINI_WIDTH, device=DEV).to(torch.bfloat16)
    partial = torch.randn(1, 1024, MINI_WIDTH, device=DEV)
    stacked = torch.cat([blocks, partial.unsqueeze(-2)], dim=-2).float()
    nudged = torch.nextafter(stacked, torch.tensor(math.inf, device=DEV))
    control = _bit_report(nudged * residual_family.row_rstd(nudged, module.norm.eps), module.norm(stacked))
    log(f"  the written-out norm parts from the norm call on {len(misses)} of {4 * cases} comparisons")
    failures = misses
    if not control:
        failures.append("control: sources one ulp off kept the bits")
    assert not failures, "the written-out norm parts from the module's, or its control fails:\n" + "\n".join(
        failures[:10]
    )


def _launch_inputs(lead, n_sources: int, width: int, *, outer: bool, adversarial: bool, seed: int):
    """``(stacked, normed_grad, logits_term, rstd, square_grads)`` of one backward: the normalized sources' gradient
    as a lone query's factors (``logits_term`` then ``None``) or as the output's term beside the logits' term."""
    generator = torch.Generator(device=DEV).manual_seed(seed)

    def draw(*shape):
        values = torch.randn(*shape, generator=generator, device=DEV)
        return _scatter_scales(values, LAUNCH_LARGE, generator) if adversarial else values

    tokens = math.prod(lead)
    stacked = draw(*lead, n_sources, width)
    if outer:
        weights = torch.randn(*lead, n_sources, 1, generator=generator, device=DEV).mul(30).softmax(dim=-2)
        factors = (weights, draw(tokens, 1, width), draw(*lead, n_sources, 1), draw(1, width))
        normed_grad, logits_term = OuterProductFactors(*factors), None
    else:
        normed_grad, logits_term = draw(*lead, n_sources, width), draw(*lead, n_sources, width)
    rstd = torch.rand(*lead, n_sources, 1, generator=generator, device=DEV) * 1e3 + 1e-3
    return stacked, normed_grad, logits_term, rstd, draw(*lead, n_sources, 1)


def _layouts(*tensors) -> tuple:
    """Each tensor's dtype, shape, strides and offset (``None`` for a missing one) and which share a buffer."""
    present = [t for t in tensors if t is not None]
    storages = [t.untyped_storage().data_ptr() for t in present]
    return (
        tuple(None if t is None else (t.dtype, tuple(t.shape), t.stride(), t.storage_offset()) for t in tensors),
        len(set(storages)) < len(storages),
    )


def _cloned(x):
    return OuterProductFactors(*(t.clone() for t in x)) if isinstance(x, OuterProductFactors) else x.clone()


def _split(stacked: torch.Tensor, dtypes, adversarial: bool) -> SplitSources | None:
    """``stacked``'s finished blocks and partial block in the call's dtypes, the blocks sliced from a stack one source
    wider as the message read's are; ``None`` where the kernels would not read them in place, or where fp16 would
    overflow or flush the adversarial scales."""
    if adversarial and torch.float16 in dtypes:
        return None
    wider = torch.cat([stacked[..., :1, :], stacked[..., :-1, :]], dim=-2).to(dtypes[0])
    sources = SplitSources(wider[..., 1:, :], stacked[..., -1, :].to(dtypes[1]))
    return sources if split_sources_refusal(sources) is None else None


def _launch_misses(label: str, inputs, dtypes, needs) -> list[str]:
    """Each launch of the kernels on ``inputs`` against its torch form on copies: the products, the summed gradient a
    materialized call leaves in place, and the sources' gradients with their layouts."""
    stacked, normed_grad, logits_term, rstd, square_grads = inputs
    runs = {}
    for name, products_launch, gradients_launch in (
        ("kernels", norm_gradient_products, source_gradients),
        ("torch", TORCH_LAUNCH_FORMS["norm_gradient_products"], TORCH_LAUNCH_FORMS["source_gradients"]),
    ):
        grad = _cloned(normed_grad)
        extra = () if logits_term is None else (logits_term.clone(),)
        products = products_launch(stacked, grad, *extra)
        dblocks, dpartial = gradients_launch(
            stacked, grad, rstd, square_grads, block_dtype=dtypes[0], partial_dtype=dtypes[1],
            need_blocks=needs[0], need_partial=needs[1],
        )  # fmt: skip
        summed = None if isinstance(grad, OuterProductFactors) else grad
        runs[name] = (products, summed, dblocks, dpartial)
    misses = [
        f"{label}: {name} {report}"
        for name, got, want in zip(("products", "summed gradient", "dblocks", "dpartial"), *runs.values(), strict=True)
        if (got is None) != (want is None) or (got is not None and (report := _bit_report(got, want)))
    ]
    kernel_layouts, torch_layouts = _layouts(*runs["kernels"][2:]), _layouts(*runs["torch"][2:])
    if kernel_layouts != torch_layouts:
        misses.append(f"{label}: gradients laid out {kernel_layouts} where the torch form lays out {torch_layouts}")
    return misses


def test_each_launch_is_its_torch_form_bit_for_bit():
    """Each kernel launch against its torch form, which the CPU tests prove composes to autograd's backward bit for
    bit: every source count meets every dtype pair, need pattern and both forms of the normalized sources' gradient,
    on widths, token counts and unit or adversarial values cycling beside them, off the fp32 stack and, where the
    kernels take them, off the sources read in place in their dtypes; then one token, where ``.to`` keeps a cast copy
    in the stack's strides, for every dtype pair, need pattern and form. Red when a kernel rounds a step apart (an FMA,
    another order, a cast), misreads a stride, a row, a source or the width's tail, writes a cell it should not, or
    hands a gradient on in another layout. Every case runs before the verdict."""
    misses, index, in_place = [], 0, 0
    for n_sources in SOURCE_COUNTS:
        for dtypes in DTYPE_PAIRS:
            for needs in NEEDS:
                for outer in (False, True):
                    width, lead = WIDTHS[index % len(WIDTHS)], LEADS[index % len(LEADS)]
                    if math.prod(lead) * n_sources * width > 2**26:
                        lead = (1, 37)
                    adversarial = index // 2 % 2 == 1
                    inputs = _launch_inputs(lead, n_sources, width, outer=outer, adversarial=adversarial, seed=index)
                    label = (
                        f"n={n_sources} {dtypes} needs={needs} outer={outer} H={width} lead={lead} adv={adversarial}"
                    )
                    misses += _launch_misses(label, inputs, dtypes, needs)
                    split = _split(inputs[0], dtypes, adversarial)
                    if split is not None:
                        misses += _launch_misses(f"{label} in place", (split, *inputs[1:]), dtypes, needs)
                        in_place += 1
                    index += 1
    log(f"  {in_place} of {index} cases also read their sources in place")
    assert in_place, "no case read its sources in place"
    for case, (dtypes, needs, outer) in enumerate(itertools.product(DTYPE_PAIRS, NEEDS, (False, True))):
        width = WIDTHS[case % len(WIDTHS)]
        inputs = _launch_inputs(ONE_TOKEN, 3, width, outer=outer, adversarial=False, seed=index + case)
        misses += _launch_misses(
            f"one token: n=3 {dtypes} needs={needs} outer={outer} H={width}", inputs, dtypes, needs
        )
    assert not misses, f"{len(misses)} misses:\n" + "\n".join(misses[:20])


def test_a_cast_copy_in_contiguous_strides_is_caught():
    """Control for the launch check: one token's cast copies re-laid in contiguous strides keep every value and are
    red, where ``.to`` keeps the stack's strides on their size-1 dimensions."""
    launch = source_gradients

    def restrided(*args, **kwargs):
        return tuple(
            None if t is None else torch.empty(t.shape, dtype=t.dtype, device=t.device).copy_(t)
            for t in launch(*args, **kwargs)
        )

    dtypes, needs = (torch.bfloat16, torch.float16), (True, True)
    inputs = _launch_inputs(ONE_TOKEN, 3, 72, outer=False, adversarial=False, seed=0)
    assert not _launch_misses("kernels", inputs, dtypes, needs)
    with mock.patch.dict(globals(), {"source_gradients": restrided}):
        misses = _launch_misses("restrided", inputs, dtypes, needs)
    assert len(misses) == 1 and "laid out" in misses[0], misses


def test_misaligned_operands_are_copied_and_misaligned_outputs_refused():
    """A read operand off the kernels' pointer alignment is copied, so its call is the aligned call's bit for bit, and
    a written one raises rather than run a binary the warm-up did not compile. Red when the copy is skipped (the
    misaligned pointer compiles anew or reads shifted cells) or a misaligned write runs."""
    stacked, normed_grad, logits_term, rstd, square_grads = _launch_inputs(
        (3, 37), 4, 1000, outer=False, adversarial=False, seed=7
    )
    shifted = torch.empty(stacked.numel() + 1, device=DEV)[1:].view(stacked.shape).copy_(stacked)
    aligned = norm_gradient_products(stacked, normed_grad.clone(), logits_term.clone())
    assert not _bit_report(norm_gradient_products(shifted, normed_grad.clone(), logits_term.clone()), aligned)
    misaligned_grad = torch.empty(normed_grad.numel() + 1, device=DEV)[1:].view(normed_grad.shape)
    try:
        norm_gradient_products(stacked, misaligned_grad.copy_(normed_grad), logits_term.clone())
    except ValueError as error:
        assert "write in place only" in str(error)
    else:
        raise AssertionError("a misaligned in-place operand ran")
    kwargs = {"block_dtype": torch.bfloat16, "partial_dtype": torch.float32, "need_blocks": True, "need_partial": True}
    want = source_gradients(stacked, normed_grad, rstd, square_grads, **kwargs)
    got = source_gradients(shifted, misaligned_grad.copy_(normed_grad), rstd, square_grads, **kwargs)
    assert not any(_bit_report(g, w) for g, w in zip(got, want, strict=True)), "a copied operand moved the gradients"
    split = SplitSources(stacked[..., :-1, :], shifted[..., -1, :])
    try:
        source_products(split)
    except ValueError as error:
        assert "off 16 bytes" in str(error)
    else:
        raise AssertionError("a misaligned source read in place ran")


def _layout_class(t: torch.Tensor) -> tuple:
    """Shape, strides, contiguity and the address's alignment up to the caching allocator's 512 bytes: what picks a
    torch reduction's or matmul's kernel besides the values."""
    pointer = t.data_ptr()
    return tuple(t.shape), t.stride(), t.is_contiguous(), min(512, pointer & -pointer)


def _in_place_case(rows, sources: int, width: int, dtypes, *, sliced: bool, adversarial: bool, seed: int):
    """``(blocks, partial)`` of one call in ``dtypes``: the blocks sliced from a stack one source wider where
    ``sliced``, as the message read's are; adversarial values, subnormal ones among them, on bf16 and fp32 alone,
    which hold their scales."""
    generator = torch.Generator(device=DEV).manual_seed(seed)
    stack_sources = sources if sliced else sources - 1
    stack = torch.randn(*rows, stack_sources, width, generator=generator, device=DEV)
    partial = torch.randn(*rows, width, generator=generator, device=DEV)
    if adversarial:
        # 2^-130 lands a unit normal value among bf16's and fp32's subnormals, which a flush to zero would lose.
        stack, partial = (_scatter_scales(t, LAUNCH_LARGE, generator, 2.0**-130) for t in (stack, partial))
    return stack.to(dtypes[0])[..., stack_sources - (sources - 1) :, :], partial.to(dtypes[1])


def _in_place_misses(label: str, blocks: torch.Tensor, partial: torch.Tensor, eps: float) -> list[str]:
    """The forward read in place against the stacked path: the squares, the factor torch's row mean gives over them
    and the normalized sources, in values and in layout."""
    stacked = torch.cat([blocks, partial.unsqueeze(-2)], dim=-2).float()
    want_squares = stacked.square()
    want_rstd = row_rstd(stacked, eps)
    want_normed = stacked * want_rstd
    sources = SplitSources(blocks, partial)
    squares = source_products(sources)
    rstd = rstd_of_squares(squares, eps)
    normed = source_products(sources, rstd)
    pairs = {"squares": (squares, want_squares), "factor": (rstd, want_rstd), "normed": (normed, want_normed)}
    misses = [f"{label}: {name} {report}" for name, (got, want) in pairs.items() if (report := _bit_report(got, want))]
    return misses + [
        f"{label}: {name} laid out {_layout_class(got)} where torch's are {_layout_class(want)}"
        for name, (got, want) in pairs.items()
        if _layout_class(got) != _layout_class(want)
    ]


def test_sources_read_in_place_feed_torch_the_stacked_paths_tensors():
    """The forward read in place against the stacked path, at each of Mini's call sites over 16 and 16,384 tokens (a
    message read on its sliced stack) and over every source count and dtype pair at the widths the kernels read in
    place, on training's and adversarial values: the kernels' squares are ``stacked.square()``'s values in its layout
    (shape, strides, contiguity and the allocator's alignment), so torch's row mean over them gives ``row_rstd``'s
    factor bit for bit, and the normalized sources are ``stacked * rstd``'s in its layout. Red when a kernel rounds a
    square or a product apart from torch's, writes another layout, or reads a source off its cell."""
    eps = _residual(1, MINI_WIDTH).norm.eps
    misses, cases = [], 0
    for index, call in enumerate(MINI_CALLS):
        for rows in ((1, 16), MINI_ROWS):
            for adversarial in (False, True):
                blocks, partial = _in_place_case(
                    rows, call.sources, MINI_WIDTH, (torch.bfloat16, call.partial_dtype), sliced=call.sliced,
                    adversarial=adversarial, seed=index,
                )  # fmt: skip
                misses += _in_place_misses(
                    f"{call.site} n={call.sources} rows={rows} adv={adversarial}", blocks, partial, eps
                )
                cases += 1
    for index, (n_sources, dtypes) in enumerate(itertools.product(SOURCE_COUNTS, DTYPE_PAIRS)):
        width, lead = (64, 128, MINI_WIDTH)[index % 3], LEADS[index % len(LEADS)]
        if math.prod(lead) * n_sources * width > 2**26:
            lead = (1, 37)
        adversarial = index % 2 == 1 and torch.float16 not in dtypes
        blocks, partial = _in_place_case(
            lead, n_sources, width, dtypes, sliced=index % 3 == 0, adversarial=adversarial, seed=100 + index
        )
        misses += _in_place_misses(
            f"n={n_sources} {dtypes} H={width} lead={lead} adv={adversarial}", blocks, partial, eps
        )
        cases += 1
    log(f"  the sources read in place part from the stacked path on {len(misses)} of {cases} calls")
    assert not misses, f"{len(misses)} misses:\n" + "\n".join(misses[:20])


def _compiled_binaries(functions: tuple = _KERNEL_FUNCTIONS) -> int:
    device = torch.cuda.current_device()
    return sum(len(fn.device_caches[device][0]) for fn in functions)


def _clear_kernel_caches() -> None:
    for fn in _KERNEL_FUNCTIONS:
        fn.device_caches.clear()


def _residual(queries, width: int) -> torch.nn.Module:
    """A frozen bf16 Mini residual of ``width``: a decoder one of ``queries`` queries, or the message read."""
    if queries == "message":
        start, end = MINI_LOOP_SPAN
        config = SimpleNamespace(
            hidden_size=width, loop_layer_index_start=start, loop_layer_index_end=end, _attn_implementation="eager"
        )
        module = Inkling2LoopMessageAttentionResidual(config)
    else:
        config = SimpleNamespace(hidden_size=width, _attn_implementation="eager")
        module = Inkling2LoopBlockAttentionResidual(config, num_queries=queries)
    generator = torch.Generator().manual_seed(width)
    torch.nn.init.normal_(module.query, generator=generator)
    return module.to(DEV, torch.bfloat16).requires_grad_(False)


class ResidualCall(NamedTuple):
    """One call of a residual through its patched forward: the leaves the gradients reach, the forward's arguments
    and the seed of the cotangents."""

    leaves: tuple[torch.Tensor, ...]
    arguments: tuple
    seed: int


def _residual_call(module, rows, sources: int, partial_dtype: torch.dtype, needs=(True, True), sliced: bool = False):
    """A call of ``module`` on bf16 blocks, a sliced call's the last ``sources - 1`` of a three-source stack as the
    message read's are, and a partial block in ``partial_dtype``, each leaf taking a gradient as ``needs`` says."""
    message = isinstance(module, Inkling2LoopMessageAttentionResidual)
    width = module.config.hidden_size
    seed = sources * 10 + math.prod(rows)
    generator = torch.Generator(device=DEV).manual_seed(seed)
    stack_sources = 3 if sliced else sources - 1
    stack = torch.randn(*rows, stack_sources, width, generator=generator, device=DEV).to(torch.bfloat16)
    partial = torch.randn(*rows, width, generator=generator, device=DEV).to(partial_dtype)
    stack.requires_grad_(needs[0])
    partial.requires_grad_(needs[1])
    blocks = stack[..., stack_sources - (sources - 1) :, :]
    leaves = tuple(leaf for leaf in (stack, partial) if leaf.requires_grad)
    return ResidualCall(leaves, (module, blocks, partial, *((MINI_LOOP_LAYER,) if message else ())), seed)


def _forward(call: ResidualCall) -> tuple[torch.Tensor, ...]:
    """The call's outputs through its patched forward at the knob's current value."""
    if isinstance(call.arguments[0], Inkling2LoopMessageAttentionResidual):
        return (_message_attention_residual_forward(*call.arguments),)
    return tuple(_block_attention_residual_kernel_forward(*call.arguments))


def _cotangents(call: ResidualCall, outputs) -> list[torch.Tensor]:
    generator = torch.Generator(device=DEV).manual_seed(call.seed + 1)
    return [torch.randn(output.shape, generator=generator, device=DEV) for output in outputs]


def _run_call(call: ResidualCall) -> tuple[torch.Tensor, ...]:
    """The call's outputs and its leaves' gradients."""
    outputs = _forward(call)
    return (*outputs, *torch.autograd.grad(outputs, call.leaves, _cotangents(call, outputs)))


def _adversarial_call(call: ResidualCall) -> ResidualCall:
    """``call`` with its leaves' values times zeros of either sign, tiny, large or unit scales, as the cotangents are."""
    generator = torch.Generator(device=DEV).manual_seed(call.seed + 2)
    with torch.no_grad():
        for leaf in call.leaves:
            leaf.copy_(_scatter_scales(leaf.float(), LAUNCH_LARGE, generator))
    return call


def _adversarial_run(call: ResidualCall) -> tuple[torch.Tensor, ...]:
    """The call's outputs and its leaves' gradients under cotangents holding zeros of either sign, products that
    underflow and subnormals."""
    outputs = _forward(call)
    generator = torch.Generator(device=DEV).manual_seed(call.seed + 1)
    cotangents = [
        _scatter_scales(torch.randn(output.shape, generator=generator, device=DEV), LAUNCH_LARGE, generator)
        for output in outputs
    ]
    return (*outputs, *torch.autograd.grad(outputs, call.leaves, cotangents))


def test_one_source_keeps_its_outer_products_in_cublas():
    """A lone query's call over one source forms no outer product in the kernels: cuBLAS forms both, and its outputs
    and gradients are plain autograd's bit for bit on sources and output gradients holding zeros of either sign,
    products that underflow and subnormals, at ``PREMISE_TOKENS``. Two sources, the control, form them in the
    kernels. Red when a one-source call's products reach the kernels. The log counts the calls on which the
    kernels' rule would have moved a bit, the premise's reach on the gradients."""
    module = _residual(1, MINI_WIDTH)
    formed, misses, moved = {1: set(), 2: set()}, [], 0
    for sources in formed:
        for tokens in PREMISE_TOKENS:
            call = _adversarial_call(_residual_call(module, (1, tokens), sources, torch.float32))
            with knob("0"):
                plain = _adversarial_run(call)
            with (
                knob("1"),
                mock.patch.object(residual_family, "norm_gradient_products", wraps=norm_gradient_products) as launches,
            ):
                fused = _adversarial_run(call)
            formed[sources] |= {isinstance(launch.args[1], OuterProductFactors) for launch in launches.call_args_list}
            misses += [
                f"{sources} sources, {tokens} tokens: {name} {report}"
                for name, got, want in zip(
                    ("output", "blocks' gradient", "partial's gradient"), fused, plain, strict=True
                )
                if (report := _bit_report(got, want))
            ]
            if sources == 1:
                with knob("1"), mock.patch.object(residual_family, "_forms_outer_products", return_value=True):
                    kernels_rule = _adversarial_run(call)
                moved += int(any(_bit_report(got, want) for got, want in zip(kernels_rule, plain, strict=True)))
    log(f"  one source: the kernels' rule would move a bit on {moved} of {len(PREMISE_TOKENS)} token counts")
    assert formed[1] == {False}, f"one source formed its outer products in the kernels: {formed[1]}"
    assert formed[2] == {True}, f"control: two sources formed their outer products in the kernels: {formed[2]}"
    assert not misses, f"{len(misses)} differences from plain autograd:\n" + "\n".join(misses[:10])


def test_no_compile_after_the_warm_up():
    """After the warm-up of Mini's width with and without the outer products for its two dtype pairs, off the fp32
    stack and read in place, calls of one to six sources, one, three and four queries, at token counts 1 to 4,096,
    with every need pattern, a sliced stack, either form of the outer products and the sources stacked or read in
    place compile nothing. Red when a call is specialized on a count, a stride, a pointer or a flag the warm-up does
    not fix."""
    _clear_kernel_caches()
    for outer, (block, partial), split in itertools.product((False, True), MINI_DTYPE_PAIRS, (False, True)):
        warm_block_attention_residual_kernels(torch.device(DEV), MINI_WIDTH, outer, block, partial, split)
    warm = _compiled_binaries()
    # Off the stack: the products' two outer-product forms and the gradients' per dtype pair. Read in place, the
    # sources' dtypes key the products' too, and the forward's two launches per pair.
    assert warm == 2 + 8 * len(MINI_DTYPE_PAIRS), f"the warm-up compiled {warm} binaries"
    with knob("1"), mock.patch.object(residual_family, "_saves_norm_factor", return_value=True):
        for outer, in_place in itertools.product((False, True), ("1", "0")):
            forms = mock.patch.object(
                residual_family, "_forms_outer_products", lambda queries, sources, o=outer: o and queries == 1
            )
            with forms, mock.patch.dict(os.environ, {IN_PLACE_KNOB: in_place}):
                for queries in (1, 3, "message"):
                    module = _residual(queries, MINI_WIDTH)
                    for sources in range(1, 7):
                        for rows in ((1, 1), (1, 2), (1, 37), (2, 4096)):
                            for _, partial_dtype in MINI_DTYPE_PAIRS:
                                for needs in NEEDS:
                                    _run_call(_residual_call(module, rows, sources, partial_dtype, needs))
                    _run_call(_residual_call(module, (2, 37), 3, torch.bfloat16, sliced=True))
    compiled = _compiled_binaries() - warm
    assert compiled == 0, f"{compiled} binaries compiled after the warm-up"


def test_a_removed_warm_up_is_caught_by_the_count():
    """The control of the count above: with no warm-up the first call compiles."""
    _clear_kernel_caches()
    with knob("1"):
        _run_call(_residual_call(_residual(1, MINI_WIDTH), (1, 37), 3, torch.bfloat16))
    assert _compiled_binaries() > 0


def test_finalizing_mini_leaves_nothing_to_compile_in_a_step(small_matmuls: bool):
    """End to end: finalizing tiny Inkling-2-Mini in bf16 with its queries frozen warms the kernels, and a step
    compiles nothing more, its lone queries' outer products formed in the kernels. At a default run's settings
    (``small_matmuls``) the warm-up covers the small matmuls' kernel and the step sums them on it; with
    ``HALO_ATTENTION_RESIDUAL_SMALL_MATMULS=0`` the step leaves them to cuBLAS and the warm-up compiles none of their
    binaries. Red when the family warm-up misses a variant a step meets or compiles small matmuls the step does not
    run, or when no residual of the step runs its backward, its outer products or, at the default, a small matmul on
    the kernels, which would make the count vacuous."""
    settings = defaults if small_matmuls else functools.partial(knob, "1")
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_FAMILIES["inkling2_loop_text"])
    excite_fused_paths(model)
    model.to(DEV, torch.bfloat16)
    for name, param in model.named_parameters():
        if name.endswith("query"):
            param.requires_grad_(False)
    kernel_warmups.register_kernel_warmup(warm_attention_residuals)
    _clear_kernel_caches()
    with settings():
        finalize_loaded_model(model)
    warm = _compiled_binaries()
    assert warm > 0, "finalizing warmed no kernel"
    ordered_warm = _compiled_binaries((kernels._ordered_matmul_kernel,))
    assert (ordered_warm > 0) is small_matmuls, f"finalizing compiled {ordered_warm} small-matmul binaries"
    input_ids = torch.randint(0, model.config.vocab_size, (2, 37), device=DEV)
    with (
        settings(),
        mock.patch.object(residual_family, "attention_residual_backward", wraps=attention_residual_backward) as calls,
        mock.patch.object(residual_family, "norm_gradient_products", wraps=norm_gradient_products) as launches,
        mock.patch.object(residual_family, "ordered_matmul", wraps=kernels.ordered_matmul) as ordered,
    ):
        model(input_ids=input_ids, labels=input_ids, use_cache=False).loss.backward()
    assert calls.call_count > 0, "no residual of the step ran its backward on the kernels"
    assert (ordered.call_count > 0) is small_matmuls, f"{ordered.call_count} small matmuls on the kernel in the step"
    formed = sum(isinstance(call.args[1], OuterProductFactors) for call in launches.call_args_list)
    assert formed > 0, "no backward formed its outer products in the kernels"
    assert _compiled_binaries() == warm, f"{_compiled_binaries() - warm} binaries compiled in the step"


def test_the_predicate_admits_frozen_cuda_calls_only():
    """The family predicate on real CUDA tensors: Inkling-2-Mini's frozen bf16 residual takes the kernel backward, and
    autocast, a trained query or the knob off keep plain autograd. Red when a device or dtype check misreads a CUDA
    tensor."""
    module = _residual(3, 1000)
    _, blocks, partial = _residual_call(module, (2, 37), 4, torch.float32).arguments
    query = module.query.view(-1, 1000)
    with knob("1"):
        assert is_attention_residual_fusable(module, blocks, partial, query)
        with torch.autocast(DEV, dtype=torch.bfloat16):
            assert not is_attention_residual_fusable(module, blocks, partial, query)
        module.query.requires_grad_(True)
        assert not is_attention_residual_fusable(module, blocks, partial, module.query.view(-1, 1000))
        module.query.requires_grad_(False)
    with knob("0"):
        assert not is_attention_residual_fusable(module, blocks, partial, query)


def _pass_forward(call: ResidualCall) -> tuple[torch.Tensor, ...]:
    """A message read's call as a later pass makes it: every looped layer's read off the call's tensors in upstream's
    order, so the reads share their norm as a step's do."""
    module, blocks, partial, _ = call.arguments
    looped = module.query.shape[0]
    return tuple(_message_attention_residual_forward(module, blocks, partial, layer) for layer in range(looped))


def _timed_call(call: ResidualCall) -> tuple[float, float]:
    """Median forward and backward milliseconds of one call at the knob's current value over ``TIMED_REPS`` runs
    after ``WARM_REPS``, by CUDA events, so a gap the host leaves between launches counts; a message read's as its
    share of one later pass's reads."""
    module = call.arguments[0]
    message = isinstance(module, Inkling2LoopMessageAttentionResidual)
    forward_of, reads = (_pass_forward, module.query.shape[0]) if message else (_forward, 1)
    cotangents = _cotangents(call, forward_of(call))
    forward, backward = [], []
    for rep in range(WARM_REPS + TIMED_REPS):
        events = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
        events[0].record()
        outputs = forward_of(call)
        events[1].record()
        torch.autograd.grad(outputs, call.leaves, cotangents)
        events[2].record()
        torch.cuda.synchronize()
        if rep >= WARM_REPS:
            forward.append(events[0].elapsed_time(events[1]))
            backward.append(events[1].elapsed_time(events[2]))
    return statistics.median(forward) / reads, statistics.median(backward) / reads


def _mini_inputs(call: MiniCall):
    return _residual_call(
        _residual("message" if call.sliced else call.queries, MINI_WIDTH),
        MINI_ROWS,
        call.sources,
        call.partial_dtype,
        sliced=call.sliced,
    )


def _agrees(call: ResidualCall) -> bool:
    """Whether the kernel path's outputs and gradients are plain autograd's bit for bit on ``call``."""
    with knob("0"):
        plain = _run_call(call)
    with knob("1"):
        fused = _run_call(call)
    return not any(_bit_report(f, p) for f, p in zip(fused, plain, strict=True))


def test_mini_call_sites_timed(metrics: dict):
    """Milliseconds per call at each of Mini's call sites over 16,384 tokens, kernel path against plain autograd, a
    lone query's outer products left to cuBLAS and the forward's sources stacked in fp32 rather than read in place,
    and the per-step totals weighted by forwards and count. Its check is that each timed call's gradients are
    autograd's bit for bit; the timings are metrics, not bounds."""
    cublas = functools.partial(mock.patch.object, residual_family, "_forms_outer_products", return_value=False)
    stacked = functools.partial(mock.patch.dict, os.environ, {IN_PLACE_KNOB: "0"})
    variants = {
        "kernel": ("1", contextlib.nullcontext),
        "plain": ("0", contextlib.nullcontext),
        "kernel, cuBLAS outer products": ("1", cublas),
        "kernel, stacked sources": ("1", stacked),
    }
    totals = dict.fromkeys(variants, 0.0)
    log(f"  {'site':<16} n q  partial   " + "   ".join(f"{name} fwd/bwd ms" for name in variants))
    for call in MINI_CALLS:
        inputs = _mini_inputs(call)
        assert _agrees(inputs), f"{call}: the timed kernel path's gradients are off autograd's"
        key, cells = f"{call.site}.n{call.sources}.q{call.queries}", []
        for name, (mode, forms) in variants.items():
            with knob(mode), forms():
                forward, backward = _timed_call(inputs)
            metrics[f"ms.{key}.{name}.fwd"], metrics[f"ms.{key}.{name}.bwd"] = forward, backward
            totals[name] += call.count * (call.forwards * forward + backward)
            cells.append(f"{forward:7.3f} / {backward:7.3f}")
        partial_name = str(call.partial_dtype).removeprefix("torch.")
        log(f"  {call.site:<16} {call.sources} {call.queries}  {partial_name:<8}  " + "   ".join(cells))
    for name, total in totals.items():
        metrics[f"ms_per_step.{name}"] = total
    metrics["retained"] = totals["kernel"] / totals["plain"]
    log("  per step: " + ", ".join(f"{name} {total:.1f} ms" for name, total in totals.items()))


def test_tile_and_warp_sweep(metrics: dict):
    """Backward milliseconds of the kernel path per row block and warp count at Mini's widest calls, the inputs to
    the choice of ``_BLOCK_ROWS`` and ``_WARPS``. A configuration that fails to build is recorded, not raised; one that
    builds must keep autograd's gradients bit for bit."""
    for call in SWEEP_CALLS:
        inputs = _mini_inputs(call)
        with knob("0"):
            plain = _timed_call(inputs)
        label = f"{call.site} n={call.sources} q={call.queries}"
        log(f"  {label}: plain autograd backward {plain[1]:.3f} ms")
        for block_rows in SWEEP_BLOCK_ROWS:
            for warps in SWEEP_WARPS:
                key = f"sweep.{label}.rows{block_rows}.warps{warps}"
                _clear_kernel_caches()
                with (
                    mock.patch.object(kernels, "_BLOCK_ROWS", block_rows),
                    mock.patch.object(kernels, "_WARPS", warps),
                ):
                    try:
                        agrees = _agrees(inputs)
                        with knob("1"):
                            backward = _timed_call(inputs)[1]
                    except OutOfResources as error:
                        metrics[f"{key}.error"] = str(error)
                        log(f"    rows {block_rows:2d} warps {warps}: failed to build ({error})")
                        continue
                assert agrees, f"{key}: the gradients are off autograd's"
                metrics[f"{key}.bwd"] = backward
                log(f"    rows {block_rows:2d} warps {warps}: {backward:.3f} ms")
    _clear_kernel_caches()


@gpu_test_main(exact_world_size=1, prefix="block_attention_residual_kernels", partial_state=False)
def run(ctx) -> dict:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--part", choices=("checks", "timing"), default="checks")
    args = parser.parse_args()
    if not is_hopper_gpu():
        # The launcher reads exit 0 with a SKIP line as a skip.
        log("SKIP: the attention residual's kernels serve Inkling-2-Mini on Hopper alone")
        sys.exit(0)
    # Full fp32, as model loading pins it for a run and the Hopper rule requires.
    torch.backends.cuda.matmul.allow_tf32 = False
    checks: dict[str, bool] = {}
    metrics: dict = {}
    if args.part == "timing":
        record_check(checks, "mini_call_sites_timed", lambda: test_mini_call_sites_timed(metrics))
        record_check(checks, "tile_and_warp_sweep", lambda: test_tile_and_warp_sweep(metrics))
        return {"checks": checks, "metrics": metrics}
    record_check(checks, "p3_cublas_outer_products", test_cublas_rounds_a_lone_querys_outer_products_as_the_kernels_do)
    record_check(checks, "one_source_in_cublas", test_one_source_keeps_its_outer_products_in_cublas)
    record_check(checks, "written_out_norm", test_the_written_out_norm_is_the_norm_calls_bits)
    record_check(checks, "launches_are_torch_forms", test_each_launch_is_its_torch_form_bit_for_bit)
    record_check(checks, "restrided_cast_copy_caught", test_a_cast_copy_in_contiguous_strides_is_caught)
    record_check(checks, "misaligned_operands", test_misaligned_operands_are_copied_and_misaligned_outputs_refused)
    record_check(checks, "in_place_forward", test_sources_read_in_place_feed_torch_the_stacked_paths_tensors)
    record_check(checks, "no_compile_after_warm_up", test_no_compile_after_the_warm_up)
    record_check(checks, "removed_warm_up_compiles", test_a_removed_warm_up_is_caught_by_the_count)
    record_check(
        checks, "finalizing_mini_warms", lambda: test_finalizing_mini_leaves_nothing_to_compile_in_a_step(True)
    )
    record_check(
        checks,
        "finalizing_mini_warms_small_matmuls_off",
        lambda: test_finalizing_mini_leaves_nothing_to_compile_in_a_step(False),
    )
    record_check(checks, "predicate_on_cuda", test_the_predicate_admits_frozen_cuda_calls_only)
    return {"checks": checks, "metrics": metrics}


if __name__ == "__main__":
    run()
