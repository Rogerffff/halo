#!/usr/bin/env python
"""Inkling 2's head-vector norm kernels against upstream's modules on CUDA. First the premises their bit-for-bit claim
rests on: each instruction alone against the torch CUDA op it stands for (on every fp32 input where one operand
suffices), the op-by-op mirror against upstream's autograd, and torch's reductions meeting upstream's tensors in every
layout; then output and gradient, bits and layout, for the four norms over the shape list, Inkling-2-Mini's calls,
every bf16 input, extreme cotangents and the kernels' input forms under every gradient layout; forward-only calls,
repeatability, saved bytes and time, compiles after the warm-up, faults that must turn the comparison red, and the
patched modules' dispatch, which leaves every other input form to upstream and Inkling-2-Small's classes to it
whole."""

import contextlib
import os
import sys
import time
from typing import NamedTuple
from unittest import mock

import torch
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling
import triton
import triton.language as tl
from transformers.models.inkling2.configuration_inkling2 import Inkling2TextConfig
from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig

from halo.hardware import is_hopper_gpu
from halo.kernels import head_vector_norm as kernels
from halo.kernels.head_vector_norm import (
    CLIP_EPS,
    _clip_terms,
    head_vector_l2_clip,
    head_vector_rms_norm,
    warm_head_vector_norm_kernels,
)
from halo.kernels.lowp.fake_quant_triton import mul_rn
from halo.kernels.rounded_arithmetic import add_rn, div_rn, fp32_reciprocal
from halo.models.families import inkling2_head_norm as family
from halo.models.families.inkling2 import UPSTREAM_HEAD_NORM_FORWARDS, apply_inkling2_patches
from tests.common.harness import gpu_test_main, record_check
from tests.common.inkling2 import TINY_INKLING2_TEXT
from tests.common.rank_log import log
from tests.cpu.models.head_vector_norm_reference import (
    GRADIENT_LAYOUTS,
    KERNEL_INPUT_FORMS,
    NORM_KINDS,
    UPSTREAM_INPUT_FORMS,
    ReductionRecorder,
    build_upstream_head_norm,
    cotangent,
    head_vectors,
    layout_of,
    mirror_clip,
    mirror_clip_backward,
    mirror_rms,
    mirror_rms_backward,
    off_alignment,
)
from tests.cpu.models.inkling2_excitation import TINY_INKLING2_CLIPPING
from tests.cpu.models.softcapped_glu_reference import bf16_patterns, bits_equal, mismatch_report, saved_tensor_bytes

DEVICE = torch.device("cuda")
BF16 = torch.bfloat16
KNOB = "HALO_INKLING2_NORM_KERNELS"
MINI = Inkling2LoopTextConfig()
EPS = MINI.rms_norm_eps
# The releases' query/key and relative-state widths, then the tiny models'.
WIDTHS = (MINI.head_dim, MINI.d_rel, TINY_INKLING2_TEXT["head_dim"], TINY_INKLING2_TEXT["d_rel"])
# The releases' clip thresholds, then the tiny models'.
THRESHOLDS = (
    MINI.qk_l2_clip_threshold,
    MINI.rel_l2_clip_threshold,
    TINY_INKLING2_CLIPPING["qk_l2_clip_threshold"],
    TINY_INKLING2_CLIPPING["rel_l2_clip_threshold"],
)
# A log-scaling floor below the shape list's positions, so the log scale is not one.
N_FLOOR = TINY_INKLING2_CLIPPING["log_scaling_n_floor"]
# The shape list: batch x length, each at a head count of its own and at every width.
LENGTHS = (1, 2, 3, 7, 31, 37, 127, 128, 129, 1000, 1025, 4097)
BATCHES = (1, 2, 3, 16)
# One Inkling-2-Mini attention call's tokens.
MINI_TOKENS = 16384
# Every fp32 bit pattern, the exhaustive premises' count per sweep.
EVERY_FP32 = 1 << 32
CLASS_NAMES = ("L2Clip", "ScaledL2Clip", "LogScaledL2Clip", "UnweightedRMSNorm")
FORMS = tuple(KERNEL_INPUT_FORMS)
INPUT_FORMS = KERNEL_INPUT_FORMS | UPSTREAM_INPUT_FORMS
# The form of every norm input on a row of one document: a view of a projection's or convolution's contiguous output.
MODEL_FORM = "token-major view"
# The norm classes of Inkling-2-Mini, which the patches send to the kernels, and of Inkling-2-Small, left upstream's.
MINI_CLASSES = (inkling2_loop_modeling, "Inkling2Loop", Inkling2LoopTextConfig)
SMALL_CLASSES = (inkling2_modeling, "Inkling2", Inkling2TextConfig)
TIMING_WARMUPS, TIMING_REPEATS = 3, 20
_PROBE_BLOCK = 1024
_FP32_SWEEP_CHUNK = 1 << 26
_PARTNERS = 128
_KERNEL_FUNCTIONS = (
    kernels._head_norm_staging_kernel,
    kernels._head_norm_fwd_kernel,
    kernels._head_norm_bwd_product_kernel,
    kernels._head_norm_bwd_kernel,
)


@triton.jit
def _clip_terms_probe(t_ptr, terms_ptr, n, eps, threshold, BLOCK: tl.constexpr):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    t = tl.load(t_ptr + offs, mask=mask, other=0.0)
    reciprocal, p, f = _clip_terms(t, eps, threshold)
    tl.store(terms_ptr + offs, add_rn(t, eps), mask=mask)
    tl.store(terms_ptr + n + offs, reciprocal, mask=mask)
    tl.store(terms_ptr + 2 * n + offs, p, mask=mask)
    tl.store(terms_ptr + 3 * n + offs, f, mask=mask)


@triton.jit
def _unary_probe(x_ptr, rounded_ptr, square_ptr, cube_ptr, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    tl.store(rounded_ptr + offs, x.to(rounded_ptr.dtype.element_ty), mask=mask)
    square = mul_rn(x, x)
    tl.store(square_ptr + offs, square, mask=mask)
    tl.store(cube_ptr + offs, mul_rn(square, x), mask=mask)


@triton.jit
def _scalar_product_probe(x_ptr, out_ptr, n, factor, BLOCK: tl.constexpr):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    tl.store(out_ptr + offs, mul_rn(tl.load(x_ptr + offs, mask=mask, other=0.0), factor), mask=mask)


@triton.jit
def _binary_probe(a_ptr, b_ptr, out_ptr, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    a = tl.load(a_ptr + offs, mask=mask, other=0.0)
    b = tl.load(b_ptr + offs, mask=mask, other=1.0)
    zero = tl.full([], 0.0, tl.float32)
    tl.store(out_ptr + offs, mul_rn(a, b), mask=mask)
    tl.store(out_ptr + n + offs, div_rn(a, b), mask=mask)
    tl.store(out_ptr + 2 * n + offs, add_rn(a, b), mask=mask)
    tl.store(out_ptr + 3 * n + offs, tl.where(b == zero, zero, div_rn(a, b)), mask=mask)


def _grid(n: int) -> tuple[int]:
    return (triton.cdiv(n, _PROBE_BLOCK),)


def _every_fp32():
    """Every fp32 bit pattern, in chunks."""
    for lo in range(-(1 << 31), 1 << 31, _FP32_SWEEP_CHUNK):
        yield (
            torch.arange(lo, lo + _FP32_SWEEP_CHUNK, device=DEVICE, dtype=torch.int64)
            .to(torch.int32)
            .view(torch.float32)
        )


def _tally(tally: dict, name: str, got, want, inputs: dict) -> None:
    """Add ``got``'s entries that differ in bits from ``want`` (NaN matching NaN) to ``tally[name]``, keeping the first
    ones met."""
    differ = int((~bits_equal(got, want)).sum().item())
    entry = tally.setdefault(name, {"mismatched": 0, "first": []})
    entry["mismatched"] += differ
    if differ and not entry["first"]:
        entry["first"] = mismatch_report(got, want, inputs, limit=3)["first"]


def _assert_tally(tally: dict, metrics: dict, key: str) -> None:
    metrics[key] = tally
    failures = [
        f"{name}: {e['mismatched']} differ, first {e['first']}" for name, e in tally.items() if e["mismatched"]
    ]
    assert not failures, f"{len(failures)} ops differ:\n  " + "\n  ".join(failures[:12])


def _assert_none(failures: list[str]) -> None:
    assert not failures, f"{len(failures)} differences:\n  " + "\n  ".join(failures[:12])


def test_premise_a_clip_terms_on_every_fp32(metrics: dict) -> None:
    """The clip's per-vector terms on every fp32 norm at each threshold: ``norm + 1e-6`` (the literal rounded to
    fp32), torch's reciprocal, ``threshold / (norm + 1e-6)`` (``Tensor.__rtruediv__``: the reciprocal times the
    threshold rounded to fp32) and ``clamp(max=1.0)``, which keeps a NaN. Red if an instruction rounds, flushes a
    subnormal or treats a NaN otherwise than torch's CUDA op."""
    tally: dict = {}
    eps = kernels._fp32(CLIP_EPS)
    swept = 0
    for threshold in THRESHOLDS:
        for t in _every_fp32():
            n = t.numel()
            swept += n
            terms = torch.empty(4, n, device=DEVICE)
            _clip_terms_probe[_grid(n)](t, terms, n, eps, kernels._fp32(threshold), BLOCK=_PROBE_BLOCK)
            total = t + CLIP_EPS
            p = threshold / total
            want = (total, torch.reciprocal(total), p, p.clamp(max=1.0))
            for name, got, expected in zip(("sum", "reciprocal", "p", "f"), terms.unbind(0), want, strict=True):
                _tally(tally, f"threshold={threshold}.{name}", got, expected, {"norm": t})
    metrics["premise_a.values_swept"] = swept
    assert swept == len(THRESHOLDS) * EVERY_FP32, f"premise a swept {swept} values"
    _assert_tally(tally, metrics, "premise_a")


def test_premise_b_rounding_square_and_cube_on_every_fp32(metrics: dict) -> None:
    """On every fp32 value: the store to bf16 (round to nearest even, subnormals kept) against
    ``Tensor.to(torch.bfloat16)``; ``u * u`` against ``u.square()``, the tensor the RMS norm's mean reduces; and
    ``(r * r) * r`` against ``r.pow(3)``, ``RsqrtBackward0``'s cube."""
    tally: dict = {}
    swept = 0
    for x in _every_fp32():
        n = x.numel()
        swept += n
        rounded = torch.empty(n, device=DEVICE, dtype=BF16)
        square, cube = torch.empty_like(x), torch.empty_like(x)
        _unary_probe[_grid(n)](x, rounded, square, cube, n, BLOCK=_PROBE_BLOCK)
        _tally(tally, "to bf16", rounded, x.to(BF16), {"x": x})
        _tally(tally, "square", square, x.square(), {"x": x})
        _tally(tally, "cube", cube, x.pow(3), {"x": x})
    metrics["premise_b.values_swept"] = swept
    assert swept == EVERY_FP32, f"premise b swept {swept} values"
    _assert_tally(tally, metrics, "premise_b")


def _scalar_cases() -> dict:
    """Each multiply of the kernels by a scalar, the factor it takes and the torch op of upstream's graph it stands
    for."""
    cases = {
        "neg (ReciprocalBackward0)": (-1.0, torch.neg),
        "times -0.5 (RsqrtBackward0)": (-0.5, lambda x: -0.5 * x),
        "times 2.0 (PowBackward0)": (2.0, lambda x: 2.0 * x),
    }
    for width in WIDTHS:
        cases[f"divided by {width} (MeanBackward1)"] = (fp32_reciprocal(width), lambda x, w=width: x / w)
    for threshold in THRESHOLDS:
        cases[f"times {threshold} (MulBackward1)"] = (kernels._fp32(threshold), lambda x, t=threshold: x * t)
    return cases


def test_premise_c_scalar_multiplies_on_every_fp32(metrics: dict) -> None:
    """On every fp32 value: negation as a multiply by -1, the rsqrt backward's -0.5, the square's backward's 2.0, the
    mean backward's division by a power-of-two width as a multiply by its reciprocal, and the threshold's multiply."""
    tally: dict = {}
    cases = _scalar_cases()
    swept = 0
    for x in _every_fp32():
        n = x.numel()
        swept += n
        out = torch.empty_like(x)
        for name, (factor, op) in cases.items():
            _scalar_product_probe[_grid(n)](x, out, n, factor, BLOCK=_PROBE_BLOCK)
            _tally(tally, name, out, op(x), {"x": x})
    metrics["premise_c.values_swept"] = swept
    assert swept == EVERY_FP32, f"premise c swept {swept} values"
    _assert_tally(tally, metrics, "premise_c")


def _operand_pairs() -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """Every bf16 value (as fp32) against each of 128 partners and the reverse, then 2**24 random fp32 bit patterns
    paired. The partners: zeros of both signs, subnormals, the smallest normal, the largest finite, infinities, NaN,
    then a Gaussian spread from 1e-40 to 1e38."""
    generator = torch.Generator(device=DEVICE).manual_seed(4)
    patterns = bf16_patterns(DEVICE).float()
    specials = torch.tensor(
        [0.0, -0.0, 1e-45, -1e-45, 1e-39, 1.17549435e-38, 3.4028235e38, float("inf"), -float("inf"), float("nan")],
        device=DEVICE,
    )
    count = _PARTNERS - specials.numel()
    body = torch.randn(count, generator=generator, device=DEVICE) * torch.logspace(-40, 38, count, device=DEVICE)
    partners = torch.cat([specials, body])
    swept = patterns[:, None].expand(-1, _PARTNERS).reshape(-1)
    fixed = partners[None, :].expand(patterns.numel(), -1).reshape(-1)
    bits = torch.randint(-(1 << 31), 1 << 31, (2, 1 << 24), generator=generator, device=DEVICE, dtype=torch.int64)
    random = bits.to(torch.int32).view(torch.float32)
    return {"every bf16 by partner": (swept, fixed), "partner by every bf16": (fixed, swept), "random": tuple(random)}


def test_premise_d_tensor_products_quotients_and_sums(metrics: dict) -> None:
    """``a * b``, ``a / b``, ``a + b`` and the vector norm backward's ``(a / b).masked_fill_(b == 0, 0)`` against the
    kernels' instructions. Red if torch's CUDA kernels contracted, flushed or divided otherwise than IEEE
    round-to-nearest."""
    tally: dict = {}
    pairs = {}
    for label, (a, b) in _operand_pairs().items():
        a, b = a.contiguous(), b.contiguous()
        n = a.numel()
        pairs[label] = n
        out = torch.empty(4, n, device=DEVICE)
        _binary_probe[_grid(n)](a, b, out, n, BLOCK=_PROBE_BLOCK)
        want = (a * b, a / b, a + b, (a / b).masked_fill_(b == 0, 0))
        for name, got, expected in zip(("product", "quotient", "sum", "norm ratio"), out.unbind(0), want, strict=True):
            _tally(tally, f"{label}.{name}", got, expected, {"a": a, "b": b})
    metrics["premise_d.pairs"] = pairs
    _assert_tally(tally, metrics, "premise_d")


class _Operands(NamedTuple):
    x: torch.Tensor
    grad: torch.Tensor
    scale: torch.Tensor
    positions: torch.Tensor
    tau: torch.Tensor
    config: Inkling2LoopTextConfig


def _vectors(batch, length, heads, width, *, seed, magnitude=1.0) -> torch.Tensor:
    return head_vectors(batch, length, heads, width, seed=seed, device=DEVICE, scale=magnitude)


def _log_scale(positions: torch.Tensor, config) -> torch.Tensor:
    """The ``[B or 1, N]`` log scale as the patched forward takes it: upstream's log scale of a one."""
    module = inkling2_loop_modeling.Inkling2LoopLogScale(config)
    return module(torch.ones((), device=DEVICE), positions).reshape(positions.shape)


def _operands(x, *, seed, layout="token-major", tau_rows=1, n_floor=N_FLOOR, grad=None) -> _Operands:
    """``x``'s cotangent in ``layout``, a scale near one, and positions of one row or one per batch row (each row
    starting further on) with their log scale."""
    batch, length, heads, width = x.shape
    generator = torch.Generator(device=DEVICE).manual_seed(seed)
    grad = cotangent(x.shape, seed=seed + 1, device=DEVICE) if grad is None else grad
    scale = 1 + 0.3 * torch.randn(heads, width, generator=generator, device=DEVICE)
    rows = 1 if tau_rows == 1 else batch
    positions = torch.arange(length, device=DEVICE)[None] + 3 * torch.arange(rows, device=DEVICE)[:, None]
    config = Inkling2LoopTextConfig(log_scaling_n_floor=n_floor)
    return _Operands(x, GRADIENT_LAYOUTS[layout](grad), scale, positions, _log_scale(positions, config), config)


def _threshold(width: int) -> float:
    """Near the median norm of ``head_vectors`` at ``width``, so some vectors clip and some do not."""
    return 0.8 * width**0.5


def _kernel(kind, ops: _Operands, threshold):
    if kind == "rms_norm":
        return lambda x: head_vector_rms_norm(x, EPS)
    scale = None if kind == "l2_clip" else ops.scale
    tau = ops.tau if kind == "log_scaled_l2_clip" else None
    return lambda x: head_vector_l2_clip(x, threshold, scale, tau)


def _upstream(kind, ops: _Operands, threshold):
    norm = build_upstream_head_norm(
        kind, *ops.x.shape[-2:], threshold=threshold, scale=ops.scale, config=ops.config, eps=EPS, device=DEVICE
    )
    return lambda x: norm(x, ops.positions)


def _vjp(forward, x, grad, form: str = "token-major"):
    """``forward``'s output on a fresh leaf of ``x``'s values taken in ``form``, and the gradient ``grad`` sends to the
    tensor the form observes (the norm's input, or the ``[B, N, H * D]`` source of a merged-heads view) as it arrives,
    strides and all."""
    observed, norm_input = INPUT_FORMS[form](x.detach().clone().requires_grad_())
    grads = []
    observed.register_hook(grads.append)
    out = forward(norm_input)
    out.backward(grad)
    return out.detach(), grads[0]


def _compare(label: str, got, want, inputs: dict, metrics: dict, *, layouts: bool = False) -> list[str]:
    """One line per output (the norm's, then the gradient) that differs in bits, or under ``layouts`` in the layout of
    its entries, its report in ``metrics``."""
    failures = []
    for name, a, b in zip(("out", "dx"), got, want, strict=True):
        if a.shape != b.shape or a.dtype != b.dtype:
            failures.append(f"{label} {name}: {tuple(a.shape)} {a.dtype} against {tuple(b.shape)} {b.dtype}")
            continue
        if layouts and layout_of(a) != layout_of(b):
            failures.append(f"{label} {name}: laid out {layout_of(a)}, upstream {layout_of(b)}")
        report = mismatch_report(a, b, inputs)
        if report["mismatched"]:
            metrics[f"{label}.{name}"] = report
            failures.append(
                f"{label} {name}: {report['mismatched']} of {report['total']} differ, first {report['first'][:2]}"
            )
    return failures


def _bitwise(label: str, kind, ops: _Operands, threshold, metrics: dict, form: str = "token-major") -> list[str]:
    """Output and observed gradient against upstream's, in bits and in layout."""
    got = _vjp(_kernel(kind, ops, threshold), ops.x, ops.grad, form)
    want = _vjp(_upstream(kind, ops, threshold), ops.x, ops.grad, form)
    return _compare(label, got, want, {"x": ops.x, "grad": ops.grad}, metrics, layouts=True)


def _clipped_share(ops: _Operands, threshold) -> float:
    norms = torch.linalg.vector_norm(ops.x.float() * ops.scale, dim=-1)
    return (norms > threshold).float().mean().item()


def test_premise_e_the_mirror_is_upstream_on_cuda(metrics: dict) -> None:
    """Without Triton: the mirror, each step one torch op and the backward written node by node, against upstream's
    autograd on CUDA for each norm and three gradient layouts. The kernels then need reproduce only each op, and a
    failure of their comparison has data on which side moved."""
    failures = []
    for shape in ((2, 37, 3, 128), (1, 129, 5, 16), (3, 7, 2, 32), (2, 9, 3, 4)):
        x = _vectors(*shape, seed=sum(shape))
        threshold = _threshold(shape[-1])
        for layout in ("token-major", "head-major", "expanded"):
            ops = _operands(x, seed=sum(shape) + 1, layout=layout, tau_rows=shape[0])
            for kind in NORM_KINDS:
                want = _vjp(_upstream(kind, ops, threshold), x, ops.grad)
                if kind == "rms_norm":
                    out, stat = mirror_rms(x, EPS)
                    dx = mirror_rms_backward(x, ops.grad, stat)
                else:
                    scale = None if kind == "l2_clip" else ops.scale
                    tau = ops.tau if kind == "log_scaled_l2_clip" else None
                    out, stat = mirror_clip(x, threshold, scale, tau)
                    dx = mirror_clip_backward(x, ops.grad, stat, threshold, scale, tau)
                failures += _compare(f"mirror {kind} {shape} {layout}", (out, dx), want, {"x": x}, metrics)
    _assert_none(failures)


def _recorded_reductions(forward, ops: _Operands, form: str) -> list[tuple]:
    with ReductionRecorder() as recorder:
        _vjp(forward, ops.x, ops.grad, form)
    return recorder.records


def _reduction_differences(label: str, got: list[tuple], want: list[tuple]) -> list[str]:
    """Where the kernels' reductions met other inputs than upstream's: another op, layout or alignment, or other bits."""
    if [record[:3] for record in got] != [record[:3] for record in want]:
        return [f"{label}: the kernels reduce {[r[:3] for r in got]}, upstream {[r[:3] for r in want]}"]
    return [
        f"{label}: {op}'s input differs in bits"
        for (op, *_, a), (*_, b) in zip(got, want, strict=True)
        if not bits_equal(a, b).all()
    ]


def test_premise_f_torch_reduces_upstreams_tensors(metrics: dict) -> None:
    """Each reduction the kernels leave to torch (the clip's vector norm, the RMS norm's mean, the backward's sum) meets
    the bits, sizes, strides and 16-byte alignment of the tensor upstream's autograd reduces at that step, recorded at
    the dispatcher on CUDA, for each input form the kernels take under every gradient layout; so torch returns
    upstream's statistic and sum. The control: the backward's product written contiguous must differ from upstream on a
    non-contiguous gradient."""
    failures, cases = [], 0
    for shape in ((1, 1024, MINI.num_key_value_heads, MINI.head_dim), (3, 129, 5, 16), (2, 9, 4, 4), (2, 7, 3, 1)):
        x = _vectors(*shape, seed=sum(shape))
        threshold = _threshold(shape[-1])
        for form in KERNEL_INPUT_FORMS:
            for layout in GRADIENT_LAYOUTS:
                ops = _operands(x, seed=sum(shape) + 1, layout=layout, tau_rows=shape[0])
                for kind in NORM_KINDS:
                    got = _recorded_reductions(_kernel(kind, ops, threshold), ops, form)
                    want = _recorded_reductions(_upstream(kind, ops, threshold), ops, form)
                    failures += _reduction_differences(f"{shape} {form} {layout} {kind}", got, want)
                    cases += 1
    metrics["premise_f.cases"] = cases
    _assert_none(failures)
    ops = _operands(_vectors(2, 9, 4, 16, seed=3), seed=4, layout="head-major")
    backward_strides = kernels._backward_strides

    def contiguous_product(shape, *arguments):
        return torch.empty(shape, device="meta").stride(), backward_strides(shape, *arguments)[1]

    with mock.patch.object(kernels, "_backward_strides", contiguous_product):
        got = _recorded_reductions(_kernel("l2_clip", ops, 1.0), ops, "token-major")
    want = _recorded_reductions(_upstream("l2_clip", ops, 1.0), ops, "token-major")
    assert _reduction_differences("control", got, want), "control: a contiguous product went unnoticed"


def test_the_shape_list_bit_for_bit(metrics: dict) -> None:
    """Every batch x length of the shape list at every width, each at a head count of its own, an input form of its
    own, the gradient in one of the model's two layouts and the log scale of one row or one per batch row. Red if a
    mask, an int64 offset, the grid's edge or the walk of a tensor's dimensions drops or misplaces an element."""
    failures, clipped = [], []
    for width in WIDTHS:
        threshold = _threshold(width)
        for batch in BATCHES:
            for length in LENGTHS:
                heads = 1 + (batch * length + width) % 5
                seed = width * 100_000 + batch * 10_000 + length
                ops = _operands(
                    _vectors(batch, length, heads, width, seed=seed),
                    seed=seed + 1,
                    layout=("token-major", "head-major")[length % 2],
                    tau_rows=batch if length % 3 == 0 else 1,
                )
                clipped.append(_clipped_share(ops, threshold))
                form = FORMS[(batch + length) % len(FORMS)]
                for kind in NORM_KINDS:
                    failures += _bitwise(
                        f"shape[{batch}x{length}x{heads}x{width}] {form} {kind}", kind, ops, threshold, metrics, form
                    )
    share = sum(clipped) / len(clipped)
    metrics["shape_list.clipped_share"] = share
    _assert_none(failures)
    assert 0.1 < share < 0.9, f"{share:.1%} of the vectors clipped: the clip's two branches are not both run"


def _mini_calls(batch: int, length: int) -> tuple:
    """Inkling-2-Mini's norm calls on rows of one document: ``(label, kind, operands, threshold, gradient layout)``, a
    full-attention layer's four and a sliding layer's key and value, whose static convolution writes a contiguous
    ``[B, N, C]``. Each input is a view of contiguous merged heads (``MODEL_FORM``), the query and relative states log
    scaled at the release's floor, the norms spread around the threshold, and each gradient in the layout it reaches
    its norm in (head-major from ``inkling2_relative_flex`` for query, key and value; token-major from the relative
    bias's matmul)."""
    qk, rel = MINI.qk_l2_clip_threshold, MINI.rel_l2_clip_threshold
    heads, kv_heads, swa_kv_heads = MINI.num_attention_heads, MINI.num_key_value_heads, MINI.swa_num_key_value_heads
    calls = []
    for label, kind, call_heads, call_width, threshold, layout in (
        ("query", "log_scaled_l2_clip", heads, MINI.head_dim, qk, "head-major"),
        ("key", "l2_clip", kv_heads, MINI.head_dim, qk, "head-major"),
        ("value", "rms_norm", kv_heads, MINI.head_dim, qk, "head-major"),
        ("sliding key", "l2_clip", swa_kv_heads, MINI.swa_head_dim, qk, "head-major"),
        ("sliding value", "rms_norm", swa_kv_heads, MINI.swa_head_dim, qk, "head-major"),
        ("relative states", "log_scaled_l2_clip", heads, MINI.d_rel, rel, "token-major"),
    ):
        seed = len(calls) * 7 + batch
        x = _vectors(batch, length, call_heads, call_width, seed=seed, magnitude=threshold / call_width**0.5)
        ops = _operands(x, seed=seed + 1, layout=layout, tau_rows=batch, n_floor=MINI.log_scaling_n_floor)
        calls.append((label, kind, ops, threshold, layout))
    return tuple(calls)


def test_inkling2_minis_calls_bit_for_bit(metrics: dict) -> None:
    """A full-attention layer's four calls and a sliding layer's key and value over 16,384 tokens as one row and as 16
    rows of 1,024 (the log scale per row), at the release's widths, head counts, thresholds and log-scaling floor."""
    failures = []
    for batch in (1, 16):
        for label, kind, ops, threshold, _ in _mini_calls(batch, MINI_TOKENS // batch):
            failures += _bitwise(f"mini {batch} rows {label}", kind, ops, threshold, metrics, MODEL_FORM)
    _assert_none(failures)


def test_every_bf16_input_bit_for_bit(metrics: dict) -> None:
    """All 65,536 bf16 values as the entries of head vectors at every width and at a width of one, where autograd sums
    no product (two heads, consecutive bit patterns per vector, so the norms run from zero through subnormal to infinite
    and NaN), through each norm under a Gaussian cotangent and under constant ones from a subnormal to 3e38 and -0."""
    failures = []
    patterns = bf16_patterns(DEVICE)
    for width in (*WIDTHS, 1):
        x = patterns.view(1, -1, 2, width).contiguous()
        cotangents = {"gaussian": None}
        cotangents |= {
            go: torch.full(x.shape, go, device=DEVICE).to(BF16) for go in (1.0, 0.37, -1e-3, 1e-39, 3e38, -0.0)
        }
        for label, grad in cotangents.items():
            ops = _operands(x, seed=width, grad=grad)
            for kind in NORM_KINDS:
                failures += _bitwise(
                    f"every bf16 w={width} grad={label} {kind}", kind, ops, MINI.rel_l2_clip_threshold, metrics
                )
    _assert_none(failures)


def test_kernel_input_forms_under_every_gradient_layout_bit_for_bit(metrics: dict) -> None:
    """Each input form the kernels take (contiguous, and a view of contiguous merged heads as the model's projections
    hand it over) under every gradient layout (dense in any order, flex's head-major among them; expanded, strided,
    sliced, a head-major slice of a padded buffer; off alignment), at a width of one too: output and observed gradient
    in upstream's bits and layout. Red if a gradient's stride or offset were read wrong or an output written in another
    layout than upstream's."""
    failures = []
    for shape in ((2, 37, 3, 128), (3, 129, 5, 16), (2, 9, 4, 32), (1, 33, 6, 4), (2, 7, 3, 1)):
        x = _vectors(*shape, seed=sum(shape))
        threshold = _threshold(shape[-1])
        for form in KERNEL_INPUT_FORMS:
            for layout in GRADIENT_LAYOUTS:
                ops = _operands(x, seed=sum(shape) + 2, layout=layout, tau_rows=shape[0])
                for kind in NORM_KINDS:
                    failures += _bitwise(f"{form} {layout} {shape} {kind}", kind, ops, threshold, metrics, form)
    _assert_none(failures)


def _input_gradient(forward, ops: _Operands, form: str) -> torch.Tensor:
    _, norm_input = INPUT_FORMS[form](ops.x.detach().clone().requires_grad_())
    grads = []
    norm_input.register_hook(grads.append)
    forward(norm_input).backward(ops.grad)
    return grads[0]


def test_views_of_merged_heads_take_a_gradient_autograd_need_not_copy(metrics: dict) -> None:
    """On a view of merged heads the kernels write the input gradient so it views as merged heads again, where upstream
    writes it in the cotangent's layout and autograd's reshape back copies it (the control: upstream's gradient does
    not view so under a head-major cotangent). The source's gradient is upstream's either way (the test above)."""
    for layout in GRADIENT_LAYOUTS:
        ops = _operands(_vectors(2, 9, 3, 16, seed=17), seed=18, layout=layout, tau_rows=2)
        for kind in NORM_KINDS:
            dx = _input_gradient(_kernel(kind, ops, 3.0), ops, "token-major view")
            assert kernels._views_as_merged_heads(dx), f"{layout} {kind}: dx {dx.stride()}"
            if layout == "head-major":
                upstream = _input_gradient(_upstream(kind, ops, 3.0), ops, "token-major view")
                assert not kernels._views_as_merged_heads(upstream), f"control: {kind} {upstream.stride()}"


def test_zero_norms_inside_the_clip_bit_for_bit(metrics: dict) -> None:
    """Thresholds below the clip's 1e-6, so every vector clips, a zero-norm one too (``threshold / 1e-6 < 1``), and its
    gradient meets the norm's backward at a zero norm, which upstream's ``LinalgVectorNormBackward0`` zeroes: all-zero
    vectors, and vectors of subnormals whose fp32 squares underflow. Red if the kernels divided by the zero norm (a
    NaN) or rounded the clipped branch otherwise than upstream."""
    failures, zero_norms = [], 0
    for shape in ((2, 37, 3, 128), (3, 9, 5, 16), (1, 33, 6, 4)):
        x = _vectors(*shape, seed=sum(shape) + 5)
        x[:, 1::3] = 0
        ops = _operands(x, seed=sum(shape) + 6, layout="head-major", tau_rows=shape[0])
        zero_norms += int((torch.linalg.vector_norm(x.float(), dim=-1) == 0).sum())
        for threshold in (1e-7, 5e-7):
            for kind in ("l2_clip", "scaled_l2_clip", "log_scaled_l2_clip"):
                failures += _bitwise(f"zero norms {shape} threshold={threshold} {kind}", kind, ops, threshold, metrics)
    metrics["zero_norm_vectors"] = zero_norms
    _assert_none(failures)
    assert zero_norms, "no zero-norm vector reached the clip"


def test_calls_without_a_gradient_run_the_forward_alone(metrics: dict) -> None:
    """Under ``no_grad``, ``inference_mode`` or on a frozen input no autograd Function runs, and the output is the
    gradient path's bits. The control: with a gradient to record, the trap on the Function fires."""
    x = _vectors(2, 37, 3, 128, seed=51)
    ops = _operands(x, seed=52)
    threshold = _threshold(128)
    for kind in NORM_KINDS:
        forward = _kernel(kind, ops, threshold)
        want = forward(x.clone().requires_grad_()).detach()
        outputs = {}
        with mock.patch.object(kernels._HeadVectorNorm, "apply", side_effect=AssertionError("the Function ran")):
            with torch.no_grad():
                outputs["no_grad"] = forward(x)
            with torch.inference_mode():
                outputs["inference_mode"] = forward(x)
            outputs["frozen"] = forward(x)
            try:
                forward(x.clone().requires_grad_())
            except AssertionError:
                outputs["control"] = None
        assert "control" in outputs, f"{kind}: the trap did not fire on a call that records a gradient"
        for name in ("no_grad", "inference_mode", "frozen"):
            assert outputs[name].grad_fn is None, f"{kind} {name}"
            assert bits_equal(outputs[name], want).all(), f"{kind} {name} differs from the gradient path"


def test_runs_repeat_bit_for_bit(metrics: dict) -> None:
    for label, kind, ops, threshold, _ in _mini_calls(1, 4096):
        first, second = (_vjp(_kernel(kind, ops, threshold), ops.x, ops.grad, MODEL_FORM) for _ in range(2))
        assert all(torch.equal(a, b) for a, b in zip(first, second, strict=True)), label


def test_the_graph_keeps_the_input_and_one_statistic_per_vector(metrics: dict) -> None:
    """The kernels' graph keeps the bf16 input and its operands alive and allocates one fp32 per vector; upstream's
    allocates at least its fp32 copy of the input, 4 bytes per element, the meter's control."""
    x = _vectors(1, 4096, MINI.num_key_value_heads, MINI.head_dim, seed=81)
    ops = _operands(x, seed=82)
    vectors = x.numel() // x.shape[-1]
    threshold = _threshold(MINI.head_dim)
    for kind in NORM_KINDS:
        saved = {}
        for name, build in (("kernel", _kernel), ("upstream", _upstream)):
            forward = build(kind, ops, threshold)
            saved[name] = saved_tensor_bytes(lambda t, *_: forward(t), x.clone().requires_grad_(), ops.scale, ops.tau)
        metrics[f"saved_bytes_per_element.{kind}"] = {name: new / x.numel() for name, (new, _) in saved.items()}
        assert saved["upstream"][0] >= 4 * x.numel(), f"{kind}: the meter saw {saved['upstream'][0]} bytes upstream"
        assert saved["kernel"][0] == 4 * vectors, f"{kind}: the kernels' graph allocated {saved['kernel'][0]} bytes"


def _forward_backward_ms(forward, x: torch.Tensor, grad: torch.Tensor, form: str) -> float:
    """Median CUDA-event time of ``forward`` on ``x`` taken in ``form`` plus its backward for ``grad`` to the observed
    tensor, so upstream's timing holds the copy autograd's reshape back to merged heads makes."""
    observed, norm_input = INPUT_FORMS[form](x.detach().clone().requires_grad_())
    times = []
    for repeat in range(TIMING_WARMUPS + TIMING_REPEATS):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        torch.autograd.grad(forward(norm_input), observed, grad, retain_graph=True)
        end.record()
        torch.cuda.synchronize()
        if repeat >= TIMING_WARMUPS:
            times.append(start.elapsed_time(end))
    return sorted(times)[len(times) // 2]


def test_the_kernels_take_less_time_than_upstream(metrics: dict) -> None:
    """Each of Mini's calls over 16,384 tokens (a full-attention layer's four, a sliding layer's key and value), forward
    plus backward timed with CUDA events in each input form the kernels take under every gradient layout. Red if a call
    lost to the eager chain it replaces with its gradient in the layout the model hands it. The other gradient layouts
    are recorded, not asserted: no call of the model receives one, and the path is chosen in the forward, before any
    cotangent exists."""
    timings, slower = {}, []
    for label, kind, ops, threshold, model_layout in _mini_calls(1, MINI_TOKENS):
        for form in KERNEL_INPUT_FORMS:
            for layout, lay_out in GRADIENT_LAYOUTS.items():
                grad = lay_out(ops.grad.contiguous())
                timing = {
                    "kernel_ms": _forward_backward_ms(_kernel(kind, ops, threshold), ops.x, grad, form),
                    "upstream_ms": _forward_backward_ms(_upstream(kind, ops, threshold), ops.x, grad, form),
                }
                timings[f"{label} | {form} | {layout}"] = timing
                if layout == model_layout and timing["kernel_ms"] >= timing["upstream_ms"]:
                    slower.append(f"{label} {form} {layout}: {timing}")
        log(f"  forward + backward, {label}: {timings[f'{label} | {MODEL_FORM} | {model_layout}']}")
    metrics["forward_backward_ms"] = timings
    assert not slower, f"{len(slower)} calls lost to upstream:\n  " + "\n  ".join(slower)


def _compiled_binaries() -> int:
    device = torch.cuda.current_device()
    return sum(len(fn.device_caches[device][0]) for fn in _KERNEL_FUNCTIONS)


def _clear_kernel_caches() -> None:
    for fn in _KERNEL_FUNCTIONS:
        fn.device_caches.clear()


# Triton specializes an integer on 1 and on divisibility by 16, and a pointer on 16-byte alignment: batch sizes, head
# counts and lengths of 1, of multiples of 16 and of neither, so sizes and strides of every class, beside a scale and
# a log scale off alignment.
COMPILE_SHAPES = ((1, 1, 1), (1, 2, 3), (2, 16, 8), (1, 17, 24), (3, 37, 5), (16, 512, 2), (1, 4100, 3))


def test_no_compile_after_the_warm_up_for_any_shape_or_layout(metrics: dict) -> None:
    """After ``warm_head_vector_norm_kernels`` at each width (one binary per kernel and width), no batch size, head
    count, length, norm, log scale, input form the kernels take, gradient layout, scale or log-scale offset or grad
    mode compiles another. Red if a size, stride or mode flag were specialized, each class compiling a binary
    mid-step."""
    _clear_kernel_caches()
    assert _compiled_binaries() == 0
    start = time.perf_counter()
    for width in WIDTHS:
        warm_head_vector_norm_kernels(DEVICE, width)
    torch.cuda.synchronize()
    metrics["warm_up_seconds"] = time.perf_counter() - start
    warm = _compiled_binaries()
    metrics["binaries_after_warm_up"] = warm
    assert warm == len(_KERNEL_FUNCTIONS) * len(WIDTHS), f"the warm-up compiled {warm} binaries"
    for batch, length, heads in COMPILE_SHAPES:
        for width in WIDTHS:
            x = _vectors(batch, length, heads, width, seed=batch + length + width)
            threshold = _threshold(width)
            for form in KERNEL_INPUT_FORMS:
                for layout in (
                    "head-major",
                    "expanded",
                    "padded head-major slice",
                    "width outermost",
                    "off alignment",
                ):
                    ops = _operands(x, seed=width, layout=layout, tau_rows=batch)
                    for kind in NORM_KINDS:
                        _vjp(_kernel(kind, ops, threshold), x, ops.grad, form)
            ops = _operands(x, seed=width)
            ops = ops._replace(scale=off_alignment(ops.scale), tau=off_alignment(ops.tau))
            for kind in NORM_KINDS:
                _vjp(_kernel(kind, ops, threshold), x, ops.grad)
                with torch.no_grad():
                    _kernel(kind, ops, threshold)(x)
    metrics["binaries_after_every_shape"] = _compiled_binaries()
    assert _compiled_binaries() == warm, f"{_compiled_binaries() - warm} binaries compiled after the warm-up"
    for fn in _KERNEL_FUNCTIONS:
        sizes = [
            param
            for param, name in zip(fn.params, fn.arg_names, strict=True)
            if name in ("n_rows", "heads", "length") or "stride" in name
        ]
        assert sizes and not any(param.is_constexpr for param in sizes), f"{fn.__name__} compiles per size"


def test_a_removed_warm_up_is_caught_by_the_count(metrics: dict) -> None:
    """Control for the count above: with no warm-up the first call compiles."""
    _clear_kernel_caches()
    x = _vectors(1, 3, 2, 16, seed=61)
    ops = _operands(x, seed=62)
    _vjp(_kernel("scaled_l2_clip", ops, 1.0), x, ops.grad)
    assert _compiled_binaries() > 0


def _faults() -> dict:
    """Each injected fault, the norms it reaches and the output it must move: a torch reduction computed in fp64 and
    rounded once, as against torch's fp32 order: the clip's norm and the RMS norm's mean (so the forward), the
    backward's sum (so the gradient alone)."""
    vector_norm, tensor_mean, tensor_sum = torch.linalg.vector_norm, torch.Tensor.mean, torch.Tensor.sum

    def norm_in_fp64(t, dim, keepdim):
        return vector_norm(t.double(), dim=dim, keepdim=keepdim).float()

    def mean_in_fp64(t, *arguments, **options):
        return tensor_mean(t.double(), *arguments, **options).float()

    def sum_in_fp64(t, *arguments, **options):
        return tensor_sum(t.double(), *arguments, **options).float()

    clips = ("l2_clip", "scaled_l2_clip", "log_scaled_l2_clip")
    return {
        "norm in fp64": (lambda: mock.patch.object(torch.linalg, "vector_norm", norm_in_fp64), clips, "out"),
        "mean in fp64": (lambda: mock.patch.object(torch.Tensor, "mean", mean_in_fp64), ("rms_norm",), "out"),
        "backward sum in fp64": (lambda: mock.patch.object(torch.Tensor, "sum", sum_in_fp64), NORM_KINDS, "dx"),
    }


def test_injected_faults_fail_the_bitwise_comparison(metrics: dict) -> None:
    """Controls for every bit-for-bit check: on Mini's query shape, each fault about one rounding off the kernels'
    arithmetic must make the output or the gradient it reaches differ from upstream: a reduction rounded once in fp64,
    and a threshold one fp32 ulp up."""
    x = _vectors(1, MINI_TOKENS, MINI.num_attention_heads, MINI.head_dim, seed=91)
    ops = _operands(x, seed=92, layout="head-major")
    threshold = _threshold(MINI.head_dim)
    want = {kind: _vjp(_upstream(kind, ops, threshold), x, ops.grad) for kind in NORM_KINDS}
    counts = {}
    for name, (patch, kinds, output) in _faults().items():
        for kind in kinds:
            with patch():
                got = _vjp(_kernel(kind, ops, threshold), x, ops.grad)
            index = ("out", "dx").index(output)
            counts[f"{name}.{kind}"] = int((~bits_equal(got[index], want[kind][index])).sum().item())
    up = torch.nextafter(torch.tensor(kernels._fp32(threshold)), torch.tensor(float("inf"))).item()
    for kind in ("l2_clip", "scaled_l2_clip", "log_scaled_l2_clip"):
        got = _vjp(_kernel(kind, ops, up), x, ops.grad)
        counts[f"threshold one ulp up.{kind}"] = int((~bits_equal(got[0], want[kind][0])).sum().item())
    metrics["injected_fault_differences"] = counts
    log(f"  injected faults, differing entries: {counts}")
    missed = [name for name, count in counts.items() if count == 0]
    assert not missed, f"the comparison saw no difference under {missed}"


def _norm_module(modeling, prefix: str, config, name: str, heads: int, width: int, threshold: float):
    """Upstream's ``name`` class of one family, a frozen scale near one, an RMS norm marked as a head-vector norm."""
    cls = getattr(modeling, f"{prefix}{name}")
    if name == "L2Clip":
        return cls(threshold).to(DEVICE)
    if name == "UnweightedRMSNorm":
        module = cls(EPS)
        setattr(module, family.HEAD_VECTOR_NORM_ATTR, True)
        return module
    module = cls(heads, width, threshold) if name == "ScaledL2Clip" else cls(config, heads, width, threshold)
    module.to(DEVICE)
    with torch.no_grad():
        module.scale.copy_(1 + 0.3 * torch.randn(heads, width, generator=torch.Generator().manual_seed(3)))
    module.scale.requires_grad_(False)
    return module


def _module_call(module, forward, positions):
    """``forward`` (the module's own, or upstream's captured one) as a function of the input."""
    if type(module).__name__.endswith("ScaledL2Clip"):
        return lambda x: forward(module, x, positions)
    return lambda x: forward(module, x)


@contextlib.contextmanager
def _kernel_calls():
    """The count of calls into either kernel entry point inside the block."""
    with (
        mock.patch.object(family, "head_vector_l2_clip", wraps=head_vector_l2_clip) as clip,
        mock.patch.object(family, "head_vector_rms_norm", wraps=head_vector_rms_norm) as rms,
    ):
        yield lambda: clip.call_count + rms.call_count


def test_the_patched_modules_dispatch_on_cuda(metrics: dict) -> None:
    """Inkling-2-Mini's four patched classes run a CUDA bf16 call on the kernels and return upstream's bits forward and
    backward; with the knob off, or on an RMS norm not marked as a head-vector norm, they run upstream's forward
    without them. Inkling-2-Small's four classes, the RMS norm marked, run the same calls with the knob on and reach no
    kernel. Red if the patch missed one of Mini's classes, reached one of Small's, or the dispatch refused a call it
    should take."""
    x = _vectors(2, 37, 3, 128, seed=71)
    ops = _operands(x, seed=72, layout="head-major")
    threshold = _threshold(128)
    failures = []
    modeling, prefix, config_cls = MINI_CLASSES
    config = config_cls(log_scaling_n_floor=N_FLOOR)
    for name in CLASS_NAMES:
        module = _norm_module(modeling, prefix, config, name, 3, 128, threshold)
        patched = _module_call(module, type(module).__call__, ops.positions)
        with _kernel_calls() as calls:
            got = _vjp(patched, x, ops.grad)
        assert calls() == 1, f"{prefix}{name}: {calls()} kernel calls"
        upstream = _module_call(module, UPSTREAM_HEAD_NORM_FORWARDS[f"{prefix}{name}"], ops.positions)
        failures += _compare(f"{prefix}{name}", got, _vjp(upstream, x, ops.grad), {"x": x}, metrics)
        with mock.patch.dict(os.environ, {KNOB: "0"}), _kernel_calls() as calls:
            _vjp(patched, x, ops.grad)
        assert calls() == 0, f"{prefix}{name}: {calls()} kernel calls with {KNOB}=0"
    unmarked = getattr(modeling, f"{prefix}UnweightedRMSNorm")(EPS)
    with _kernel_calls() as calls:
        _vjp(unmarked, x, ops.grad)
    assert calls() == 0, f"{prefix}UnweightedRMSNorm unmarked: {calls()} kernel calls"
    modeling, prefix, config_cls = SMALL_CLASSES
    config = config_cls(log_scaling_n_floor=N_FLOOR)
    for name in CLASS_NAMES:
        module = _norm_module(modeling, prefix, config, name, 3, 128, threshold)
        with _kernel_calls() as calls:
            _vjp(_module_call(module, type(module).__call__, ops.positions), x, ops.grad)
        assert calls() == 0, f"{prefix}{name}: {calls()} kernel calls on Inkling-2-Small's class"
    _assert_none(failures)


def test_other_input_forms_run_upstream(metrics: dict) -> None:
    """Each input form the kernels do not take (channel-major, as a packed row's sliding keys and values come;
    head-major; strided; off alignment): the entry points refuse it, and Inkling-2-Mini's patched classes run
    upstream's forward on it with no kernel launched, in upstream's bits forward and backward. Red if such an input
    reached the kernels."""
    x = _vectors(2, 37, 3, 128, seed=73)
    ops = _operands(x, seed=74, layout="head-major")
    threshold = _threshold(128)
    failures = []
    for form, take in UPSTREAM_INPUT_FORMS.items():
        _, norm_input = take(x.clone())
        for kind in NORM_KINDS:
            try:
                _kernel(kind, ops, threshold)(norm_input)
            except ValueError:
                continue
            failures.append(f"{form} {kind}: the entry point took it")
        modeling, prefix, config_cls = MINI_CLASSES
        config = config_cls(log_scaling_n_floor=N_FLOOR)
        for name in CLASS_NAMES:
            module = _norm_module(modeling, prefix, config, name, 3, 128, threshold)
            patched = _module_call(module, type(module).__call__, ops.positions)
            with _kernel_calls() as calls:
                got = _vjp(patched, x, ops.grad, form)
            if calls():
                failures.append(f"{form} {prefix}{name}: {calls()} kernel calls")
            upstream = _module_call(module, UPSTREAM_HEAD_NORM_FORWARDS[f"{prefix}{name}"], ops.positions)
            want = _vjp(upstream, x, ops.grad, form)
            failures += _compare(f"{form} {prefix}{name}", got, want, {"x": x}, metrics, layouts=True)
    _assert_none(failures)


@gpu_test_main(exact_world_size=1, prefix="head_vector_norm", partial_state=False)
def run(ctx) -> dict:
    if not is_hopper_gpu():
        # The launcher reads exit 0 with a SKIP line as a skip.
        log("SKIP: the head-vector norm kernels serve Inkling-2-Mini on Hopper alone")
        sys.exit(0)
    apply_inkling2_patches()
    checks: dict[str, bool] = {}
    metrics: dict = {}
    record_check(checks, "premise_a_clip_terms", lambda: test_premise_a_clip_terms_on_every_fp32(metrics))
    record_check(
        checks,
        "premise_b_rounding_square_cube",
        lambda: test_premise_b_rounding_square_and_cube_on_every_fp32(metrics),
    )
    record_check(
        checks, "premise_c_scalar_multiplies", lambda: test_premise_c_scalar_multiplies_on_every_fp32(metrics)
    )
    record_check(checks, "premise_d_tensor_ops", lambda: test_premise_d_tensor_products_quotients_and_sums(metrics))
    record_check(checks, "premise_e_mirror_on_cuda", lambda: test_premise_e_the_mirror_is_upstream_on_cuda(metrics))
    record_check(checks, "premise_f_reductions", lambda: test_premise_f_torch_reduces_upstreams_tensors(metrics))
    record_check(
        checks, "no_compile_after_warm_up", lambda: test_no_compile_after_the_warm_up_for_any_shape_or_layout(metrics)
    )
    record_check(checks, "removed_warm_up_compiles", lambda: test_a_removed_warm_up_is_caught_by_the_count(metrics))
    record_check(checks, "shape_list", lambda: test_the_shape_list_bit_for_bit(metrics))
    record_check(checks, "mini_calls", lambda: test_inkling2_minis_calls_bit_for_bit(metrics))
    record_check(checks, "every_bf16_input", lambda: test_every_bf16_input_bit_for_bit(metrics))
    record_check(
        checks,
        "kernel_input_forms_and_gradient_layouts",
        lambda: test_kernel_input_forms_under_every_gradient_layout_bit_for_bit(metrics),
    )
    record_check(
        checks,
        "merged_heads_views_skip_the_copy",
        lambda: test_views_of_merged_heads_take_a_gradient_autograd_need_not_copy(metrics),
    )
    record_check(checks, "zero_norms_inside_the_clip", lambda: test_zero_norms_inside_the_clip_bit_for_bit(metrics))
    record_check(checks, "no_grad_forward_only", lambda: test_calls_without_a_gradient_run_the_forward_alone(metrics))
    record_check(checks, "repeatable", lambda: test_runs_repeat_bit_for_bit(metrics))
    record_check(checks, "saved_bytes", lambda: test_the_graph_keeps_the_input_and_one_statistic_per_vector(metrics))
    record_check(checks, "faster_than_upstream", lambda: test_the_kernels_take_less_time_than_upstream(metrics))
    record_check(checks, "injected_faults", lambda: test_injected_faults_fail_the_bitwise_comparison(metrics))
    record_check(checks, "dispatch", lambda: test_the_patched_modules_dispatch_on_cuda(metrics))
    record_check(checks, "other_input_forms_run_upstream", lambda: test_other_input_forms_run_upstream(metrics))
    return {"checks": checks, "metrics": metrics}


if __name__ == "__main__":
    run()
