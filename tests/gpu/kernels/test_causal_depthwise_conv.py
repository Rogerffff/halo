#!/usr/bin/env python
"""The causal depthwise convolution kernel against upstream's Inkling-2-Mini static short convolution on CUDA. First
the premises its bit-for-bit claim rests on (causal-conv1d's fast-math tap chains at two to four taps, the other order
of its channel-first kernel, the scalar division), then output and input gradient bit for bit over the shape list,
input and weight dtypes, padding masks, data down to subnormals, both backward paths of the package and the layouts a
call can meet; compiles after the warm-up, saved bytes, time, injected faults, packed rows, upstream on torch's conv1d.
Inkling-2-Small's convolution runs the shape list on upstream's forward with no kernel call."""

import math
import os
import random
import sys
import time
import zlib
from unittest import mock

import torch
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling
import triton
import triton.language as tl

from halo.hardware import is_hopper_gpu
from halo.kernels import causal_depthwise_conv as kernels
from halo.kernels.causal_depthwise_conv import (
    _tap,
    _tokens,
    causal_depthwise_conv,
    warm_causal_depthwise_conv_kernels,
)
from halo.kernels.rounded_arithmetic import fma_rn, fma_rn_ftz, fp32_reciprocal
from halo.models.families import inkling2_short_convolution as family
from halo.models.families.inkling2 import apply_inkling2_patches
from tests.common.harness import gpu_test_main, record_check
from tests.common.rank_log import log
from tests.cpu.models.softcapped_glu_reference import bits_equal, mismatch_report, saved_tensor_bytes

DEVICE = torch.device("cuda")
BF16, FP32 = torch.bfloat16, torch.float32
KNOB = "HALO_SHORT_CONVOLUTION_KERNELS"
# causal-conv1d's backward reads this per call: "1" its deterministic path, "0" its default (atomic) one.
PACKAGE_PATH_ENV = "CAUSAL_CONV1D_DETERMINISTIC"
PACKAGE_PATHS = ("0", "1")
# Inkling-2-Mini's static convolution, which takes the kernel, and Inkling-2-Small's, which keeps upstream's forward.
MINI_CONVOLUTION = inkling2_loop_modeling.Inkling2LoopShortConvolution
SMALL_CONVOLUTION = inkling2_modeling.Inkling2ShortConvolution
# The probe's widths: Inkling-2-Mini's key and value width and its hidden width.
WIDTHS = (1024, 2304)
# Rows of 1 to 5 tokens hold fewer tokens than taps; 31 to 33 and 127 straddle the 32-token tile.
SHAPES = tuple((b, n) for b in (1, 2, 3, 16) for n in (1, 2, 3, 4, 5, 31, 32, 33, 127, 1000)) + (
    (1, 4096),
    (1, 16384),
    (16, 1024),
)
SWEEP_SHAPES = ((3, 129), (1, 1000))
# Widths off the 128-channel tile; 40 is no multiple of 16, the other class a launch specializes on.
SWEEP_WIDTHS = (1024, 80, 40)
DATA_KINDS = ("normal", "wide", "subnormal")
MASK_KINDS = ("none", "right", "left", "broadcast")
TAPS = (2, 3, 4)
# The probe's timed shape: one row of 16,384 tokens.
TIMED_TOKENS = 16384
TIMING_WARMUPS, TIMING_REPEATS = 3, 20
_PROBE_BLOCK_N, _PROBE_BLOCK_C = 32, 128
_KERNEL_FUNCTIONS = (kernels._causal_depthwise_conv_fwd_kernel, kernels._causal_depthwise_conv_bwd_kernel)


@triton.jit
def _chain_probe(
    src_ptr,
    w_ptr,
    out_ptr,
    n_tokens,
    channels,
    stride_wc,
    stride_wk,
    BACKWARD: tl.constexpr,
    OLDEST_FIRST: tl.constexpr,
    FLUSH: tl.constexpr,
    TAPS: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """The tap chain alone over one fp32 ``[tokens, channels]`` row, in the kernel's order: forward ``sum_k w[:, k] *
    x[t - TAPS + 1 + k]`` from the oldest token, backward ``sum_l w[:, TAPS - 1 - l] * g[s + l]`` from the newest, or
    with ``OLDEST_FIRST`` from ``l = TAPS - 1``. ``FLUSH`` picks the flushing multiply-add the kernel runs, else the
    IEEE one."""
    t = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    c = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
    channel_ok = c < channels
    acc = tl.zeros((BLOCK_N, BLOCK_C), tl.float32)
    for i in tl.static_range(TAPS):
        if BACKWARD:
            lag = TAPS - 1 - i if OLDEST_FIRST else i
            values = _tokens(src_ptr, 0, t, lag, n_tokens, channels, c, channel_ok)
            weight = _tap(w_ptr, c, channel_ok, stride_wc, stride_wk, TAPS - 1 - lag, BLOCK_N, BLOCK_C)
        else:
            values = _tokens(src_ptr, 0, t, i - (TAPS - 1), n_tokens, channels, c, channel_ok)
            weight = _tap(w_ptr, c, channel_ok, stride_wc, stride_wk, i, BLOCK_N, BLOCK_C)
        acc = fma_rn_ftz(weight, values, acc) if FLUSH else fma_rn(weight, values, acc)
    offsets = t.to(tl.int64)[:, None] * channels + c[None, :]
    tl.store(out_ptr + offsets, acc, mask=(t < n_tokens)[:, None] & channel_ok[None, :])


def _seed(*parts) -> int:
    return zlib.crc32(repr(parts).encode()) & 0xFFFF


def _chain(
    src: torch.Tensor, weight: torch.Tensor, *, backward: bool, flush: bool, oldest_first: bool = False
) -> torch.Tensor:
    tokens, channels = src.shape
    out = torch.empty_like(src)
    grid = (triton.cdiv(tokens, _PROBE_BLOCK_N), triton.cdiv(channels, _PROBE_BLOCK_C))
    _chain_probe[grid](
        src,
        weight,
        out,
        tokens,
        channels,
        weight.stride(0),
        weight.stride(1),
        BACKWARD=backward,
        OLDEST_FIRST=oldest_first,
        FLUSH=flush,
        TAPS=weight.shape[1],
        BLOCK_N=_PROBE_BLOCK_N,
        BLOCK_C=_PROBE_BLOCK_C,
    )
    return out


def _data(shape: tuple[int, ...], dtype: torch.dtype, kind: str, seed: int) -> torch.Tensor:
    """``normal``: unit Gaussian; ``wide``: magnitudes over about 13 octaves each way; ``subnormal``: around 1e-38,
    where products and partial sums fall below fp32's smallest normal."""
    generator = torch.Generator(device=DEVICE).manual_seed(seed)
    x = torch.randn(shape, device=DEVICE, generator=generator)
    if kind == "wide":
        x = x * torch.exp(3 * torch.randn(shape, device=DEVICE, generator=generator))
    elif kind == "subnormal":
        x = x * 1e-38
    return x.to(dtype)


def _weight(channels: int, taps: int, dtype: torch.dtype, seed: int) -> torch.Tensor:
    generator = torch.Generator(device=DEVICE).manual_seed(seed)
    return (0.5 * torch.randn(channels, taps, device=DEVICE, generator=generator)).to(dtype)


def _mask(kind: str, batch: int, tokens: int, seed: int) -> torch.Tensor | None:
    """int64, as the model hands it over: ``right`` keeps a random prefix of each row, ``left`` a suffix, and
    ``broadcast`` is one row's mask for the whole batch."""
    if kind == "none":
        return None
    rng = random.Random(seed)
    rows = 1 if kind == "broadcast" else batch
    mask = torch.zeros(rows, tokens, dtype=torch.int64)
    for row in range(rows):
        mask[row, : rng.randint(max(1, tokens // 3), tokens)] = 1
    return (mask.flip(-1) if kind == "left" else mask).to(DEVICE)


def _convolution(cls, weight: torch.Tensor) -> torch.nn.Module:
    """``cls`` holding ``weight``, frozen as under LoRA."""
    channels, taps = weight.shape
    module = cls(channels, taps, layer_idx=0, conv_idx=0).to(DEVICE)
    module.conv1d.weight = torch.nn.Parameter(weight.detach().clone().view(channels, 1, taps), requires_grad=False)
    return module


def _vjp(module, x, grad, mask, knob: str, package_path: str = "0"):
    """Output and input gradient of ``module`` with the knob at ``knob``, and the kernel's calls."""
    x = x.detach().requires_grad_()
    environment = {KNOB: knob, PACKAGE_PATH_ENV: package_path}
    with (
        mock.patch.dict(os.environ, environment),
        mock.patch.object(family, "causal_depthwise_conv", wraps=family.causal_depthwise_conv) as kernel,
    ):
        y = module(x, conv_mask=mask)
        (dx,) = torch.autograd.grad(y, x, grad)
    return (y.detach(), dx), kernel.call_count


def _compare(label: str, got, want, metrics: dict) -> list[str]:
    """One line per output that differs from upstream's by ``torch.equal``; bit patterns (signs of zero) and layouts
    that differ are recorded."""
    failures = []
    for name, a, b in zip(("y", "dx"), got, want, strict=True):
        if a.shape != b.shape or a.dtype != b.dtype:
            failures.append(f"{label} {name}: {tuple(a.shape)} {a.dtype} against {tuple(b.shape)} {b.dtype}")
            continue
        if a.stride() != b.stride():
            metrics.setdefault("layouts_differ", []).append(f"{label} {name}: {a.stride()} against {b.stride()}")
        if not torch.equal(a, b):
            report = mismatch_report(a, b, {})
            metrics[f"{label}.{name}"] = report
            mismatched = f"{report['mismatched']} of {report['total']}"
            failures.append(f"{label} {name}: {mismatched} differ, first {report['first'][:2]}")
        elif not bits_equal(a, b).all():
            metrics.setdefault("signs_of_zero_differ", []).append(f"{label} {name}")
    return failures


def _bitwise_case(
    label: str, module, x, grad, mask, metrics: dict, package_path: str = "0", on_kernel: bool = True
) -> list[str]:
    got, on_calls = _vjp(module, x, grad, mask, "1", package_path)
    want, off_calls = _vjp(module, x, grad, mask, "0", package_path)
    failures = _compare(label, got, want, metrics)
    if (on_calls, off_calls) != (int(on_kernel), 0):
        failures.append(f"{label}: the kernel ran {on_calls} times with the knob on and {off_calls} with it off")
    return failures


def _assert_none(failures: list[str]) -> None:
    assert not failures, f"{len(failures)} differences:\n  " + "\n  ".join(failures[:12])


def _package_forward(x32: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """causal-conv1d on a channel-last fp32 ``[1, tokens, channels]`` row, as upstream calls it."""
    return inkling2_modeling.causal_conv1d_fn(x32.transpose(1, 2), weight, None).transpose(1, 2)


def _package_dx(g32: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    x = torch.zeros_like(g32, requires_grad=True)
    out = inkling2_modeling.causal_conv1d_fn(x.transpose(1, 2), weight, None)
    (dx,) = torch.autograd.grad(out, x, g32.transpose(1, 2))
    return dx


def _package_channel_first_dx(g32: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """causal-conv1d's input gradient on a channel-major input, whose ``[1, channels, tokens]`` view is contiguous:
    the layout that takes its channel-first kernel."""
    x = torch.zeros(g32.shape[0], g32.shape[2], g32.shape[1], device=DEVICE, requires_grad=True)
    out = inkling2_modeling.causal_conv1d_fn(x, weight, None)
    (dx,) = torch.autograd.grad(out, x, g32.transpose(1, 2))
    return dx.transpose(1, 2)


def test_premise_a_the_package_chains_flushing_multiply_adds(metrics: dict) -> None:
    """causal-conv1d's forward output and input gradient are the kernel's chain of flushing multiply-adds, oldest
    token first forward and newest first backward, at two to four taps, on both of its backward paths. The control is
    the same chain without the flush, which the subnormal data must tell apart."""
    failures, control_differences = [], 0
    for taps in TAPS:
        for tokens, channels in ((1, 1024), (3, 2304), (129, 1024), (4096, 2304)):
            for weight_dtype in (BF16, FP32):
                for kind in DATA_KINDS:
                    seed = _seed(taps, tokens, channels, weight_dtype, kind)
                    weight = _weight(channels, taps, weight_dtype, seed)
                    src = _data((1, tokens, channels), BF16, kind, seed + 1).float()
                    label = f"taps={taps} {tokens}x{channels} w={weight_dtype} {kind}"
                    for backward in (False, True):
                        chain = _chain(src[0], weight, backward=backward, flush=True)
                        unflushed = _chain(src[0], weight, backward=backward, flush=False)
                        for path in PACKAGE_PATHS if backward else ("0",):
                            with mock.patch.dict(os.environ, {PACKAGE_PATH_ENV: path}):
                                want = (_package_dx if backward else _package_forward)(src, weight)[0]
                            if not bits_equal(chain, want).all():
                                report = mismatch_report(chain, want, {"src": src[0]})
                                failures.append(f"{label} backward={backward} path={path}: {report['mismatched']}")
                            control_differences += int((~bits_equal(unflushed, want)).sum().item())
    metrics["premise_a.unflushed_chain_differences"] = control_differences
    _assert_none(failures)
    assert control_differences > 0, "the subnormal data did not tell the flushing chain from the IEEE one"


def test_premise_b_scalar_division_is_a_reciprocal_multiply(metrics: dict) -> None:
    """torch's CUDA division by ``sqrt(K + 1)`` multiplies by the host's fp32 reciprocal, which the kernel takes. The
    control: a true division differs from that multiply on these inputs."""
    x = _data((1 << 22,), FP32, "wide", 5)
    failures, true_differences = [], 0
    for taps in TAPS:
        divisor = math.sqrt(taps + 1)
        divided, multiplied = x / divisor, x * fp32_reciprocal(divisor)
        if not bits_equal(divided, multiplied).all():
            failures.append(f"taps={taps}: {mismatch_report(divided, multiplied, {'x': x})['first'][:2]}")
        true_differences += int((~bits_equal(multiplied, x / torch.full_like(x, divisor))).sum().item())
    metrics["premise_b.true_division_differences"] = true_differences
    _assert_none(failures)
    assert true_differences > 0, "the control saw no difference"


def test_premise_c_the_channel_first_input_gradient_chains_from_the_oldest_tap(metrics: dict) -> None:
    """On a channel-major input causal-conv1d runs its channel-first kernel, whose input gradient chains the same
    flushing multiply-adds from the oldest tap, the reverse of the kernel's order: why such an input runs upstream's
    forward. The control: the kernel's order differs from that kernel's on this data."""
    failures, kernel_order_differences = [], 0
    for taps in TAPS:
        for tokens, channels in ((129, 1024), (4096, 2304)):
            for kind in DATA_KINDS:
                seed = _seed("channel-first", taps, tokens, channels, kind)
                weight = _weight(channels, taps, FP32, seed)
                src = _data((1, tokens, channels), BF16, kind, seed + 1).float()
                oldest_first = _chain(src[0], weight, backward=True, flush=True, oldest_first=True)
                kernel_order = _chain(src[0], weight, backward=True, flush=True)
                for path in PACKAGE_PATHS:
                    with mock.patch.dict(os.environ, {PACKAGE_PATH_ENV: path}):
                        want = _package_channel_first_dx(src, weight)[0]
                    if not bits_equal(oldest_first, want).all():
                        report = mismatch_report(oldest_first, want, {"src": src[0]})
                        failures.append(f"taps={taps} {tokens}x{channels} {kind} path={path}: {report['mismatched']}")
                    kernel_order_differences += int((~bits_equal(kernel_order, want)).sum().item())
    metrics["premise_c.kernel_order_differences"] = kernel_order_differences
    _assert_none(failures)
    assert kernel_order_differences > 0, "the kernel's order matched the channel-first kernel on every element"


def test_the_shape_list_bit_for_bit(metrics: dict) -> None:
    """Every shape at both widths, an fp32 weight (the release's pin) on bf16 input, with and without a padding mask:
    Mini's module runs each call on the kernel, whose output and input gradient are upstream's, and Small's runs each
    with the knob on and calls no kernel."""
    failures = []
    for cls in (MINI_CONVOLUTION, SMALL_CONVOLUTION):
        for width in WIDTHS:
            module = _convolution(cls, _weight(width, 4, FP32, width))
            for batch, tokens in SHAPES:
                for mask_kind in ("none", "right"):
                    seed = _seed(cls.__name__, width, batch, tokens, mask_kind)
                    x = _data((batch, tokens, width), BF16, "normal", seed)
                    grad = _data((batch, tokens, width), BF16, "normal", seed + 1)
                    mask = _mask(mask_kind, batch, tokens, seed + 2)
                    label = f"{cls.__name__} {batch}x{tokens}x{width} mask={mask_kind}"
                    on_kernel = cls is MINI_CONVOLUTION
                    failures += _bitwise_case(label, module, x, grad, mask, metrics, on_kernel=on_kernel)
    _assert_none(failures)


def _sweep(metrics: dict, package_path: str) -> list[str]:
    failures = []
    for taps in TAPS:
        for x_dtype in (BF16, FP32):
            for weight_dtype in (BF16, FP32):
                for width in SWEEP_WIDTHS:
                    module = _convolution(MINI_CONVOLUTION, _weight(width, taps, weight_dtype, taps * width))
                    for batch, tokens in SWEEP_SHAPES:
                        for mask_kind in MASK_KINDS:
                            for kind in DATA_KINDS:
                                seed = _seed(taps, x_dtype, weight_dtype, width, batch, mask_kind, kind)
                                x = _data((batch, tokens, width), x_dtype, kind, seed)
                                grad = _data((batch, tokens, width), x_dtype, kind, seed + 1)
                                mask = _mask(mask_kind, batch, tokens, seed + 2)
                                label = (
                                    f"taps={taps} x={x_dtype} w={weight_dtype} {batch}x{tokens}x{width} "
                                    f"mask={mask_kind} {kind} path={package_path}"
                                )
                                failures += _bitwise_case(label, module, x, grad, mask, metrics, package_path)
    return failures


def test_every_dtype_taps_mask_and_data_kind_bit_for_bit(metrics: dict) -> None:
    """Two to four taps, bf16 and fp32 inputs and weights, widths off the tile and off a multiple of 16, right and left
    padding and one mask for the batch, data from wide to subnormal, on causal-conv1d's default backward path."""
    _assert_none(_sweep(metrics, "0"))


def test_the_deterministic_package_path_bit_for_bit(metrics: dict) -> None:
    """The same sweep on causal-conv1d's deterministic backward path, which ``full_determinism`` and the GPU harness
    select: red if that path's input gradient rounds apart from the default one's."""
    _assert_none(_sweep(metrics, "1"))


def _kernel_vjp(x, weight, mask, grad):
    x = x.detach().requires_grad_()
    y = causal_depthwise_conv(x, weight, mask, math.sqrt(weight.shape[1] + 1))
    (dx,) = torch.autograd.grad(y, x, grad)
    return y.detach(), dx


def _layouts(batch: int, tokens: int, width: int) -> dict[str, tuple]:
    """``(x, grad, mask)`` laid out as a call can meet them: views with gaps, a channel-major input, rows interleaved
    token by token, a storage offset that misaligns a contiguous input, an expanded cotangent, a mask sliced from a
    longer one or strided."""
    x = _data((batch, tokens, width), BF16, "normal", 31)
    grad = _data((batch, tokens, width), BF16, "normal", 32)
    mask = _mask("right", batch, tokens, 33)
    wide = torch.cat([x, x], dim=-1)
    flat = torch.cat([x.new_zeros(1), x.reshape(-1)])
    long_mask = torch.cat([torch.ones(batch, 5, dtype=torch.int64, device=DEVICE), mask], dim=-1)
    strided_mask = torch.stack([mask, mask], dim=-1).reshape(batch, 2 * tokens)[:, ::2]
    return {
        "contiguous": (x, grad, mask),
        "input view with gaps": (wide[..., :width], grad, mask),
        "channel-major input": (x.transpose(1, 2).contiguous().transpose(1, 2), grad, mask),
        "interleaved rows": (x.transpose(0, 1).contiguous().transpose(0, 1), grad, mask),
        "misaligned input": (flat[1:].view(batch, tokens, width), grad, mask),
        "channel-major cotangent": (x, grad.transpose(1, 2).contiguous().transpose(1, 2), mask),
        "expanded cotangent": (x, grad[:1].expand(batch, tokens, width), mask),
        "mask sliced from a longer one": (x, grad, long_mask[:, -tokens:]),
        "strided mask": (x, grad, strided_mask),
    }


def test_views_and_layouts_bit_for_bit(metrics: dict) -> None:
    """Every layout of input, cotangent and mask gives upstream's bits, and a weight read through strides gives the
    contiguous weight's. Red if the kernel read a layout through the wrong strides, or took the channel-major input,
    which upstream sums on causal-conv1d's channel-first kernel (premise C)."""
    failures = []
    module = _convolution(MINI_CONVOLUTION, _weight(1024, 4, FP32, 7))
    for name, (x, grad, mask) in _layouts(3, 129, 1024).items():
        on_kernel = name != "channel-major input"
        failures += _bitwise_case(name, module, x, grad, mask, metrics, on_kernel=on_kernel)
    x, grad = _data((2, 77, 1024), BF16, "normal", 8), _data((2, 77, 1024), BF16, "normal", 9)
    strided = _weight(1024, 4, FP32, 10).t().contiguous().t()
    for weight in (strided, strided.to(BF16)):
        got = _kernel_vjp(x, weight, None, grad)
        want = _kernel_vjp(x, weight.contiguous(), None, grad)
        failures += _compare(f"weight strides {weight.stride()} {weight.dtype}", got, want, metrics)
    _assert_none(failures)


def _compiled_binaries() -> int:
    device = torch.cuda.current_device()
    return sum(len(fn.device_caches[device][0]) for fn in _KERNEL_FUNCTIONS)


def _clear_kernel_caches() -> None:
    for fn in _KERNEL_FUNCTIONS:
        fn.device_caches.clear()


# Triton specializes an integer on 1 and on divisibility by 16: 1, 16 and 512 tokens are in beside odd counts. The
# widths share one class, a multiple of 16, as a convolution's width is fixed and warmed.
COMPILE_SHAPES = ((1, 1), (1, 2), (1, 16), (1, 17), (2, 37), (16, 512), (3, 4100))
COMPILE_WIDTHS = (1024, 2304, 64, 16)
WARM_VARIANTS = tuple((x, w, 4, 1024) for x in (BF16, FP32) for w in (BF16, FP32))


def test_no_compile_after_the_warm_up_for_any_shape_or_layout(metrics: dict) -> None:
    """After ``warm_causal_depthwise_conv_kernels`` for each dtype pair no token count, batch, width of the class,
    layout, mask or gradient mode compiles a binary. Red if a size, stride or mask argument were specialized."""
    _clear_kernel_caches()
    assert _compiled_binaries() == 0
    start = time.perf_counter()
    for variant in WARM_VARIANTS:
        warm_causal_depthwise_conv_kernels(DEVICE, *variant)
    torch.cuda.synchronize()
    metrics["warm_up_seconds"] = time.perf_counter() - start
    warm = _compiled_binaries()
    metrics["binaries_after_warm_up"] = warm
    assert warm > 0, "the warm-up compiled nothing"
    for batch, tokens in COMPILE_SHAPES:
        for width in COMPILE_WIDTHS:
            for x_dtype, weight_dtype, taps, _ in WARM_VARIANTS:
                weight = _weight(width, taps, weight_dtype, width)
                for name, (x, grad, mask) in _layouts(batch, tokens, width).items():
                    x, grad = x.to(x_dtype), grad.to(x_dtype)
                    _kernel_vjp(x, weight, mask, grad)
                    if name == "contiguous":
                        _kernel_vjp(x, weight, None, grad)
                        with torch.no_grad():
                            causal_depthwise_conv(x, weight, mask, 2.0)
    metrics["binaries_after_every_shape"] = _compiled_binaries()
    assert _compiled_binaries() == warm, f"{_compiled_binaries() - warm} binaries compiled after the warm-up"
    for fn in _KERNEL_FUNCTIONS:
        sizes = [
            param
            for param, name in zip(fn.params, fn.arg_names, strict=True)
            if name in ("n_tokens", "channels", "has_mask") or name.startswith("stride")
        ]
        assert sizes and not any(param.is_constexpr for param in sizes), f"{fn.__name__} compiles per size"


def test_a_removed_warm_up_is_caught_by_the_count(metrics: dict) -> None:
    """Control for the count above: with no warm-up the first call compiles."""
    _clear_kernel_caches()
    x, grad = _data((1, 37, 1024), BF16, "normal", 1), _data((1, 37, 1024), BF16, "normal", 2)
    _kernel_vjp(x, _weight(1024, 4, BF16, 3), None, grad)
    assert _compiled_binaries() > 0


def _one_fp32_step_up(value: float) -> float:
    as_fp32 = torch.tensor(value, dtype=FP32)
    return torch.nextafter(as_fp32, torch.tensor(math.inf, dtype=FP32)).item()


def test_injected_faults_fail_the_comparison(metrics: dict) -> None:
    """Control for every bit-for-bit check: the kernel handed reversed taps, no mask, or a divisor one fp32 step off
    (its reciprocal one rounding apart) differs from upstream on bf16 data. Premise A's control covers the flush."""
    module = _convolution(MINI_CONVOLUTION, _weight(1024, 4, FP32, 11))
    x, grad = _data((2, 4099, 1024), BF16, "normal", 12), _data((2, 4099, 1024), BF16, "normal", 13)
    mask = _mask("right", 2, 4099, 14)
    faults = {
        "reversed taps": lambda x, w, m, d: causal_depthwise_conv(x, w.flip(-1), m, d),
        "mask dropped": lambda x, w, m, d: causal_depthwise_conv(x, w, None, d),
        "divisor one fp32 step up": lambda x, w, m, d: causal_depthwise_conv(x, w, m, _one_fp32_step_up(d)),
    }
    caught = {}
    for name, fault in faults.items():
        with mock.patch.object(family, "causal_depthwise_conv", fault):
            got, _ = _vjp(module, x, grad, mask, "1")
        want, _ = _vjp(module, x, grad, mask, "0")
        caught[name] = len(_compare(name, got, want, {}))
    metrics["faults_caught"] = caught
    assert all(caught.values()), f"the comparison missed a fault: {caught}"


def test_packed_rows_keep_the_existing_path(metrics: dict) -> None:
    """A packed row never reaches the kernel and gives the same bits with the knob on and off. Recorded for the
    follow-up that would take it: CUDA's ``index_add`` (the packed path's leak subtraction) flushes subnormal addends,
    as its atomic add does, and the deterministic path does not."""
    module = _convolution(MINI_CONVOLUTION, _weight(1024, 4, FP32, 21))
    documents = (3, 1, 2, 700, 1, 317)
    tokens = sum(documents)
    module.document_positions = torch.cat([torch.arange(n) for n in documents]).view(1, tokens).to(DEVICE)
    try:
        x, grad = _data((1, tokens, 1024), BF16, "normal", 22), _data((1, tokens, 1024), BF16, "normal", 23)
        on, on_calls = _vjp(module, x, grad, None, "1")
        off, _ = _vjp(module, x, grad, None, "0")
    finally:
        module.document_positions = None
    assert on_calls == 0, "the kernel took a packed row"
    _assert_none(_compare("packed row", on, off, metrics))
    tiny = torch.full((64,), 1e-39, device=DEVICE)
    index = torch.arange(64, device=DEVICE)
    atomic = torch.zeros_like(tiny).index_add(0, index, tiny)
    record = {"index_add_flushes_subnormal_addends": bool((atomic == 0).all())}
    torch.use_deterministic_algorithms(True)
    try:
        kept = torch.zeros_like(tiny).index_add(0, index, tiny)
        record["deterministic_index_add_keeps_them"] = bool(torch.equal(kept, tiny))
    except RuntimeError as error:
        record["deterministic_index_add_error"] = repr(error)
    finally:
        torch.use_deterministic_algorithms(False)
    metrics["packed_path_follow_up"] = record
    log(f"  packed path: {record}")


def test_calls_upstream_runs_on_torch_conv1d_run_upstream(metrics: dict) -> None:
    """Where upstream's ``causal_conv1d_fn`` runs torch's conv1d (the modeling module holding the torch body, as its
    capture does without causal-conv1d, or a ``torch.export`` trace), a call runs upstream's forward bit for bit; the
    same call with the package captured takes the kernel. Red if the kernel took one. How many of the kernel's bits
    differ from torch's conv1d there is recorded."""
    module = _convolution(MINI_CONVOLUTION, _weight(1024, 4, FP32, 81))
    x, grad = _data((2, 129, 1024), BF16, "normal", 82), _data((2, 129, 1024), BF16, "normal", 83)
    mask = _mask("right", 2, 129, 84)
    failures = _bitwise_case("package captured", module, x, grad, mask, metrics)
    kernel = _kernel_vjp(x, module.conv1d.weight.squeeze(1), mask, grad)
    torch_body = inkling2_loop_modeling.causal_conv1d_fn.__wrapped__
    cases = {
        "torch body captured": mock.patch.object(inkling2_loop_modeling, "causal_conv1d_fn", torch_body),
        "torch.export trace": mock.patch(
            "transformers.integrations.hub_kernels.is_torchdynamo_exporting", return_value=True
        ),
    }
    differing = {}
    for name, on_torch in cases.items():
        with on_torch:
            failures += _bitwise_case(name, module, x, grad, mask, metrics, on_kernel=False)
            upstream, _ = _vjp(module, x, grad, mask, "0")
        differing[name] = {
            output: int((~bits_equal(a, b)).sum()) for output, a, b in zip(("y", "dx"), kernel, upstream, strict=True)
        }
    metrics["torch_conv1d_upstream.kernel_bits_differing"] = differing
    log(f"  kernel bits off upstream on torch's conv1d: {differing}")
    _assert_none(failures)


def test_the_graph_keeps_no_activation(metrics: dict) -> None:
    """The kernel's backward keeps only the weight and the mask; upstream keeps causal-conv1d's fp32 input. Red if the
    Function saved the input or an intermediate."""
    module = _convolution(MINI_CONVOLUTION, _weight(1024, 4, BF16, 41))
    x = _data((1, 4096, 1024), BF16, "normal", 42).requires_grad_()
    mask = _mask("right", 1, 4096, 43)
    saved = {}
    for knob in ("1", "0"):
        with mock.patch.dict(os.environ, {KNOB: knob}):
            saved[knob] = sum(saved_tensor_bytes(lambda x: module(x, conv_mask=mask), x))
    metrics["saved_bytes"] = {"kernel": saved["1"], "upstream": saved["0"]}
    kept = module.conv1d.weight.untyped_storage().nbytes() + mask.untyped_storage().nbytes()
    assert saved["1"] == kept, saved
    assert saved["0"] >= x.numel() * 4, saved


def _forward_backward_ms(module, x: torch.Tensor, grad: torch.Tensor) -> float:
    times = []
    for repeat in range(TIMING_WARMUPS + TIMING_REPEATS):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        torch.autograd.grad(module(x), x, grad)
        end.record()
        torch.cuda.synchronize()
        if repeat >= TIMING_WARMUPS:
            times.append(start.elapsed_time(end))
    return sorted(times)[len(times) // 2]


def test_the_kernel_takes_less_time_than_upstream(metrics: dict) -> None:
    """Forward plus backward of one 16,384-token row at both widths, bf16 weights, timed with CUDA events. Red if the
    kernel lost to the path it replaces."""
    timings = {}
    for width in WIDTHS:
        module = _convolution(MINI_CONVOLUTION, _weight(width, 4, BF16, width))
        x = _data((1, TIMED_TOKENS, width), BF16, "normal", 51).requires_grad_()
        grad = _data((1, TIMED_TOKENS, width), BF16, "normal", 52)
        row = {}
        for name, knob in (("kernel_ms", "1"), ("upstream_ms", "0")):
            with mock.patch.dict(os.environ, {KNOB: knob}):
                row[name] = _forward_backward_ms(module, x, grad)
        timings[f"{TIMED_TOKENS}x{width}"] = row
    metrics["forward_backward_ms"] = timings
    log(f"  forward + backward: {timings}")
    assert all(t["kernel_ms"] < t["upstream_ms"] for t in timings.values()), timings


def test_calls_without_a_gradient_run_the_forward_kernel_alone(metrics: dict) -> None:
    """Under ``no_grad``, ``inference_mode`` or on a frozen input no autograd Function runs, and the output is the
    gradient path's bits. The control: with a gradient to record, the trap on the Function fires."""
    weight, mask = _weight(1024, 4, FP32, 61), _mask("right", 2, 37, 62)
    x = _data((2, 37, 1024), BF16, "normal", 63).requires_grad_()
    want = causal_depthwise_conv(x, weight, mask, 2.0).detach()
    trap = mock.patch.object(kernels._CausalDepthwiseConv, "apply", side_effect=AssertionError("the Function ran"))
    outputs = {}
    with trap:
        with torch.no_grad():
            outputs["no_grad"] = causal_depthwise_conv(x, weight, mask, 2.0)
        with torch.inference_mode():
            outputs["inference_mode"] = causal_depthwise_conv(x.detach(), weight, mask, 2.0)
        outputs["frozen"] = causal_depthwise_conv(x.detach(), weight, mask, 2.0)
        try:
            causal_depthwise_conv(x, weight, mask, 2.0)
        except AssertionError:
            outputs["control"] = None
    assert "control" in outputs, "the trap did not fire on a call that records a gradient"
    for name in ("no_grad", "inference_mode", "frozen"):
        assert outputs[name].grad_fn is None, name
        assert bits_equal(outputs[name], want).all(), f"{name} differs from the gradient path"


def test_runs_repeat_bit_for_bit(metrics: dict) -> None:
    weight, mask = _weight(2304, 4, BF16, 71), _mask("left", 3, 1025, 72)
    x, grad = _data((3, 1025, 2304), BF16, "wide", 73), _data((3, 1025, 2304), BF16, "wide", 74)
    first, second = (_kernel_vjp(x, weight, mask, grad) for _ in range(2))
    assert all(torch.equal(a, b) for a, b in zip(first, second, strict=True))


@gpu_test_main(exact_world_size=1, prefix="causal_depthwise_conv", partial_state=False)
def run(ctx) -> dict:
    if not is_hopper_gpu():
        # The launcher reads exit 0 with a SKIP line as a skip.
        log("SKIP: the causal depthwise convolution kernel serves Inkling-2-Mini on Hopper alone")
        sys.exit(0)
    apply_inkling2_patches()
    checks: dict[str, bool] = {}
    metrics: dict = {}
    record_check(
        checks, "premise_a_package_chains", lambda: test_premise_a_the_package_chains_flushing_multiply_adds(metrics)
    )
    record_check(
        checks, "premise_b_scalar_division", lambda: test_premise_b_scalar_division_is_a_reciprocal_multiply(metrics)
    )
    record_check(
        checks,
        "premise_c_channel_first_order",
        lambda: test_premise_c_the_channel_first_input_gradient_chains_from_the_oldest_tap(metrics),
    )
    record_check(
        checks, "no_compile_after_warm_up", lambda: test_no_compile_after_the_warm_up_for_any_shape_or_layout(metrics)
    )
    record_check(checks, "removed_warm_up_compiles", lambda: test_a_removed_warm_up_is_caught_by_the_count(metrics))
    record_check(checks, "shape_list", lambda: test_the_shape_list_bit_for_bit(metrics))
    record_check(checks, "sweep", lambda: test_every_dtype_taps_mask_and_data_kind_bit_for_bit(metrics))
    record_check(
        checks, "deterministic_package_path", lambda: test_the_deterministic_package_path_bit_for_bit(metrics)
    )
    record_check(checks, "views_and_layouts", lambda: test_views_and_layouts_bit_for_bit(metrics))
    record_check(checks, "fault_controls", lambda: test_injected_faults_fail_the_comparison(metrics))
    record_check(checks, "packed_rows", lambda: test_packed_rows_keep_the_existing_path(metrics))
    record_check(
        checks, "torch_conv1d_upstream", lambda: test_calls_upstream_runs_on_torch_conv1d_run_upstream(metrics)
    )
    record_check(checks, "saved_bytes", lambda: test_the_graph_keeps_no_activation(metrics))
    record_check(checks, "faster_than_upstream", lambda: test_the_kernel_takes_less_time_than_upstream(metrics))
    record_check(
        checks, "no_grad_forward_only", lambda: test_calls_without_a_gradient_run_the_forward_kernel_alone(metrics)
    )
    record_check(checks, "repeatable", lambda: test_runs_repeat_bit_for_bit(metrics))
    return {"checks": checks, "metrics": metrics}


if __name__ == "__main__":
    run()
