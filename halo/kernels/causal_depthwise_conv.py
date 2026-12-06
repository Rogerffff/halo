"""A depthwise causal convolution over channel-last rows with its input added back, ``(conv(x * mask) + x) /
divisor``, as one Triton launch per direction that saves no activation. The taps chain as causal-conv1d's fast-math
channel-last kernel chains them (flushing fused multiply-adds, the oldest token first forward and the newest first
backward), and the rest rounds where torch's eager form rounds, so output and input gradient match that path bit for
bit. It computes no weight gradient."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from halo.kernels.lowp.fake_quant_triton import mul_rn
from halo.kernels.rounded_arithmetic import add_rn, fma_rn_ftz, fp32_reciprocal

# One program's tile: tokens and channels, powers of two as ``tl.arange`` takes.
_BLOCK_N = 32
_BLOCK_C = 128
# A launch specializes on the input's and output's addresses being 16-byte aligned; an input that is not is copied.
_ALIGNMENT = 16
# What the GPU test proves bit for bit against causal-conv1d's path; a caller runs that path on anything else.
SUPPORTED_KERNEL_SIZES = (2, 3, 4)
SUPPORTED_DTYPES = (torch.bfloat16, torch.float32)
SUPPORTED_WEIGHT_DTYPES = (torch.bfloat16, torch.float32)
SUPPORTED_MASK_DTYPES = (torch.int64,)


@triton.jit
def _tokens(ptr, row_base, t, shift: tl.constexpr, n_tokens, channels, c, channel_ok):
    """Tokens ``t + shift`` of the row starting at ``row_base`` as fp32, zero outside ``[0, n_tokens)``."""
    src = t + shift
    ok = (src >= 0) & (src < n_tokens)
    offsets = row_base + src.to(tl.int64)[:, None] * channels + c[None, :]
    return tl.load(ptr + offsets, mask=ok[:, None] & channel_ok[None, :], other=0.0).to(tl.float32)


@triton.jit
def _masked(
    values,
    mask_ptr,
    mask_base,
    t,
    shift: tl.constexpr,
    n_tokens,
    stride_mn,
    has_mask,
    BLOCK_N: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """``values`` times the mask of tokens ``t + shift`` as torch multiplies an fp32 tensor by an int64 one: the mask
    converted to fp32, one rounded product. Without a mask the product is by 1, which changes no value."""
    src = t + shift
    ok = (src >= 0) & (src < n_tokens) & (has_mask != 0)
    factor = tl.load(mask_ptr + mask_base + src.to(tl.int64) * stride_mn, mask=ok, other=1).to(tl.float32)
    return mul_rn(values, tl.broadcast_to(factor[:, None], (BLOCK_N, BLOCK_C)))


@triton.jit
def _tap(w_ptr, c, channel_ok, stride_wc, stride_wk, k: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_C: tl.constexpr):
    w = tl.load(w_ptr + c * stride_wc + k * stride_wk, mask=channel_ok, other=0.0).to(tl.float32)
    return tl.broadcast_to(w[None, :], (BLOCK_N, BLOCK_C))


# Token counts and the weight's and mask's layouts change with the batch and the run; specialized, each class of
# them (1, a multiple of 16, neither) would compile its own binary mid-step. The weight and the mask are read where
# they lie. The channel count stays specialized, so a row's loads vectorize: it is fixed per convolution and warmed.
@triton.jit(
    do_not_specialize=["n_tokens", "stride_wc", "stride_wk", "stride_mb", "stride_mn", "has_mask"],
    do_not_specialize_on_alignment=["w_ptr", "mask_ptr"],
)
def _causal_depthwise_conv_fwd_kernel(
    x_ptr,
    w_ptr,
    mask_ptr,
    y_ptr,
    n_tokens,
    channels,
    stride_wc,
    stride_wk,
    stride_mb,
    stride_mn,
    has_mask,
    inv_divisor,
    TAPS: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    t = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    c = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
    b = tl.program_id(2).to(tl.int64)
    channel_ok = c < channels
    # int64, as a batch of rows can exceed 2**31 elements.
    row_base = b * n_tokens * channels
    mask_base = b * stride_mb
    # causal-conv1d's chain: weight[:, 0] times the oldest token first, each tap one flushing fused multiply-add.
    acc = tl.zeros((BLOCK_N, BLOCK_C), tl.float32)
    for k in tl.static_range(TAPS - 1):
        older = _tokens(x_ptr, row_base, t, k - (TAPS - 1), n_tokens, channels, c, channel_ok)
        older = _masked(older, mask_ptr, mask_base, t, k - (TAPS - 1), n_tokens, stride_mn, has_mask, BLOCK_N, BLOCK_C)
        acc = fma_rn_ftz(_tap(w_ptr, c, channel_ok, stride_wc, stride_wk, k, BLOCK_N, BLOCK_C), older, acc)
    x = _tokens(x_ptr, row_base, t, 0, n_tokens, channels, c, channel_ok)
    newest = _masked(x, mask_ptr, mask_base, t, 0, n_tokens, stride_mn, has_mask, BLOCK_N, BLOCK_C)
    acc = fma_rn_ftz(_tap(w_ptr, c, channel_ok, stride_wc, stride_wk, TAPS - 1, BLOCK_N, BLOCK_C), newest, acc)
    # The residual is the unmasked input; torch's division by a Python scalar multiplies by its fp32 reciprocal.
    y = mul_rn(add_rn(acc, x), inv_divisor)
    offsets = row_base + t.to(tl.int64)[:, None] * channels + c[None, :]
    tl.store(y_ptr + offsets, y.to(y_ptr.dtype.element_ty), mask=(t < n_tokens)[:, None] & channel_ok[None, :])


@triton.jit(
    do_not_specialize=["n_tokens", "stride_wc", "stride_wk", "stride_mb", "stride_mn", "has_mask"],
    do_not_specialize_on_alignment=["w_ptr", "mask_ptr"],
)
def _causal_depthwise_conv_bwd_kernel(
    dy_ptr,
    w_ptr,
    mask_ptr,
    dx_ptr,
    n_tokens,
    channels,
    stride_wc,
    stride_wk,
    stride_mb,
    stride_mn,
    has_mask,
    inv_divisor,
    TAPS: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    t = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    c = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
    b = tl.program_id(2).to(tl.int64)
    channel_ok = c < channels
    row_base = b * n_tokens * channels
    mask_base = b * stride_mb
    # The division's gradient, which reaches the residual and every tap.
    grad = mul_rn(_tokens(dy_ptr, row_base, t, 0, n_tokens, channels, c, channel_ok), inv_divisor)
    # causal-conv1d's chain backward: the newest token's tap, weight[:, -1], first.
    acc = tl.zeros((BLOCK_N, BLOCK_C), tl.float32)
    acc = fma_rn_ftz(_tap(w_ptr, c, channel_ok, stride_wc, stride_wk, TAPS - 1, BLOCK_N, BLOCK_C), grad, acc)
    for lag in tl.static_range(1, TAPS):
        later = mul_rn(_tokens(dy_ptr, row_base, t, lag, n_tokens, channels, c, channel_ok), inv_divisor)
        weight = _tap(w_ptr, c, channel_ok, stride_wc, stride_wk, TAPS - 1 - lag, BLOCK_N, BLOCK_C)
        acc = fma_rn_ftz(weight, later, acc)
    # The mask's gradient, then the residual's added where autograd sums the input's two uses.
    dx = add_rn(grad, _masked(acc, mask_ptr, mask_base, t, 0, n_tokens, stride_mn, has_mask, BLOCK_N, BLOCK_C))
    offsets = row_base + t.to(tl.int64)[:, None] * channels + c[None, :]
    tl.store(dx_ptr + offsets, dx.to(dx_ptr.dtype.element_ty), mask=(t < n_tokens)[:, None] & channel_ok[None, :])


def _launchable(t: torch.Tensor) -> torch.Tensor:
    """``t`` contiguous at an aligned address, the layout the kernels specialize on: ``t`` itself where it is."""
    if t.is_contiguous() and t.data_ptr() % _ALIGNMENT == 0:
        return t
    return t.clone(memory_format=torch.contiguous_format)


def _mask_arguments(mask: torch.Tensor | None, batch: int, n_tokens: int, device: torch.device) -> tuple:
    """The mask a launch reads, its batch and token strides and whether there is one; without, an unread int64
    stand-in, so a call with no mask runs the binary of one with a mask."""
    if mask is None:
        return torch.empty(1, dtype=torch.int64, device=device), 0, 0, 0
    mask = mask.expand(batch, n_tokens)
    return mask, mask.stride(0), mask.stride(1), 1


def _launch(kernel, source: torch.Tensor, weight: torch.Tensor, mask, inv_divisor: float) -> torch.Tensor:
    """``kernel`` over ``source``, a ``[batch, tokens, channels]`` input or output gradient, into a fresh tensor of its
    shape and dtype."""
    out = torch.empty(source.shape, device=source.device, dtype=source.dtype)
    if out.numel() == 0:
        return out
    source = _launchable(source)
    batch, n_tokens, channels = source.shape
    mask, stride_mb, stride_mn, has_mask = _mask_arguments(mask, batch, n_tokens, source.device)
    kernel[(triton.cdiv(n_tokens, _BLOCK_N), triton.cdiv(channels, _BLOCK_C), batch)](
        source,
        weight,
        mask,
        out,
        n_tokens,
        channels,
        weight.stride(0),
        weight.stride(1),
        stride_mb,
        stride_mn,
        has_mask,
        inv_divisor,
        TAPS=weight.shape[1],
        BLOCK_N=_BLOCK_N,
        BLOCK_C=_BLOCK_C,
    )
    return out


class _CausalDepthwiseConv(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, mask: torch.Tensor | None, inv_divisor: float):
        ctx.save_for_backward(weight, mask)
        ctx.inv_divisor = inv_divisor
        return _launch(_causal_depthwise_conv_fwd_kernel, x, weight, mask, inv_divisor)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_y: torch.Tensor):
        weight, mask = ctx.saved_tensors
        return _launch(_causal_depthwise_conv_bwd_kernel, grad_y, weight, mask, ctx.inv_divisor), None, None, None


# Eager under torch.compile: traced, the kernel's token count would become a graph input.
@torch.compiler.disable
def causal_depthwise_conv(
    x: torch.Tensor, weight: torch.Tensor, mask: torch.Tensor | None, divisor: float
) -> torch.Tensor:
    """``(conv(x * mask[..., None]) + x) / divisor`` in fp32, stored in ``x``'s dtype, where output token ``t`` of
    ``conv`` sums ``weight[:, k] * input[t - taps + 1 + k]`` over its own row: ``x`` a CUDA ``[batch, tokens,
    channels]`` input, ``weight`` its ``[channels, taps]`` filter, ``mask`` ``None`` or a ``[batch, tokens]`` (or ``[1,
    tokens]``) mask on the convolution's input only, in the ``SUPPORTED_*`` dtypes and taps; ``divisor`` divides as
    torch's division by a Python scalar does. Differentiable once in ``x``; raises ``ValueError`` on a weight taking a
    gradient or an operand outside those. With no gradient to record it runs the forward kernel alone."""
    taps = weight.shape[-1]
    if (
        x.dim() != 3
        or weight.shape != (x.shape[-1], taps)
        or taps not in SUPPORTED_KERNEL_SIZES
        or x.dtype not in SUPPORTED_DTYPES
        or weight.dtype not in SUPPORTED_WEIGHT_DTYPES
        or (
            mask is not None
            and (
                mask.dim() != 2
                or mask.shape[1] != x.shape[1]
                or mask.shape[0] not in (1, x.shape[0])
                or mask.dtype not in SUPPORTED_MASK_DTYPES
            )
        )
    ):
        mask_layout = None if mask is None else f"{tuple(mask.shape)} {mask.dtype}"
        raise ValueError(
            f"causal_depthwise_conv takes a [batch, tokens, channels] input, a [channels, taps] weight and a [batch, "
            f"tokens] mask in SUPPORTED_DTYPES, SUPPORTED_WEIGHT_DTYPES, SUPPORTED_KERNEL_SIZES and "
            f"SUPPORTED_MASK_DTYPES; got {tuple(x.shape)} {x.dtype}, {tuple(weight.shape)} {weight.dtype} and "
            f"{mask_layout}"
        )
    if weight.requires_grad and torch.is_grad_enabled():
        raise ValueError(
            "causal_depthwise_conv computes no weight gradient: run a trained weight on causal-conv1d's path"
        )
    inv_divisor = fp32_reciprocal(divisor)
    if torch.is_grad_enabled() and x.requires_grad:
        return _CausalDepthwiseConv.apply(x, weight, mask, inv_divisor)
    return _launch(_causal_depthwise_conv_fwd_kernel, x, weight, mask, inv_divisor)


def warm_causal_depthwise_conv_kernels(
    device: torch.device, dtype: torch.dtype, weight_dtype: torch.dtype, taps: int, channels: int
) -> None:
    """Compile the forward and backward kernels on ``device`` for a ``dtype`` input of ``channels`` channels and a
    ``weight_dtype`` filter of ``taps`` taps, all a launch specializes on: any token count, batch, layout and mask (an
    int64 one or none) runs the same two binaries. Rank-local."""
    x = torch.zeros(1, 2, channels, device=device, dtype=dtype, requires_grad=True)
    weight = torch.zeros(channels, taps, device=device, dtype=weight_dtype)
    y = causal_depthwise_conv(x, weight, torch.ones(1, 2, dtype=torch.int64, device=device), 1.0)
    torch.autograd.grad(y, x, torch.ones_like(y))
