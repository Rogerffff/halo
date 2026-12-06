"""Inkling 2's head-vector norms over contiguous ``[B, N, H, D]`` bf16 vectors: the L2 clip (with a learned scale, and
a log scale per position) and the unweighted RMS norm. Each reduction is torch's own op on an fp32 tensor of the
values, shape and strides of the one upstream reduces; four Triton launches do the elementwise rest, each step one IEEE
round-to-nearest PTX instruction in the order of upstream's eager ops and of autograd's nodes, so outputs and gradients
match upstream bit for bit. The backward saves the bf16 input and one fp32 statistic per vector."""

from __future__ import annotations

import functools

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from halo.kernels.lowp.fake_quant_triton import mul_rn
from halo.kernels.rounded_arithmetic import add_rn, div_rn, fp32_reciprocal

# A program's tile holds this many entries: ``_TILE // width`` vectors.
_TILE = 2048
# Upstream's literal in the clip's ``threshold / (norm + 1e-6)``.
CLIP_EPS = 1e-6
# The input dtype the GPU test proves bit for bit against upstream; a caller runs upstream's forward on any other.
SUPPORTED_DTYPES = (torch.bfloat16,)
# A launch specializes on the head width alone, which must be a power of two.
MIN_WIDTH, MAX_WIDTH = 1, _TILE
# The address alignment, in bytes, of every tensor a launch reads or writes by vector: the binaries specialize on it.
ALIGNMENT = 16
# Distinct gradient layouts whose upstream product and input-gradient layouts stay cached.
_LAYOUT_CACHE_SIZE = 4096


@triton.jit
def _rows_and_columns(n_rows, WIDTH: tl.constexpr, ROWS: tl.constexpr):
    # int64, as rows * width can exceed 2**31.
    rows = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
    return rows, tl.arange(0, WIDTH), rows < n_rows


@triton.jit
def _vector_index(rows, heads, length):
    """``(batch, position, head)`` of each row of a contiguous ``[B, N, H, D]`` tensor."""
    token = rows // heads
    return token // length, token % length, rows % heads


@triton.jit
def _vector_offsets(rows, columns, heads, length, stride_batch, stride_position, stride_head, WIDTH: tl.constexpr):
    """The offsets of each row's vector in a ``[B, N, H, D]`` layout of these outer strides whose vectors are
    contiguous at multiples of the width."""
    batch, position, head = _vector_index(rows, heads, length)
    base = batch * stride_batch + position * stride_position + head * stride_head
    return tl.multiple_of(base, WIDTH)[:, None] + columns[None, :]


@triton.jit
def _scaled_input(x_ptr, scale_ptr, rows, columns, valid, heads, has_scale, WIDTH: tl.constexpr):
    """``x.float() * scale.float()``, or ``x.float()``: upstream's ``u``."""
    mask = valid[:, None]
    u = tl.load(x_ptr + rows[:, None] * WIDTH + columns[None, :], mask=mask, other=0.0).to(tl.float32)
    if has_scale:
        scale_offsets = (rows % heads)[:, None] * WIDTH + columns[None, :]
        u = mul_rn(u, tl.load(scale_ptr + scale_offsets, mask=mask, other=0.0))
    return u


@triton.jit
def _log_scale(tau_ptr, rows, valid, heads, length, tau_stride_batch):
    batch, position, _ = _vector_index(rows, heads, length)
    return tl.load(tau_ptr + batch * tau_stride_batch + position, mask=valid, other=1.0)[:, None]


@triton.jit
def _clip_terms(norm, eps, threshold):
    """``r = 1 / (norm + eps)``, ``p = r * threshold`` (``Tensor.__rtruediv__``) and ``f = clamp(p, max=1)``, which
    keeps a NaN as torch's clamp does."""
    one = tl.full([], 1.0, tl.float32)
    reciprocal = div_rn(one, add_rn(norm, eps))
    p = mul_rn(reciprocal, threshold)
    return reciprocal, p, tl.where(p > one, one, p)


@triton.jit
def _output_gradient(
    grad_ptr,
    tau_ptr,
    rows,
    columns,
    valid,
    heads,
    length,
    tau_stride_batch,
    grad_stride_batch,
    grad_stride_position,
    grad_stride_head,
    has_tau,
    WIDTH: tl.constexpr,
):
    """The cotangent reaching ``u * f``: ``grad.float()``, through the log scale's multiply and its two roundings
    under ``has_tau``."""
    offsets = _vector_offsets(
        rows, columns, heads, length, grad_stride_batch, grad_stride_position, grad_stride_head, WIDTH
    )
    gz = tl.load(grad_ptr + offsets, mask=valid[:, None], other=0.0).to(tl.float32)
    if has_tau:
        tau = _log_scale(tau_ptr, rows, valid, heads, length, tau_stride_batch)
        gz = mul_rn(gz, tau).to(grad_ptr.dtype.element_ty).to(tl.float32)
    return gz


# Row counts, head counts, lengths and strides change with the batch, the layer and the gradient's layout; specialized,
# each class of them (1, a multiple of 16, neither) would compile its own binary mid-step, and so would the mode
# flags. The scale is a parameter's fp32 copy and the log scale a caller's, at whatever offset their owners give them.
@triton.jit(
    do_not_specialize=["n_rows", "heads", "has_scale", "square"],
    do_not_specialize_on_alignment=["scale_ptr"],
)
def _head_norm_staging_kernel(
    x_ptr, scale_ptr, out_ptr, n_rows, heads, has_scale, square, WIDTH: tl.constexpr, ROWS: tl.constexpr
):
    """``u``, or ``u * u`` (``u.square()``), in fp32: the tensor torch's norm or mean reduces."""
    rows, columns, valid = _rows_and_columns(n_rows, WIDTH, ROWS)
    u = _scaled_input(x_ptr, scale_ptr, rows, columns, valid, heads, has_scale, WIDTH)
    if square:
        u = mul_rn(u, u)
    tl.store(out_ptr + rows[:, None] * WIDTH + columns[None, :], u, mask=valid[:, None])


@triton.jit(
    do_not_specialize=["n_rows", "heads", "length", "tau_stride_batch", "has_scale", "has_tau", "rms"],
    do_not_specialize_on_alignment=["scale_ptr", "tau_ptr"],
)
def _head_norm_fwd_kernel(
    x_ptr,
    scale_ptr,
    stat_ptr,
    tau_ptr,
    out_ptr,
    n_rows,
    heads,
    length,
    tau_stride_batch,
    has_scale,
    has_tau,
    rms,
    clip_eps,
    threshold,
    WIDTH: tl.constexpr,
    ROWS: tl.constexpr,
):
    """``u * r`` for the RMS norm (``r`` the per-vector rsqrt); ``u * f`` for the clip (``stat`` the norm), rounded to
    the output dtype and, under ``has_tau``, multiplied by the log scale and rounded again."""
    rows, columns, valid = _rows_and_columns(n_rows, WIDTH, ROWS)
    u = _scaled_input(x_ptr, scale_ptr, rows, columns, valid, heads, has_scale, WIDTH)
    stat = tl.load(stat_ptr + rows, mask=valid, other=1.0)[:, None]
    if rms:
        z = mul_rn(u, stat)
    else:
        z = mul_rn(u, _clip_terms(stat, clip_eps, threshold)[2])
        if has_tau:
            tau = _log_scale(tau_ptr, rows, valid, heads, length, tau_stride_batch)
            z = mul_rn(z.to(out_ptr.dtype.element_ty).to(tl.float32), tau)
    tl.store(out_ptr + rows[:, None] * WIDTH + columns[None, :], z.to(out_ptr.dtype.element_ty), mask=valid[:, None])


@triton.jit(
    do_not_specialize=[
        "n_rows",
        "heads",
        "length",
        "tau_stride_batch",
        "grad_stride_batch",
        "grad_stride_position",
        "grad_stride_head",
        "product_stride_batch",
        "product_stride_position",
        "product_stride_head",
        "has_scale",
        "has_tau",
    ],
    do_not_specialize_on_alignment=["scale_ptr", "tau_ptr"],
)
def _head_norm_bwd_product_kernel(
    x_ptr,
    scale_ptr,
    tau_ptr,
    grad_ptr,
    product_ptr,
    n_rows,
    heads,
    length,
    tau_stride_batch,
    grad_stride_batch,
    grad_stride_position,
    grad_stride_head,
    product_stride_batch,
    product_stride_position,
    product_stride_head,
    has_scale,
    has_tau,
    WIDTH: tl.constexpr,
    ROWS: tl.constexpr,
):
    """``gz * u``, the product whose ``sum_to`` is the gradient of the per-vector factor."""
    rows, columns, valid = _rows_and_columns(n_rows, WIDTH, ROWS)
    u = _scaled_input(x_ptr, scale_ptr, rows, columns, valid, heads, has_scale, WIDTH)
    gz = _output_gradient(
        grad_ptr,
        tau_ptr,
        rows,
        columns,
        valid,
        heads,
        length,
        tau_stride_batch,
        grad_stride_batch,
        grad_stride_position,
        grad_stride_head,
        has_tau,
        WIDTH,
    )
    offsets = _vector_offsets(
        rows, columns, heads, length, product_stride_batch, product_stride_position, product_stride_head, WIDTH
    )
    tl.store(product_ptr + offsets, mul_rn(gz, u), mask=valid[:, None])


@triton.jit(
    do_not_specialize=[
        "n_rows",
        "heads",
        "length",
        "tau_stride_batch",
        "grad_stride_batch",
        "grad_stride_position",
        "grad_stride_head",
        "sum_stride_batch",
        "sum_stride_position",
        "sum_stride_head",
        "dx_stride_batch",
        "dx_stride_position",
        "dx_stride_head",
        "has_scale",
        "has_tau",
        "rms",
    ],
    do_not_specialize_on_alignment=["scale_ptr", "tau_ptr"],
)
def _head_norm_bwd_kernel(
    x_ptr,
    scale_ptr,
    tau_ptr,
    stat_ptr,
    grad_ptr,
    sum_ptr,
    dx_ptr,
    n_rows,
    heads,
    length,
    tau_stride_batch,
    grad_stride_batch,
    grad_stride_position,
    grad_stride_head,
    sum_stride_batch,
    sum_stride_position,
    sum_stride_head,
    dx_stride_batch,
    dx_stride_position,
    dx_stride_head,
    has_scale,
    has_tau,
    rms,
    clip_eps,
    threshold,
    inv_width,
    WIDTH: tl.constexpr,
    ROWS: tl.constexpr,
):
    """``dx`` from the two gradients of ``u``: through ``u * f`` (``u * r``) and through the norm (the mean), the
    latter from torch's sum of the product kernel's output, each node rounding where autograd's rounds."""
    rows, columns, valid = _rows_and_columns(n_rows, WIDTH, ROWS)
    u = _scaled_input(x_ptr, scale_ptr, rows, columns, valid, heads, has_scale, WIDTH)
    gz = _output_gradient(
        grad_ptr,
        tau_ptr,
        rows,
        columns,
        valid,
        heads,
        length,
        tau_stride_batch,
        grad_stride_batch,
        grad_stride_position,
        grad_stride_head,
        has_tau,
        WIDTH,
    )
    batch, position, head = _vector_index(rows, heads, length)
    sum_offsets = batch * sum_stride_batch + position * sum_stride_position + head * sum_stride_head
    total = tl.load(sum_ptr + sum_offsets, mask=valid, other=0.0)[:, None]
    stat = tl.load(stat_ptr + rows, mask=valid, other=1.0)[:, None]
    zero = tl.full([], 0.0, tl.float32)
    if rms:
        # RsqrtBackward0: (-0.5 * g) * r.pow(3), the cube (r * r) * r; MeanBackward1 divides by the width; and
        # PowBackward0 of the square: g * (2.0 * u).
        grad_mean = mul_rn(mul_rn(total, tl.full([], -0.5, tl.float32)), mul_rn(mul_rn(stat, stat), stat))
        through_stat = mul_rn(mul_rn(grad_mean, inv_width), mul_rn(u, tl.full([], 2.0, tl.float32)))
        grad_u = add_rn(mul_rn(gz, stat), through_stat)
    else:
        reciprocal, p, f = _clip_terms(stat, clip_eps, threshold)
        # ClampBackward1, MulBackward1 by the threshold, ReciprocalBackward0 (-g * (r * r)) and the vector norm's
        # g * (u / norm), zero where the norm is.
        grad_reciprocal = mul_rn(tl.where(p <= 1.0, total, zero), threshold)
        grad_norm = mul_rn(mul_rn(grad_reciprocal, tl.full([], -1.0, tl.float32)), mul_rn(reciprocal, reciprocal))
        ratio = tl.where(stat == zero, zero, div_rn(u, stat))
        grad_u = add_rn(mul_rn(gz, f), mul_rn(grad_norm, ratio))
    if has_scale:
        scale_offsets = head[:, None] * WIDTH + columns[None, :]
        grad_u = mul_rn(grad_u, tl.load(scale_ptr + scale_offsets, mask=valid[:, None], other=0.0))
    dx_offsets = _vector_offsets(
        rows, columns, heads, length, dx_stride_batch, dx_stride_position, dx_stride_head, WIDTH
    )
    tl.store(dx_ptr + dx_offsets, grad_u.to(dx_ptr.dtype.element_ty), mask=valid[:, None])


@functools.cache
def _fp32(value: float) -> float:
    """``value`` as torch's CUDA kernels take a Python scalar: rounded to fp32."""
    return torch.tensor(value, dtype=torch.float32).item()


def has_kernel_layout(x: torch.Tensor) -> bool:
    """Whether ``x`` is contiguous at an ``ALIGNMENT``-byte address, the input layout the kernels read."""
    return x.is_contiguous() and x.data_ptr() % ALIGNMENT == 0


def _addresses_vectors(shape: torch.Size, stride: tuple[int, ...]) -> bool:
    """Whether a ``[B, N, H, D]`` layout of ``stride`` holds each vector contiguous at a multiple of the width, as the
    kernels address a gradient, product or input gradient by row."""
    width = shape[-1]
    return (width == 1 or stride[-1] == 1) and all(
        s % width == 0 for s, n in zip(stride[:3], shape[:3], strict=True) if n > 1
    )


def _launch_shape(x: torch.Tensor) -> tuple[int, int, int, int, tuple[int]]:
    """Rows, heads, length, rows per program and the grid of a contiguous ``[B, N, H, D]`` input."""
    _, length, heads, width = x.shape
    n_rows = x.numel() // width
    rows_per_program = _TILE // width
    return n_rows, heads, length, rows_per_program, (triton.cdiv(n_rows, rows_per_program),)


def _tau_stride(tau: torch.Tensor | None) -> int:
    """The batch stride of the ``[B or 1, N]`` log scale: 0 where one row serves every batch row."""
    return 0 if tau is None or tau.shape[0] == 1 else tau.stride(0)


def _meta(shape: tuple[int, ...], stride: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
    return torch.empty_strided(shape, stride, dtype=dtype, device="meta")


def _views_as_merged_heads(t: torch.Tensor) -> bool:
    heads, width = t.shape[-2:]
    return heads == 1 or width == 1 or t.stride(-2) == width * t.stride(-1)


@functools.lru_cache(maxsize=_LAYOUT_CACHE_SIZE)
def _backward_strides(
    shape, grad_stride, has_scale, tau_layout, rms, merges_heads
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """The strides of the product upstream's backward sums (``gz * u``) and of its input gradient, from upstream's own
    ops on meta tensors (TensorIterator lays a result out by its operands' strides alike on every device) for a
    contiguous input: that of ``gz * f``, the first of the two gradients of ``u`` to reach its input buffer, which
    keeps its layout, through the scale and back to bf16; contiguous instead where the input views merged heads and
    that layout does not, as autograd's reshape back to them then copies it to contiguous."""
    u = torch.empty(shape, dtype=torch.bfloat16, device="meta").float()
    scale = torch.empty(shape[-2:], device="meta") if has_scale else None
    if scale is not None:
        u = u * scale
    if rms:
        factor = torch.rsqrt(u.square().mean(-1, keepdim=True) + 1.0)
    else:
        factor = (1.0 / (torch.linalg.vector_norm(u, dim=-1, keepdim=True) + CLIP_EPS)).clamp(max=1.0)
    gz = _meta(shape, grad_stride, torch.bfloat16).float()
    if tau_layout is not None:
        gz = (gz * _meta(*tau_layout, torch.float32)[..., None, None]).to(torch.bfloat16).float()
    dx = gz * factor
    if scale is not None:
        dx = dx * scale
    dx = dx.to(torch.bfloat16)
    if merges_heads and not _views_as_merged_heads(dx):
        dx = dx.contiguous()
    return (gz * u).stride(), dx.stride()


def _written(like: torch.Tensor, stride: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
    """A fresh tensor of ``like``'s shape for a kernel to write by row: of ``stride`` where that layout holds each
    vector contiguous at a multiple of the width, else contiguous, for ``_laid_out`` to move."""
    if _addresses_vectors(like.shape, stride):
        return torch.empty_strided(like.shape, stride, device=like.device, dtype=dtype)
    return torch.empty(like.shape, device=like.device, dtype=dtype)


def _laid_out(t: torch.Tensor, stride: tuple[int, ...]) -> torch.Tensor:
    if t.stride() == stride:
        return t
    return torch.empty_strided(t.shape, stride, device=t.device, dtype=t.dtype).copy_(t)


def _readable_gradient(grad: torch.Tensor) -> torch.Tensor:
    """``grad`` where the kernels can read its vectors as they are, else a contiguous copy at a fresh address."""
    if _addresses_vectors(grad.shape, grad.stride()) and grad.data_ptr() % ALIGNMENT == 0:
        return grad
    return grad.clone(memory_format=torch.contiguous_format)


def _forward(x, scale, tau, threshold, eps, rms) -> tuple[torch.Tensor, torch.Tensor]:
    """The output and the per-vector statistic ``[B, N, H, 1]``: the norm for the clip, the rsqrt for the RMS norm.
    On a contiguous input upstream's fp32 copy, the tensor it reduces and its output are contiguous too."""
    n_rows, heads, length, rows_per_program, grid = _launch_shape(x)
    width = x.shape[-1]
    staged = torch.empty(x.shape, device=x.device, dtype=torch.float32)
    # An absent operand's pointer is any fp32 tensor's, which the flags keep unread.
    _head_norm_staging_kernel[grid](
        x,
        staged if scale is None else scale,
        staged,
        n_rows,
        heads,
        int(scale is not None),
        int(rms),
        WIDTH=width,
        ROWS=rows_per_program,
    )
    if rms:
        stat = torch.rsqrt(staged.mean(-1, keepdim=True) + eps)
    else:
        stat = torch.linalg.vector_norm(staged, dim=-1, keepdim=True)
    del staged
    out = torch.empty_like(x)
    _head_norm_fwd_kernel[grid](
        x,
        stat if scale is None else scale,
        stat,
        stat if tau is None else tau,
        out,
        n_rows,
        heads,
        length,
        _tau_stride(tau),
        int(scale is not None),
        int(tau is not None),
        int(rms),
        _fp32(CLIP_EPS),
        _fp32(threshold),
        WIDTH=width,
        ROWS=rows_per_program,
    )
    return out, stat


def _backward(x, scale, tau, stat, grad, threshold, rms, merges_heads) -> torch.Tensor:
    n_rows, heads, length, rows_per_program, grid = _launch_shape(x)
    width = x.shape[-1]
    tau_layout = None if tau is None else (tuple(tau.shape), tau.stride())
    product_stride, dx_stride = _backward_strides(
        tuple(x.shape), grad.stride(), scale is not None, tau_layout, rms, merges_heads
    )
    source = _readable_gradient(grad)
    flags = (int(scale is not None), int(tau is not None))
    scale_ptr = stat if scale is None else scale
    tau_ptr = stat if tau is None else tau
    common = (n_rows, heads, length, _tau_stride(tau), *source.stride()[:3])
    product = _written(x, product_stride, torch.float32)
    _head_norm_bwd_product_kernel[grid](
        x,
        scale_ptr,
        tau_ptr,
        source,
        product,
        *common,
        *product.stride()[:3],
        *flags,
        WIDTH=width,
        ROWS=rows_per_program,
    )
    product = _laid_out(product, product_stride)
    # ``sum_to`` sums no dimension of one entry, which would turn a -0.0 into +0.0.
    total = product.sum(-1, keepdim=True) if width > 1 else product
    del product
    dx = _written(x, dx_stride, x.dtype)
    _head_norm_bwd_kernel[grid](
        x,
        scale_ptr,
        tau_ptr,
        stat,
        source,
        total,
        dx,
        *common,
        *total.stride()[:3],
        *dx.stride()[:3],
        *flags,
        int(rms),
        _fp32(CLIP_EPS),
        _fp32(threshold),
        fp32_reciprocal(width),
        WIDTH=width,
        ROWS=rows_per_program,
    )
    return _laid_out(dx, dx_stride)


class _HeadVectorNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, scale, tau, threshold, eps, rms, merges_heads):
        out, stat = _forward(x, scale, tau, threshold, eps, rms)
        ctx.save_for_backward(x, scale, tau, stat)
        ctx.constants = (threshold, rms, merges_heads)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        x, scale, tau, stat = ctx.saved_tensors
        return _backward(x, scale, tau, stat, grad, *ctx.constants), None, None, None, None, None, None


def _validate_operands(x: torch.Tensor, scale: torch.Tensor | None, tau: torch.Tensor | None) -> None:
    """Raise ``ValueError`` on operands the kernels cannot take: ``x`` a non-empty CUDA bf16 ``[B, N, H, D]`` of the
    kernel layout (``has_kernel_layout``) with ``D`` a power of two, ``scale`` a contiguous fp32 ``[H, D]``, ``tau``
    an fp32 ``[B or 1, N]`` of unit last stride."""
    if x.dim() != 4 or not x.is_cuda or x.dtype not in SUPPORTED_DTYPES or x.numel() == 0:
        raise ValueError(
            f"head_vector_norm takes a non-empty CUDA bf16 [B, N, H, D] input, got {tuple(x.shape)} {x.dtype} on "
            f"{x.device}"
        )
    width = x.shape[-1]
    if not has_kernel_layout(x) or width & (width - 1) or not MIN_WIDTH <= width <= MAX_WIDTH:
        raise ValueError(
            f"head_vector_norm takes a contiguous, {ALIGNMENT}-byte-aligned input whose head width is a power of two "
            f"up to {MAX_WIDTH}, got shape {tuple(x.shape)}, strides {x.stride()}"
        )
    if scale is not None and (
        scale.shape != x.shape[-2:] or scale.dtype != torch.float32 or scale.stride() != (width, 1)
    ):
        raise ValueError(
            f"head_vector_norm takes a contiguous fp32 [H, D] scale, got {tuple(scale.shape)} {scale.dtype}"
        )
    if tau is not None and (
        tau.dim() != 2
        or tau.shape[0] not in (1, x.shape[0])
        or tau.shape[1] != x.shape[1]
        or tau.dtype != torch.float32
        or tau.stride(-1) != 1
    ):
        raise ValueError(f"head_vector_norm takes an fp32 [B or 1, N] log scale, got {tuple(tau.shape)} {tau.dtype}")


def _merges_heads(x: torch.Tensor) -> bool:
    """Whether ``x`` is a ``view`` of a ``[..., H * D]`` tensor, so autograd reshapes ``dx`` back to it."""
    node = x.grad_fn
    return type(node).__name__ == "ViewBackward0" and tuple(node._saved_self_sym_sizes) == (
        *x.shape[:-2],
        x.shape[-2] * x.shape[-1],
    )


def _apply(x, scale, tau, threshold, eps, rms) -> torch.Tensor:
    _validate_operands(x, scale, tau)
    if not torch.is_grad_enabled():
        return _forward(x, scale, tau, threshold, eps, rms)[0]
    if any(t is not None and t.requires_grad for t in (scale, tau)):
        raise ValueError(
            "head_vector_norm computes no gradient for the scale or the log scale: run a trained scale on upstream's "
            "forward"
        )
    if x.requires_grad:
        return _HeadVectorNorm.apply(x, scale, tau, threshold, eps, rms, _merges_heads(x))
    return _forward(x, scale, tau, threshold, eps, rms)[0]


def head_vector_l2_clip(
    x: torch.Tensor, threshold: float, scale: torch.Tensor | None = None, tau: torch.Tensor | None = None
) -> torch.Tensor:
    """Upstream's L2 clip of each head vector of ``x``: ``u * clamp(threshold / (||u|| + 1e-6), max=1)`` for ``u =
    x.float() * scale`` (``x.float()`` without ``scale``), stored in ``x``'s dtype; with ``tau``, the ``[B or 1, N]``
    log scale, that result times ``tau`` stored again (``LogScaledL2Clip``). The output is contiguous, as upstream's
    is; ``dx`` takes the strides upstream's would for any cotangent, except a ``dx`` autograd would copy to contiguous
    on its way to a ``view``'s source, written contiguous. Raises ``ValueError`` on operands the kernels cannot take
    (see ``_validate_operands``). Differentiable once in ``x`` (``scale`` and ``tau`` take no gradient); with no
    gradient to record it saves nothing."""
    return _apply(x, scale, tau, float(threshold), 0.0, False)


def head_vector_rms_norm(x: torch.Tensor, eps: float) -> torch.Tensor:
    """Upstream's unweighted RMS norm of each head vector of ``x``, ``u * rsqrt(mean(u * u) + eps)`` for ``u =
    x.float()``, stored in ``x``'s dtype. Lays out, raises and differentiates as ``head_vector_l2_clip`` does."""
    return _apply(x, None, None, 0.0, float(eps), True)


def warm_head_vector_norm_kernels(device: torch.device, width: int) -> None:
    """Compile the four kernels for bf16 head vectors of ``width`` on ``device``, the only property a launch
    specializes on (every mode and gradient layout runs on the same binaries). Rank-local."""
    x = torch.zeros(1, 2, 2, width, device=device, dtype=torch.bfloat16, requires_grad=True)
    scale = torch.ones(2, width, device=device)
    tau = torch.ones(1, 2, device=device)
    out = head_vector_l2_clip(x, 1.0, scale, tau)
    torch.autograd.grad(out, x, torch.ones_like(out))
