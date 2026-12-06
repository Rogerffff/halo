"""Triton kernels for Inkling-2-Mini's message gate: the unit RMS norms of ``h`` and ``m`` joined ahead of its
projections, and the tanh-gated mix ``(1 - tanh(a)) * h + tanh(b) * m`` after them, as autograd functions with eager
autograd's bits forward and backward. Every row reduction stays a torch op on the tensor autograd reduces; the kernels
run the elementwise steps in autograd's op order, each rounded once. Row strides, the width and the row count are
runtime arguments, so one compile per dtype serves every shape and strided view."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from halo.kernels.lowp.fake_quant_triton import mul_rn
from halo.kernels.rounded_arithmetic import add_rn, fma_rn, sub_rn, tanh_keeping_subnormals

SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
# Contract tanh's derivative ``1 - t * t`` into one fused multiply-add, as nvcc compiles torch's ``tanh_backward``; the
# GPU test pins which form matches torch bit for bit.
TANH_GRAD_FMA = True
# One program's columns, a power of two as ``tl.arange`` takes.
_MAX_BLOCK = 512


def _block(hidden: int) -> int:
    return min(_MAX_BLOCK, triton.next_power_of_2(hidden))


def _grid(x: torch.Tensor) -> tuple[int, int]:
    """One program per row and block of columns."""
    hidden = x.shape[-1]
    return x.numel() // hidden, triton.cdiv(hidden, _block(hidden))


def _row_stride(x: torch.Tensor) -> int:
    return x.view(-1, x.shape[-1]).stride(0)


def has_row_stride(x: torch.Tensor) -> bool:
    """Whether ``x`` views as ``[rows, x.shape[-1]]`` without a copy, with unit column stride and one row stride: the
    layout both functions read."""
    if x.dim() == 0 or x.stride(-1) != 1:
        return False
    span = None
    for size, stride in zip(reversed(x.shape[:-1]), reversed(x.stride()[:-1]), strict=True):
        if size == 1:
            continue
        if span is not None and stride != span:
            return False
        span = stride * size
    return True


def _require_rows(*tensors: torch.Tensor) -> None:
    first = tensors[0]
    for x in tensors:
        if x.shape != first.shape or x.device != first.device or not has_row_stride(x):
            raise ValueError(
                f"tanh_gated_mix kernels take tensors of one shape and device whose rows share one stride, got "
                f"{tuple(x.shape)} with strides {x.stride()} on {x.device} beside {tuple(first.shape)} on "
                f"{first.device}: has_row_stride says which layouts they read"
            )


@triton.jit(
    do_not_specialize=["x_row_stride", "y_row_stride", "hidden"],
    do_not_specialize_on_alignment=["x_ptr", "y_ptr", "x_rstd_ptr", "y_rstd_ptr", "out_ptr"],
)
def _unit_rms_concat_fwd_kernel(
    x_ptr, y_ptr, x_rstd_ptr, y_rstd_ptr, out_ptr, x_row_stride, y_row_stride, hidden, BLOCK: tl.constexpr,
):  # fmt: skip
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    in_col = cols < hidden
    x = tl.load(x_ptr + row * x_row_stride + cols, mask=in_col, other=0.0)
    y = tl.load(y_ptr + row * y_row_stride + cols, mask=in_col, other=0.0)
    out_row = out_ptr + row * 2 * hidden
    dtype = out_ptr.dtype.element_ty
    # One rounding for the product and one, to nearest even, for the cast: torch's multiply, then its ``to``.
    tl.store(out_row + cols, mul_rn(x, tl.load(x_rstd_ptr + row)).to(dtype), mask=in_col)
    tl.store(out_row + hidden + cols, mul_rn(y, tl.load(y_rstd_ptr + row)).to(dtype), mask=in_col)


@triton.jit(
    do_not_specialize=["x_row_stride", "y_row_stride", "hidden"],
    do_not_specialize_on_alignment=["grad_ptr", "x_ptr", "y_ptr", "x_product_ptr", "y_product_ptr"],
)
def _norm_products_kernel(
    grad_ptr, x_ptr, y_ptr, x_product_ptr, y_product_ptr, x_row_stride, y_row_stride, hidden, BLOCK: tl.constexpr,
):  # fmt: skip
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    in_col = cols < hidden
    grad_row = grad_ptr + row * 2 * hidden
    cells = row * hidden + cols
    x = tl.load(x_ptr + row * x_row_stride + cols, mask=in_col, other=0.0)
    y = tl.load(y_ptr + row * y_row_stride + cols, mask=in_col, other=0.0)
    x_grad = tl.load(grad_row + cols, mask=in_col, other=0.0).to(tl.float32)
    y_grad = tl.load(grad_row + hidden + cols, mask=in_col, other=0.0).to(tl.float32)
    tl.store(x_product_ptr + cells, mul_rn(x_grad, x), mask=in_col)
    tl.store(y_product_ptr + cells, mul_rn(y_grad, y), mask=in_col)


@triton.jit(
    do_not_specialize=["x_row_stride", "y_row_stride", "hidden"],
    do_not_specialize_on_alignment=[
        "grad_ptr", "x_ptr", "y_ptr", "x_rstd_ptr", "y_rstd_ptr", "x_square_grad_ptr", "y_square_grad_ptr",
        "x_mul_ptr", "x_pow_ptr", "y_mul_ptr", "y_pow_ptr",
    ],
)  # fmt: skip
def _norm_gradients_kernel(
    grad_ptr, x_ptr, y_ptr, x_rstd_ptr, y_rstd_ptr, x_square_grad_ptr, y_square_grad_ptr,
    x_mul_ptr, x_pow_ptr, y_mul_ptr, y_pow_ptr, x_row_stride, y_row_stride, hidden, BLOCK: tl.constexpr,
):  # fmt: skip
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    in_col = cols < hidden
    grad_row = grad_ptr + row * 2 * hidden
    cells = row * hidden + cols
    x = tl.load(x_ptr + row * x_row_stride + cols, mask=in_col, other=0.0)
    y = tl.load(y_ptr + row * y_row_stride + cols, mask=in_col, other=0.0)
    x_grad = tl.load(grad_row + cols, mask=in_col, other=0.0).to(tl.float32)
    y_grad = tl.load(grad_row + hidden + cols, mask=in_col, other=0.0).to(tl.float32)
    two = tl.full([], 2.0, tl.float32)
    # The product's gradient ``grad * r``, then the square's ``g_sq * (2 * x)``, pow's backward (``2 * x`` is exact).
    tl.store(x_mul_ptr + cells, mul_rn(x_grad, tl.load(x_rstd_ptr + row)), mask=in_col)
    tl.store(x_pow_ptr + cells, mul_rn(tl.load(x_square_grad_ptr + row), mul_rn(x, two)), mask=in_col)
    tl.store(y_mul_ptr + cells, mul_rn(y_grad, tl.load(y_rstd_ptr + row)), mask=in_col)
    tl.store(y_pow_ptr + cells, mul_rn(tl.load(y_square_grad_ptr + row), mul_rn(y, two)), mask=in_col)


@triton.jit(
    do_not_specialize=["a_row_stride", "b_row_stride", "h_row_stride", "m_row_stride", "hidden"],
    do_not_specialize_on_alignment=["a_ptr", "b_ptr", "h_ptr", "m_ptr", "out_ptr"],
)
def _tanh_gated_mix_fwd_kernel(
    a_ptr, b_ptr, h_ptr, m_ptr, out_ptr, a_row_stride, b_row_stride, h_row_stride, m_row_stride, hidden,
    BLOCK: tl.constexpr,
):  # fmt: skip
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    in_col = cols < hidden
    a = tl.load(a_ptr + row * a_row_stride + cols, mask=in_col, other=0.0).to(tl.float32)
    b = tl.load(b_ptr + row * b_row_stride + cols, mask=in_col, other=0.0).to(tl.float32)
    h = tl.load(h_ptr + row * h_row_stride + cols, mask=in_col, other=0.0)
    m = tl.load(m_ptr + row * m_row_stride + cols, mask=in_col, other=0.0)
    one = tl.full([], 1.0, tl.float32)
    # Each operation rounded once, as torch's eager ops round them: no fused multiply-add, no flush to zero.
    out = add_rn(mul_rn(sub_rn(one, tanh_keeping_subnormals(a)), h), mul_rn(tanh_keeping_subnormals(b), m))
    tl.store(out_ptr + row * hidden + cols, out, mask=in_col)


@triton.jit(
    do_not_specialize=["a_row_stride", "b_row_stride", "h_row_stride", "m_row_stride", "hidden"],
    do_not_specialize_on_alignment=[
        "grad_ptr", "a_ptr", "b_ptr", "h_ptr", "m_ptr", "da_ptr", "db_ptr", "dh_ptr", "dm_ptr"
    ],
)  # fmt: skip
def _tanh_gated_mix_bwd_kernel(
    grad_ptr, a_ptr, b_ptr, h_ptr, m_ptr, da_ptr, db_ptr, dh_ptr, dm_ptr,
    a_row_stride, b_row_stride, h_row_stride, m_row_stride, hidden,
    CONTRACT_TANH_GRAD: tl.constexpr, BLOCK: tl.constexpr,
):  # fmt: skip
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    in_col = cols < hidden
    cells = row * hidden + cols
    grad = tl.load(grad_ptr + cells, mask=in_col, other=0.0)
    a = tl.load(a_ptr + row * a_row_stride + cols, mask=in_col, other=0.0).to(tl.float32)
    b = tl.load(b_ptr + row * b_row_stride + cols, mask=in_col, other=0.0).to(tl.float32)
    h = tl.load(h_ptr + row * h_row_stride + cols, mask=in_col, other=0.0)
    m = tl.load(m_ptr + row * m_row_stride + cols, mask=in_col, other=0.0)
    one = tl.full([], 1.0, tl.float32)
    forget = tanh_keeping_subnormals(a)
    gain = tanh_keeping_subnormals(b)
    if CONTRACT_TANH_GRAD:
        forget_slope = fma_rn(-forget, forget, one)
        gain_slope = fma_rn(-gain, gain, one)
    else:
        forget_slope = sub_rn(one, mul_rn(forget, forget))
        gain_slope = sub_rn(one, mul_rn(gain, gain))
    # torch's order: each product's gradient, rsub's negation, then tanh_backward's grad * (1 - t * t), each rounded
    # once; the negation multiplies by -1 so that a subnormal keeps its value and a zero its flipped sign.
    da = mul_rn(mul_rn(mul_rn(grad, h), tl.full([], -1.0, tl.float32)), forget_slope)
    db = mul_rn(mul_rn(grad, m), gain_slope)
    tl.store(da_ptr + cells, da.to(da_ptr.dtype.element_ty), mask=in_col)
    tl.store(db_ptr + cells, db.to(db_ptr.dtype.element_ty), mask=in_col)
    tl.store(dh_ptr + cells, mul_rn(grad, sub_rn(one, forget)), mask=in_col)
    tl.store(dm_ptr + cells, mul_rn(grad, gain), mask=in_col)


def _row_rstd(x: torch.Tensor, eps: float) -> torch.Tensor:
    """``rsqrt(mean(x^2) + eps)`` with a kept row axis, through upstream's unweighted RMS norm's own ops on ``x`` as
    given, so the reduction adds in the order the eager norm's does."""
    return torch.rsqrt(x.square().mean(-1, keepdim=True) + eps)


def _square_gradient(products: torch.Tensor, rstd: torch.Tensor) -> torch.Tensor:
    """The gradient eager autograd hands each element of a row's ``x.square()``, one value per row: ``sum_to``'s row
    sum of ``MulBackward0``'s ``grad * x``, then ``RsqrtBackward0``'s ``-0.5 * g * r.pow(3)`` and ``MeanBackward1``'s
    ``/ H`` (``AddBackward1`` passes it unchanged), as torch's own ops on the shapes autograd gives them."""
    return products.sum(-1, keepdim=True).mul(-0.5).mul(rstd.pow(3)).div(products.shape[-1])


def _unit_rms_concat_forward(
    x: torch.Tensor, y: torch.Tensor, x_rstd: torch.Tensor, y_rstd: torch.Tensor, out_dtype: torch.dtype
) -> torch.Tensor:
    hidden = x.shape[-1]
    out = torch.empty(*x.shape[:-1], 2 * hidden, device=x.device, dtype=out_dtype)
    if x.numel():
        _unit_rms_concat_fwd_kernel[_grid(x)](
            x, y, x_rstd, y_rstd, out, _row_stride(x), _row_stride(y), hidden, BLOCK=_block(hidden)
        )
    return out


def _norm_backward_products(grad: torch.Tensor, x: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``(grad_x * x, grad_y * y)`` in fp32, contiguous at ``x``'s shape (the layout of autograd's own product), for
    the contiguous ``grad = cat([grad_x, grad_y], -1)``."""
    products = tuple(torch.empty(x.shape, device=x.device, dtype=torch.float32) for _ in range(2))
    if x.numel():
        hidden = x.shape[-1]
        _norm_products_kernel[_grid(x)](
            grad, x, y, *products, _row_stride(x), _row_stride(y), hidden, BLOCK=_block(hidden)
        )
    return products


def _norm_backward_gradients(
    grad: torch.Tensor,
    x: torch.Tensor,
    y: torch.Tensor,
    x_rstd: torch.Tensor,
    y_rstd: torch.Tensor,
    x_square_grad: torch.Tensor,
    y_square_grad: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(grad_x * r_x, g_sq_x * (2 * x), grad_y * r_y, g_sq_y * (2 * y))`` in fp32 at ``x``'s shape."""
    gradients = tuple(torch.empty(x.shape, device=x.device, dtype=torch.float32) for _ in range(4))
    if x.numel():
        hidden = x.shape[-1]
        _norm_gradients_kernel[_grid(x)](
            grad, x, y, x_rstd, y_rstd, x_square_grad, y_square_grad, *gradients,
            _row_stride(x), _row_stride(y), hidden, BLOCK=_block(hidden),
        )  # fmt: skip
    return gradients


def _tanh_gated_mix_forward(a: torch.Tensor, b: torch.Tensor, h: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
    hidden = h.shape[-1]
    out = torch.empty(h.shape, device=h.device, dtype=torch.float32)
    if h.numel():
        _tanh_gated_mix_fwd_kernel[_grid(h)](
            a, b, h, m, out, _row_stride(a), _row_stride(b), _row_stride(h), _row_stride(m), hidden,
            BLOCK=_block(hidden),
        )  # fmt: skip
    return out


def _tanh_gated_mix_backward(
    grad: torch.Tensor, a: torch.Tensor, b: torch.Tensor, h: torch.Tensor, m: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(da, db, dh, dm)`` for the contiguous fp32 ``grad``, ``da`` and ``db`` in the gates' dtype."""
    hidden = h.shape[-1]
    da, db = (torch.empty(h.shape, device=h.device, dtype=a.dtype) for _ in range(2))
    dh, dm = (torch.empty(h.shape, device=h.device, dtype=torch.float32) for _ in range(2))
    if h.numel():
        _tanh_gated_mix_bwd_kernel[_grid(h)](
            grad, a, b, h, m, da, db, dh, dm,
            _row_stride(a), _row_stride(b), _row_stride(h), _row_stride(m), hidden,
            CONTRACT_TANH_GRAD=TANH_GRAD_FMA, BLOCK=_block(hidden),
        )  # fmt: skip
    return da, db, dh, dm


class _UnitRmsConcat(torch.autograd.Function):
    """Takes ``x`` and ``y`` twice each, one input per eager node that hands it a gradient (the norm's product with its
    row factor, then its square), and returns the two as separate gradients, so the engine adds them one at a time to
    what reached the input before, in eager autograd's grouping: ``(mix + product) + square``."""

    @staticmethod
    def forward(ctx, x, x_again, y, y_again, eps: float, out_dtype: torch.dtype) -> torch.Tensor:
        x_rstd, y_rstd = _row_rstd(x, eps), _row_rstd(y, eps)
        ctx.save_for_backward(x, y, x_rstd, y_rstd)
        return _unit_rms_concat_forward(x, y, x_rstd, y_rstd, out_dtype)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        x, y, x_rstd, y_rstd = ctx.saved_tensors
        grad_out = grad_out.contiguous()
        x_products, y_products = _norm_backward_products(grad_out, x, y)
        x_square_grad, y_square_grad = _square_gradient(x_products, x_rstd), _square_gradient(y_products, y_rstd)
        del x_products, y_products  # freed before the four gradients are allocated
        x_mul, x_pow, y_mul, y_pow = _norm_backward_gradients(
            grad_out, x, y, x_rstd, y_rstd, x_square_grad, y_square_grad
        )
        return x_mul, x_pow, y_mul, y_pow, None, None


class _TanhGatedMix(torch.autograd.Function):
    """Saves the four inputs and recomputes both tanh backward, so the graph holds no fp32 gate."""

    @staticmethod
    def forward(ctx, a, b, h, m) -> torch.Tensor:
        ctx.save_for_backward(a, b, h, m)
        return _tanh_gated_mix_forward(a, b, h, m)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        a, b, h, m = ctx.saved_tensors
        return _tanh_gated_mix_backward(grad_out.contiguous(), a, b, h, m)


def unit_rms_concat(x: torch.Tensor, y: torch.Tensor, eps: float, out_dtype: torch.dtype) -> torch.Tensor:
    """``cat([x * r_x, y * r_y], -1).to(out_dtype)``, ``r = rsqrt(mean(row^2) + eps)`` per row: upstream's unweighted
    RMS norm of each, joined and cast, for fp32 ``x`` and ``y`` of one shape whose rows share one stride. Forward it
    gives the eager ops' bits; backward each input takes the eager norm's two gradients as separate contributions, so
    what it accumulates holds eager autograd's bits where the call stands in the eager norms' place. Grad mode picks
    only whether an autograd node records the launch. Raises ``ValueError`` on another layout or dtype."""
    _require_rows(x, y)
    if x.dtype != torch.float32 or y.dtype != torch.float32:
        raise ValueError(f"unit_rms_concat reads fp32 x and y, got {x.dtype} and {y.dtype}: upcast them first")
    if out_dtype not in SUPPORTED_DTYPES:
        raise ValueError(f"unit_rms_concat writes bf16, fp16 or fp32, got {out_dtype}")
    if torch.is_grad_enabled() and (x.requires_grad or y.requires_grad):
        return _UnitRmsConcat.apply(x, x, y, y, eps, out_dtype)
    return _unit_rms_concat_forward(x, y, _row_rstd(x, eps), _row_rstd(y, eps), out_dtype)


def tanh_gated_mix(a: torch.Tensor, b: torch.Tensor, h: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
    """``(1 - tanh(a)) * h + tanh(b) * m`` in fp32 for gates ``a`` and ``b`` of one dtype and fp32 ``h`` and ``m``, all
    of one shape whose rows share one stride: torch's eager ops on ``a.float()`` and ``b.float()`` bit for bit, the
    output and each gradient. Raises ``ValueError`` on another layout or dtype."""
    _require_rows(h, a, b, m)
    if a.dtype != b.dtype or a.dtype not in SUPPORTED_DTYPES:
        raise ValueError(f"tanh_gated_mix takes gates of one dtype, bf16, fp16 or fp32, got {a.dtype} and {b.dtype}")
    if h.dtype != torch.float32 or m.dtype != torch.float32:
        raise ValueError(f"tanh_gated_mix reads fp32 h and m, got {h.dtype} and {m.dtype}: upcast them first")
    if torch.is_grad_enabled() and any(t.requires_grad for t in (a, b, h, m)):
        return _TanhGatedMix.apply(a, b, h, m)
    return _tanh_gated_mix_forward(a, b, h, m)


def warm_tanh_gated_mix_kernels(device: torch.device, hidden: int, eps: float) -> None:
    """Compile all five kernels, forward and backward, for one row of ``hidden`` fp32 features, with the normalized
    rows and the gates in each of ``SUPPORTED_DTYPES``. Rank-local."""
    options = {"device": device, "requires_grad": True}
    for dtype in SUPPORTED_DTYPES:
        x, y = (torch.zeros(1, hidden, **options) for _ in range(2))
        a, b = (torch.zeros(1, hidden, dtype=dtype, **options) for _ in range(2))
        normed = unit_rms_concat(x, y, eps, dtype)
        out = tanh_gated_mix(a, b, x, y)
        torch.autograd.grad((normed, out), (x, y, a, b), (torch.ones_like(normed), torch.ones_like(out)))
