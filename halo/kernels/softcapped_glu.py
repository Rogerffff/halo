"""Softcapped SwiGLU, ``gate_cap * tanh(gate / gate_cap) * sigmoid(gate) * up_cap * tanh(up / up_cap)`` in fp32
between half-precision operands, as one Triton launch per direction whose backward saves only the two operands. Each
step rounds where torch's eager CUDA form of the expression rounds, in its order, on IEEE PTX arithmetic (Triton's own
flushes subnormals and fuses multiply-adds), so outputs and gradients match that form bit for bit."""

from __future__ import annotations

import functools

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable
from triton.language.extra import libdevice

from halo.kernels.lowp.fake_quant_triton import mul_rn
from halo.kernels.rounded_arithmetic import add_rn, div_rn, fma_rn, sub_rn, tanh_keeping_subnormals

# One program's tile: columns, a power of two as ``tl.arange`` takes, and rows.
_BLOCK_M = 128
_ROWS = 8
# torch's CUDA ``tanh_backward`` is ``grad * (1 - t * t)``, which nvcc contracts to ``grad * fma(-t, t, 1)``. This
# picks the form the backward kernel runs; the GPU test checks it against torch.
TANH_GRAD_FMA = True
# The operand dtype the GPU test proves bit for bit against torch's form; a caller runs that form on any other.
SUPPORTED_DTYPES = (torch.bfloat16,)


@triton.jit
def _sigmoid(x):
    """torch's CUDA sigmoid, ``1 / (1 + exp(-x))``. A subnormal ``exp(-x)`` the flush zeroes leaves ``1 + exp(-x)`` at
    1 either way."""
    one = tl.full([], 1.0, tl.float32)
    return div_rn(one, add_rn(one, libdevice.exp(-x)))


@triton.jit
def _softcapped_glu_terms(gate, up, gate_cap, inv_gate_cap, up_cap, inv_up_cap):
    """``t``, ``gate_cap * t``, ``sigmoid(gate)``, their product, ``tu`` and ``up_cap * tu``, for ``t = tanh(gate /
    gate_cap)`` and ``tu = tanh(up / up_cap)``: torch's CUDA division by a Python scalar multiplies by its fp32
    reciprocal."""
    t = tanh_keeping_subnormals(mul_rn(gate, inv_gate_cap))
    sg = mul_rn(t, gate_cap)
    s = _sigmoid(gate)
    tu = tanh_keeping_subnormals(mul_rn(up, inv_up_cap))
    return t, sg, s, mul_rn(sg, s), tu, mul_rn(tu, up_cap)


@triton.jit
def _softcapped_glu_tanh_grad(grad, t, FMA: tl.constexpr):
    """torch's ``tanh_backward(grad, t)``, ``grad * (1 - t * t)``, with ``1 - t * t`` one fused multiply-add when
    ``FMA``."""
    one = tl.full([], 1.0, tl.float32)
    factor = fma_rn(-t, t, one) if FMA else sub_rn(one, mul_rn(t, t))
    return mul_rn(grad, factor)


# Row counts, the width and the row strides change with the batch and the family; specialized, each class of them (1,
# a multiple of 16, neither) would compile its own binary mid-step. A view's offset moves an operand's alignment the
# same way.
@triton.jit(
    do_not_specialize=["n_rows", "width", "stride_gate", "stride_up"],
    do_not_specialize_on_alignment=["gate_ptr", "up_ptr"],
)
def _softcapped_glu_fwd_kernel(
    gate_ptr,
    up_ptr,
    out_ptr,
    n_rows,
    width,
    stride_gate,
    stride_up,
    gate_cap,
    inv_gate_cap,
    up_cap,
    inv_up_cap,
    BLOCK_M: tl.constexpr,
    ROWS: tl.constexpr,
):
    # int64, as rows * stride can exceed 2**31.
    row0 = tl.program_id(0).to(tl.int64) * ROWS
    cols = tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M)
    col_mask = cols < width
    for r in tl.static_range(ROWS):
        row = row0 + r
        mask = col_mask & (row < n_rows)
        gate = tl.load(gate_ptr + row * stride_gate + cols, mask=mask, other=0.0).to(tl.float32)
        up = tl.load(up_ptr + row * stride_up + cols, mask=mask, other=0.0).to(tl.float32)
        _, _, _, p, _, su = _softcapped_glu_terms(gate, up, gate_cap, inv_gate_cap, up_cap, inv_up_cap)
        tl.store(out_ptr + row * width + cols, mul_rn(p, su).to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit(
    do_not_specialize=["n_rows", "width", "stride_gate", "stride_up", "stride_dout"],
    do_not_specialize_on_alignment=["gate_ptr", "up_ptr", "dout_ptr"],
)
def _softcapped_glu_bwd_kernel(
    gate_ptr,
    up_ptr,
    dout_ptr,
    dgate_ptr,
    dup_ptr,
    n_rows,
    width,
    stride_gate,
    stride_up,
    stride_dout,
    gate_cap,
    inv_gate_cap,
    up_cap,
    inv_up_cap,
    TANH_GRAD_FMA: tl.constexpr,
    BLOCK_M: tl.constexpr,
    ROWS: tl.constexpr,
):
    row0 = tl.program_id(0).to(tl.int64) * ROWS
    cols = tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M)
    col_mask = cols < width
    one = tl.full([], 1.0, tl.float32)
    for r in tl.static_range(ROWS):
        row = row0 + r
        mask = col_mask & (row < n_rows)
        gate = tl.load(gate_ptr + row * stride_gate + cols, mask=mask, other=0.0).to(tl.float32)
        up = tl.load(up_ptr + row * stride_up + cols, mask=mask, other=0.0).to(tl.float32)
        dout = tl.load(dout_ptr + row * stride_dout + cols, mask=mask, other=0.0).to(tl.float32)
        t, sg, s, p, tu, su = _softcapped_glu_terms(gate, up, gate_cap, inv_gate_cap, up_cap, inv_up_cap)
        # Each cotangent autograd forms through (sg * s) * su, rounded where its backward node rounds it.
        grad_p = mul_rn(dout, su)
        grad_su = mul_rn(dout, p)
        dup = mul_rn(_softcapped_glu_tanh_grad(mul_rn(grad_su, up_cap), tu, TANH_GRAD_FMA), inv_up_cap)
        grad_sg = mul_rn(grad_p, s)
        grad_s = mul_rn(grad_p, sg)
        # sigmoid_backward: (grad * (1 - s)) * s, added to the tanh path where the two uses of the fp32 gate meet.
        dgate_sigmoid = mul_rn(mul_rn(grad_s, sub_rn(one, s)), s)
        dgate_tanh = mul_rn(_softcapped_glu_tanh_grad(mul_rn(grad_sg, gate_cap), t, TANH_GRAD_FMA), inv_gate_cap)
        offsets = row * width + cols
        tl.store(dgate_ptr + offsets, add_rn(dgate_tanh, dgate_sigmoid).to(dgate_ptr.dtype.element_ty), mask=mask)
        tl.store(dup_ptr + offsets, dup.to(dup_ptr.dtype.element_ty), mask=mask)


@functools.cache
def _fp32_scalars(cap: float) -> tuple[float, float]:
    """``cap`` and ``1 / cap`` as torch's CUDA kernels take a Python scalar: rounded to fp32, the reciprocal computed
    in fp32 on the host."""
    cap32 = torch.tensor(cap, dtype=torch.float32)
    return cap32.item(), (torch.tensor(1.0, dtype=torch.float32) / cap32).item()


def _as_rows(t: torch.Tensor) -> torch.Tensor:
    """``[rows, width]`` with unit column stride, a view where the layout allows."""
    return (t if t.stride(-1) == 1 else t.contiguous()).reshape(-1, t.shape[-1])


def _grid(n_rows: int, width: int) -> tuple[int, int]:
    return triton.cdiv(n_rows, _ROWS), triton.cdiv(width, _BLOCK_M)


def _forward(gate: torch.Tensor, up: torch.Tensor, gate_cap: float, up_cap: float) -> torch.Tensor:
    out = torch.empty(gate.shape, device=gate.device, dtype=gate.dtype)
    if out.numel() == 0:
        return out
    gate_rows, up_rows = _as_rows(gate), _as_rows(up)
    n_rows, width = gate_rows.shape
    _softcapped_glu_fwd_kernel[_grid(n_rows, width)](
        gate_rows,
        up_rows,
        out,
        n_rows,
        width,
        gate_rows.stride(0),
        up_rows.stride(0),
        *_fp32_scalars(gate_cap),
        *_fp32_scalars(up_cap),
        BLOCK_M=_BLOCK_M,
        ROWS=_ROWS,
    )
    return out


def _backward(
    gate: torch.Tensor, up: torch.Tensor, grad_out: torch.Tensor, gate_cap: float, up_cap: float
) -> tuple[torch.Tensor, torch.Tensor]:
    dgate = torch.empty(gate.shape, device=gate.device, dtype=gate.dtype)
    dup = torch.empty(up.shape, device=up.device, dtype=up.dtype)
    if dgate.numel() == 0:
        return dgate, dup
    gate_rows, up_rows, dout_rows = _as_rows(gate), _as_rows(up), _as_rows(grad_out)
    n_rows, width = gate_rows.shape
    _softcapped_glu_bwd_kernel[_grid(n_rows, width)](
        gate_rows,
        up_rows,
        dout_rows,
        dgate,
        dup,
        n_rows,
        width,
        gate_rows.stride(0),
        up_rows.stride(0),
        dout_rows.stride(0),
        *_fp32_scalars(gate_cap),
        *_fp32_scalars(up_cap),
        TANH_GRAD_FMA=TANH_GRAD_FMA,
        BLOCK_M=_BLOCK_M,
        ROWS=_ROWS,
    )
    return dgate, dup


class _SoftcappedGLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate: torch.Tensor, up: torch.Tensor, gate_cap: float, up_cap: float) -> torch.Tensor:
        ctx.save_for_backward(gate, up)
        ctx.caps = (gate_cap, up_cap)
        return _forward(gate, up, gate_cap, up_cap)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        gate, up = ctx.saved_tensors
        dgate, dup = _backward(gate, up, grad_out, *ctx.caps)
        return dgate, dup, None, None


def softcapped_glu(gate: torch.Tensor, up: torch.Tensor, gate_cap: float, up_cap: float) -> torch.Tensor:
    """``(gate_cap * tanh(gate / gate_cap)) * sigmoid(gate) * (up_cap * tanh(up / up_cap))`` in fp32, stored in the
    operands' dtype, for CUDA ``gate`` and ``up`` of one shape, dtype and device (views of one block allowed). Raises
    ``ValueError`` on operands that differ. Differentiable once in both; with no gradient to record it runs the forward
    kernel alone and saves nothing."""
    if gate.shape != up.shape or gate.dtype != up.dtype or gate.device != up.device:
        raise ValueError(
            f"softcapped_glu takes gate and up of one shape, dtype and device; got {tuple(gate.shape)} {gate.dtype} "
            f"on {gate.device} and {tuple(up.shape)} {up.dtype} on {up.device}"
        )
    gate_cap, up_cap = float(gate_cap), float(up_cap)
    if torch.is_grad_enabled() and (gate.requires_grad or up.requires_grad):
        return _SoftcappedGLU.apply(gate, up, gate_cap, up_cap)
    return _forward(gate, up, gate_cap, up_cap)


def warm_softcapped_glu_kernels(device: torch.device, dtype: torch.dtype, width: int) -> None:
    """Compile the forward and backward kernels for ``dtype`` operands on ``device``, the only properties a launch
    specializes on, over two rows of ``width``-wide halves of one block. Rank-local."""
    block = torch.zeros(2, 2 * width, device=device, dtype=dtype, requires_grad=True)
    out = softcapped_glu(*block.chunk(2, dim=-1), 1.0, 1.0)
    torch.autograd.grad(out, block, torch.ones_like(out))
