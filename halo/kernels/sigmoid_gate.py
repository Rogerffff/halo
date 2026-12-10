"""A sigmoid gate, ``(x.float() * sigmoid(gate.float())).to(x.dtype)`` between half-precision operands, as one Triton
launch per direction whose backward saves only the two operands. Each step rounds where torch's eager CUDA form of the
expression rounds, in its order, so the output and both gradients match that form bit for bit."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from halo.kernels.launch_layout import as_rows
from halo.kernels.lowp.fake_quant_triton import mul_rn
from halo.kernels.rounded_arithmetic import sigmoid_rn, sub_rn

# One program's tile: columns, a power of two as ``tl.arange`` takes, and rows.
_BLOCK_M = 128
_ROWS = 8
# The operand dtype the GPU test proves bit for bit against torch's form; a caller runs that form on any other.
SUPPORTED_DTYPES = (torch.bfloat16,)


# Row counts, the width and the row strides change with the batch and the layer; specialized, each class of them (1, a
# multiple of 16, neither) would compile its own binary mid-step. A view's offset moves an operand's alignment the
# same way.
@triton.jit(
    do_not_specialize=["n_rows", "width", "stride_x", "stride_gate"],
    do_not_specialize_on_alignment=["x_ptr", "gate_ptr"],
)
def _sigmoid_gate_fwd_kernel(
    x_ptr, gate_ptr, out_ptr, n_rows, width, stride_x, stride_gate, BLOCK_M: tl.constexpr, ROWS: tl.constexpr
):
    # int64, as rows * stride can exceed 2**31.
    row0 = tl.program_id(0).to(tl.int64) * ROWS
    cols = tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M)
    col_mask = cols < width
    for r in tl.static_range(ROWS):
        row = row0 + r
        mask = col_mask & (row < n_rows)
        x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
        gate = tl.load(gate_ptr + row * stride_gate + cols, mask=mask, other=0.0).to(tl.float32)
        tl.store(out_ptr + row * width + cols, mul_rn(x, sigmoid_rn(gate)).to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit(
    do_not_specialize=["n_rows", "width", "stride_x", "stride_gate", "stride_dout"],
    do_not_specialize_on_alignment=["x_ptr", "gate_ptr", "dout_ptr"],
)
def _sigmoid_gate_bwd_kernel(
    x_ptr,
    gate_ptr,
    dout_ptr,
    dx_ptr,
    dgate_ptr,
    n_rows,
    width,
    stride_x,
    stride_gate,
    stride_dout,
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
        x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
        gate = tl.load(gate_ptr + row * stride_gate + cols, mask=mask, other=0.0).to(tl.float32)
        dout = tl.load(dout_ptr + row * stride_dout + cols, mask=mask, other=0.0).to(tl.float32)
        s = sigmoid_rn(gate)
        # MulBackward0 of x * s hands each operand the cotangent times the other; sigmoid_backward is
        # (grad * (1 - s)) * s.
        dx = mul_rn(dout, s)
        dgate = mul_rn(mul_rn(mul_rn(dout, x), sub_rn(one, s)), s)
        offsets = row * width + cols
        tl.store(dx_ptr + offsets, dx.to(dx_ptr.dtype.element_ty), mask=mask)
        tl.store(dgate_ptr + offsets, dgate.to(dgate_ptr.dtype.element_ty), mask=mask)


def _grid(n_rows: int, width: int) -> tuple[int, int]:
    return triton.cdiv(n_rows, _ROWS), triton.cdiv(width, _BLOCK_M)


def _forward(x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    out = torch.empty(x.shape, device=x.device, dtype=x.dtype)
    if out.numel() == 0:
        return out
    x_rows, gate_rows = as_rows(x), as_rows(gate)
    n_rows, width = x_rows.shape
    _sigmoid_gate_fwd_kernel[_grid(n_rows, width)](
        x_rows, gate_rows, out, n_rows, width, x_rows.stride(0), gate_rows.stride(0), BLOCK_M=_BLOCK_M, ROWS=_ROWS
    )
    return out


def _backward(x: torch.Tensor, gate: torch.Tensor, grad_out: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    dx = torch.empty(x.shape, device=x.device, dtype=x.dtype)
    dgate = torch.empty(gate.shape, device=gate.device, dtype=gate.dtype)
    if dx.numel() == 0:
        return dx, dgate
    x_rows, gate_rows, dout_rows = as_rows(x), as_rows(gate), as_rows(grad_out)
    n_rows, width = x_rows.shape
    _sigmoid_gate_bwd_kernel[_grid(n_rows, width)](
        x_rows,
        gate_rows,
        dout_rows,
        dx,
        dgate,
        n_rows,
        width,
        x_rows.stride(0),
        gate_rows.stride(0),
        dout_rows.stride(0),
        BLOCK_M=_BLOCK_M,
        ROWS=_ROWS,
    )
    return dx, dgate


class _SigmoidGate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(x, gate)
        return _forward(x, gate)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        x, gate = ctx.saved_tensors
        return _backward(x, gate, grad_out)


def sigmoid_gate(x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    """``(x.float() * sigmoid(gate.float())).to(x.dtype)``, contiguous, for CUDA ``x`` and ``gate`` of one shape, dtype
    and device. Raises ``ValueError`` on operands that differ. Differentiable once in both; with no gradient to record
    it runs the forward kernel alone and saves nothing."""
    if x.shape != gate.shape or x.dtype != gate.dtype or x.device != gate.device:
        raise ValueError(
            f"sigmoid_gate takes x and gate of one shape, dtype and device; got {tuple(x.shape)} {x.dtype} on "
            f"{x.device} and {tuple(gate.shape)} {gate.dtype} on {gate.device}"
        )
    if torch.is_grad_enabled() and (x.requires_grad or gate.requires_grad):
        return _SigmoidGate.apply(x, gate)
    return _forward(x, gate)


def warm_sigmoid_gate_kernels(device: torch.device, dtype: torch.dtype, width: int) -> None:
    """Compile the forward and backward kernels for ``dtype`` operands on ``device``, the only properties a launch
    specializes on, over two rows of ``width``. Rank-local."""
    x = torch.zeros(2, width, device=device, dtype=dtype, requires_grad=True)
    gate = torch.zeros(2, width, device=device, dtype=dtype, requires_grad=True)
    out = sigmoid_gate(x, gate)
    torch.autograd.grad(out, (x, gate), torch.ones_like(out))
