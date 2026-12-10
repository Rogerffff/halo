"""A head's softcap over fp32 logits from half-precision ones, ``cap * tanh(logits.float() / cap)``, as one Triton
launch per direction whose backward saves only the half-precision logits. Each step rounds where torch's eager CUDA
form of the expression rounds, in its order, so the logits and their gradient match that form bit for bit."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from halo.kernels.launch_layout import aligned_contiguous
from halo.kernels.lowp.fake_quant_triton import mul_rn
from halo.kernels.rounded_arithmetic import fma_rn, fp32_scalar_and_reciprocal, sub_rn, tanh_keeping_subnormals

# Elements per program, a power of two as ``tl.arange`` takes. A multiple of 8, so every program but the last starts
# 16-byte aligned in both dtypes.
_BLOCK = 2048
# torch's CUDA ``tanh_backward`` is ``grad * (1 - t * t)``, which nvcc contracts to ``grad * fma(-t, t, 1)``. This
# picks the form the backward kernel runs; the GPU test checks it against torch.
TANH_GRAD_FMA = True
# The logits dtype the GPU test proves bit for bit against torch's form; a caller runs that form on any other.
SUPPORTED_DTYPES = (torch.bfloat16,)


@triton.jit
def _softcap(x, cap, inv_cap):
    """``t = tanh(x / cap)`` and ``cap * t``: torch's CUDA division by a Python scalar multiplies by its fp32
    reciprocal."""
    t = tanh_keeping_subnormals(mul_rn(x, inv_cap))
    return t, mul_rn(t, cap)


@triton.jit
def _softcap_grad(grad, x, cap, inv_cap, TANH_GRAD_FMA: tl.constexpr):
    """The gradient through autograd's nodes of ``tanh(x / cap) * cap``: ``MulBackward0`` by ``cap``,
    ``tanh_backward`` as ``grad * (1 - t * t)`` (one fused multiply-add for ``1 - t * t`` when ``TANH_GRAD_FMA``) and
    ``DivBackward0``, a multiply by the reciprocal."""
    one = tl.full([], 1.0, tl.float32)
    t, _ = _softcap(x, cap, inv_cap)
    factor = fma_rn(-t, t, one) if TANH_GRAD_FMA else sub_rn(one, mul_rn(t, t))
    return mul_rn(mul_rn(mul_rn(grad, cap), factor), inv_cap)


# Every program but the last covers a whole block, which it reads and writes unmasked, so its loads and stores
# vectorize; the last covers the ``tail`` elements past them. The element count passes as those two numbers, both small
# enough for 32 bits at any token count (Triton types an integer argument by its value, so a count past 2**31 would
# compile another binary), and neither is specialized.
@triton.jit(do_not_specialize=["whole_blocks", "tail"])
def _logit_softcap_fwd_kernel(x_ptr, out_ptr, whole_blocks, tail, cap, inv_cap, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    if pid < whole_blocks:
        _, y = _softcap(tl.load(x_ptr + offs).to(tl.float32), cap, inv_cap)
        tl.store(out_ptr + offs, y)
    else:
        mask = tl.arange(0, BLOCK) < tail
        _, y = _softcap(tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32), cap, inv_cap)
        tl.store(out_ptr + offs, y, mask=mask)


@triton.jit(do_not_specialize=["whole_blocks", "tail"])
def _logit_softcap_bwd_kernel(
    x_ptr, dout_ptr, dx_ptr, whole_blocks, tail, cap, inv_cap, TANH_GRAD_FMA: tl.constexpr, BLOCK: tl.constexpr
):
    pid = tl.program_id(0)
    offs = pid.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    if pid < whole_blocks:
        x = tl.load(x_ptr + offs).to(tl.float32)
        dx = _softcap_grad(tl.load(dout_ptr + offs), x, cap, inv_cap, TANH_GRAD_FMA)
        tl.store(dx_ptr + offs, dx.to(dx_ptr.dtype.element_ty))
    else:
        mask = tl.arange(0, BLOCK) < tail
        x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        dx = _softcap_grad(tl.load(dout_ptr + offs, mask=mask, other=0.0), x, cap, inv_cap, TANH_GRAD_FMA)
        tl.store(dx_ptr + offs, dx.to(dx_ptr.dtype.element_ty), mask=mask)


def _grid(n: int) -> tuple[tuple[int], int, int]:
    """The launch grid, the whole blocks and the tail of ``n`` elements."""
    whole_blocks, tail = divmod(n, _BLOCK)
    return (triton.cdiv(n, _BLOCK),), whole_blocks, tail


def _forward(logits: torch.Tensor, cap: float) -> torch.Tensor:
    out = torch.empty(logits.shape, device=logits.device, dtype=torch.float32)
    if out.numel() == 0:
        return out
    grid, whole_blocks, tail = _grid(out.numel())
    _logit_softcap_fwd_kernel[grid](
        aligned_contiguous(logits), out, whole_blocks, tail, *fp32_scalar_and_reciprocal(cap), BLOCK=_BLOCK
    )
    return out


def _backward(logits: torch.Tensor, grad_out: torch.Tensor, cap: float) -> torch.Tensor:
    dx = torch.empty(logits.shape, device=logits.device, dtype=logits.dtype)
    if dx.numel() == 0:
        return dx
    grid, whole_blocks, tail = _grid(dx.numel())
    _logit_softcap_bwd_kernel[grid](
        aligned_contiguous(logits),
        aligned_contiguous(grad_out),
        dx,
        whole_blocks,
        tail,
        *fp32_scalar_and_reciprocal(cap),
        TANH_GRAD_FMA=TANH_GRAD_FMA,
        BLOCK=_BLOCK,
    )
    return dx


class _LogitSoftcap(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits: torch.Tensor, cap: float) -> torch.Tensor:
        ctx.save_for_backward(logits)
        ctx.cap = cap
        return _forward(logits, cap)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        (logits,) = ctx.saved_tensors
        return _backward(logits, grad_out, ctx.cap), None


def logit_softcap(logits: torch.Tensor, cap: float) -> torch.Tensor:
    """``cap * tanh(logits.float() / cap)`` in fp32, contiguous, for CUDA half-precision ``logits``. Differentiable
    once; the gradient comes back in ``logits``' dtype. The fp32 output is no input of the backward, so a loss may
    overwrite it in place. With no gradient to record it runs the forward kernel alone and saves nothing."""
    cap = float(cap)
    if torch.is_grad_enabled() and logits.requires_grad:
        return _LogitSoftcap.apply(logits, cap)
    return _forward(logits, cap)


def warm_logit_softcap_kernels(device: torch.device, dtype: torch.dtype) -> None:
    """Compile the forward and backward kernels for ``dtype`` logits on ``device``, over one whole block and a tail, so
    both paths of each kernel run. Rank-local."""
    logits = torch.zeros(_BLOCK + 1, device=device, dtype=dtype, requires_grad=True)
    out = logit_softcap(logits, 1.0)
    torch.autograd.grad(out, logits, torch.ones_like(out))
