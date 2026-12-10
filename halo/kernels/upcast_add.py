"""Sums of two tensors in fp32, ``a.float() + b.float()`` stored in fp32 or in ``b``'s dtype, as one Triton launch
whose backward is a cast of the cotangent. The sum and the store each round once, where torch's eager CUDA form of the
expression rounds, so the sum and both gradients match that form bit for bit."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from halo.kernels.launch_layout import aligned_contiguous
from halo.kernels.rounded_arithmetic import add_rn

# Elements per program, a power of two as ``tl.arange`` takes. A multiple of 8, so every program but the last starts
# 16-byte aligned in each dtype.
_BLOCK = 2048
# The half-precision operand dtype the GPU test proves bit for bit against torch's form; a caller runs that form on
# any other.
SUPPORTED_DTYPES = (torch.bfloat16,)


# Every program but the last covers a whole block, which it reads and writes unmasked, so its loads and stores
# vectorize; the last covers the ``tail`` elements past them. Both numbers stay within 32 bits at any token count
# (Triton types an integer argument by its value) and neither is specialized.
@triton.jit(do_not_specialize=["whole_blocks", "tail"])
def _upcast_add_kernel(a_ptr, b_ptr, out_ptr, whole_blocks, tail, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    if pid < whole_blocks:
        total = add_rn(tl.load(a_ptr + offs).to(tl.float32), tl.load(b_ptr + offs).to(tl.float32))
        tl.store(out_ptr + offs, total.to(out_ptr.dtype.element_ty))
    else:
        mask = tl.arange(0, BLOCK) < tail
        a = tl.load(a_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        b = tl.load(b_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        tl.store(out_ptr + offs, add_rn(a, b).to(out_ptr.dtype.element_ty), mask=mask)


def _upcast_add(a: torch.Tensor, b: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    out = torch.empty(b.shape, device=b.device, dtype=dtype)
    if out.numel():
        whole_blocks, tail = divmod(out.numel(), _BLOCK)
        _upcast_add_kernel[(triton.cdiv(out.numel(), _BLOCK),)](
            aligned_contiguous(a), aligned_contiguous(b), out, whole_blocks, tail, BLOCK=_BLOCK
        )
    return out


class _Fp32Sum(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        ctx.operand_dtype = a.dtype
        return _upcast_add(a, b, torch.float32)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad: torch.Tensor):
        # Each operand's upcast hands back the cotangent rounded to its dtype: one tensor, rounded once, for both.
        rounded = grad.to(ctx.operand_dtype)
        return rounded, rounded


class _RoundedSum(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return _upcast_add(a, b, b.dtype)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad: torch.Tensor):
        # The cast to the half-precision dtype hands back the cotangent upcast; the fp32 operand takes it as is and the
        # other one cast back, which is the cotangent itself.
        return grad.float(), grad


def _check_pair(a: torch.Tensor, b: torch.Tensor, a_dtype: torch.dtype) -> None:
    if a.shape != b.shape or a.dtype != a_dtype or a.device != b.device:
        raise ValueError(
            f"upcast_add takes a of b's shape and device, a in {a_dtype}; got {tuple(a.shape)} {a.dtype} on "
            f"{a.device} and {tuple(b.shape)} {b.dtype} on {b.device}"
        )


def fp32_sum(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """``a.float() + b.float()``, contiguous fp32, for CUDA half-precision ``a`` and ``b`` of one shape, dtype and
    device. Raises ``ValueError`` on operands that differ. Differentiable once: both gradients are the cotangent
    rounded to the operands' dtype, one tensor."""
    _check_pair(a, b, b.dtype)
    if torch.is_grad_enabled() and (a.requires_grad or b.requires_grad):
        return _Fp32Sum.apply(a, b)
    return _upcast_add(a, b, torch.float32)


def rounded_sum(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """``(a + b.float()).to(b.dtype)``, contiguous, for a CUDA fp32 ``a`` and a half-precision ``b`` of one shape and
    device. Raises ``ValueError`` on operands that differ. Differentiable once: ``a``'s gradient is the cotangent in
    fp32, ``b``'s the cotangent itself."""
    _check_pair(a, b, torch.float32)
    if torch.is_grad_enabled() and (a.requires_grad or b.requires_grad):
        return _RoundedSum.apply(a, b)
    return _upcast_add(a, b, b.dtype)


def warm_upcast_add_kernels(device: torch.device, dtype: torch.dtype) -> None:
    """Compile the kernel for ``dtype`` operands summed into fp32 and for an fp32 and a ``dtype`` operand summed into
    ``dtype``, the only properties a launch specializes on, over one whole block and a tail. Rank-local."""
    half = torch.zeros(_BLOCK + 1, device=device, dtype=dtype, requires_grad=True)
    total = fp32_sum(half, half)
    out = rounded_sum(total, half)
    torch.autograd.grad(out, half, torch.ones_like(out))
