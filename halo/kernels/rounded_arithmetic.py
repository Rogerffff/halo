"""IEEE fp32 arithmetic for a Triton kernel that has to round where torch's CUDA kernels round: Triton's own arithmetic
flushes subnormals to zero and may fuse a multiply into an add, so each operation here is one round-to-nearest PTX
instruction (``fma_rn_ftz`` the flushing one a fast-math build of an extension runs). ``mul_rn`` is in
:mod:`halo.kernels.lowp.fake_quant_triton`; ``fp32_reciprocal`` is the factor torch divides by a Python scalar with."""

import functools

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

_FP32_SMALLEST_NORMAL = tl.constexpr(1.1754943508222875e-38)


@triton.jit
def add_rn(a, b):
    return tl.inline_asm_elementwise(
        "add.rn.f32 $0, $1, $2;", "=r,r,r", [a, b], dtype=tl.float32, is_pure=True, pack=1
    )


@triton.jit
def sub_rn(a, b):
    return tl.inline_asm_elementwise(
        "sub.rn.f32 $0, $1, $2;", "=r,r,r", [a, b], dtype=tl.float32, is_pure=True, pack=1
    )


@triton.jit
def div_rn(a, b):
    return tl.inline_asm_elementwise(
        "div.rn.f32 $0, $1, $2;", "=r,r,r", [a, b], dtype=tl.float32, is_pure=True, pack=1
    )


@triton.jit
def sigmoid_rn(x):
    """torch's CUDA sigmoid, ``1 / (1 + exp(-x))``. A subnormal ``exp(-x)`` the flush zeroes leaves ``1 + exp(-x)`` at
    1 either way."""
    one = tl.full([], 1.0, tl.float32)
    return div_rn(one, add_rn(one, libdevice.exp(-x)))


@triton.jit
def fma_rn(a, b, c):
    return tl.inline_asm_elementwise(
        "fma.rn.f32 $0, $1, $2, $3;", "=r,r,r,r", [a, b, c], dtype=tl.float32, is_pure=True, pack=1
    )


@triton.jit
def fma_rn_ftz(a, b, c):
    """``a * b + c`` rounded once, subnormal inputs and result flushed to a zero of their sign."""
    return tl.inline_asm_elementwise(
        "fma.rn.ftz.f32 $0, $1, $2, $3;", "=r,r,r,r", [a, b, c], dtype=tl.float32, is_pure=True, pack=1
    )


@triton.jit
def tanh_keeping_subnormals(x):
    """torch's tanh returns a subnormal input as it is, where libdevice's under Triton's flush returns zero. The select
    also keeps the compiler from fusing tanh's last multiply into the caller's arithmetic."""
    return tl.where(tl.abs(x) < _FP32_SMALLEST_NORMAL, x, libdevice.tanh(x))


@functools.cache
def fp32_reciprocal(divisor: float) -> float:
    """``1 / divisor`` as torch's CUDA division by a Python scalar takes it, which multiplies by that factor: the
    divisor rounded to fp32, the reciprocal computed in fp32 on the host."""
    return (torch.tensor(1.0, dtype=torch.float32) / torch.tensor(divisor, dtype=torch.float32)).item()


@functools.cache
def fp32_scalar_and_reciprocal(value: float) -> tuple[float, float]:
    """``value`` and ``1 / value`` as torch's CUDA kernels take a Python scalar: rounded to fp32, the reciprocal
    computed in fp32 on the host."""
    return torch.tensor(value, dtype=torch.float32).item(), fp32_reciprocal(value)
