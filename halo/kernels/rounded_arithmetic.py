"""IEEE fp32 arithmetic for a Triton kernel that has to round where torch's CUDA kernels round: Triton's own arithmetic
flushes subnormals to zero and may fuse a multiply into an add, so each operation here is one round-to-nearest PTX
instruction. ``mul_rn`` is in :mod:`halo.kernels.lowp.fake_quant_triton`."""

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
def fma_rn(a, b, c):
    return tl.inline_asm_elementwise(
        "fma.rn.f32 $0, $1, $2, $3;", "=r,r,r,r", [a, b, c], dtype=tl.float32, is_pure=True, pack=1
    )


@triton.jit
def tanh_keeping_subnormals(x):
    """torch's tanh returns a subnormal input as it is, where libdevice's under Triton's flush returns zero. The select
    also keeps the compiler from fusing tanh's last multiply into the caller's arithmetic."""
    return tl.where(tl.abs(x) < _FP32_SMALLEST_NORMAL, x, libdevice.tanh(x))
