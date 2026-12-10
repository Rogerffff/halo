"""References for the upcast-add kernel of Inkling-2-Mini's decoder layers: its two sums' contracts in torch ops
(upstream's ops forward, autograd's nodes backward), which stand in for the kernel where no GPU runs, and upstream's
two sums as its decoder layers write them."""

import torch
from torch.autograd.function import once_differentiable


def upstream_residual_sum(block_residual: torch.Tensor, hidden_states: torch.Tensor) -> torch.Tensor:
    """Upstream's ``hidden_states.float()`` then ``block_residual.float() + hidden_states``."""
    hidden_states = hidden_states.float()
    return block_residual.float() + hidden_states


def upstream_residual_output(residual: torch.Tensor, hidden_states: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Upstream's ``(residual + hidden_states).to(dtype)``."""
    return (residual + hidden_states).to(dtype)


class TorchFp32Sum(torch.autograd.Function):
    """``fp32_sum``'s contract: the sum in fp32, and backward one rounding of the cotangent to the operands' dtype,
    handed to both, as each operand's ``ToCopyBackward0`` behind ``AddBackward0`` rounds it."""

    @staticmethod
    def forward(ctx, a, b):
        ctx.operand_dtype = a.dtype
        return upstream_residual_sum(a, b)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        rounded = grad.to(ctx.operand_dtype)
        return rounded, rounded


class TorchRoundedSum(torch.autograd.Function):
    """``rounded_sum``'s contract: the sum rounded to ``b``'s dtype, and backward the cotangent upcast for the fp32
    ``a`` and the cotangent itself for ``b``, as ``ToCopyBackward0`` and ``AddBackward0`` hand them."""

    @staticmethod
    def forward(ctx, a, b):
        return upstream_residual_output(a, b, b.dtype)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        return grad.float(), grad
