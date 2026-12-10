"""References for the logit softcap kernel of Inkling-2-Mini's head: the kernel's contract in torch ops (upstream's
steps forward, autograd's nodes backward, saving only the half-precision logits), which stands in for the kernel where
no GPU runs; the fp64 closed form with an explicit backward (the oracle); and a loss that writes its gradient into the
logits in place, as Liger's cross-entropy does."""

import torch
from torch.autograd.function import once_differentiable

# Rows the in-place loss handles at a time.
_LOSS_ROWS = 256


def upstream_steps(logits: torch.Tensor, cap: float) -> torch.Tensor:
    """Upstream's head after its projection: ``logits.float()``, then ``Inkling2LoopSoftcap``'s ``tanh(x / cap) *
    cap``."""
    return torch.tanh(logits.float() / cap) * cap


class TorchLogitSoftcap(torch.autograd.Function):
    """``upstream_steps``, saving only ``logits`` as the kernel does. The backward runs autograd's nodes of upstream's
    graph in torch ops: ``MulBackward0`` by the bound, ``TanhBackward0`` on the recomputed ``tanh``, ``DivBackward0``
    and ``ToCopyBackward0``, so on any device its bits are upstream's."""

    @staticmethod
    def forward(ctx, logits, cap):
        ctx.save_for_backward(logits)
        ctx.cap = cap
        return upstream_steps(logits, cap)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out):
        (logits,) = ctx.saved_tensors
        t = torch.tanh(logits.float() / ctx.cap)
        grad = torch.ops.aten.tanh_backward(grad_out * ctx.cap, t) / ctx.cap
        return grad.to(logits.dtype), None


def oracle(logits, grad_out, cap) -> tuple[torch.Tensor, torch.Tensor]:
    """The capped logits and their gradient at fp64: ``cap * t`` and ``go * (1 - t^2)`` for ``t = tanh(x / cap)``."""
    x, go = logits.double(), grad_out.double()
    t = torch.tanh(x / cap)
    return cap * t, go * (1 - t * t)


class ClosedLogitSoftcap(torch.autograd.Function):
    """The fp64 closed form with its explicit backward, which ``gradcheck`` holds to autograd's."""

    @staticmethod
    def forward(ctx, logits, cap):
        ctx.save_for_backward(logits)
        ctx.cap = cap
        return cap * torch.tanh(logits / cap)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out):
        (logits,) = ctx.saved_tensors
        return oracle(logits, grad_out, ctx.cap)[1], None


class InPlaceGradientLoss(torch.autograd.Function):
    """Mean cross-entropy of ``logits [N, V]`` against ``target [N]`` that writes its gradient into ``logits`` during
    the forward, a block of rows at a time so it allocates little beside them, and hands that buffer back, scaled in
    place, as its backward: the interface and the memory Liger's cross-entropy keeps with the logits it is given. A
    producer that saved its own output for its backward fails under it."""

    @staticmethod
    def forward(ctx, logits, target):
        total = logits.new_zeros((), dtype=torch.float64)
        rows = target.numel()
        for start in range(0, rows, _LOSS_ROWS):
            block, labels = logits[start : start + _LOSS_ROWS], target[start : start + _LOSS_ROWS]
            logprobs = torch.log_softmax(block, dim=-1)
            total -= logprobs.gather(-1, labels[:, None]).double().sum()
            grad = logprobs.exp_()
            grad[torch.arange(labels.numel(), device=grad.device), labels] -= 1
            block.copy_(grad.div_(rows))
        ctx.save_for_backward(logits.detach())
        return (total / rows).to(logits.dtype)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out):
        (grad,) = ctx.saved_tensors
        return grad.mul_(grad_out), None
