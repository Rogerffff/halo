"""References for the sigmoid gate kernel of Inkling-2-Mini's attention output gate: the kernel's contract in torch ops
(upstream's steps forward, autograd's nodes backward, saving only the two operands), which stands in for the kernel
where no GPU runs, the fp64 closed form with an explicit backward (the oracle), and the identity-projection gate that
runs upstream's own forward on the two operands alone."""

import torch
from torch import nn
from torch.autograd.function import once_differentiable


class TorchSigmoidGate(torch.autograd.Function):
    """``(x.float() * sigmoid(gate.float())).to(x.dtype)``, saving only ``x`` and ``gate`` as the kernel does. The
    backward runs autograd's nodes of upstream's graph in torch ops: ``ToCopyBackward0``, ``MulBackward0`` (each
    operand's cotangent times the other), ``SigmoidBackward0`` and each operand's ``ToCopyBackward0``, so on any device
    its bits are upstream's."""

    @staticmethod
    def forward(ctx, x, gate):
        ctx.save_for_backward(x, gate)
        return (x.float() * torch.sigmoid(gate.float())).to(x.dtype)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out):
        x, gate = ctx.saved_tensors
        s = torch.sigmoid(gate.float())
        grad = grad_out.float()
        d_gate = torch.ops.aten.sigmoid_backward(grad * x.float(), s)
        return (grad * s).to(x.dtype), d_gate.to(gate.dtype)


def oracle(x, gate, grad_out) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Output and both gradients at fp64: ``x * s``, ``go * s`` and ``go * x * s * (1 - s)`` for ``s =
    sigmoid(gate)``."""
    x, gate, grad = x.double(), gate.double(), grad_out.double()
    s = torch.sigmoid(gate)
    return x * s, grad * s, grad * x * s * (1 - s)


class ClosedSigmoidGate(torch.autograd.Function):
    """The fp64 closed form with its explicit backward, which ``gradcheck`` holds to autograd's."""

    @staticmethod
    def forward(ctx, x, gate):
        ctx.save_for_backward(x, gate)
        return x * torch.sigmoid(gate)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out):
        x, gate = ctx.saved_tensors
        return oracle(x, gate, grad_out)[1:]


def identity_projection_gate(gate_cls: type, config) -> nn.Module:
    """``gate_cls`` built from ``config`` with both projections replaced by identities, so its forward on
    ``(x, gate)`` is the steps between them on the operands themselves."""
    module = gate_cls(config, config.num_attention_heads, config.head_dim)
    module.gate_proj, module.linear = nn.Identity(), nn.Identity()
    return module


def gate_vjp(forward, x, gate, grad_out) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Output and both gradients of ``forward(x, gate)`` for ``grad_out``."""
    x, gate = x.detach().clone().requires_grad_(), gate.detach().clone().requires_grad_()
    out = forward(x, gate)
    out.backward(grad_out)
    return out.detach(), x.grad, gate.grad
