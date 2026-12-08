"""References for ``halo/kernels/tanh_gated_mix.py`` and Inkling-2-Mini's message gate: the gate's forward as the
family ran it before the kernels, both functions' eager forms, the gradients autograd hands an input through the eager
norm, each kernel launch as torch ops, the gate's fp64 truth, and the gates and looped-layer inputs the tests build."""

from __future__ import annotations

import torch
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling
from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig

# What ``excite_messages`` draws the gate projections at, so tanh works away from zero.
GATE_PROJECTION_STD = 0.2


def _gate_projection(linear: torch.nn.Module, inputs: torch.Tensor) -> torch.Tensor:
    return linear(inputs.to(linear.weight.dtype)).float()


def stock_message_gate_forward(gate: torch.nn.Module, hidden_states: torch.Tensor, message: torch.Tensor):
    """The family's message gate forward before the kernels, line for line: what every fallback gives bit for bit."""
    hidden_states, message = hidden_states.float(), message.float()
    gate_hidden_states = torch.cat([gate.norm(hidden_states), gate.norm(message)], dim=-1)
    gate_hidden_states = gate.down_proj(gate_hidden_states.to(gate.down_proj.weight.dtype)).float()
    forget_gate = torch.tanh(_gate_projection(gate.forget_gate_proj, gate_hidden_states))
    message_gate = torch.tanh(_gate_projection(gate.message_gate_proj, gate_hidden_states))
    return (1 - forget_gate) * hidden_states + message_gate * message


def stock_unit_rms_concat(x: torch.Tensor, y: torch.Tensor, eps: float, out_dtype: torch.dtype) -> torch.Tensor:
    """``unit_rms_concat`` as the stock forward computes it: upstream's norm on each, joined, cast."""
    norm = inkling2_loop_modeling.Inkling2LoopUnweightedRMSNorm(eps)
    return torch.cat([norm(x.float()), norm(y.float())], dim=-1).to(out_dtype)


def stock_tanh_gated_mix(a: torch.Tensor, b: torch.Tensor, h: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
    """``tanh_gated_mix`` as the stock forward's tail computes it."""
    return (1 - torch.tanh(a.float())) * h + torch.tanh(b.float()) * m


def _rstd(x: torch.Tensor, eps: float) -> torch.Tensor:
    """Upstream's unweighted RMS norm's row factor, op for op."""
    return torch.rsqrt(x.square().mean(-1, keepdim=True) + eps)


def autograd_norm_gradients(grad: torch.Tensor, x: torch.Tensor, eps: float) -> tuple[torch.Tensor, torch.Tensor]:
    """The two gradients eager autograd hands fp32 ``x`` through upstream's unweighted RMS norm, for the gradient
    ``grad`` of its output, op for op from torch's derivative formulas: ``MulBackward0``'s ``grad * r`` for the
    product, then ``PowBackward0``'s ``g * (2.0 * x.pow(1.0))`` for the square, whose ``g`` is ``sum_to``'s row sum
    of ``grad * x`` through ``RsqrtBackward0``'s ``-0.5 * g * r.pow(3)`` and ``MeanBackward1``'s
    ``g.expand(shape) / H``."""
    rstd = _rstd(x, eps)
    grad_rstd = (grad * x).sum(-1, keepdim=True)
    grad_squares = grad_rstd.mul(-0.5).mul(rstd.pow(3)).expand(x.shape).div(x.shape[-1])
    return grad * rstd, grad_squares * x.pow(1.0).mul(2.0)


def torch_unit_rms_concat_forward(x, y, x_rstd, y_rstd, out_dtype):
    """``_unit_rms_concat_forward`` as torch ops: each row times its factor, joined, cast."""
    return torch.cat([x * x_rstd, y * y_rstd], -1).to(out_dtype)


def torch_norm_backward_products(grad, x, y):
    """``_norm_backward_products`` as torch ops: each input's half of the joined rows' gradient times the input."""
    grad, hidden = grad.float(), x.shape[-1]
    return grad[..., :hidden] * x, grad[..., hidden:] * y


def torch_norm_backward_gradients(grad, x, y, x_rstd, y_rstd, x_square_grad, y_square_grad):
    """``_norm_backward_gradients`` as torch ops: the product's gradient and the square's, for each input."""
    grad, hidden = grad.float(), x.shape[-1]
    x_grad, y_grad = grad[..., :hidden], grad[..., hidden:]
    return x_grad * x_rstd, x_square_grad * (x * 2.0), y_grad * y_rstd, y_square_grad * (y * 2.0)


def torch_tanh_gated_mix_backward(grad, a, b, h, m):
    """``_tanh_gated_mix_backward`` as torch ops, in the order autograd runs the eager tail's backward."""
    forget, gain = torch.tanh(a.float()), torch.tanh(b.float())
    da = torch.ops.aten.tanh_backward(-(grad * h), forget).to(a.dtype)
    db = torch.ops.aten.tanh_backward(grad * m, gain).to(b.dtype)
    return da, db, grad * (1 - forget), grad * gain


# Each launch helper of ``halo.kernels.tanh_gated_mix`` and its torch form, which the CPU tests run in its place and
# the GPU test holds it to bit for bit.
TORCH_LAUNCH_FORMS = {
    "_unit_rms_concat_forward": torch_unit_rms_concat_forward,
    "_norm_backward_products": torch_norm_backward_products,
    "_norm_backward_gradients": torch_norm_backward_gradients,
    "_tanh_gated_mix_forward": stock_tanh_gated_mix,
    "_tanh_gated_mix_backward": torch_tanh_gated_mix_backward,
}


def truth_message_gate(
    hidden_states: torch.Tensor,
    message: torch.Tensor,
    down_weight: torch.Tensor,
    forget_weight: torch.Tensor,
    gain_weight: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """The gate's arithmetic in fp64 with no rounding between the steps: what every precision is measured against."""
    h, m = hidden_states.double(), message.double()
    down = torch.cat([h * _rstd(h, eps), m * _rstd(m, eps)], -1) @ down_weight.double().T
    return (1 - torch.tanh(down @ forget_weight.double().T)) * h + torch.tanh(down @ gain_weight.double().T) * m


def build_message_gate(
    hidden: int, rank: int, down_dtype: torch.dtype, gate_dtype: torch.dtype, *, eps: float = 1e-6, seed: int = 0
) -> torch.nn.Module:
    """An upstream ``Inkling2LoopMessageGate`` on CPU, its gate projections drawn at ``GATE_PROJECTION_STD``,
    ``down_proj`` in ``down_dtype`` and both gate projections in ``gate_dtype``."""
    torch.manual_seed(seed)
    config = Inkling2LoopTextConfig(hidden_size=hidden, loop_gate_rank=rank, rms_norm_eps=eps)
    gate = inkling2_loop_modeling.Inkling2LoopMessageGate(config)
    with torch.no_grad():
        gate.forget_gate_proj.weight.normal_(std=GATE_PROJECTION_STD)
        gate.message_gate_proj.weight.normal_(std=GATE_PROJECTION_STD)
    gate.down_proj.to(down_dtype)
    gate.forget_gate_proj.to(gate_dtype)
    gate.message_gate_proj.to(gate_dtype)
    return gate


def message_gate_inputs(
    batch: int,
    seq: int,
    hidden: int,
    layout: str,
    *,
    dtype: torch.dtype = torch.float32,
    scale: tuple[float, float] = (1.0, 1.0),
    seed: int = 1,
    device: str | torch.device = "cpu",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(hidden_source, messages, h, m)`` as a looped layer hands a gate its inputs: ``m`` an ``unbind(-2)`` view of
    the ``[B, S, 4, H]`` messages (row stride 4H); ``h`` the contiguous source (``sliding``: a sliding layer's q/k/v
    gates and every MLP gate) or a view of the full layer's ``[B, S, 3, H]`` attention-residual output (``full``, row
    stride 3H). ``scale`` multiplies ``h`` and ``m``; zero gives an all-zero input, as a padding position's."""
    generator = torch.Generator(device=device).manual_seed(seed)
    options = {"generator": generator, "device": device, "dtype": torch.float64}
    messages = (torch.randn(batch, seq, 4, hidden, **options) * scale[1]).to(dtype)
    if layout == "full":
        hidden_source = (torch.randn(batch, seq, 3, hidden, **options) * scale[0]).to(dtype)
        h = hidden_source.unbind(-2)[1]
    elif layout == "sliding":
        hidden_source = (torch.randn(batch, seq, hidden, **options) * scale[0]).to(dtype)
        h = hidden_source
    else:
        raise ValueError(f"layout {layout!r} is neither 'sliding' nor 'full'")
    return hidden_source, messages, h, messages.unbind(-2)[2]
