"""Inkling-2-Mini's message gate on the kernels of ``halo/kernels/tanh_gated_mix.py``, behind
``HALO_INKLING2_MESSAGE_GATE_KERNELS``: the norms ahead of the gate's three projections and the mix after them, with
the eager forward's bits forward and backward, while the projections keep their module calls. Which calls the kernels
serve (``is_message_gate_fusable``; any other runs the eager forward), and the load-time warm-up of every variant a
gate can meet."""

from __future__ import annotations

import time

import torch
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling
from torch import nn

from halo.env import env_flag
from halo.kernels.tanh_gated_mix import (
    SUPPORTED_DTYPES,
    has_row_stride,
    tanh_gated_mix,
    unit_rms_concat,
    warm_tanh_gated_mix_kernels,
)
from halo.log import info_logger, warn_once
from halo.models.introspection.config_access import text_config
from halo.runtime.ranks import is_global_main_process

# INFO: the warm-up's status line is the record of whether a run's message gates take the kernels.
logger = info_logger(__name__)

# The reason of a call off CUDA, empty, or with a message the eager forward rejects: expected, so never logged.
_EXPECTED_FALLBACK = "off CUDA, empty or mismatched input"
_warned_fallbacks: set[str] = set()


def uses_message_gate_kernels() -> bool:
    """Read per call, so a test or an A/B toggles without reinstalling."""
    return env_flag("HALO_INKLING2_MESSAGE_GATE_KERNELS", True)


def _holds_readable_storage(x: torch.Tensor) -> bool:
    """A plain tensor or a subclass without a dispatch of its own; a wrapper subclass (DTensor, FakeTensor) holds no
    storage a kernel can read."""
    return type(x).__torch_dispatch__ is torch.Tensor.__torch_dispatch__


def _unfusable_reason(gate: nn.Module, hidden_states: torch.Tensor, message: torch.Tensor) -> str | None:
    """Why the kernels cannot run this call, or ``None``: the expected cases first, so a CPU run never logs, then the
    gate's norm, then the tensors. Neither grad mode nor autocast enters: a checkpoint's no-grad pass and its recompute
    take one path, and autocast casts only the three projections, which run through their own calls on both paths,
    while the norms and the tail compute in fp32 under any autocast. Qwen4-exp's gated residual requires the autocast
    dtype because its kernels replace its projections; these kernels leave them alone."""
    if not hidden_states.is_cuda or message.device != hidden_states.device or hidden_states.numel() == 0:
        return _EXPECTED_FALLBACK
    if message.shape != hidden_states.shape:
        return _EXPECTED_FALLBACK  # a mismatched pair raises in the eager forward, as it always has
    norm = gate.norm
    if type(norm) is not inkling2_loop_modeling.Inkling2LoopUnweightedRMSNorm:
        return f"a {type(norm).__name__} norm where the kernels stand in for upstream's unweighted RMS norm"
    if norm._forward_hooks or norm._forward_pre_hooks or norm._backward_hooks or norm._backward_pre_hooks:
        return "a forward or backward hook on the gate's norm, which the kernels do not call"
    if not (_holds_readable_storage(hidden_states) and _holds_readable_storage(message)):
        return "hidden states or a message of a tensor subclass with its own dispatch"
    if hidden_states.dtype != torch.float32 or message.dtype != torch.float32:
        return f"hidden states in {hidden_states.dtype} and a message in {message.dtype}, not upcast to fp32"
    if not (has_row_stride(hidden_states) and has_row_stride(message)):
        return "hidden states or a message whose rows share no one stride"
    if gate.down_proj.weight.dtype not in SUPPORTED_DTYPES:
        return f"a down_proj weight in {gate.down_proj.weight.dtype} (bf16, fp16 or fp32)"
    return None


def _mix_unfusable_reason(forget: torch.Tensor, gain: torch.Tensor, hidden_states: torch.Tensor) -> str | None:
    """Why the mix kernel cannot take the two gate projections' outputs, or ``None``."""
    if forget.dtype != gain.dtype or forget.dtype not in SUPPORTED_DTYPES:
        return f"gate projections returning {forget.dtype} and {gain.dtype} (one of bf16, fp16 or fp32)"
    if not (_holds_readable_storage(forget) and _holds_readable_storage(gain)):
        return "gate projections returning a tensor subclass with its own dispatch"
    if forget.shape != hidden_states.shape or gain.shape != hidden_states.shape or forget.device != gain.device:
        shapes = (tuple(forget.shape), tuple(gain.shape), tuple(hidden_states.shape))
        return "gate projections returning {} and {} for {}".format(*shapes)
    if not (has_row_stride(forget) and has_row_stride(gain)):
        return "gate projections returning rows that share no one stride"
    return None


def _log_fallback(reason: str) -> None:
    if reason != _EXPECTED_FALLBACK and is_global_main_process():
        warn_once(
            logger,
            _warned_fallbacks,
            reason,
            "Inkling-2-Mini's message gate runs its eager forward where it meets %s.",
            reason,
        )


def is_message_gate_fusable(gate: nn.Module, hidden_states: torch.Tensor, message: torch.Tensor) -> bool:
    """Whether ``gate`` runs on the kernels for the fp32 ``hidden_states`` and ``message`` its forward upcast: the knob
    is on, the norm is upstream's unhooked unweighted RMS norm, the two are CUDA tensors of one shape whose rows share
    one stride, and ``down_proj`` holds bf16, fp16 or fp32. Frozen, trained and adapter-wrapped projections all run. A
    CUDA call the knob would take but that cannot run logs its reason once on rank 0; a CPU call never logs."""
    if not uses_message_gate_kernels():
        return False
    reason = _unfusable_reason(gate, hidden_states, message)
    if reason is None:
        return True
    _log_fallback(reason)
    return False


def fused_message_gate_forward(gate: nn.Module, hidden_states: torch.Tensor, message: torch.Tensor) -> torch.Tensor:
    """``(1 - tanh(forget)) * hidden_states + tanh(gain) * message`` on the kernels for a call
    ``is_message_gate_fusable`` accepts, the eager forward's bits forward and backward. Every eager op between the
    launches stays, casts included: the projections keep their own calls, which FSDP2's unshard hooks and a PEFT
    adapter wrap, and the fp32 round trip after ``down_proj`` keeps an adapter's gradient meeting its base layer's
    before the other projection's, as in the eager graph."""
    gate_input = unit_rms_concat(hidden_states, message, gate.norm.eps, gate.down_proj.weight.dtype)
    down = gate.down_proj(gate_input).float()
    forget = gate.forget_gate_proj(down.to(gate.forget_gate_proj.weight.dtype))
    gain = gate.message_gate_proj(down.to(gate.message_gate_proj.weight.dtype))
    reason = _mix_unfusable_reason(forget, gain, hidden_states)
    if reason is None:
        return tanh_gated_mix(forget, gain, hidden_states, message)
    _log_fallback(reason)
    return (1 - torch.tanh(forget.float())) * hidden_states + torch.tanh(gain.float()) * message


def find_message_gate_layout(model: nn.Module) -> tuple[int, float] | None:
    """``(hidden size, norm eps)`` of ``model``'s message gates, read off its text config wherever the gates sit (meta
    included), or ``None`` where it holds no gate."""
    if not any(isinstance(module, inkling2_loop_modeling.Inkling2LoopMessageGate) for module in model.modules()):
        return None
    config = text_config(model.config)
    return config.hidden_size, config.rms_norm_eps


def _log_status(status: str) -> None:
    if is_global_main_process():
        logger.info("Inkling-2-Mini's message gates %s.", status)


def warm_message_gate(model: nn.Module) -> None:
    """Compile on the current CUDA device every kernel of both functions, forward and backward, for the fp32 inputs
    the gate's forward upcasts and the projections in each dtype they take (under FSDP2 a weight reads in its compute
    dtype, not the stored one), so no step compiles one. Rank-local, no collective. Rank 0 logs whether the gates take
    the kernels and, if not, why."""
    layout = find_message_gate_layout(model)
    if layout is None:
        return
    if not uses_message_gate_kernels():
        _log_status("run their eager forward: HALO_INKLING2_MESSAGE_GATE_KERNELS=0")
        return
    if not torch.cuda.is_available():
        _log_status("run their eager forward: no CUDA device")
        return
    start = time.perf_counter()
    warm_tanh_gated_mix_kernels(torch.device("cuda", torch.cuda.current_device()), *layout)
    _log_status(
        "run on the tanh-gated mix kernels where a call allows (fp32 CUDA inputs whose rows share a stride, an "
        f"unhooked norm); the warm-up took {time.perf_counter() - start:.1f} s"
    )
