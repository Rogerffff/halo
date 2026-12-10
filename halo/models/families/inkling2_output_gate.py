"""Inkling-2-Mini's attention output gate with its elementwise steps on the kernel of ``halo/kernels/sigmoid_gate.py``,
behind ``HALO_INKLING2_OUTPUT_GATE_KERNELS``: which calls the kernel serves (``is_output_gate_fusable``; any other runs
upstream's steps), the patched forward, whose two projections keep their module calls, and the load-time warm-up."""

from __future__ import annotations

import functools
import time

import torch
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling
from torch import nn

from halo.env import env_flag
from halo.hardware import is_hopper_process
from halo.kernels.sigmoid_gate import SUPPORTED_DTYPES, sigmoid_gate, warm_sigmoid_gate_kernels
from halo.log import info_logger, warn_once
from halo.models.introspection.config_access import text_config
from halo.runtime.ranks import is_global_main_process

# INFO: the warm-up's status line is the record of whether a run's output gates take the kernel.
logger = info_logger(__name__)

# The reason of a call off Hopper, off CUDA, empty or in another dtype than bf16: expected, so never logged. The kernel
# is verified bit for bit on Hopper alone, so another GPU runs upstream's steps.
_EXPECTED_FALLBACK = "off Hopper, off CUDA, empty or not bf16"
_OUTPUT_GATE_CLASSES = (inkling2_loop_modeling.Inkling2LoopGatedOutputProjection,)
_warned_fallbacks: set[str] = set()


def uses_output_gate_kernel() -> bool:
    """Read per call, so a test or an A/B toggles without reinstalling."""
    return env_flag("HALO_INKLING2_OUTPUT_GATE_KERNELS", True)


def _unfusable_reason(attn_output: torch.Tensor, gate: torch.Tensor) -> str | None:
    """Why the kernel cannot run this call, or ``None``: the expected cases first, so a CPU run never logs, then the
    pair. Neither grad mode nor autocast enters: a checkpoint's no-grad pass and its recompute take one path, and
    autocast casts only the two projections, which run through their own calls on both paths, while the steps between
    them take no autocast op."""
    if not (attn_output.is_cuda and gate.is_cuda) or attn_output.device != gate.device or attn_output.numel() == 0:
        return _EXPECTED_FALLBACK
    if not is_hopper_process():
        return _EXPECTED_FALLBACK
    if attn_output.dtype not in SUPPORTED_DTYPES:
        return _EXPECTED_FALLBACK
    if attn_output.shape != gate.shape or attn_output.dtype != gate.dtype:
        return (
            f"attention output {tuple(attn_output.shape)} {attn_output.dtype} and gate {tuple(gate.shape)} "
            f"{gate.dtype}, which differ"
        )
    return None


def _log_fallback(reason: str) -> None:
    if reason != _EXPECTED_FALLBACK and is_global_main_process():
        warn_once(logger, _warned_fallbacks, reason, "Inkling 2's output gate runs upstream's steps on %s.", reason)


def is_output_gate_fusable(attn_output: torch.Tensor, gate: torch.Tensor) -> bool:
    """Whether the gate's steps run on the kernel for this call: the knob is on, the process runs on Hopper, and
    ``attn_output`` and the gate projection's output ``gate`` are non-empty CUDA bf16 tensors of one shape. A call the
    knob would take but that cannot run logs its reason once on rank 0, unless it is off Hopper."""
    if not uses_output_gate_kernel():
        return False
    reason = _unfusable_reason(attn_output, gate)
    if reason is None:
        return True
    _log_fallback(reason)
    return False


def build_output_gate_forward(upstream):
    """``GatedOutputProjection.forward``: ``upstream`` with the knob off; else the gate projection, the kernel on a
    call ``is_output_gate_fusable`` accepts or upstream's steps in its order, then the output projection."""

    @functools.wraps(upstream)
    def forward(self, attn_output: torch.Tensor, hidden_states: torch.Tensor) -> torch.Tensor:
        if not uses_output_gate_kernel():
            return upstream(self, attn_output, hidden_states)
        gate = self.gate_proj(hidden_states)
        if is_output_gate_fusable(attn_output, gate):
            return self.linear(sigmoid_gate(attn_output, gate))
        gate = torch.sigmoid(gate.float())
        return self.linear((attn_output.float() * gate).to(attn_output.dtype))

    return forward


def _inactive_reason() -> str | None:
    if not uses_output_gate_kernel():
        return "HALO_INKLING2_OUTPUT_GATE_KERNELS=0"
    if not torch.cuda.is_available():
        return "no CUDA device"
    if not is_hopper_process():
        return "a GPU other than Hopper (SM90), on which the kernel is not verified"
    return None


def warm_output_gates(model: nn.Module) -> None:
    """Compile the kernel for a model holding Inkling-2-Mini's output gates, on the current CUDA device if it is
    Hopper, and say on rank 0 whether the kernel serves it; any other model does nothing. Only bf16 compiles, the one
    dtype the kernel takes; no row count, width or layout compiles another. Rank-local, no collective."""
    if not any(isinstance(module, _OUTPUT_GATE_CLASSES) for module in model.modules()):
        return
    reason = _inactive_reason()
    if reason is not None:
        if is_global_main_process():
            logger.info("Inkling 2's output gates run upstream's steps: %s.", reason)
        return
    config = text_config(model.config)
    width = config.num_attention_heads * config.head_dim
    device = torch.device("cuda", torch.cuda.current_device())
    start = time.perf_counter()
    for dtype in SUPPORTED_DTYPES:
        warm_sigmoid_gate_kernels(device, dtype, width)
    if is_global_main_process():
        logger.info(
            "Inkling 2's output gates run on Halo's kernel for CUDA bf16 operands; other calls run upstream's steps. "
            "Its warm-up took %.1f s.",
            time.perf_counter() - start,
        )
