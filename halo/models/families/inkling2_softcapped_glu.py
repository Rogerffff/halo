"""Inkling-2-Mini's softcapped SwiGLU on the Triton kernel of ``halo/kernels/softcapped_glu.py``, on Hopper, behind
``HALO_SOFTCAPPED_GLU`` and ``HALO_FUSED_GLU``. Which calls the kernel serves (``is_softcapped_glu_fusable``; any other
runs upstream's forward, the reference), and the load-time warm-up of the kernel's one variant."""

from __future__ import annotations

import functools
import time

import torch
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling
from torch import nn

from halo.env import env_flag
from halo.hardware import is_hopper_process
from halo.kernels.fused_glu import fused_glu_enabled
from halo.kernels.softcapped_glu import SUPPORTED_DTYPES, softcapped_glu, warm_softcapped_glu_kernels
from halo.log import info_logger, warn_once
from halo.models.introspection.config_access import text_config
from halo.runtime.ranks import is_global_main_process

# INFO: the warm-up's status line is the record of whether a run's activation takes the kernel.
logger = info_logger(__name__)

# The reason of a call off CUDA, empty, in another dtype than bf16 or off Hopper: expected, so never logged. The
# kernel is verified bit for bit on Hopper alone, so another GPU runs upstream's forward.
_EXPECTED_FALLBACK = "off CUDA, empty, not bf16 or off Hopper"
_SOFTCAPPED_SWIGLU_CLASSES = (inkling2_loop_modeling.Inkling2LoopSoftcappedSwiGLU,)
_SOFTCAP_CLASSES = (inkling2_loop_modeling.Inkling2LoopSoftcap,)
_warned_fallbacks: set[str] = set()


def uses_softcapped_glu_kernel() -> bool:
    """``HALO_SOFTCAPPED_GLU`` read per call, so a test or an A/B toggles without reinstalling; ``HALO_FUSED_GLU=0``,
    read once at the import of ``halo.kernels.fused_glu``, turns it off too."""
    return env_flag("HALO_SOFTCAPPED_GLU", True) and fused_glu_enabled()


def _matches_autocast(x: torch.Tensor) -> bool:
    device_type = x.device.type
    return not torch.is_autocast_enabled(device_type) or x.dtype == torch.get_autocast_dtype(device_type)


def _unfusable_reason(module: nn.Module, gate: torch.Tensor, up: torch.Tensor) -> str | None:
    """Why the kernel cannot run this call, or ``None``: the expected cases first, so a CPU run never logs, then the
    softcap modules, then the pair. Grad mode never enters: a reentrant checkpoint's no-grad pass and its recompute
    take one path."""
    if not (gate.is_cuda and up.is_cuda) or gate.device != up.device or gate.numel() == 0:
        return _EXPECTED_FALLBACK
    if gate.dtype not in SUPPORTED_DTYPES or not is_hopper_process():
        return _EXPECTED_FALLBACK
    softcaps = (module.gate_softcap, module.up_softcap)
    if any(type(softcap) not in _SOFTCAP_CLASSES for softcap in softcaps):
        return "a softcap that is not upstream's module"
    if any(m._forward_hooks or m._forward_pre_hooks or m._backward_hooks or m._backward_pre_hooks for m in softcaps):
        return "a forward or backward hook on a softcap, which the kernel does not call"
    if any(type(softcap.softcap) not in (int, float) for softcap in softcaps):
        return "a softcap bound that is not a Python number"
    if gate.shape != up.shape or gate.dtype != up.dtype:
        return f"gate {tuple(gate.shape)} {gate.dtype} and up {tuple(up.shape)} {up.dtype}, which differ"
    if not _matches_autocast(gate):
        return f"{gate.dtype} operands under an autocast to {torch.get_autocast_dtype(gate.device.type)}"
    return None


def _log_fallback(reason: str) -> None:
    if reason != _EXPECTED_FALLBACK and is_global_main_process():
        warn_once(
            logger,
            _warned_fallbacks,
            reason,
            "Inkling 2's softcapped SwiGLU runs upstream's forward on %s.",
            reason,
        )


def is_softcapped_glu_fusable(module: nn.Module, gate: torch.Tensor, up: torch.Tensor) -> bool:
    """Whether ``module`` runs on the kernel for this call: both knobs are on, the process runs on Hopper, ``gate`` and
    ``up`` are non-empty CUDA bf16 tensors of one shape (autocast off or to bf16), and both softcaps are upstream's
    unhooked modules holding a Python bound. A call the knobs would take but that cannot run logs its reason once on
    rank 0, unless it is off Hopper."""
    if not uses_softcapped_glu_kernel():
        return False
    reason = _unfusable_reason(module, gate, up)
    if reason is None:
        return True
    _log_fallback(reason)
    return False


def build_softcapped_swiglu_forward(original):
    """The class forward: the kernel on a call ``is_softcapped_glu_fusable`` accepts, else ``original``."""

    @functools.wraps(original)
    def forward(self, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        if not is_softcapped_glu_fusable(self, gate, up):
            return original(self, gate, up)
        return softcapped_glu(gate, up, self.gate_softcap.softcap, self.up_softcap.softcap)

    return forward


def _inactive_reason() -> str | None:
    if not env_flag("HALO_SOFTCAPPED_GLU", True):
        return "HALO_SOFTCAPPED_GLU=0"
    if not fused_glu_enabled():
        return "HALO_FUSED_GLU=0"
    if not torch.cuda.is_available():
        return "no CUDA device"
    if not is_hopper_process():
        return "a GPU other than Hopper (SM90), on which the kernel is not verified"
    return None


def warm_softcapped_swiglu(model: nn.Module) -> None:
    """Compile the kernel for a model holding Inkling-2-Mini's activation, on the current CUDA device if it is Hopper,
    at the config's expert width, and say on rank 0 whether the kernel serves it; any other model does nothing. Only
    bf16 compiles: the one dtype the kernel takes, which a weight stored or configured in fp32 still reaches through
    FSDP2's compute dtype or autocast. Rank-local, no collective."""
    if not any(isinstance(module, _SOFTCAPPED_SWIGLU_CLASSES) for module in model.modules()):
        return
    reason = _inactive_reason()
    if reason is not None:
        if is_global_main_process():
            logger.info("Inkling 2's softcapped SwiGLU runs upstream's forward: %s.", reason)
        return
    width = text_config(model.config).moe_intermediate_size
    device = torch.device("cuda", torch.cuda.current_device())
    start = time.perf_counter()
    for dtype in SUPPORTED_DTYPES:
        warm_softcapped_glu_kernels(device, dtype, width)
    if is_global_main_process():
        logger.info(
            "Inkling 2's softcapped SwiGLU runs on Halo's kernel for CUDA bf16 operands (expert width %d); other "
            "calls run upstream's forward. Its warm-up took %.1f s.",
            width,
            time.perf_counter() - start,
        )
