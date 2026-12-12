"""Inkling-2-Mini's head-vector norms (the query, key and relative-bias L2 clips and the value RMS norm) on the kernels
of ``halo/kernels/head_vector_norm.py``, on Hopper, behind ``HALO_INKLING2_NORM_KERNELS``: which calls the kernels
serve (``is_head_norm_fusable``; any other runs upstream's forward, the reference), the patched forwards, the decoder
layer's mark on its value norm, and the load-time warm-up of each head width."""

from __future__ import annotations

import functools
import time

import torch
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling
from torch import nn

from halo.env import env_flag
from halo.hardware import is_hopper_process
from halo.kernels.head_vector_norm import (
    ALIGNMENT,
    MAX_WIDTH,
    SUPPORTED_DTYPES,
    has_kernel_layout,
    head_vector_l2_clip,
    head_vector_rms_norm,
    warm_head_vector_norm_kernels,
)
from halo.log import info_logger, warn_once
from halo.models.introspection.config_access import text_config
from halo.runtime.ranks import is_global_main_process

# INFO: the warm-up's status line is the record of whether a run's head-vector norms take the kernels.
logger = info_logger(__name__)

# The reason of a call off CUDA, empty, not bf16, of a shape upstream rejects, on an RMS norm not marked as a
# head-vector norm, or off Hopper: expected, so never logged. The kernels are verified bit for bit on Hopper alone, so
# another GPU runs upstream's forward.
_EXPECTED_FALLBACK = "off CUDA, empty, not bf16, misshapen, not a head-vector norm or off Hopper"
# Set on each value projection's RMS norm by ``build_value_norm_marking_forward``: upstream's class also normalizes the
# block residuals' sources and the message gate's inputs, whose widths the warm-up does not cover.
HEAD_VECTOR_NORM_ATTR = "normalizes_head_vectors"
_L2_CLIP_CLASSES = (inkling2_loop_modeling.Inkling2LoopL2Clip,)
_SCALED_L2_CLIP_CLASSES = (inkling2_loop_modeling.Inkling2LoopScaledL2Clip,)
_LOG_SCALED_L2_CLIP_CLASSES = (inkling2_loop_modeling.Inkling2LoopLogScaledL2Clip,)
_LOG_SCALE_CLASSES = (inkling2_loop_modeling.Inkling2LoopLogScale,)
_RMS_NORM_CLASSES = (inkling2_loop_modeling.Inkling2LoopUnweightedRMSNorm,)
_warned_fallbacks: set[str] = set()


def uses_head_norm_kernels() -> bool:
    """Read per call, so a test or an A/B toggles without reinstalling."""
    return env_flag("HALO_INKLING2_NORM_KERNELS", True)


def _has_hooks(module: nn.Module) -> bool:
    return bool(
        module._forward_hooks or module._forward_pre_hooks or module._backward_hooks or module._backward_pre_hooks
    )


def _is_power_of_two(width: int) -> bool:
    return 0 < width <= MAX_WIDTH and width & (width - 1) == 0


def _scale_reason(module: nn.Module, x: torch.Tensor) -> str | None:
    scale = module.scale
    # A DTensor parameter is a subclass of Tensor, which this layer cannot import to test for.
    if type(scale) is not nn.Parameter:
        return "a scale that is not a plain parameter, as a sharded DTensor is"
    if scale.requires_grad:
        return "a trained scale, whose gradient the kernels do not compute"
    if not scale.data_ptr():
        return "a scale holding no local data, as a resharded parameter does"
    if scale.shape != x.shape[-2:]:
        return _EXPECTED_FALLBACK  # upstream broadcasts or raises
    return None


def _structure_reason(module: nn.Module, x: torch.Tensor, position_ids: torch.Tensor | None) -> str | None:
    """What of the module or its call the kernels cannot reproduce, or ``None``."""
    if isinstance(module, _RMS_NORM_CLASSES):
        return None if type(module.eps) in (int, float) else "an eps that is not a Python number"
    clip = module.l2_clip if isinstance(module, _LOG_SCALED_L2_CLIP_CLASSES) else module
    if isinstance(module, _LOG_SCALED_L2_CLIP_CLASSES):
        parts = (module.l2_clip, module.log_scale)
        if type(module.l2_clip) not in _L2_CLIP_CLASSES or type(module.log_scale) not in _LOG_SCALE_CLASSES:
            return "an L2 clip or log scale that is not upstream's module"
        if any(_has_hooks(part) for part in parts):
            return "a forward or backward hook on the L2 clip or log scale, which the kernels do not call"
        if position_ids is None or position_ids.dim() != 2 or position_ids.shape[0] not in (1, x.shape[0]):
            return _EXPECTED_FALLBACK  # upstream raises or broadcasts
        if position_ids.shape[1] != x.shape[1]:
            return _EXPECTED_FALLBACK
    if type(clip.threshold) not in (int, float):
        return "a clip threshold that is not a Python number"
    if not isinstance(module, _L2_CLIP_CLASSES):
        return _scale_reason(module, x)
    return None


def _unfusable_reason(module: nn.Module, x: torch.Tensor, position_ids: torch.Tensor | None = None) -> str | None:
    """Why the kernels cannot run this call, or ``None``: the expected cases first, so a CPU run never logs, then the
    head width and the input's layout, then the module. Grad mode never enters: a reentrant checkpoint's no-grad pass
    and its recompute take one path."""
    if not x.is_cuda or x.numel() == 0 or x.dtype not in SUPPORTED_DTYPES:
        return _EXPECTED_FALLBACK
    if isinstance(module, _RMS_NORM_CLASSES) and not getattr(module, HEAD_VECTOR_NORM_ATTR, False):
        return _EXPECTED_FALLBACK
    if x.dim() != 4:
        return _EXPECTED_FALLBACK  # not head vectors
    if not is_hopper_process():
        return _EXPECTED_FALLBACK
    if not _is_power_of_two(x.shape[-1]):
        return f"head width {x.shape[-1]}, where the kernels take a power of two up to {MAX_WIDTH}"
    if not has_kernel_layout(x):
        # Kernels reading and writing by strides are slower than upstream's ops on an H200, so other layouts run it.
        return f"an input that is not contiguous at a {ALIGNMENT}-byte-aligned address, as a packed row's keys are"
    return _structure_reason(module, x, position_ids)


def _log_fallback(reason: str) -> None:
    if reason != _EXPECTED_FALLBACK and is_global_main_process():
        warn_once(
            logger, _warned_fallbacks, reason, "Inkling 2's head-vector norm runs upstream's forward on %s.", reason
        )


def is_head_norm_fusable(module: nn.Module, x: torch.Tensor, position_ids: torch.Tensor | None = None) -> bool:
    """Whether ``module``'s call on ``x`` runs on the kernels: the knob is on; the process runs on Hopper; ``x`` is a
    contiguous, 16-byte-aligned CUDA bf16 ``[B, N, H, D]`` with ``D`` a power of two; an RMS norm carries
    ``HEAD_VECTOR_NORM_ATTR``; a scale is a frozen plain parameter of shape ``[H, D]``; thresholds and eps are Python
    numbers; a log-scaled clip holds upstream's unhooked clip and log scale and takes ``[B or 1, N]`` positions.
    Autocast changes nothing on either path. A call the knob would take but that cannot run logs its reason once on
    rank 0, unless it is off Hopper."""
    if not uses_head_norm_kernels():
        return False
    reason = _unfusable_reason(module, x, position_ids)
    if reason is None:
        return True
    _log_fallback(reason)
    return False


def _fp32_scale(module: nn.Module) -> torch.Tensor:
    """``module.scale.float()``, upstream's operand, contiguous: its layout leaves upstream's ``u`` and gradients, which
    take the input's, unchanged."""
    return module.scale.float().contiguous()


def build_l2_clip_forward(upstream):
    """``L2Clip.forward``: the kernels on a call ``is_head_norm_fusable`` accepts, else ``upstream``."""

    @functools.wraps(upstream)
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if not is_head_norm_fusable(self, hidden_states):
            return upstream(self, hidden_states)
        return head_vector_l2_clip(hidden_states, self.threshold)

    return forward


def build_scaled_l2_clip_forward(upstream):
    """``ScaledL2Clip.forward``, which ignores its positions."""

    @functools.wraps(upstream)
    def forward(self, hidden_states: torch.Tensor, position_ids: torch.Tensor | None = None) -> torch.Tensor:
        if not is_head_norm_fusable(self, hidden_states):
            return upstream(self, hidden_states, position_ids)
        return head_vector_l2_clip(hidden_states, self.threshold, _fp32_scale(self))

    return forward


def build_log_scaled_l2_clip_forward(upstream):
    """``LogScaledL2Clip.forward``. The log scale comes from the module's own ``log_scale`` on a one, so its value is
    upstream's ``tau`` bit for bit."""

    @functools.wraps(upstream)
    def forward(self, hidden_states: torch.Tensor, position_ids: torch.Tensor) -> torch.Tensor:
        if not is_head_norm_fusable(self, hidden_states, position_ids):
            return upstream(self, hidden_states, position_ids)
        tau = self.log_scale(hidden_states.new_ones((), dtype=torch.float32), position_ids)
        return head_vector_l2_clip(
            hidden_states, self.l2_clip.threshold, _fp32_scale(self), tau.reshape(position_ids.shape)
        )

    return forward


def build_rms_norm_forward(upstream):
    """``UnweightedRMSNorm.forward``, on the kernels only where the module carries ``HEAD_VECTOR_NORM_ATTR``."""

    @functools.wraps(upstream)
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if not is_head_norm_fusable(self, hidden_states):
            return upstream(self, hidden_states)
        return head_vector_rms_norm(hidden_states, self.eps)

    return forward


def build_value_norm_marking_forward(upstream):
    """A decoder layer's forward that marks its value projection's RMS norm with ``HEAD_VECTOR_NORM_ATTR``, as it
    always normalizes head vectors, then runs ``upstream``. Set per call, so a gradient-checkpoint recompute sets it
    too."""

    @functools.wraps(upstream)
    def forward(self, *args, **kwargs):
        setattr(self.self_attn.v_proj.norm, HEAD_VECTOR_NORM_ATTR, True)
        return upstream(self, *args, **kwargs)

    return forward


# Per upstream class, by its name past the family prefix: the parameters its forward takes and the builder of the
# patched forward.
HEAD_NORM_FORWARDS = (
    ("L2Clip", ("self", "hidden_states"), build_l2_clip_forward),
    ("ScaledL2Clip", ("self", "hidden_states", "position_ids"), build_scaled_l2_clip_forward),
    ("LogScaledL2Clip", ("self", "hidden_states", "position_ids"), build_log_scaled_l2_clip_forward),
    ("UnweightedRMSNorm", ("self", "hidden_states"), build_rms_norm_forward),
)


def _inactive_reason() -> str | None:
    if not uses_head_norm_kernels():
        return "HALO_INKLING2_NORM_KERNELS=0"
    if not torch.cuda.is_available():
        return "no CUDA device"
    if not is_hopper_process():
        return "a GPU other than Hopper (SM90), on which the kernels are not verified"
    return None


def warm_head_norms(model: nn.Module) -> None:
    """Compile the kernels for a model holding Inkling-2-Mini's clips, on the current CUDA device if it is Hopper, at
    each head width the config names (query and key, sliding and full, and the relative states), and say on rank 0
    whether the kernels serve it; any other model does nothing. A width that is no power of two compiles nothing: its
    calls run upstream's forward. Rank-local, no collective."""
    clips = _L2_CLIP_CLASSES + _SCALED_L2_CLIP_CLASSES + _LOG_SCALED_L2_CLIP_CLASSES
    if not any(isinstance(module, clips) for module in model.modules()):
        return
    reason = _inactive_reason()
    if reason is not None:
        if is_global_main_process():
            logger.info("Inkling 2's head-vector norms run upstream's forward: %s.", reason)
        return
    config = text_config(model.config)
    widths = sorted(w for w in {config.head_dim, config.swa_head_dim, config.d_rel} if _is_power_of_two(w))
    device = torch.device("cuda", torch.cuda.current_device())
    start = time.perf_counter()
    for width in widths:
        warm_head_vector_norm_kernels(device, width)
    if is_global_main_process():
        logger.info(
            "Inkling 2's head-vector norms run on Halo's kernels for contiguous CUDA bf16 head vectors (widths %s); "
            "other calls run upstream's forward. Their warm-up took %.1f s.",
            ", ".join(map(str, widths)),
            time.perf_counter() - start,
        )
