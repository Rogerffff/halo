"""Inkling 2's short convolutions: the static and dynamic convolutions of a packed row with each tap stopped at its
document's start, on every release; Inkling-2-Mini's static convolution of a row holding one document on the kernel of
``halo/kernels/causal_depthwise_conv.py``, on Hopper, behind ``HALO_SHORT_CONVOLUTION_KERNELS``
(``is_short_convolution_fusable``; any other call runs upstream's forward), and the load-time warm-up of the kernel
variants Mini's convolutions meet."""

from __future__ import annotations

import math
import sys
import time

import torch
import torch.nn.functional as F
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling
from torch import nn

from halo.env import env_flag
from halo.hardware import is_hopper_process
from halo.kernels.causal_depthwise_conv import (
    SUPPORTED_DTYPES,
    SUPPORTED_KERNEL_SIZES,
    SUPPORTED_MASK_DTYPES,
    SUPPORTED_WEIGHT_DTYPES,
    causal_depthwise_conv,
    warm_causal_depthwise_conv_kernels,
)
from halo.kernels.hub_kernel_dispatch import uses_package_kernel
from halo.log import info_logger, warn_once
from halo.models.segment_markers import positions_restart
from halo.models.upstream.upstream_guard import takes_legacy_cache_names
from halo.runtime.ranks import is_global_main_process

# INFO: the warm-up's status line is the record of whether a run's convolutions take the kernel.
logger = info_logger(__name__)

# Set on the forward's ``position_ids``: per kernel size, the convolution taps that cross a document start, and
# whether a row restarts.
_CROSSING_TAPS_ATTR = "_inkling2_crossing_taps"
_RESTARTS_ATTR = "_inkling2_restarts"
_CONVOLUTION_CLASSES = (inkling2_loop_modeling.Inkling2LoopShortConvolution,)
# The reason of a call off CUDA, empty, under a KV cache, of a shape upstream rejects or off Hopper: expected, so never
# logged. The kernel is verified bit for bit on Hopper alone, so another GPU runs upstream's forward.
_EXPECTED_FALLBACK = "off CUDA, empty, cached, misshapen input or off Hopper"
_warned_fallbacks: set[str] = set()


def uses_short_convolution_kernels() -> bool:
    """Read per call, so a test or an A/B toggles without reinstalling."""
    return env_flag("HALO_SHORT_CONVOLUTION_KERNELS", True)


def crossing_taps(position_ids: torch.Tensor, kernel_size: int) -> tuple[tuple[int, torch.Tensor], ...]:
    """Per lag, the tokens of a one-row ``position_ids`` whose tap at that lag reaches into the previous document:
    ``position < lag <= token index``. Empty on a row holding one document."""
    cache = getattr(position_ids, _CROSSING_TAPS_ATTR, None)
    if cache is None:
        cache = {}
        setattr(position_ids, _CROSSING_TAPS_ATTR, cache)
    if kernel_size not in cache:
        positions = position_ids[0]
        index = torch.arange(positions.shape[0], device=positions.device)
        taps = []
        for lag in range(1, kernel_size):
            tokens = torch.nonzero((positions < lag) & (index >= lag)).squeeze(-1)
            if tokens.numel():
                taps.append((lag, tokens))
        cache[kernel_size] = tuple(taps)
    return cache[kernel_size]


def has_restart(position_ids: torch.Tensor) -> bool:
    """Whether a row of ``[rows, seq]`` ``position_ids`` restarts, read once per forward and kept on them."""
    restarts = getattr(position_ids, _RESTARTS_ATTR, None)
    if restarts is None:
        restarts = positions_restart(position_ids)
        setattr(position_ids, _RESTARTS_ATTR, restarts)
    return restarts


def carry_position_caches(source: torch.Tensor, target: torch.Tensor) -> None:
    """The crossing taps and restarts ``source`` holds, onto ``target``, a tensor of the same position values: a
    convolution reading ``target`` then finds them, as a graph capture, which cannot read the device, needs."""
    for attr in (_CROSSING_TAPS_ATTR, _RESTARTS_ATTR):
        if hasattr(source, attr):
            setattr(target, attr, getattr(source, attr))


def _layer_crossing_taps(convolution, hidden_states: torch.Tensor) -> tuple[tuple[int, torch.Tensor], ...]:
    positions = getattr(convolution, "document_positions", None)
    if positions is None or positions.dim() != 2:
        return ()
    if positions.shape[0] != 1:
        if has_restart(positions):
            raise ValueError(
                f"position_ids of shape {tuple(positions.shape)} restart inside a row: the short convolutions stop "
                "their taps at document starts on one [1, N] row only; packed documents run as one [1, N] row."
            )
        return ()
    taps = crossing_taps(positions, convolution.conv_kernel_size)
    if taps and hidden_states.shape[0] != 1:
        raise ValueError(
            f"A batch of {hidden_states.shape[0]} rows shares one position_ids row that restarts; packed documents "
            "run as one [1, N] row."
        )
    return taps


def _upstream_runs_the_package(module: nn.Module) -> bool:
    """Whether upstream's forward of ``module`` convolves on causal-conv1d's kernel: the ``causal_conv1d_fn`` of its
    modeling module, which that forward calls, captured the package."""
    return uses_package_kernel(getattr(sys.modules[type(module).__module__], "causal_conv1d_fn", None))


def _unfusable_reason(
    module: nn.Module, hidden_states: torch.Tensor, cache, conv_mask: torch.Tensor | None, kwargs: dict
) -> str | None:
    """Why the kernel cannot run this call, or ``None``: the expected fallbacks first, so a CPU or decoding run logs
    nothing, then upstream's convolution, the module's structure and the call's tensors."""
    if cache is not None or not hidden_states.is_cuda or hidden_states.numel() == 0 or hidden_states.dim() != 3:
        return _EXPECTED_FALLBACK
    if not is_hopper_process():
        return _EXPECTED_FALLBACK
    # The kernel reproduces causal-conv1d's bits, not those of torch's conv1d, which upstream runs without it.
    if not _upstream_runs_the_package(module):
        return (
            "an upstream causal_conv1d_fn that runs torch's conv1d or cannot be read (causal-conv1d missing or not "
            "captured at import, a wrapper over the capture, or a torch.export trace)"
        )
    convolution = module.conv1d
    if type(convolution) is not nn.Conv1d:
        return f"a conv1d of type {type(convolution).__name__} where the kernel reads torch's Conv1d weight"
    weight = convolution.weight
    if weight.shape[0] != hidden_states.shape[-1] or weight.device != hidden_states.device:
        return _EXPECTED_FALLBACK  # upstream raises its own error
    if getattr(convolution, "_hf_hook", None) is not None:
        return "an accelerate hook on conv1d, which upstream's forward fires and the kernel does not"
    if convolution.bias is not None:
        return "a convolution bias, which the kernel does not add"
    if kwargs.get("seq_idx") is not None:
        return "a seq_idx, whose document starts the kernel does not read"
    # torch's own conv1d, upstream's form where causal-conv1d is absent, runs in the autocast dtype.
    if torch.is_autocast_enabled("cuda"):
        return "an active autocast, under which upstream's convolution can run in the autocast dtype"
    # A DTensor parameter is a subclass of Tensor, which this layer cannot import to test for.
    if type(weight) is not nn.Parameter:
        return "a weight that is not a plain parameter, as a sharded DTensor is"
    if weight.requires_grad:
        return "a trained weight, whose gradient the kernel does not compute"
    if weight.dim() != 3 or weight.shape[1] != 1 or weight.shape[2] not in SUPPORTED_KERNEL_SIZES:
        return f"a weight of shape {tuple(weight.shape)}, where the kernel takes [channels, 1, 2 to 4 taps]"
    if hidden_states.dtype not in SUPPORTED_DTYPES or weight.dtype not in SUPPORTED_WEIGHT_DTYPES:
        return f"an input in {hidden_states.dtype} and a weight in {weight.dtype} (bf16 or fp32 each)"
    # causal-conv1d runs its channel-last kernel, whose tap order the kernel follows, only where upstream's fp32 copy
    # has unit-stride channels and tokens further apart; the copy keeps the input's stride order, and of one channel
    # puts tokens at unit stride. Its channel-first kernel sums the input gradient's taps in the reverse order.
    if hidden_states.stride(-1) != 1 or hidden_states.stride(1) <= 1 or hidden_states.shape[-1] == 1:
        return (
            "an input causal-conv1d runs on its channel-first kernel, whose input gradient sums the taps in another "
            "order (the kernel takes more than one channel at unit stride with tokens further apart)"
        )
    if conv_mask is not None and (
        conv_mask.dtype not in SUPPORTED_MASK_DTYPES
        or conv_mask.dim() != 2
        or conv_mask.shape[1] != hidden_states.shape[1]
        or conv_mask.shape[0] not in (1, hidden_states.shape[0])
        or conv_mask.device != hidden_states.device
    ):
        return (
            f"a conv_mask of shape {tuple(conv_mask.shape)} in {conv_mask.dtype} on {conv_mask.device}, where the "
            "kernel takes an int64 [batch, tokens] mask on the input's device"
        )
    return None


def _log_fallback(reason: str) -> None:
    if reason != _EXPECTED_FALLBACK and is_global_main_process():
        warn_once(
            logger,
            _warned_fallbacks,
            reason,
            "Inkling 2's short convolution runs upstream's forward for a call with %s.",
            reason,
        )


def is_short_convolution_fusable(
    module: nn.Module, hidden_states: torch.Tensor, cache, conv_mask: torch.Tensor | None, kwargs: dict
) -> bool:
    """Whether static convolution ``module``'s call on ``hidden_states`` runs on the kernel: the knob is on, the
    process runs on Hopper, upstream's ``causal_conv1d_fn`` runs causal-conv1d's kernel, the call has no KV cache and
    no ``seq_idx`` and runs outside autocast, its input is CUDA bf16 or fp32 with unit-stride channels and tokens
    further apart, the layout on which causal-conv1d runs its channel-last kernel, any ``conv_mask`` is an int64
    ``[batch, tokens]``, and the weight a frozen plain bias-free parameter of 2 to 4 taps without an accelerate hook.
    Upstream reads ``conv1d``'s weight without calling the module, so no other hook on it fires on either path. It
    reads the weight's own ``requires_grad``, never the grad mode, so a reentrant checkpoint's no-grad pass and its
    recompute take one path. A CUDA call the knob would take but that cannot run logs its reason once on rank 0, unless
    it is off Hopper."""
    if not uses_short_convolution_kernels():
        return False
    reason = _unfusable_reason(module, hidden_states, cache, conv_mask, kwargs)
    if reason is None:
        return True
    _log_fallback(reason)
    return False


def build_short_convolution_kernel_forward(upstream):
    """Inkling-2-Mini's static convolution of a row holding one document: on the kernel where
    ``is_short_convolution_fusable`` admits the call, else ``upstream``."""

    def forward(self, hidden_states, dynamic_input=None, cache=None, conv_mask=None, cache_offset=0, **kwargs):
        if is_short_convolution_fusable(self, hidden_states, cache, conv_mask, kwargs):
            return causal_depthwise_conv(
                hidden_states, self.conv1d.weight.squeeze(1), conv_mask, math.sqrt(self.conv_kernel_size + 1)
            )
        return upstream(
            self,
            hidden_states,
            dynamic_input,
            cache=cache,
            conv_mask=conv_mask,
            cache_offset=cache_offset,
            **kwargs,
        )

    return forward


def build_short_convolution_forward(single_document):
    """On a packed row, the upstream convolution less the taps that reach into the previous document; a row holding
    one document runs ``single_document``: upstream's forward, or on Inkling-2-Mini
    :func:`build_short_convolution_kernel_forward`'s."""

    @takes_legacy_cache_names
    def forward(self, hidden_states, dynamic_input=None, cache=None, conv_mask=None, cache_offset=0, **kwargs):
        taps = () if cache is not None else _layer_crossing_taps(self, hidden_states)
        if not taps:
            return single_document(
                self,
                hidden_states,
                dynamic_input,
                cache=cache,
                conv_mask=conv_mask,
                cache_offset=cache_offset,
                **kwargs,
            )
        input_dtype = hidden_states.dtype
        residual = hidden_states.float()
        context = inkling2_modeling.apply_mask_to_padding_states(residual, conv_mask).transpose(1, 2)
        weight = self.conv1d.weight.squeeze(1)
        out = inkling2_modeling.causal_conv1d_fn(context, weight, self.conv1d.bias)
        # Output t sums weight[:, K - 1 - lag] * x[t - lag]; remove the terms whose source token is another document's.
        for lag, tokens in taps:
            leaked = weight[:, self.conv_kernel_size - 1 - lag, None] * context[0][:, tokens - lag]
            out = out.index_add(-1, tokens, -leaked.to(out.dtype).unsqueeze(0))
        out = (out.transpose(1, 2) + residual) / math.sqrt(self.conv_kernel_size + 1)
        return out.to(input_dtype)

    return forward


def build_dynamic_short_convolution_forward(upstream):
    """On a packed row, the upstream convolution with each tap's weight zeroed where it reaches into the previous
    document; a row holding one document runs the upstream forward."""

    @takes_legacy_cache_names
    def forward(self, hidden_states, dynamic_input, cache=None, conv_mask=None, cache_offset=0, **kwargs):
        taps = () if cache is not None else _layer_crossing_taps(self, hidden_states)
        if not taps:
            return upstream(
                self,
                hidden_states,
                dynamic_input,
                cache=cache,
                conv_mask=conv_mask,
                cache_offset=cache_offset,
                **kwargs,
            )
        kernel_size = self.conv_kernel_size
        input_dtype = hidden_states.dtype
        batch_size, seq_len, hidden_size = hidden_states.shape
        dynamic_weights = self.weight_proj(dynamic_input).float()
        dynamic_weights = dynamic_weights.view(batch_size, seq_len, self.num_heads, 1, kernel_size)
        weights = self.static_weight.float().T.view(self.num_heads, -1, kernel_size) + dynamic_weights
        # The tap at lag l reads the token l back, which is in this token's document only while l <= its position.
        positions = self.document_positions[0]
        reach = positions[:, None] >= torch.arange(kernel_size, device=positions.device)
        weights = weights * reach[None, :, None, None, :]

        residual = hidden_states.float()
        context = inkling2_modeling.apply_mask_to_padding_states(residual, conv_mask).transpose(1, 2)
        context = F.pad(context, (kernel_size - 1, 0))
        windows = context.unfold(-1, kernel_size, 1).flip(-1).transpose(1, 2)
        windows = windows.reshape(batch_size, seq_len, self.num_heads, -1, kernel_size)
        out = (windows * weights).sum(-1).reshape(batch_size, seq_len, hidden_size)
        return ((out + residual) / math.sqrt(2 * kernel_size + 1)).to(input_dtype)

    return forward


def _run_dtypes(weight_dtype: torch.dtype) -> set[torch.dtype]:
    """The input and weight dtypes a convolution holding a ``weight_dtype`` weight can meet: an fp32 weight is a run of
    fp32 masters or the release's fp32 pin, whose activations, and under FSDP2's mixed precision the unsharded weight,
    may be bf16."""
    return {weight_dtype, torch.bfloat16} if weight_dtype == torch.float32 else {weight_dtype}


def short_convolution_variants(model: nn.Module) -> set[tuple[torch.dtype, torch.dtype, int, int]]:
    """``(input dtype, weight dtype, taps, channels)`` of each kernel variant Inkling-2-Mini's static short
    convolutions in ``model`` can launch, read off their weights on any device, meta included."""
    variants = set()
    for module in model.modules():
        if not isinstance(module, _CONVOLUTION_CLASSES) or type(module.conv1d) is not nn.Conv1d:
            continue
        if not _upstream_runs_the_package(module):
            continue
        weight = module.conv1d.weight
        if weight.shape[-1] not in SUPPORTED_KERNEL_SIZES:
            continue
        dtypes = _run_dtypes(weight.dtype)
        for dtype in dtypes.intersection(SUPPORTED_DTYPES):
            for weight_dtype in dtypes.intersection(SUPPORTED_WEIGHT_DTYPES):
                variants.add((dtype, weight_dtype, weight.shape[-1], weight.shape[0]))
    return variants


def _log_status(status: str) -> None:
    if is_global_main_process():
        logger.info("Inkling 2's short convolutions %s.", status)


def warm_short_convolutions(model: nn.Module) -> None:
    """Compile on the current CUDA device, if it is Hopper, the kernel variants each of Inkling-2-Mini's static short
    convolutions in ``model`` can meet, wherever the convolutions sit (meta included), so no step compiles one; a model
    without one does nothing. Rank-local, no collective. Rank 0 logs whether the convolutions take the kernel and, if
    not, why."""
    convolutions = [module for module in model.modules() if isinstance(module, _CONVOLUTION_CLASSES)]
    if not convolutions:
        return
    if not uses_short_convolution_kernels():
        _log_status("run upstream's forward: HALO_SHORT_CONVOLUTION_KERNELS=0")
        return
    if not torch.cuda.is_available():
        _log_status("run upstream's forward: no CUDA device")
        return
    if not is_hopper_process():
        _log_status("run upstream's forward: a GPU other than Hopper (SM90), on which the kernel is not verified")
        return
    if not any(_upstream_runs_the_package(module) for module in convolutions):
        _log_status(
            "run upstream's forward: its causal_conv1d_fn runs torch's conv1d, not causal-conv1d's kernel (install "
            "causal-conv1d)"
        )
        return
    device = torch.device("cuda", torch.cuda.current_device())
    variants = short_convolution_variants(model)
    start = time.perf_counter()
    for variant in sorted(variants, key=str):
        warm_causal_depthwise_conv_kernels(device, *variant)
    _log_status(
        f"run on the causal depthwise convolution kernel where a call allows (a frozen weight, a row holding one "
        f"document, no KV cache); {len(variants)} warm-up calls took {time.perf_counter() - start:.1f} s"
    )
