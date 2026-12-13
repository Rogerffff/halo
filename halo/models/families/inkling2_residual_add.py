# _sliding_layer_forward, _sliding_loop_layer_forward, _full_layer_forward and _full_loop_layer_forward are copied from
# the forwards of Inkling2LoopSlidingDecoderLayer, Inkling2LoopSlidingLoopDecoderLayer, Inkling2LoopFullDecoderLayer
# and Inkling2LoopFullLoopDecoderLayer in transformers 5.24.1
# (src/transformers/models/inkling2_loop/modeling_inkling2_loop.py). Changed from upstream: the type annotations, the
# deprecate_kwarg decorator and upstream's docstrings are left out, the fp32 upcast after the post-attention
# convolution moves into the block-boundary branch, and the two residual sums call residual_sum and residual_output.
# The license of the file they come from, which these portions stay under:
#
# Copyright 2026 the HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Inkling-2-Mini's decoder-layer residual adds, the two fp32 sums around each layer's MLP sublayer, on the kernel of
``halo/kernels/upcast_add.py`` behind ``HALO_INKLING2_RESIDUAL_ADD_KERNELS``: which sums the kernel serves
(``is_residual_add_fusable``; any other runs upstream's ops), and copies of upstream's four decoder-layer forwards that
call :func:`residual_sum` and :func:`residual_output` where upstream upcasts, adds and rounds back."""

from __future__ import annotations

import functools
import time

import torch
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling
from torch import nn

from halo.env import env_flag
from halo.hardware import is_hopper_process
from halo.kernels.upcast_add import SUPPORTED_DTYPES, fp32_sum, rounded_sum, warm_upcast_add_kernels
from halo.log import info_logger, warn_once
from halo.runtime.ranks import is_global_main_process

# INFO: the warm-up's status line is the record of whether a run's decoder layers take the kernel.
logger = info_logger(__name__)

# The reason of a sum off CUDA, empty, in another dtype than bf16 or over an operand that is not contiguous: expected,
# so never logged. The kernel writes a contiguous sum where upstream's takes its operands' layout, so a packed row's
# channel-major convolution output runs upstream's sum.
_EXPECTED_FALLBACK = "off CUDA, empty, not bf16 or not contiguous"
_DECODER_LAYER_CLASSES = tuple(
    getattr(inkling2_loop_modeling, f"Inkling2Loop{name}")
    for name in ("SlidingDecoderLayer", "FullDecoderLayer", "SlidingLoopDecoderLayer", "FullLoopDecoderLayer")
)
_warned_fallbacks: set[str] = set()


def uses_residual_add_kernel() -> bool:
    """Read per call, so a test or an A/B toggles without reinstalling."""
    return env_flag("HALO_INKLING2_RESIDUAL_ADD_KERNELS", True)


def _unfusable_reason(a: torch.Tensor, b: torch.Tensor, a_dtype: torch.dtype, dtype: torch.dtype) -> str | None:
    """Why the kernel cannot sum ``a`` (in ``a_dtype``) and ``b`` (in the layer's ``dtype``), or ``None``: the expected
    cases first, so a CPU run or a packed row never logs, then the pair. Neither grad mode nor autocast enters: a
    checkpoint's no-grad pass and its recompute take one path, and an upcast, an add and a cast take no autocast op."""
    if not (a.is_cuda and b.is_cuda) or a.device != b.device or b.numel() == 0 or dtype not in SUPPORTED_DTYPES:
        return _EXPECTED_FALLBACK
    if not (a.is_contiguous() and b.is_contiguous()):
        return _EXPECTED_FALLBACK
    if a.shape != b.shape or a.dtype != a_dtype or b.dtype != dtype:
        return f"{tuple(a.shape)} {a.dtype} and {tuple(b.shape)} {b.dtype} in a {dtype} layer, which do not pair"
    return None


def _log_fallback(reason: str) -> None:
    if reason != _EXPECTED_FALLBACK and is_global_main_process():
        warn_once(logger, _warned_fallbacks, reason, "Inkling 2's decoder layer runs upstream's sum on %s.", reason)


def is_residual_add_fusable(a: torch.Tensor, b: torch.Tensor, a_dtype: torch.dtype, dtype: torch.dtype) -> bool:
    """Whether the kernel sums ``a`` and ``b`` for this call: the knob is on, the layer's ``dtype`` is bf16, ``b`` is
    in it and ``a`` in ``a_dtype``, and both are non-empty contiguous CUDA tensors of one shape. A call the knob would
    take but that cannot run logs its reason once on rank 0, unless it is off CUDA, not bf16 or not contiguous."""
    if not uses_residual_add_kernel():
        return False
    reason = _unfusable_reason(a, b, a_dtype, dtype)
    if reason is None:
        return True
    _log_fallback(reason)
    return False


def residual_sum(block_residual: torch.Tensor, hidden_states: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Upstream's ``hidden_states.float()`` then ``block_residual.float() + hidden_states``, in that order."""
    if is_residual_add_fusable(block_residual, hidden_states, dtype, dtype):
        return fp32_sum(block_residual, hidden_states)
    hidden_states = hidden_states.float()
    return block_residual.float() + hidden_states


def residual_output(residual: torch.Tensor, hidden_states: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Upstream's ``(residual + hidden_states).to(dtype)``."""
    if is_residual_add_fusable(residual, hidden_states, torch.float32, dtype):
        return rounded_sum(residual, hidden_states)
    return (residual + hidden_states).to(dtype)


def _sliding_layer_forward(
    self,
    hidden_states,
    block_states,
    attention_mask=None,
    relative_distance=None,
    conv_mask=None,
    cache=None,
    **kwargs,
):
    """Upstream's ``SlidingDecoderLayer.forward``, its two sums in :func:`residual_sum` and :func:`residual_output`."""
    dtype = hidden_states.dtype
    block_residual = hidden_states
    if self.attention_input is not None:
        hidden_states = self.attention_input(block_states, hidden_states)[0]

    hidden_states, _ = self.self_attn(
        hidden_states=self.input_layernorm(hidden_states).to(dtype),
        attention_mask=attention_mask,
        relative_distance=relative_distance,
        conv_mask=conv_mask,
        cache=cache,
        **kwargs,
    )
    hidden_states = self.post_attention_convolution(hidden_states, cache=cache, conv_mask=conv_mask, **kwargs)

    if self.is_block_boundary:
        residual = hidden_states = hidden_states.float()
        block_states = torch.cat([block_states, block_residual.unsqueeze(-2)], dim=-2)
    else:
        residual = hidden_states = residual_sum(block_residual, hidden_states, dtype)

    hidden_states = self.mlp_input(block_states, hidden_states)[0]
    hidden_states = self.mlp(self.post_attention_layernorm(hidden_states).to(dtype))
    hidden_states = self.post_mlp_convolution(hidden_states, cache=cache, conv_mask=conv_mask, **kwargs)
    return residual_output(residual, hidden_states, dtype)


def _sliding_loop_layer_forward(
    self,
    hidden_states,
    block_states,
    messages=None,
    attention_mask=None,
    relative_distance=None,
    conv_mask=None,
    cache=None,
    cache_offset=0,
    **kwargs,
):
    """Upstream's ``SlidingLoopDecoderLayer.forward``, its two sums in :func:`residual_sum` and
    :func:`residual_output`."""
    dtype = hidden_states.dtype
    block_residual = hidden_states
    hidden_states = self.attention_input(block_states, hidden_states)[0]

    if messages is None:
        query_hidden_states = key_hidden_states = value_hidden_states = self.input_layernorm(hidden_states)
    else:
        query_message, key_message, value_message, mlp_message = messages.unbind(-2)
        query_hidden_states = self.input_layernorm(self.q_message_gate(hidden_states, query_message))
        key_hidden_states = self.input_layernorm(self.k_message_gate(hidden_states, key_message))
        value_hidden_states = self.input_layernorm(self.v_message_gate(hidden_states, value_message))

    hidden_states, _ = self.self_attn(
        hidden_states=query_hidden_states.to(dtype),
        key_hidden_states=key_hidden_states.to(dtype),
        value_hidden_states=value_hidden_states.to(dtype),
        attention_mask=attention_mask,
        relative_distance=relative_distance,
        conv_mask=conv_mask,
        cache=cache,
        cache_offset=cache_offset,
        **kwargs,
    )
    hidden_states = self.post_attention_convolution(
        hidden_states, cache=cache, conv_mask=conv_mask, cache_offset=cache_offset, **kwargs
    )

    if self.is_block_boundary:
        residual = hidden_states = hidden_states.float()
        block_states = torch.cat([block_states, block_residual.unsqueeze(-2)], dim=-2)
    else:
        residual = hidden_states = residual_sum(block_residual, hidden_states, dtype)

    hidden_states = self.mlp_input(block_states, hidden_states)[0]
    if messages is not None:
        hidden_states = self.mlp_message_gate(hidden_states, mlp_message)
    hidden_states = self.mlp(self.post_attention_layernorm(hidden_states).to(dtype))
    hidden_states = self.post_mlp_convolution(
        hidden_states, cache=cache, conv_mask=conv_mask, cache_offset=cache_offset, **kwargs
    )
    return residual_output(residual, hidden_states, dtype)


def _full_layer_forward(
    self,
    hidden_states,
    block_states,
    attention_mask=None,
    relative_distance=None,
    conv_mask=None,
    cache=None,
    **kwargs,
):
    """Upstream's ``FullDecoderLayer.forward``, its two sums in :func:`residual_sum` and :func:`residual_output`."""
    dtype = hidden_states.dtype
    block_residual = hidden_states
    if self.attention_input is None:
        query_hidden_states = key_hidden_states = value_hidden_states = hidden_states
    else:
        query_hidden_states, key_hidden_states, value_hidden_states = self.attention_input(block_states, hidden_states)

    hidden_states, _ = self.self_attn(
        hidden_states=self.q_input_layernorm(query_hidden_states).to(dtype),
        key_hidden_states=self.k_input_layernorm(key_hidden_states).to(dtype),
        value_hidden_states=self.v_input_layernorm(value_hidden_states).to(dtype),
        attention_mask=attention_mask,
        relative_distance=relative_distance,
        conv_mask=conv_mask,
        cache=cache,
        **kwargs,
    )
    hidden_states = self.post_attention_convolution(hidden_states, cache=cache, conv_mask=conv_mask, **kwargs)

    if self.is_block_boundary:
        residual = hidden_states = hidden_states.float()
        block_states = torch.cat([block_states, block_residual.unsqueeze(-2)], dim=-2)
    else:
        residual = hidden_states = residual_sum(block_residual, hidden_states, dtype)

    hidden_states = self.mlp_input(block_states, hidden_states)[0]
    hidden_states = self.mlp(self.post_attention_layernorm(hidden_states).to(dtype))
    hidden_states = self.post_mlp_convolution(hidden_states, cache=cache, conv_mask=conv_mask, **kwargs)
    return residual_output(residual, hidden_states, dtype)


def _full_loop_layer_forward(
    self,
    hidden_states,
    block_states,
    messages=None,
    attention_mask=None,
    relative_distance=None,
    conv_mask=None,
    cache=None,
    cache_offset=0,
    **kwargs,
):
    """Upstream's ``FullLoopDecoderLayer.forward``, its two sums in :func:`residual_sum` and
    :func:`residual_output`."""
    dtype = hidden_states.dtype
    block_residual = hidden_states
    query_hidden_states, key_hidden_states, value_hidden_states = self.attention_input(block_states, hidden_states)

    if messages is not None:
        query_message, key_message, value_message, mlp_message = messages.unbind(-2)
        query_hidden_states = self.q_message_gate(query_hidden_states, query_message)
        key_hidden_states = self.k_message_gate(key_hidden_states, key_message)
        value_hidden_states = self.v_message_gate(value_hidden_states, value_message)

    hidden_states, _ = self.self_attn(
        hidden_states=self.q_input_layernorm(query_hidden_states).to(dtype),
        key_hidden_states=self.k_input_layernorm(key_hidden_states).to(dtype),
        value_hidden_states=self.v_input_layernorm(value_hidden_states).to(dtype),
        attention_mask=attention_mask,
        relative_distance=relative_distance,
        conv_mask=conv_mask,
        cache=cache,
        cache_offset=cache_offset,
        **kwargs,
    )
    hidden_states = self.post_attention_convolution(
        hidden_states, cache=cache, conv_mask=conv_mask, cache_offset=cache_offset, **kwargs
    )

    if self.is_block_boundary:
        residual = hidden_states = hidden_states.float()
        block_states = torch.cat([block_states, block_residual.unsqueeze(-2)], dim=-2)
    else:
        residual = hidden_states = residual_sum(block_residual, hidden_states, dtype)

    hidden_states = self.mlp_input(block_states, hidden_states)[0]
    if messages is not None:
        hidden_states = self.mlp_message_gate(hidden_states, mlp_message)
    hidden_states = self.mlp(self.post_attention_layernorm(hidden_states).to(dtype))
    hidden_states = self.post_mlp_convolution(
        hidden_states, cache=cache, conv_mask=conv_mask, cache_offset=cache_offset, **kwargs
    )
    return residual_output(residual, hidden_states, dtype)


def uses_layer_copy(layer: nn.Module) -> bool:
    """Whether ``layer``'s forward runs the copy, read per call: the knob is on and the layer sits on a Hopper GPU, the
    one the kernel is verified on. A layer off CUDA answers without asking the driver."""
    return (
        uses_residual_add_kernel() and layer.post_attention_convolution.conv1d.weight.is_cuda and is_hopper_process()
    )


def build_residual_add_forward(upstream, copy):
    """A decoder layer's forward: ``copy``, upstream's forward with its two sums in :func:`residual_sum` and
    :func:`residual_output`, where :func:`uses_layer_copy` admits the layer, else ``upstream``."""

    @functools.wraps(upstream)
    def forward(self, *args, **kwargs):
        if not uses_layer_copy(self):
            return upstream(self, *args, **kwargs)
        return copy(self, *args, **kwargs)

    return forward


_LAYER_PARAMETERS = (
    "self",
    "hidden_states",
    "block_states",
    "attention_mask",
    "relative_distance",
    "conv_mask",
    "cache",
    "kwargs",
)
_LOOP_LAYER_PARAMETERS = (*_LAYER_PARAMETERS[:3], "messages", *_LAYER_PARAMETERS[3:7], "cache_offset", "kwargs")
# Per upstream class, by its name past the family prefix: the parameters its forward takes and its copy.
RESIDUAL_ADD_FORWARDS = (
    ("SlidingDecoderLayer", _LAYER_PARAMETERS, _sliding_layer_forward),
    ("FullDecoderLayer", _LAYER_PARAMETERS, _full_layer_forward),
    ("SlidingLoopDecoderLayer", _LOOP_LAYER_PARAMETERS, _sliding_loop_layer_forward),
    ("FullLoopDecoderLayer", _LOOP_LAYER_PARAMETERS, _full_loop_layer_forward),
)


def _inactive_reason() -> str | None:
    if not uses_residual_add_kernel():
        return "HALO_INKLING2_RESIDUAL_ADD_KERNELS=0"
    if not torch.cuda.is_available():
        return "no CUDA device"
    if not is_hopper_process():
        return "a GPU other than Hopper (SM90), on which the kernel is not verified"
    return None


def warm_residual_adds(model: nn.Module) -> None:
    """Compile the kernel's two variants for a model holding Inkling-2-Mini's decoder layers, on the current CUDA
    device if it is Hopper, and say on rank 0 whether the kernel serves them; any other model does nothing. Only bf16
    compiles, the one layer dtype the kernel takes; no token count compiles another. Rank-local, no collective."""
    if not any(isinstance(module, _DECODER_LAYER_CLASSES) for module in model.modules()):
        return
    reason = _inactive_reason()
    if reason is not None:
        if is_global_main_process():
            logger.info("Inkling 2's decoder layers run upstream's sums: %s.", reason)
        return
    device = torch.device("cuda", torch.cuda.current_device())
    start = time.perf_counter()
    for dtype in SUPPORTED_DTYPES:
        warm_upcast_add_kernels(device, dtype)
    if is_global_main_process():
        logger.info(
            "Inkling 2's decoder layers run their residual adds on Halo's kernel for contiguous CUDA bf16 operands; "
            "other sums run upstream's. Its warm-up took %.1f s.",
            time.perf_counter() - start,
        )
