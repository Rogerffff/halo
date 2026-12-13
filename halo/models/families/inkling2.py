"""Inkling 2's patched forwards, on its classes and on Inkling-2-Mini's copies of them: the router and Mini's message
gates at the run dtype, the compact relative logits ``inkling2_relative_flex`` reads, short convolutions whose taps
stop at the start of each packed document, and the block and message attention residuals as plain matmuls. Mini's
copies alone run on Halo's kernels where a call allows, the forwards ``_mini_kernel_forwards`` builds, their decoder
layers' first pass as CUDA graphs."""

from __future__ import annotations

import functools

import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling

from halo.models.attention.inkling2_relative_flex import INKLING2_RELATIVE_FLEX, warm_single_process_relative_flex
from halo.models.families.inkling2_block_residual import (
    attend_with_kernel_backward,
    attention_residual_matmul_form,
    attention_residual_queries,
    is_attention_residual_fusable,
    warm_attention_residuals,
)
from halo.models.families.inkling2_first_pass_graphs import build_first_pass_graph_forward, warm_first_pass_graphs
from halo.models.families.inkling2_head_norm import (
    HEAD_NORM_FORWARDS,
    build_value_norm_marking_forward,
    warm_head_norms,
)
from halo.models.families.inkling2_logit_softcap import HEAD_FORWARDS, warm_logit_softcaps
from halo.models.families.inkling2_message_gate import (
    fused_message_gate_forward,
    is_message_gate_fusable,
    warm_message_gate,
)
from halo.models.families.inkling2_output_gate import build_output_gate_forward, warm_output_gates
from halo.models.families.inkling2_recompute_graphs import build_recompute_graph_forward, warm_recompute_graphs
from halo.models.families.inkling2_residual_add import (
    RESIDUAL_ADD_FORWARDS,
    build_residual_add_forward,
    warm_residual_adds,
)
from halo.models.families.inkling2_short_convolution import (
    build_dynamic_short_convolution_forward,
    build_short_convolution_forward,
    build_short_convolution_kernel_forward,
    warm_short_convolutions,
)
from halo.models.families.inkling2_softcapped_glu import build_softcapped_swiglu_forward, warm_softcapped_swiglu
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.introspection.param_roles import FP32_INTERLAYER_RESIDUAL_ATTR
from halo.models.kernel_warmups import register_kernel_warmup
from halo.models.upstream.upstream_guard import takes_legacy_cache_names, verify_upstream_parameters

# ``Inkling2TopKRouter``'s renormalization floor.
_TOPK_WEIGHT_NORM_EPS = 1e-20
# Kept for the parity tests: this module is the only one that replaces them.
UPSTREAM_GET_RELATIVE_DISTANCE = inkling2_modeling.get_relative_distance
UPSTREAM_BLOCK_ATTENTION_RESIDUAL_FORWARD = inkling2_modeling.Inkling2BlockAttentionResidual.forward
UPSTREAM_LOOP_GET_RELATIVE_DISTANCE = inkling2_loop_modeling.get_relative_distance
UPSTREAM_MESSAGE_ATTENTION_RESIDUAL_FORWARD = inkling2_loop_modeling.Inkling2LoopMessageAttentionResidual.forward
UPSTREAM_SHORT_CONVOLUTION_FORWARD = inkling2_modeling.Inkling2ShortConvolution.forward
UPSTREAM_LOOP_SOFTCAPPED_SWIGLU_FORWARD = inkling2_loop_modeling.Inkling2LoopSoftcappedSwiGLU.forward
UPSTREAM_LOOP_GATED_OUTPUT_PROJECTION_FORWARD = inkling2_loop_modeling.Inkling2LoopGatedOutputProjection.forward
UPSTREAM_LOOP_SHORT_CONVOLUTION_FORWARD = inkling2_loop_modeling.Inkling2LoopShortConvolution.forward
UPSTREAM_LOOP_HEAD_FORWARDS = {
    f"Inkling2Loop{name}": getattr(inkling2_loop_modeling, f"Inkling2Loop{name}").forward
    for name, _, _ in HEAD_FORWARDS
}
UPSTREAM_LOOP_DECODER_LAYER_FORWARDS = {
    f"Inkling2Loop{name}": getattr(inkling2_loop_modeling, f"Inkling2Loop{name}").forward
    for name, _, _ in RESIDUAL_ADD_FORWARDS
}
UPSTREAM_HEAD_NORM_FORWARDS = {
    f"Inkling2Loop{name}": getattr(inkling2_loop_modeling, f"Inkling2Loop{name}").forward
    for name, _, _ in HEAD_NORM_FORWARDS
}


def _router_forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The upstream router matmuls fp32 hidden states against a weight transformers pins to fp32; the toolkit trains
    that weight at the run dtype (FSDP2 takes one dtype per shard group), so it is upcast at use."""
    flat = hidden_states.float().reshape(-1, self.hidden_dim)
    logits = F.linear(flat, self.weight.float())
    scores = self.score_fn(logits)
    indices = torch.topk(scores + self.e_score_correction_bias, self.top_k, dim=-1, sorted=False).indices
    weights = scores.gather(1, indices)
    weights = weights / (weights.sum(dim=-1, keepdim=True) + _TOPK_WEIGHT_NORM_EPS)
    return logits, weights * self.routed_scaling_factor, indices


def _block_attention_residual_forward(self, block_states, partial_block_states):
    """Each position's queries attend over its block states, as two matmuls and a softmax over the blocks. Under SDPA the
    memory-efficient kernel's backward holds a gradient tile of a whole query block per position, three times this peak
    at Inkling-2-Small's width; upstream's attention interface runs the eager attention for this family, the same two
    matmuls."""
    return attention_residual_matmul_form(self, block_states, partial_block_states).unbind(-2)


def _block_attention_residual_kernel_forward(self, block_states, partial_block_states):
    """Inkling-2-Mini's: :func:`_block_attention_residual_forward`, its backward's elementwise steps on the block
    attention residual kernels where ``is_attention_residual_fusable`` admits the call, bit for bit with
    ``HALO_ATTENTION_RESIDUAL_SMALL_MATMULS=0``."""
    if is_attention_residual_fusable(self, block_states, partial_block_states, attention_residual_queries(self)):
        attended = attend_with_kernel_backward(self, block_states, partial_block_states)
        # A lone query's squeeze hands its gradient back as a view, where unbind's backward would stack a copy.
        return (attended.squeeze(-2),) if attended.shape[-2] == 1 else attended.unbind(-2)
    return _block_attention_residual_forward(self, block_states, partial_block_states)


def _gate_projection(linear: nn.Module, inputs: torch.Tensor) -> torch.Tensor:
    """``linear`` through its own call, which FSDP2's unshard hooks and a PEFT adapter wrap, on input at its weight's
    dtype: fp32 where the run keeps the pin (fp32 masters), the run dtype where it casts it, which upstream's fp32
    input would not meet."""
    return linear(inputs.to(linear.weight.dtype)).float()


def _message_gate_forward(self, hidden_states: torch.Tensor, message: torch.Tensor) -> torch.Tensor:
    """Inkling-2-Mini's ``(1 - forget) * hidden + gain * message``: on the tanh-gated mix kernels where
    ``is_message_gate_fusable`` admits the call, else in eager ops. Upstream runs the two gate projections on fp32
    inputs against the weights it pins to fp32, which the run dtype casts."""
    hidden_states, message = hidden_states.float(), message.float()
    if is_message_gate_fusable(self, hidden_states, message):
        return fused_message_gate_forward(self, hidden_states, message)
    gate_hidden_states = torch.cat([self.norm(hidden_states), self.norm(message)], dim=-1)
    gate_hidden_states = self.down_proj(gate_hidden_states.to(self.down_proj.weight.dtype)).float()
    forget_gate = torch.tanh(_gate_projection(self.forget_gate_proj, gate_hidden_states))
    message_gate = torch.tanh(_gate_projection(self.message_gate_proj, gate_hidden_states))
    return (1 - forget_gate) * hidden_states + message_gate * message


def _message_attention_residual_forward(self, block_states, partial_block_states, loop_layer_idx):
    """Inkling-2-Mini's messages: a looped layer's four queries (query, key, value, MLP) attend over the previous
    pass's block states, ``[..., 4, hidden]``, as :func:`_block_attention_residual_forward` does, the backward's
    elementwise steps on the kernels where a call allows. Upstream hands them to the attention interface, which under
    ``inkling2_relative_flex`` would run the toolkit kernel on a call that has no heads."""
    queries = attention_residual_queries(self, loop_layer_idx)
    if is_attention_residual_fusable(self, block_states, partial_block_states, queries):
        return attend_with_kernel_backward(self, block_states, partial_block_states, loop_layer_idx)
    return attention_residual_matmul_form(self, block_states, partial_block_states, loop_layer_idx)


def _relative_distance_forward(upstream):
    """Without a cache, every layer's distance is ``arange(q)[:, None] - arange(q)[None, :]``, which the model builds
    as two dense int64 ``[q_len, q_len]`` matrices held through the decoder loop (16 GiB at 32,768 tokens) while
    ``inkling2_relative_flex`` reads only their shape. Here it is a zero-stride view of that shape, and the eager bias
    rebuilds the values for its own layer."""

    @functools.wraps(upstream)
    def get_relative_distance(inputs_embeds, cache, is_sliding):
        if cache is not None:
            return upstream(inputs_embeds, cache, is_sliding)
        q_len = inputs_embeds.shape[1]
        return torch.zeros((), dtype=torch.long, device=inputs_embeds.device).expand(q_len, q_len)

    return get_relative_distance


def _relative_position_bias_forward(upstream):
    """Under ``inkling2_relative_flex``, the ``[batch, heads, q_len, rel_extent]`` logits in place of the dense
    ``[batch, heads, q_len, kv_len]`` bias the eager path adds."""

    def forward(self, hidden_states, relative_distance, position_ids):
        # A KV-cache decode step has fewer queries than keys and runs the eager attention.
        q_len, kv_len = relative_distance.shape[-2:]
        if not getattr(self, "emits_compact_logits", False) or q_len != kv_len:
            if relative_distance.stride() == (0, 0):  # get_relative_distance's stand-in for an uncached forward
                positions = torch.arange(q_len, device=relative_distance.device)
                relative_distance = positions[:, None] - positions[None, :]
            return upstream(self, hidden_states, relative_distance, position_ids)
        relative_states = self.linear(hidden_states).view(*hidden_states.shape[:-1], self.num_heads, -1)
        relative_states = self.norm(relative_states, position_ids)
        # relative_states: [batch, q_len, num_heads, d_rel] -> [batch, num_heads, q_len, rel_extent]
        return (relative_states @ self.proj).transpose(1, 2)

    return forward


def _decoder_layer_forward(upstream):
    """Sets what the layer's patched modules read for this call: whether the relative logits stay compact, and on each
    short convolution the ``position_ids`` of a full-sequence forward (None under a KV cache). Set per layer call, so
    a gradient-checkpoint recompute, which calls the layer again, sets it too, as does each pass of a looped layer."""

    @takes_legacy_cache_names
    @functools.wraps(upstream)
    def forward(self, *args, **kwargs):
        attention = self.self_attn
        attention.relative_position_bias.emits_compact_logits = (
            attention.config._attn_implementation == INKLING2_RELATIVE_FLEX
        )
        positions = kwargs.get("position_ids") if kwargs.get("cache") is None else None
        convolutions = (
            attention.k_proj.sconv,
            attention.v_proj.sconv,
            self.post_attention_convolution,
            self.post_mlp_convolution,
        )
        for convolution in convolutions:
            convolution.document_positions = positions
        try:
            return upstream(self, *args, **kwargs)
        finally:
            for convolution in convolutions:
                convolution.document_positions = None

    return forward


_CONVOLUTION_PARAMETERS = ("self", "hidden_states", "dynamic_input", "cache", "conv_mask", "cache_offset", "kwargs")
_DECODER_LAYERS = ("SlidingDecoderLayer", "FullDecoderLayer")
_LOOP_DECODER_LAYERS = ("SlidingLoopDecoderLayer", "FullLoopDecoderLayer")


def _baseline_forwards(modeling, prefix: str, decoder_layers: tuple[str, ...]) -> dict:
    """Per class name past ``prefix`` (``Inkling2``, ``Inkling2Loop``), the forward every Inkling 2 release runs, each
    upstream forward it replaces checked first."""

    def cls(name: str):
        return getattr(modeling, f"{prefix}{name}")

    verify_upstream_parameters(cls("TopKRouter").forward, ("self", "hidden_states"), "_router_forward")
    verify_upstream_parameters(
        cls("RelativePositionBias").forward,
        ("self", "hidden_states", "relative_distance", "position_ids"),
        "_relative_position_bias_forward",
    )
    verify_upstream_parameters(
        cls("ShortConvolution").forward, _CONVOLUTION_PARAMETERS, "build_short_convolution_forward"
    )
    verify_upstream_parameters(
        cls("DynamicShortConvolution").forward, _CONVOLUTION_PARAMETERS, "build_dynamic_short_convolution_forward"
    )
    verify_upstream_parameters(
        cls("BlockAttentionResidual").forward,
        ("self", "block_states", "partial_block_states"),
        "_block_attention_residual_forward",
    )
    return {
        "TopKRouter": _router_forward,
        "BlockAttentionResidual": _block_attention_residual_forward,
        "RelativePositionBias": _relative_position_bias_forward(cls("RelativePositionBias").forward),
        "ShortConvolution": build_short_convolution_forward(cls("ShortConvolution").forward),
        "DynamicShortConvolution": build_dynamic_short_convolution_forward(cls("DynamicShortConvolution").forward),
        **{name: _decoder_layer_forward(cls(name).forward) for name in decoder_layers},
    }


def _mini_kernel_forwards() -> dict:
    """Per class name past ``Inkling2Loop``, Inkling-2-Mini's forwards on Halo's kernels where a call allows, each
    running the baseline forward or upstream's on any other call, each upstream forward it replaces checked first."""

    def cls(name: str):
        return getattr(inkling2_loop_modeling, f"Inkling2Loop{name}")

    verify_upstream_parameters(
        cls("MessageAttentionResidual").forward,
        ("self", "block_states", "partial_block_states", "loop_layer_idx"),
        "_message_attention_residual_forward",
    )
    verify_upstream_parameters(
        cls("MessageGate").forward, ("self", "hidden_states", "message"), "_message_gate_forward"
    )
    verify_upstream_parameters(
        cls("SoftcappedSwiGLU").forward, ("self", "gate", "up"), "build_softcapped_swiglu_forward"
    )
    verify_upstream_parameters(
        cls("GatedOutputProjection").forward, ("self", "attn_output", "hidden_states"), "build_output_gate_forward"
    )
    for name, parameters, build in HEAD_NORM_FORWARDS + HEAD_FORWARDS:
        verify_upstream_parameters(cls(name).forward, parameters, build.__name__)
    for name, parameters, _ in RESIDUAL_ADD_FORWARDS:
        verify_upstream_parameters(cls(name).forward, parameters, "build_residual_add_forward")
    return {
        "BlockAttentionResidual": _block_attention_residual_kernel_forward,
        "MessageAttentionResidual": _message_attention_residual_forward,
        "MessageGate": _message_gate_forward,
        "ShortConvolution": build_short_convolution_forward(
            build_short_convolution_kernel_forward(cls("ShortConvolution").forward)
        ),
        "SoftcappedSwiGLU": build_softcapped_swiglu_forward(cls("SoftcappedSwiGLU").forward),
        "GatedOutputProjection": build_output_gate_forward(cls("GatedOutputProjection").forward),
        **{name: build(cls(name).forward) for name, _, build in HEAD_NORM_FORWARDS + HEAD_FORWARDS},
        **{
            name: build_recompute_graph_forward(
                build_first_pass_graph_forward(
                    build_value_norm_marking_forward(
                        _decoder_layer_forward(build_residual_add_forward(cls(name).forward, copy))
                    )
                )
            )
            for name, _, copy in RESIDUAL_ADD_FORWARDS
        },
    }


def _patch_module(modeling, prefix: str, forwards: dict) -> None:
    """``modeling``'s uncached relative distance and each class ``forwards`` names past ``prefix``, replaced."""
    verify_upstream_parameters(
        modeling.get_relative_distance, ("inputs_embeds", "cache", "is_sliding"), "_relative_distance_forward"
    )
    modeling.get_relative_distance = _relative_distance_forward(modeling.get_relative_distance)
    for name, forward in forwards.items():
        patch_layer_forward(getattr(modeling, f"{prefix}{name}"), forward)


def apply_inkling2_patches() -> None:
    """Inkling 2's and Inkling-2-Mini's modules, each patched once: the baseline forwards on both, Mini's kernel
    forwards over them on Mini alone, and the load-time warm-ups of Mini's kernels registered, the relative-attention
    kernel's among them for a single process."""
    register_kernel_warmup(warm_single_process_relative_flex)
    register_kernel_warmup(warm_attention_residuals)
    register_kernel_warmup(warm_message_gate)
    register_kernel_warmup(warm_softcapped_swiglu)
    register_kernel_warmup(warm_short_convolutions)
    register_kernel_warmup(warm_head_norms)
    register_kernel_warmup(warm_output_gates)
    register_kernel_warmup(warm_logit_softcaps)
    register_kernel_warmup(warm_residual_adds)
    register_kernel_warmup(warm_first_pass_graphs)
    # After the first pass's: the recompute's state reads the first pass's, and makes it where that knob is off.
    register_kernel_warmup(warm_recompute_graphs)
    if inkling2_modeling.Inkling2TopKRouter.forward is not _router_forward:
        _patch_module(
            inkling2_modeling, "Inkling2", _baseline_forwards(inkling2_modeling, "Inkling2", _DECODER_LAYERS)
        )
    if inkling2_loop_modeling.Inkling2LoopTopKRouter.forward is not _router_forward:
        baseline = _baseline_forwards(inkling2_loop_modeling, "Inkling2Loop", _DECODER_LAYERS + _LOOP_DECODER_LAYERS)
        _patch_module(inkling2_loop_modeling, "Inkling2Loop", baseline | _mini_kernel_forwards())
    # A later pass hands each looped layer its messages as an fp32 positional input, which one process keeps fp32. The
    # FSDP2 wrap's forward-input cast would round them to the run dtype at every looped layer, so it is left off.
    for name in _LOOP_DECODER_LAYERS:
        setattr(getattr(inkling2_loop_modeling, f"Inkling2Loop{name}"), FP32_INTERLAYER_RESIDUAL_ATTR, True)
