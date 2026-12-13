# _causal_lm_forward and _conditional_generation_forward are copied from the forwards of Inkling2LoopForCausalLM and
# Inkling2LoopForConditionalGeneration in transformers 5.24.1
# (src/transformers/models/inkling2_loop/modeling_inkling2_loop.py). Changed from upstream: the type annotations, the
# auto_docstring decorator and upstream's docstrings are left out, and the head's projection and softcap run in
# softcapped_logits. The license of the file they come from, which these portions stay under:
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
"""Inkling-2-Mini's head, ``logit_softcap(lm_head(hidden).float())``, with the upcast and the softcap on the kernel of
``halo/kernels/logit_softcap.py`` behind ``HALO_INKLING2_LOGIT_SOFTCAP_KERNELS``: which calls the kernel serves
(``is_logit_softcap_fusable``; any other runs upstream's two steps), the forwards of Mini's two causal-LM classes,
copies of upstream's with those two steps in :func:`softcapped_logits`, and the load-time warm-up."""

from __future__ import annotations

import functools
import time

import torch
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling
from torch import nn
from transformers.modeling_utils import slice_logits_to_keep
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopCausalLMOutputWithPast
from transformers.utils import can_return_tuple
from transformers.utils.deprecation import deprecate_kwarg

from halo.env import env_flag
from halo.hardware import is_hopper_process
from halo.kernels.logit_softcap import SUPPORTED_DTYPES, logit_softcap, warm_logit_softcap_kernels
from halo.log import info_logger, warn_once
from halo.runtime.ranks import is_global_main_process

# INFO: the warm-up's status line is the record of whether a run's head takes the kernel.
logger = info_logger(__name__)

# The reason of a call off CUDA, empty or in another dtype than bf16: expected, so never logged.
_EXPECTED_FALLBACK = "off CUDA, empty or not bf16"
_HEAD_CLASSES = (
    inkling2_loop_modeling.Inkling2LoopForCausalLM,
    inkling2_loop_modeling.Inkling2LoopForConditionalGeneration,
)
_SOFTCAP_CLASSES = (inkling2_loop_modeling.Inkling2LoopSoftcap,)
# The head module's attribute holding what a training forward's head reports to once the forward returned
# (``note_head()``).
HEAD_MEMORY_ATTR = "_halo_head_memory"
_warned_fallbacks: set[str] = set()


def uses_logit_softcap_kernel() -> bool:
    """Read per call, so a test or an A/B toggles without reinstalling."""
    return env_flag("HALO_INKLING2_LOGIT_SOFTCAP_KERNELS", True)


def _unfusable_module_reason(softcap: nn.Module) -> str | None:
    """Why the kernel cannot serve ``softcap`` on any call, or ``None``."""
    if type(softcap) not in _SOFTCAP_CLASSES:
        return "a softcap that is not upstream's module"
    if softcap._forward_hooks or softcap._forward_pre_hooks or softcap._backward_hooks or softcap._backward_pre_hooks:
        return "a forward or backward hook on the softcap, which the kernel does not call"
    if type(softcap.softcap) not in (int, float):
        return "a softcap bound that is not a Python number"
    return None


def _unfusable_reason(softcap: nn.Module, logits: torch.Tensor) -> str | None:
    """Why the kernel cannot run this call, or ``None``: the expected cases first, so a CPU run never logs, then the
    softcap module. Neither grad mode nor autocast enters: the upcast, the division, tanh and the multiply take no
    autocast op."""
    if not logits.is_cuda or logits.numel() == 0 or logits.dtype not in SUPPORTED_DTYPES:
        return _EXPECTED_FALLBACK
    return _unfusable_module_reason(softcap)


def _log_fallback(reason: str) -> None:
    if reason != _EXPECTED_FALLBACK and is_global_main_process():
        warn_once(logger, _warned_fallbacks, reason, "Inkling 2's head runs upstream's softcap on %s.", reason)


def is_logit_softcap_fusable(softcap: nn.Module, logits: torch.Tensor) -> bool:
    """Whether the head's upcast and softcap run on the kernel for this call: the knob is on, ``logits`` (the head
    projection's output) is a non-empty CUDA bf16 tensor, and ``softcap`` is upstream's unhooked module holding a
    Python bound. A call the knob would take but that cannot run logs its reason once on rank 0."""
    if not uses_logit_softcap_kernel():
        return False
    reason = _unfusable_reason(softcap, logits)
    if reason is None:
        return True
    _log_fallback(reason)
    return False


def softcapped_logits(model: nn.Module, hidden_states: torch.Tensor) -> torch.Tensor:
    """``model.logit_softcap(model.lm_head(hidden_states).float())``: the head projection through its own call, then
    the kernel where ``is_logit_softcap_fusable`` admits the call, else upstream's two steps. The fp32 logits are no
    input of the kernel's backward, so a loss may overwrite them in place, as Liger's cross-entropy does."""
    logits = model.lm_head(hidden_states)
    if is_logit_softcap_fusable(model.logit_softcap, logits):
        return logit_softcap(logits, model.logit_softcap.softcap)
    return model.logit_softcap(logits.float())


@can_return_tuple
@deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
def _causal_lm_forward(
    self,
    input_ids=None,
    attention_mask=None,
    position_ids=None,
    cache=None,
    inputs_embeds=None,
    labels=None,
    use_cache=None,
    logits_to_keep=0,
    **kwargs,
):
    """Upstream's ``Inkling2LoopForCausalLM.forward``, its head in :func:`softcapped_logits`."""
    outputs = self.model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        position_ids=position_ids,
        cache=cache,
        inputs_embeds=inputs_embeds,
        use_cache=use_cache,
        **kwargs,
    )
    hidden_states = slice_logits_to_keep(outputs.last_hidden_state, logits_to_keep)
    logits = softcapped_logits(self, hidden_states)
    loss = None
    if labels is not None:
        loss = self.loss_function(logits=logits, labels=labels, vocab_size=logits.shape[-1], **kwargs)
    return Inkling2LoopCausalLMOutputWithPast(
        loss=loss,
        logits=logits,
        cache=outputs.cache,
        hidden_states=outputs.hidden_states,
        attentions=outputs.attentions,
        router_logits=outputs.router_logits,
    )


@can_return_tuple
@deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
def _conditional_generation_forward(
    self,
    input_ids=None,
    pixel_values=None,
    image_grid_thw=None,
    attention_mask=None,
    position_ids=None,
    cache=None,
    inputs_embeds=None,
    labels=None,
    use_cache=None,
    logits_to_keep=0,
    mm_encoder_outputs=None,
    **kwargs,
):
    """Upstream's ``Inkling2LoopForConditionalGeneration.forward``, its head in :func:`softcapped_logits`."""
    outputs = self.model(
        input_ids=input_ids,
        pixel_values=pixel_values,
        image_grid_thw=image_grid_thw,
        attention_mask=attention_mask,
        position_ids=position_ids,
        cache=cache,
        inputs_embeds=inputs_embeds,
        use_cache=use_cache,
        mm_encoder_outputs=mm_encoder_outputs,
        **kwargs,
    )
    hidden_states = slice_logits_to_keep(outputs.last_hidden_state, logits_to_keep)
    logits = softcapped_logits(self, hidden_states)
    loss = None
    if labels is not None:
        loss = self.loss_function(logits=logits, labels=labels, vocab_size=logits.shape[-1], **kwargs)
    return Inkling2LoopCausalLMOutputWithPast(
        loss=loss,
        logits=logits,
        cache=outputs.cache,
        hidden_states=outputs.hidden_states,
        attentions=outputs.attentions,
        image_outputs=outputs.image_outputs,
        video_outputs=outputs.video_outputs,
        router_logits=outputs.router_logits,
    )


def uses_head_copy(model: nn.Module) -> bool:
    """Whether ``model``'s forward runs the copy, read per forward: the knob is on and the head projection sits on a
    Hopper GPU, the one the kernel is verified on. A head off CUDA answers without asking the driver."""
    return uses_logit_softcap_kernel() and model.lm_head.weight.is_cuda and is_hopper_process()


def is_head_softcap_on_kernel(model: nn.Module) -> bool:
    """Whether every forward of ``model``, a model holding Mini's head, runs that head's upcast and softcap on the
    kernel: :func:`uses_head_copy` admits it, its head projection holds a dtype the kernel takes and its softcap module
    passes the kernel's checks. A memory plan that counts on the kernel's saving reads this."""
    return (
        uses_head_copy(model)
        and model.lm_head.weight.dtype in SUPPORTED_DTYPES
        and _unfusable_module_reason(model.logit_softcap) is None
    )


def _knob_dispatch(upstream, copy):
    """The class forward: ``copy`` where :func:`uses_head_copy` admits the model, else ``upstream``."""

    @functools.wraps(upstream)
    def forward(self, *args, **kwargs):
        output = copy(self, *args, **kwargs) if uses_head_copy(self) else upstream(self, *args, **kwargs)
        holder = self.__dict__.get(HEAD_MEMORY_ATTR)
        if holder is not None and self.training and torch.is_grad_enabled():
            holder.note_head()
        return output

    return forward


def build_causal_lm_forward(upstream):
    """``ForCausalLM.forward``: ``upstream`` with the knob off or off Hopper, else its copy with the head on the
    kernel."""
    return _knob_dispatch(upstream, _causal_lm_forward)


def build_conditional_generation_forward(upstream):
    """``ForConditionalGeneration.forward``: ``upstream`` with the knob off or off Hopper, else its copy with the head
    on the kernel."""
    return _knob_dispatch(upstream, _conditional_generation_forward)


# Per upstream class, by its name past the family prefix: the parameters its forward takes and the builder of the
# patched forward.
HEAD_FORWARDS = (
    (
        "ForCausalLM",
        (
            "self",
            "input_ids",
            "attention_mask",
            "position_ids",
            "cache",
            "inputs_embeds",
            "labels",
            "use_cache",
            "logits_to_keep",
            "kwargs",
        ),
        build_causal_lm_forward,
    ),
    (
        "ForConditionalGeneration",
        (
            "self",
            "input_ids",
            "pixel_values",
            "image_grid_thw",
            "attention_mask",
            "position_ids",
            "cache",
            "inputs_embeds",
            "labels",
            "use_cache",
            "logits_to_keep",
            "mm_encoder_outputs",
            "kwargs",
        ),
        build_conditional_generation_forward,
    ),
)


def _inactive_reason() -> str | None:
    if not uses_logit_softcap_kernel():
        return "HALO_INKLING2_LOGIT_SOFTCAP_KERNELS=0"
    if not torch.cuda.is_available():
        return "no CUDA device"
    if not is_hopper_process():
        return "a GPU other than Hopper (SM90), on which the kernel is not verified"
    return None


def warm_logit_softcaps(model: nn.Module) -> None:
    """Compile the kernel for a model holding Inkling-2-Mini's head, on the current CUDA device if it is Hopper, and
    say on rank 0 whether the kernel serves it; any other model does nothing. Only bf16 compiles, the one dtype the
    kernel takes; no token count compiles another. Rank-local, no collective."""
    if not any(isinstance(module, _HEAD_CLASSES) for module in model.modules()):
        return
    reason = _inactive_reason()
    if reason is not None:
        if is_global_main_process():
            logger.info("Inkling 2's head runs upstream's softcap: %s.", reason)
        return
    device = torch.device("cuda", torch.cuda.current_device())
    start = time.perf_counter()
    for dtype in SUPPORTED_DTYPES:
        warm_logit_softcap_kernels(device, dtype)
    if is_global_main_process():
        logger.info(
            "Inkling 2's head runs its upcast and softcap on Halo's kernel for CUDA bf16 logits; other calls run "
            "upstream's softcap. Its warm-up took %.1f s.",
            time.perf_counter() - start,
        )
