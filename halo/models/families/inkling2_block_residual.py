"""Inkling 2's block attention residuals and Inkling-2-Mini's message read: the matmul form every release runs, and on
Mini's alone, when ``HALO_ATTENTION_RESIDUAL_KERNELS`` is set (off by default), the same forward with its backward on
the kernel of ``halo/kernels/block_attention_residual.py``: which calls the kernel can serve
(``is_attention_residual_fusable``; any other keeps plain autograd), and the load-time warm-up of the variants Mini's
residuals can meet."""

from __future__ import annotations

import math
import time

import torch
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling
from torch import nn
from torch.autograd.function import once_differentiable

from halo.env import env_flag
from halo.kernels.block_attention_residual import (
    MAX_QUERIES,
    MAX_SOURCES,
    block_attention_residual_backward,
    warm_block_attention_residual_kernels,
)
from halo.log import info_logger, warn_once
from halo.runtime.ranks import is_global_main_process

# INFO: the warm-up's status line is the record of whether a run's residuals take the kernel.
logger = info_logger(__name__)

_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_NORM_CLASSES = (inkling2_loop_modeling.Inkling2LoopUnweightedRMSNorm,)
_RESIDUAL_CLASSES = (
    inkling2_loop_modeling.Inkling2LoopBlockAttentionResidual,
    inkling2_loop_modeling.Inkling2LoopMessageAttentionResidual,
)
# The reason of a call off CUDA, empty or of a shape upstream rejects: expected, so never logged.
_EXPECTED_FALLBACK = "off CUDA, empty or misshapen input"
_warned_fallbacks: set[str] = set()


def uses_attention_residual_kernels() -> bool:
    """Read per call, so a test or an A/B toggles without reinstalling. Off unless set: the kernel sums the backward in
    its own fp32 order, so its gradients are not plain autograd's bit for bit."""
    return env_flag("HALO_ATTENTION_RESIDUAL_KERNELS", False)


def _has_hooks(module: nn.Module) -> bool:
    return bool(
        module._forward_hooks or module._forward_pre_hooks or module._backward_hooks or module._backward_pre_hooks
    )


def _unfusable_reason(
    module: nn.Module, blocks: torch.Tensor, partial: torch.Tensor, query: torch.Tensor
) -> str | None:
    """Why the kernel cannot run this call, or ``None``: the expected fallbacks first, so a CPU run logs nothing, then
    the module's structure, then the call's tensors."""
    tensors = (blocks, partial, query)
    if not all(t.is_cuda for t in tensors) or partial.numel() == 0:
        return _EXPECTED_FALLBACK
    width = partial.shape[-1]
    if (
        blocks.dim() != partial.dim() + 1
        or blocks.shape[:-2] != partial.shape[:-1]
        or blocks.shape[-1] != width
        or query.dim() != 2
        or query.shape[-1] != width
        or not blocks.device == partial.device == query.device
    ):
        return _EXPECTED_FALLBACK  # the matmul form raises its own error
    if type(module.norm) not in _NORM_CLASSES:
        return f"a norm of type {type(module.norm).__name__} where the kernel computes upstream's unweighted RMS norm"
    if _has_hooks(module.norm):
        return "a forward or backward hook on the residual's norm, which the kernel does not call"
    # A DTensor parameter is a subclass of Tensor, which this layer cannot import to test for.
    if type(module.query) is not nn.Parameter:
        return "a query that is not a plain parameter, as a sharded DTensor is"
    if module.query.requires_grad:
        return "a trained query, whose gradient the kernel does not compute"
    if not query.data_ptr():
        return "a query holding no local data, as a resharded parameter does"
    if any(t.dtype not in _SUPPORTED_DTYPES for t in tensors):
        return f"inputs in {blocks.dtype}, {partial.dtype} and {query.dtype} (bf16, fp16 or fp32 each)"
    if torch.is_autocast_enabled("cuda"):
        return "an active autocast, under which the matmul form multiplies in the autocast dtype"
    if blocks.shape[-2] + 1 > MAX_SOURCES or query.shape[0] > MAX_QUERIES:
        return (
            f"{blocks.shape[-2] + 1} sources and {query.shape[0]} queries, past the kernel's {MAX_SOURCES} and "
            f"{MAX_QUERIES}"
        )
    return None


def _log_fallback(reason: str) -> None:
    if reason != _EXPECTED_FALLBACK and is_global_main_process():
        warn_once(
            logger,
            _warned_fallbacks,
            reason,
            "Inkling 2's attention residual keeps plain autograd for a call with %s.",
            reason,
        )


def is_attention_residual_fusable(
    module: nn.Module, blocks: torch.Tensor, partial: torch.Tensor, query: torch.Tensor
) -> bool:
    """Whether ``module``'s call on ``blocks``, ``partial`` and its ``[q, H]`` ``query`` takes its backward on the
    kernel: the knob is on, the inputs are CUDA bf16, fp16 or fp32 outside autocast and within the kernel's sources and
    queries, the norm is upstream's and hook-free, and the query a frozen plain parameter. It reads the parameter's own
    ``requires_grad``, never the grad mode, so a reentrant checkpoint's no-grad pass and its recompute take one path.
    Under autocast the matmul form multiplies in the autocast dtype where the kernel recomputes in fp32, so such a call
    keeps plain autograd. A CUDA call the knob would take but that cannot run logs its reason once on rank 0."""
    if not uses_attention_residual_kernels():
        return False
    reason = _unfusable_reason(module, blocks, partial, query)
    if reason is None:
        return True
    _log_fallback(reason)
    return False


def attention_residual_queries(module: nn.Module, loop_layer_idx: int | None = None) -> torch.Tensor:
    """``module``'s ``[q, H]`` queries as a view of its parameter: a decoder residual's, or the message read's four of
    looped layer ``loop_layer_idx``."""
    if loop_layer_idx is None:
        return module.query.view(-1, module.query.shape[-1])
    return module.query[loop_layer_idx]


def attention_residual_matmul_form(
    module: nn.Module, blocks: torch.Tensor, partial: torch.Tensor, loop_layer_idx: int | None = None
) -> torch.Tensor:
    """``[..., q, H]`` fp32: ``module``'s queries attend over ``cat(blocks, partial)``, normalized by the module's own
    norm call, as two matmuls and a softmax over the blocks: the one definition of their values."""
    stacked_states = torch.cat([blocks, partial.unsqueeze(-2)], dim=-2).float()
    stacked_states = module.norm(stacked_states)
    hidden_size = stacked_states.shape[-1]
    # Read after the norm: autograd runs the latest-recorded ready node first, so a trained query's gradient then
    # lands before the norm's backward instead of living through that peak.
    queries = attention_residual_queries(module, loop_layer_idx).float()
    # [..., blocks, queries], normalized over the blocks
    weights = (stacked_states @ queries.T * hidden_size**-0.5).softmax(dim=-2)
    return weights.transpose(-1, -2) @ stacked_states


class _KernelBackwardResidual(torch.autograd.Function):
    """The matmul form's values with no graph recorded and only the inputs and queries saved, as the views they are (a
    view keeps its base alive until the backward); the backward recomputes the norms and weights from them on the
    kernel."""

    @staticmethod
    def forward(ctx, module, blocks, partial, loop_layer_idx):
        ctx.save_for_backward(blocks, partial, attention_residual_queries(module, loop_layer_idx))
        ctx.eps = module.norm.eps
        return attention_residual_matmul_form(module, blocks, partial, loop_layer_idx)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out):
        blocks, partial, queries = ctx.saved_tensors
        dblocks, dpartial = block_attention_residual_backward(grad_out, blocks, partial, queries, ctx.eps)
        _, need_blocks, need_partial, _ = ctx.needs_input_grad
        return None, dblocks if need_blocks else None, dpartial if need_partial else None, None


# Eager under torch.compile: traced, the kernel's token count would become a graph input.
@torch.compiler.disable
def attend_with_kernel_backward(
    module: nn.Module, blocks: torch.Tensor, partial: torch.Tensor, loop_layer_idx: int | None = None
) -> torch.Tensor:
    """``attention_residual_matmul_form`` bit for bit, whose backward runs on the kernel and saves no intermediate.
    Gradients reach ``blocks`` and ``partial`` only, so a module whose query takes one raises."""
    if module.query.requires_grad and torch.is_grad_enabled():
        raise ValueError(
            "attend_with_kernel_backward computes no gradient for a residual's queries: run a trained query on the "
            "matmul form"
        )
    return _KernelBackwardResidual.apply(module, blocks, partial, loop_layer_idx)


def _most_sources(config) -> int:
    """The finished blocks of the final residual, one per block of layers, and the partial block."""
    return math.ceil(config.num_hidden_layers / config.n_layers_per_attn_res_block) + 1


def attention_residual_layouts(model: nn.Module) -> set[tuple]:
    """``(dtype, hidden size, queries, norm eps, most sources)`` of each Inkling-2-Mini attention residual of ``model``
    (the decoder layers', the final one and the message read), read off its config and its query's shape on any device,
    meta included: a row in the query's dtype and, where the config names one, a row in the config's."""
    layouts = set()
    for module in model.modules():
        if isinstance(module, _RESIDUAL_CLASSES):
            config = module.config
            queries = module.query.shape[-2] if module.query.dim() > 1 else 1
            for dtype in {module.query.dtype, config.dtype} - {None}:
                layouts.add((dtype, config.hidden_size, queries, module.norm.eps, _most_sources(config)))
    return layouts


def _call_dtypes(query_dtype: torch.dtype) -> set[tuple[torch.dtype, torch.dtype, torch.dtype]]:
    """``(blocks, partial, query)`` dtypes a residual with a ``query_dtype`` query can meet: the blocks in the run
    dtype, the partial block in it or fp32. An fp32 query is a run of fp32 masters, whose activations, and under
    FSDP2's mixed precision the unsharded query, may be bf16."""
    run_dtypes = {query_dtype, torch.bfloat16} if query_dtype == torch.float32 else {query_dtype}
    return {
        (block, partial, query) for block in run_dtypes for partial in (block, torch.float32) for query in run_dtypes
    }


def _log_status(status: str) -> None:
    if is_global_main_process():
        logger.info("Inkling 2's attention residuals %s.", status)


def warm_attention_residuals(model: nn.Module) -> None:
    """Compile on the current CUDA device the backward kernel variants each Inkling-2-Mini attention residual of
    ``model`` can meet, wherever the residuals sit (meta included), so no step compiles one; a model without one does
    nothing. Rank-local, no collective. Rank 0 logs whether the residuals take the kernel and, if not, why."""
    layouts = attention_residual_layouts(model)
    if not layouts:
        return
    if not uses_attention_residual_kernels():
        _log_status("keep plain autograd: HALO_ATTENTION_RESIDUAL_KERNELS is off")
        return
    if not torch.cuda.is_available():
        _log_status("keep plain autograd: no CUDA device")
        return
    device = torch.device("cuda", torch.cuda.current_device())
    variants = {
        (*dtypes, *layout[1:])
        for layout in layouts
        if layout[0] in _SUPPORTED_DTYPES
        for dtypes in _call_dtypes(layout[0])
    }
    start = time.perf_counter()
    for variant in sorted(variants, key=str):
        warm_block_attention_residual_kernels(device, *variant)
    _log_status(
        f"run their backward on the block attention residual kernel where a call allows (a frozen query, CUDA "
        f"inputs outside autocast); {len(variants)} warm-up calls took {time.perf_counter() - start:.1f} s"
    )
