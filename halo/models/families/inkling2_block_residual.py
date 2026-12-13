"""Inkling 2's block attention residuals and Inkling-2-Mini's message read: the matmul form every release runs, and on
Mini's alone, on Hopper, unless ``HALO_ATTENTION_RESIDUAL_KERNELS`` is off, its values saving what autograd saves, with
a backward whose elementwise steps run on ``halo/kernels/block_attention_residual.py``, both autograd's bit for bit with
``HALO_ATTENTION_RESIDUAL_SMALL_MATMULS=0``: which calls take it (``is_attention_residual_fusable``; any other keeps
plain autograd), the forward's sources read in place, the norm a later pass's message reads share, and the warm-up."""

from __future__ import annotations

import itertools
import math
import time
import weakref
from typing import NamedTuple

import torch
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling
from torch import nn
from torch.autograd.function import once_differentiable

from halo.env import env_flag
from halo.hardware import is_hopper_process
from halo.kernels.block_attention_residual import (
    OuterProductFactors,
    SplitSources,
    norm_gradient_products,
    ordered_matmul,
    source_gradients,
    source_products,
    split_sources_refusal,
    warm_block_attention_residual_kernels,
    warm_ordered_matmul,
)
from halo.kernels.unweighted_rms_norm import row_rstd, rstd_of_squares, square_gradient
from halo.log import info_logger, warn_once
from halo.runtime.ranks import is_global_main_process

# INFO: the warm-up's status line is the record of whether a run's residuals take the kernels.
logger = info_logger(__name__)

_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_NORM_CLASSES = (inkling2_loop_modeling.Inkling2LoopUnweightedRMSNorm,)
_RESIDUAL_CLASSES = (
    inkling2_loop_modeling.Inkling2LoopBlockAttentionResidual,
    inkling2_loop_modeling.Inkling2LoopMessageAttentionResidual,
)
# The reason of a call off CUDA, empty, of a shape upstream rejects or off Hopper: expected, so never logged. The
# kernels are verified bit for bit on Hopper alone, so another GPU keeps plain autograd.
_EXPECTED_FALLBACK = "off CUDA, empty, misshapen input or off Hopper"
# The pointer alignment cuBLAS can choose a kernel by: torch passes cublasLt an operand's alignment up to 256 bytes.
_GEMM_OPERAND_ALIGNMENT = 256
# The message read's attribute holding the normalized sources its reads of one pass share.
_SHARED_MESSAGE_SOURCES_ATTR = "shared_message_sources"
_warned_fallbacks: set[str] = set()


class _NormalizedSources(NamedTuple):
    """A kernel-path call's sources as its backward reads them: the fp32 ``[..., n, H]`` stack of the finished blocks
    and the partial block (``None`` where the forward read those in place, as the backward then does), its norm and,
    where the forward hands it over, the ``[..., n, 1]`` norm factor (``None`` where the backward recomputes it)."""

    stacked: torch.Tensor | None
    normed: torch.Tensor
    rstd: torch.Tensor | None


class _SharedMessageSources(NamedTuple):
    """The normalized sources of one pass's message reads, held in a one-item list that either input's death empties,
    with weak references to the block stack and partial block they came from and those inputs' versions then."""

    blocks: weakref.ref
    partial: weakref.ref
    versions: tuple[int, int]
    sources: list[_NormalizedSources]


def uses_attention_residual_kernels() -> bool:
    """Read per call, so a test or an A/B toggles without reinstalling."""
    return env_flag("HALO_ATTENTION_RESIDUAL_KERNELS", True)


def uses_saved_norm_factor() -> bool:
    """Whether the kernel path's forward hands its norm factor to the backward where the GPU allows. Read per call."""
    return env_flag("HALO_ATTENTION_RESIDUAL_SAVED_NORM_FACTOR", True)


def uses_shared_message_norm() -> bool:
    """Whether a pass's message reads on the kernel path normalize their sources once. Read per call."""
    return env_flag("HALO_ATTENTION_RESIDUAL_SHARED_MESSAGE_NORM", True)


def uses_in_place_sources() -> bool:
    """Whether the kernel path's forward reads its sources in place where the forward hands its norm factor over.
    Read per call."""
    return env_flag("HALO_ATTENTION_RESIDUAL_IN_PLACE_SOURCES", True)


def uses_small_matmul_kernel() -> bool:
    """Whether the kernel path's matmuls of a small inner dimension run on ``ordered_matmul`` where the GPU allows, in
    place of cuBLAS's sums. Read per call."""
    return env_flag("HALO_ATTENTION_RESIDUAL_SMALL_MATMULS", True)


def _has_hooks(module: nn.Module) -> bool:
    return bool(
        module._forward_hooks or module._forward_pre_hooks or module._backward_hooks or module._backward_pre_hooks
    )


def _unfusable_reason(
    module: nn.Module, blocks: torch.Tensor, partial: torch.Tensor, query: torch.Tensor
) -> str | None:
    """Why the kernels cannot take this call, or ``None``: the expected fallbacks first, so a CPU run logs nothing, then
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
    if not is_hopper_process():
        return _EXPECTED_FALLBACK
    if type(module.norm) not in _NORM_CLASSES:
        return (
            f"a norm of type {type(module.norm).__name__} where the backward recomputes upstream's unweighted RMS norm"
        )
    if _has_hooks(module.norm):
        return "a forward or backward hook on the residual's norm, which the backward does not call"
    # A DTensor parameter is a subclass of Tensor, which this layer cannot import to test for.
    if type(module.query) is not nn.Parameter:
        return "a query that is not a plain parameter, as a sharded DTensor is"
    if module.query.requires_grad:
        return "a trained query, whose gradient the backward does not compute"
    if not query.data_ptr():
        return "a query holding no local data, as a resharded parameter does"
    if any(t.dtype not in _SUPPORTED_DTYPES for t in tensors):
        return f"inputs in {blocks.dtype}, {partial.dtype} and {query.dtype} (bf16, fp16 or fp32 each)"
    if torch.is_autocast_enabled("cuda"):
        return "an active autocast, under which the matmul form multiplies in the autocast dtype"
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


def _warn_ordered_copy(reason: str) -> None:
    """Rank 0's one line per reason for a small matmul whose operand ``ordered_matmul`` copies first."""
    if is_global_main_process():
        message = "Inkling 2's attention residual copies %s before a small matmul on Halo's kernel; values unchanged."
        warn_once(logger, _warned_fallbacks, reason, message, reason)


def is_attention_residual_fusable(
    module: nn.Module, blocks: torch.Tensor, partial: torch.Tensor, query: torch.Tensor
) -> bool:
    """Whether ``module``'s call on ``blocks``, ``partial`` and its ``[q, H]`` ``query`` takes the kernels' backward:
    the knob is on, the process runs on Hopper, the inputs are CUDA bf16, fp16 or fp32 outside autocast, the norm is
    upstream's and hook-free, and the query a frozen plain parameter. It reads the parameter's own ``requires_grad``,
    never the grad mode, so a reentrant checkpoint's no-grad pass and its recompute take one path. Under autocast the
    matmul form multiplies in the autocast dtype, which the backward's fp32 ops would not match, so such a call keeps
    plain autograd. A CUDA call the knob would take but that cannot run logs its reason once on rank 0, unless it is
    off Hopper."""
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


def _stacked_states(blocks: torch.Tensor, partial: torch.Tensor) -> torch.Tensor:
    """``[..., n, H]`` fp32: the finished blocks and the partial block, the sources the norm reads."""
    return torch.cat([blocks, partial.unsqueeze(-2)], dim=-2).float()


def _attend(
    normed: torch.Tensor, queries: torch.Tensor, *, ordered: bool = False
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(weights, attended)``: the ``[q, H]`` ``queries``' softmax weights over the normalized sources ``normed``,
    ``[..., n, q]``, and the ``[..., q, H]`` sum they weight, summed over the sources in ``ordered_matmul``'s order
    where ``ordered``."""
    weights = (normed @ queries.float().T * normed.shape[-1] ** -0.5).softmax(dim=-2)
    attending = weights.transpose(-1, -2)
    return weights, ordered_matmul(attending, normed, on_copy=_warn_ordered_copy) if ordered else attending @ normed


def attention_residual_matmul_form(
    module: nn.Module, blocks: torch.Tensor, partial: torch.Tensor, loop_layer_idx: int | None = None
) -> torch.Tensor:
    """``[..., q, H]`` fp32: ``module``'s queries attend over ``cat(blocks, partial)``, normalized by the module's own
    norm call, as two matmuls and a softmax over the blocks: the one definition of their values."""
    normed = module.norm(_stacked_states(blocks, partial))
    # Read after the norm: autograd runs the latest-recorded ready node first, so a trained query's gradient then
    # lands before the norm's backward instead of living through that peak.
    return _attend(normed, attention_residual_queries(module, loop_layer_idx))[1]


def _saves_norm_factor() -> bool:
    """Whether the forward writes upstream's unweighted RMS norm out op for op and keeps its norm factor for the
    backward: on Hopper, where the written-out norm is measured to give the module call's bits (H200), unless
    ``HALO_ATTENTION_RESIDUAL_SAVED_NORM_FACTOR`` is off, when the forward calls the norm and the backward recomputes
    the factor by the same ops."""
    return uses_saved_norm_factor() and is_hopper_process()


def _orders_small_matmuls() -> bool:
    """Whether the kernel path's matmuls over the sources or the queries, the forward's weighted sum and a call of
    several queries' backward products, run on ``ordered_matmul``: with ``uses_small_matmul_kernel`` on Hopper, the
    GPU the residual's kernels are verified on. A lone query's backward forms its outer products as before."""
    return uses_small_matmul_kernel() and is_hopper_process()


def _in_place_sources_reason() -> str | None:
    """Why the forward stacks its sources in fp32 rather than read them in place on the kernels, or ``None``: the knob
    off, or a norm factor the forward does not hand over (``_saves_norm_factor``), which the backward would recompute
    off a stack."""
    if not uses_in_place_sources():
        return "HALO_ATTENTION_RESIDUAL_IN_PLACE_SOURCES=0"
    if not _saves_norm_factor():
        return "a norm factor the backward recomputes, with HALO_ATTENTION_RESIDUAL_SAVED_NORM_FACTOR=0"
    return None


def _find_split_sources(blocks: torch.Tensor, partial: torch.Tensor) -> SplitSources | None:
    """``blocks`` and ``partial`` for the kernels to read in place, or ``None`` where the forward stacks them: in place
    on CUDA, unless ``_in_place_sources_reason`` gives one; a layout the kernels do not read logs its reason once on
    rank 0. Every step after the reads is the stacked path's op on a tensor of its layout, so the values do not move."""
    if not blocks.is_cuda or _in_place_sources_reason() is not None:
        return None
    sources = SplitSources(blocks, partial)
    reason = split_sources_refusal(sources)
    if reason is None:
        return sources
    if is_global_main_process():
        message = "Inkling 2's attention residual stacks its sources in fp32 for a call with %s."
        warn_once(logger, _warned_fallbacks, reason, message, reason)
    return None


def _normalized_sources(module: nn.Module, blocks: torch.Tensor, partial: torch.Tensor) -> _NormalizedSources:
    split = _find_split_sources(blocks, partial)
    if split is not None:
        rstd = rstd_of_squares(source_products(split), module.norm.eps)
        return _NormalizedSources(None, source_products(split, rstd), rstd)
    stacked = _stacked_states(blocks, partial)
    if _saves_norm_factor():
        rstd = row_rstd(stacked, module.norm.eps)
        return _NormalizedSources(stacked, stacked * rstd, rstd)
    return _NormalizedSources(stacked, module.norm(stacked), None)


def _message_read_sources(
    module: nn.Module, blocks: torch.Tensor, partial: torch.Tensor, loop_layer_idx: int
) -> _NormalizedSources:
    """The message read's normalized sources. A later pass reads every looped layer's messages off one block stack and
    partial block, so with ``uses_shared_message_norm`` its reads share one normalization: a read of the tensors the
    held one came from, at the versions it saw, reuses it, any other read computes and holds its own, and the last
    looped layer's read drops it. Each read still saves them and runs its own backward, so autograd sums the reads'
    gradients as it sums twelve normalizations' (the norm's ops are deterministic, so each would give these bits)."""
    # Inference tensors keep no version, and sources computed in inference mode could not be saved for a later read.
    inference = torch.is_inference_mode_enabled() or blocks.is_inference() or partial.is_inference()
    if inference or not uses_shared_message_norm():
        return _normalized_sources(module, blocks, partial)
    versions = (blocks._version, partial._version)
    shared = getattr(module, _SHARED_MESSAGE_SOURCES_ATTR, None)
    held = shared is not None and shared.blocks() is blocks and shared.partial() is partial
    if not held or shared.versions != versions:
        box = [_normalized_sources(module, blocks, partial)]

        # A pass cut short leaves the sources no longer than its inputs live. The callback touches this entry's list
        # alone, never the module, and a held entry's inputs are alive, so no read finds its list emptied.
        def drop(_: weakref.ref) -> None:
            box.clear()

        shared = _SharedMessageSources(weakref.ref(blocks, drop), weakref.ref(partial, drop), versions, box)
    # Held for this pass alone: past it the reads' saves keep what their backward needs.
    last = loop_layer_idx == module.query.shape[0] - 1
    setattr(module, _SHARED_MESSAGE_SOURCES_ATTR, None if last else shared)
    return shared.sources[0]


def _kernel_path_forward(
    module: nn.Module, blocks: torch.Tensor, partial: torch.Tensor, loop_layer_idx: int | None
) -> tuple[_NormalizedSources, torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(sources, queries, weights, attended)``: ``attention_residual_matmul_form``'s values op for op, the weighted
    sum on ``ordered_matmul`` where ``_orders_small_matmuls``, with the normalized sources, the ``[q, H]`` queries' view
    of the parameter and the softmax weights its backward reads. Run with no graph recorded: the query is frozen, so the
    order the ops record in is moot."""
    if loop_layer_idx is None:
        sources = _normalized_sources(module, blocks, partial)
    else:
        sources = _message_read_sources(module, blocks, partial, loop_layer_idx)
    queries = attention_residual_queries(module, loop_layer_idx)
    weights, attended = _attend(sources.normed, queries, ordered=_orders_small_matmuls())
    return sources, queries, weights, attended


def _stacked_gradient(grad_out: torch.Tensor, tokens: int, n_queries: int, width: int, unbound: bool) -> torch.Tensor:
    """``grad_out`` as the ``[T, q, H]`` rows autograd's batched-matmul backward reads. An unbound output's gradient is
    the fresh tensor unbind's backward stacks; a lone query's squeeze hands a view instead, copied unless it already
    has the stack's strides, the size-1 dimension's included, and a pointer aligned as a fresh allocation is."""
    rows = grad_out.reshape(tokens, n_queries, width)
    if unbound and (rows.stride() != (n_queries * width, width, 1) or rows.data_ptr() % _GEMM_OPERAND_ALIGNMENT):
        return rows.clone(memory_format=torch.contiguous_format)
    return rows


def _forms_outer_products(n_queries: int, n_sources: int) -> bool:
    """Whether a call's outer products run in the kernels: a lone query's (``K = 1``) over two sources or more, on
    Hopper with fp32 matmuls at full precision, where cuBLAS rounds each as one product plus zero, measured on H200 and
    checked by the kernels' GPU test. Over one source the output's batched matmul is one row per token, whose zero
    products cuBLAS leaves signed, as H200 shows, and under TF32 cuBLAS rounds the factors first, so the backward's
    matmuls form them there, as they do for a call of several queries (``_orders_small_matmuls`` picks which)."""
    return n_queries == 1 and n_sources > 1 and not torch.backends.cuda.matmul.allow_tf32 and is_hopper_process()


def attention_residual_backward(
    grad_out: torch.Tensor,
    stacked: torch.Tensor | SplitSources,
    normed: torch.Tensor,
    weights: torch.Tensor,
    queries: torch.Tensor,
    rstd: torch.Tensor,
    *,
    unbound: bool,
    block_dtype: torch.dtype,
    partial_dtype: torch.dtype,
    need_blocks: bool,
    need_partial: bool,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """``(dblocks, dpartial)``, each ``None`` unless needed: autograd's backward of ``attention_residual_matmul_form``
    for frozen ``queries``, from the tensors its graph saves (the fp32 sources ``stacked``, or the ``SplitSources``
    they stack, their norm factor ``rstd`` and norm ``normed``, and the softmax ``weights``), bit for bit, the views it
    hands back included, but for the two products over the queries ``_orders_small_matmuls`` puts on ``ordered_matmul``.
    Every other matmul, softmax backward and row sum is autograd's op on operands of autograd's shapes, strides and
    alignment, and the elementwise steps between them run on the kernels, each rounded once in autograd's order.
    ``unbound``: the caller unbinds the output, whose backward stacks the gradient."""
    lead, (n_sources, width) = stacked.shape[:-2], stacked.shape[-2:]
    n_queries, tokens = queries.shape[0], math.prod(lead)
    queries = queries.float()
    rows = _stacked_gradient(grad_out, tokens, n_queries, width, unbound)
    grad_weights = torch.bmm(rows, normed.reshape(tokens, n_sources, width).transpose(1, 2))
    grad_logits = torch._softmax_backward_data(
        grad_weights.view(*lead, n_queries, n_sources).transpose(-1, -2), weights, -2, torch.float32
    )
    grad_logits = grad_logits * width**-0.5
    del grad_weights
    if _forms_outer_products(n_queries, n_sources):
        normed_grad = OuterProductFactors(weights, rows, grad_logits, queries)
        products = norm_gradient_products(stacked, normed_grad)
    else:
        # The output's batched matmul as matmul folds it, weights^T [T, q, n] by the normalized sources [T, n, H].
        attending = weights.transpose(-1, -2).reshape(tokens, n_queries, n_sources)
        if _orders_small_matmuls():
            normed_grad = ordered_matmul(attending.transpose(1, 2), rows, on_copy=_warn_ordered_copy)
            logits_term = ordered_matmul(
                grad_logits.reshape(tokens * n_sources, n_queries), queries, on_copy=_warn_ordered_copy
            )
        else:
            normed_grad = torch.bmm(attending.transpose(1, 2), rows)
            logits_term = torch.mm(grad_logits.reshape(tokens * n_sources, n_queries), queries)
        products = norm_gradient_products(stacked, normed_grad, logits_term)
        del logits_term
    square_grads = square_gradient(products, rstd)
    del products
    return source_gradients(
        stacked,
        normed_grad,
        rstd,
        square_grads,
        block_dtype=block_dtype,
        partial_dtype=partial_dtype,
        need_blocks=need_blocks,
        need_partial=need_partial,
    )


class _KernelBackwardResidual(torch.autograd.Function):
    """The matmul form's values with no graph recorded, saving what its graph saves (the sources, or the inputs where
    the forward read them in place, their norm factor where the forward hands it over, their norm and the weights) and
    the queries' view; the backward recomputes a factor not handed over by the forward's ops and runs
    ``attention_residual_backward`` from them."""

    @staticmethod
    def forward(ctx, module, blocks, partial, loop_layer_idx):
        sources, queries, weights, attended = _kernel_path_forward(module, blocks, partial, loop_layer_idx)
        stack = (blocks, partial) if sources.stacked is None else (sources.stacked, None)
        ctx.save_for_backward(*stack, sources.normed, sources.rstd, weights, queries)
        ctx.eps = module.norm.eps
        ctx.unbound = loop_layer_idx is None
        ctx.source_dtypes = (blocks.dtype, partial.dtype)
        return attended

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out):
        stacked, partial, normed, rstd, weights, queries = ctx.saved_tensors
        if partial is not None:
            stacked = SplitSources(stacked, partial)
        _, need_blocks, need_partial, _ = ctx.needs_input_grad
        block_dtype, partial_dtype = ctx.source_dtypes
        dblocks, dpartial = attention_residual_backward(
            grad_out,
            stacked,
            normed,
            weights,
            queries,
            row_rstd(stacked, ctx.eps) if rstd is None else rstd,
            unbound=ctx.unbound,
            block_dtype=block_dtype,
            partial_dtype=partial_dtype,
            need_blocks=need_blocks,
            need_partial=need_partial,
        )
        return None, dblocks, dpartial, None


# Eager under torch.compile: compiled, torch's ops around the kernels would fuse and round apart from autograd's eager
# ones.
@torch.compiler.disable
def attend_with_kernel_backward(
    module: nn.Module, blocks: torch.Tensor, partial: torch.Tensor, loop_layer_idx: int | None = None
) -> torch.Tensor:
    """``attention_residual_matmul_form``, saving what its graph saves, its backward autograd's with the elementwise
    steps on the kernels, both bit for bit with ``HALO_ATTENTION_RESIDUAL_SMALL_MATMULS=0``. A decoder residual's caller
    unbinds the output (``loop_layer_idx`` ``None``). Gradients reach ``blocks`` and ``partial`` only, so a module whose
    query takes one raises. Under no-grad, a reentrant checkpoint's first pass among others, the same values come
    without the Function, which would save nothing."""
    if not torch.is_grad_enabled():
        return _kernel_path_forward(module, blocks, partial, loop_layer_idx)[-1]
    if module.query.requires_grad:
        raise ValueError(
            "attend_with_kernel_backward computes no gradient for a residual's queries: run a trained query on the "
            "matmul form"
        )
    return _KernelBackwardResidual.apply(module, blocks, partial, loop_layer_idx)


def attention_residual_layouts(model: nn.Module) -> set[tuple]:
    """``(dtype, hidden size, queries)`` of each Inkling-2-Mini attention residual of ``model`` (the decoder layers',
    the final one and the message read), read off its config and its query's shape on any device, meta included: a row
    in the query's dtype and, where the config names one, a row in the config's."""
    layouts = set()
    for module in model.modules():
        if isinstance(module, _RESIDUAL_CLASSES):
            queries = module.query.shape[-2] if module.query.dim() > 1 else 1
            for dtype in {module.query.dtype, module.config.dtype} - {None}:
                layouts.add((dtype, module.config.hidden_size, queries))
    return layouts


def attention_residual_source_counts(model: nn.Module) -> range:
    """The source counts ``model``'s Inkling-2-Mini attention residuals meet: upstream's decoder loop adds a block at
    each layer whose ``is_block_boundary`` is set (the first layer's is), and every residual reads the finished blocks
    and the partial one, so a call meets every count from 2 to one past the boundaries, the final input's."""
    boundaries = sum(bool(getattr(module, "is_block_boundary", False)) for module in model.modules())
    return range(2, boundaries + 2)


def _ordered_inner_dims(model: nn.Module, layouts: set[tuple]) -> set[int]:
    """The inner dimensions the kernel takes in the small matmuls ``model``'s residuals run: the forward sums over each
    source count, and the backward's products over each query count a call of it does not form as outer products,
    two or more each, since ``ordered_matmul`` multiplies a single product on torch."""
    sources = attention_residual_source_counts(model)
    queries = {layout[2] for layout in layouts}
    backward = {q for q in queries for n in sources if not _forms_outer_products(q, n)}
    return (set(sources) | backward) - {1}


def _call_dtypes(query_dtype: torch.dtype) -> set[tuple[torch.dtype, torch.dtype, torch.dtype]]:
    """``(blocks, partial, query)`` dtypes a residual with a ``query_dtype`` query can meet: the blocks in the run
    dtype, the partial block in it or fp32. An fp32 query is a run of fp32 masters, whose activations, and under
    FSDP2's mixed precision the unsharded query, may be bf16."""
    run_dtypes = {query_dtype, torch.bfloat16} if query_dtype == torch.float32 else {query_dtype}
    return {
        (block, partial, query) for block in run_dtypes for partial in (block, torch.float32) for query in run_dtypes
    }


def _small_matmuls_status() -> str:
    if _orders_small_matmuls():
        return "run in a fixed order on Halo's kernel"
    return "run on cuBLAS (HALO_ATTENTION_RESIDUAL_SMALL_MATMULS=0)"


def _log_status(status: str) -> None:
    if is_global_main_process():
        logger.info("Inkling 2's attention residuals %s.", status)


def warm_attention_residuals(model: nn.Module) -> None:
    """Compile on the current CUDA device, if it is Hopper, the kernel variants each Inkling-2-Mini attention residual
    of ``model`` can meet, wherever the residuals sit (meta included), so no step compiles one; a model without one
    does nothing. The queries reach the kernels in fp32, so only the width, the sources' dtypes and where a lone
    query's outer products are formed pick a variant; where the forward reads its sources in place, each variant also
    reading them so, since a call of a layout the kernels do not read stacks them. Rank-local, no collective. Rank 0
    logs whether the residuals take the kernels and, if not, why."""
    layouts = attention_residual_layouts(model)
    if not layouts:
        return
    if not uses_attention_residual_kernels():
        _log_status("keep plain autograd: HALO_ATTENTION_RESIDUAL_KERNELS is off")
        return
    if not torch.cuda.is_available():
        _log_status("keep plain autograd: no CUDA device")
        return
    if not is_hopper_process():
        _log_status("keep plain autograd: a GPU other than Hopper (SM90), on which the kernels are not verified")
        return
    device = torch.device("cuda", torch.cuda.current_device())
    in_place_reason = _in_place_sources_reason()
    # One source and several: the source counts the outer products' rule tells apart.
    variants = {
        (width, _forms_outer_products(queries, sources), block, partial, split)
        for dtype, width, queries in layouts
        if dtype in _SUPPORTED_DTYPES
        for sources in (1, 2)
        for block, partial, _ in _call_dtypes(dtype)
        for split in ((False,) if in_place_reason else (False, True))
    }
    ordered = _orders_small_matmuls()
    start = time.perf_counter()
    for variant in sorted(variants, key=str):
        warm_block_attention_residual_kernels(device, *variant)
    if ordered:
        widths = {width for dtype, width, _ in layouts if dtype in _SUPPORTED_DTYPES}
        for width, inner in sorted(itertools.product(widths, _ordered_inner_dims(model, layouts))):
            warm_ordered_matmul(device, width, inner)
    outer = "in the kernels over two sources or more" if any(variant[1] for variant in variants) else "by cuBLAS"
    shared = uses_shared_message_norm()
    reads = "a pass's message reads normalizing once" if shared else "each message read normalizing"
    factor = "handed over by the forward" if _saves_norm_factor() else "recomputed in the backward"
    sources = f"stacked in fp32 ({in_place_reason})" if in_place_reason else "read in place on the kernels"
    _log_status(
        f"run their backward's elementwise steps on Halo's kernels where a call allows (a frozen query, CUDA inputs "
        f"outside autocast), the forward's sources {sources}, the norm factor {factor}, {reads}, a lone query's "
        f"outer products formed {outer}; {len(variants)} warm-up calls took {time.perf_counter() - start:.1f} s; the "
        f"matmuls over the sources or queries {_small_matmuls_status()}"
    )
