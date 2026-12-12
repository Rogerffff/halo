"""The ``inkling2_relative_flex`` attention: Inkling 2's attention layers on compiled FlexAttention, the relative
logits read per score at their compact ``[batch, heads, q_len, rel_extent]`` size, the sinks applied from the softmax
normalizer, and causality, the sliding window, padding and packed documents in one block mask per call and forward.
Inkling-2-Mini's layers run Halo's relative-attention kernel (16-bit, Hopper) or FlexAttention over several batch rows
a call, every other layer one row per call. A KV-cache decode step runs the eager attention."""

from __future__ import annotations

import contextlib
import itertools
import threading
from collections.abc import Hashable, Iterator
from typing import NamedTuple

import torch
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling
from torch.nn.attention.flex_attention import AuxRequest, BlockMask, create_block_mask, flex_attention
from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS, eager_mask, flash_attention_mask
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from halo.env import env_flag
from halo.hardware import is_hopper_process
from halo.kernels.inkling2_relative_attention import (
    BACKWARD_CONFIG,
    FORWARD_CONFIG,
    CallMasks,
    register_warmed_variant,
    relative_attention,
    relative_attention_refusal,
    relative_attention_unsupported,
    sink_scale,
    sink_scale_reference,
    variant_key,
)
from halo.log import info_logger, warn_once
from halo.runtime.ranks import get_global_world_size, is_global_main_process

# INFO: the warm-up's status line is the record of whether a run's attention takes the relative-attention kernel.
logger = info_logger(__name__)

INKLING2_RELATIVE_FLEX = "inkling2_relative_flex"
# On (the default), Inkling-2-Mini's 16-bit calls on Hopper run Halo's relative-attention kernel; off, FlexAttention as
# every other GPU and dtype does.
_KERNEL_FLAG = "HALO_INKLING2_ATTENTION_KERNEL"
# On (the default), the kernel's calls scale their output by the sink's share on one launch each way; off, on torch's
# ops, the same bits.
_SINK_FLAG = "HALO_INKLING2_SINK_SCALE_KERNEL"
# Tags the kernel's calls' masks in a forward's block-mask cache, apart from FlexAttention's.
_KERNEL_MASKS = "relative_attention"

# Set on the forward's ``position_ids``, so every layer and the checkpoint recompute share the masks and they are freed
# with the forward.
_BLOCK_MASKS_ATTR = "_inkling2_relative_flex_block_masks"
# On, an Inkling-2-Mini forward's batch rows share kernel calls, as many to a call as ``_rows_per_call`` (FlexAttention)
# or ``_rows_per_mask`` (the relative-attention kernel) allows; off, each row runs its own.
_ONE_CALL_FLAG = "HALO_INKLING2_FLEX_BATCH"

# Inkling-2-Mini's are transformers' copies of Inkling 2's, classes of their own. Calls over several rows, split rows
# and Hopper's tiles are measured on these alone, so every other layer runs one sliced row per call on the narrower
# tiles.
_MINI_ATTENTION_CLASSES = (
    inkling2_loop_modeling.Inkling2LoopSlidingAttention,
    inkling2_loop_modeling.Inkling2LoopFullAttention,
)
_ATTENTION_CLASSES = (
    inkling2_modeling.Inkling2SlidingAttention,
    inkling2_modeling.Inkling2FullAttention,
    *_MINI_ATTENTION_CLASSES,
)

# Backward tiles of the 16-bit head_dim-128 kernels: the defaults, with a score_mod reading a captured tensor, exceed
# SM100's 227 KiB of shared memory per block. fp32 inputs keep the defaults, whose fp32 accumulation these tiles drop.
_KERNEL_OPTIONS = {"BLOCK_M1": 32, "BLOCK_N1": 64, "BLOCK_M2": 64, "BLOCK_N2": 32}
# Hopper's (SM90), for Inkling-2-Mini's layers: on an H200 their backward takes 19 to 26% less time on them, in the same
# values. Measured on Hopper alone, they leave SM100 and every other architecture on the tiles above.
_HOPPER_BACKWARD_KERNEL_OPTIONS = {"BLOCK_M1": 32, "BLOCK_N1": 128, "BLOCK_M2": 128, "BLOCK_N2": 32}
# With them, unless HALO_INKLING2_FLEX_FORWARD_TILES is off, Hopper's forward for the same layers: 64 queries a program
# on 4 warps and 2 stages, where FlexAttention's 16-bit head_dim-128 default takes 128 on 8 warps and 3 stages. Each
# query still sums over the same 64-key blocks in the same order, so the values hold; on an H200 the forward takes 3 to
# 19% less time over Mini's call shapes.
_HOPPER_KERNEL_OPTIONS = {
    **_HOPPER_BACKWARD_KERNEL_OPTIONS,
    "fwd_BLOCK_M": 64,
    "fwd_num_warps": 4,
    "fwd_num_stages": 2,
}

# FlexAttention's block-sparsity tile.
_TILE = 128
# Dynamo specializes an axis of size 1, so every call is more than one tile long: shorter rows are padded to this
# length.
_MIN_ROW_LENGTH = _TILE + 1
# Inductor indexes a kernel with 32-bit offsets while its iteration space and every tensor it touches hold at most this
# many elements, and guards on it: past it, a call recompiles with 64-bit offsets
# (TritonScheduling.can_use_32bit_indexing). A call takes no more batch rows than keep both of its graphs within, so a
# batch of many short rows compiles nothing mid-run.
_INDEXABLE_ELEMENTS = torch.iinfo(torch.int32).max
# FlexAttention's backward accumulates a call's whole relative-logit gradient in one fp32 buffer, so a call over several
# rows peaks above per-row calls by up to that buffer. A call takes no more rows than keep the buffer within this many
# bytes, and one row always, so a micro-batch's peak stays within this of its per-row calls'. At 512 MiB, 16 rows of
# 1,024 tokens on Inkling-2-Mini run five to a call in 0.78 of per-row calls' time on an H200 at their backward peak,
# where eight to a call peak 98 MiB higher.
_RELATIVE_GRADIENT_BUDGET = 512 * 2**20

# Per attention signature (heads, widths, relative extent and scaling of the layer; all inputs requiring grad or none),
# a call of one row and, on Inkling-2-Mini's layers, a call of several rows are two shape families, Dynamo specializing
# a batch of one; each compiles a training and a forward-only graph, all at warm-up. Dynamic, so each micro-batch's
# batch size and length reuse them.
_compiled_flex = torch.compile(flex_attention, dynamic=True)
# Compiled, the mask function fuses into the block reduction, so no dense ``[q_len, kv_len]`` mask is built.
_compiled_block_mask = torch.compile(create_block_mask, dynamic=True)

# The CUDA graph capture recording on this thread, whose builds and reads the block-mask caches note
# (:func:`block_mask_capture`).
_mask_capture = threading.local()
# The reasons the relative-attention kernel refused a call's inputs, each warned about once.
_warned_refusals: set[str] = set()


class _WarmupCall(NamedTuple):
    """What the compiled kernel's guards key on, and whether the layer is Inkling-2-Mini's, whose calls take several
    rows."""

    heads: int
    kv_heads: int
    head_dim: int
    extent: int
    scaling: float
    mini: bool


class BlockMaskCache(dict):
    """A forward's block masks, kept on its ``position_ids`` and keyed as :func:`_block_masks` and :func:`_kernel_masks`
    key them, each entry the padding mask they were built under, the calls' block masks in order and the calls'
    :class:`CallMasks` (each mask with the bounds its function reads). Under
    :func:`block_mask_capture` it notes the capture that builds each mask and the masks a capture reads that another
    built, so a graph replays only behind its masks' builders; outside one it is a plain dict."""

    def __init__(self):
        super().__init__()
        self.builders: dict = {}
        self.reads: dict = {}

    def get(self, key, default=None):
        owner = getattr(_mask_capture, "owner", None)
        if owner is not None and key in self and self.builders.get(key) != owner:
            self.reads.setdefault(owner, set()).add(key)
        return super().get(key, default)

    def __setitem__(self, key, value):
        owner = getattr(_mask_capture, "owner", None)
        if owner is not None:
            builder = self.builders.get(key)
            if builder is not None and builder != owner:
                raise RuntimeError(
                    f"block mask {key!r} is built by capture {builder!r} already; capture {owner!r} built it again, "
                    "and one replay would then hand out the other's mask"
                )
            self.builders[key] = owner
        super().__setitem__(key, value)

    def built_by(self, owner: Hashable) -> set:
        return {key for key, builder in self.builders.items() if builder == owner}

    def builders_read_by(self, owner: Hashable) -> set:
        """The captures whose masks ``owner`` read."""
        return {self.builders[key] for key in self.reads.get(owner, ()) if self.builders.get(key, owner) != owner}

    def drop_built_by(self, owner: Hashable) -> None:
        """The masks of a capture that failed or was dropped: no later capture may read them."""
        for key in self.built_by(owner):
            self.pop(key, None)
            del self.builders[key]
        self.reads.pop(owner, None)


@contextlib.contextmanager
def block_mask_capture(owner: Hashable | None) -> Iterator[None]:
    """Within: the masks :func:`_block_masks` builds or reads on a :class:`BlockMaskCache` count as ``owner``'s, a CUDA
    graph capture; ``None`` notes nothing."""
    previous = getattr(_mask_capture, "owner", None)
    _mask_capture.owner = owner
    try:
        yield
    finally:
        _mask_capture.owner = previous


def block_mask_cache(position_ids: torch.Tensor) -> BlockMaskCache:
    """The block-mask cache on ``position_ids``, set empty where they hold none."""
    cache = getattr(position_ids, _BLOCK_MASKS_ATTR, None)
    if cache is None:
        cache = BlockMaskCache()
        setattr(position_ids, _BLOCK_MASKS_ATTR, cache)
    return cache


def _first_keys(position_ids: torch.Tensor, window: int | None, batch: int, length: int) -> torch.Tensor:
    """``[batch, seq]`` int32, the first key each query reaches: the start of its document (the last token at or before
    it whose position is 0), or the edge of the sliding window where that is later."""
    index = torch.arange(length, device=position_ids.device, dtype=torch.int32)
    first = torch.where(position_ids.expand(batch, -1) == 0, index, 0).cummax(dim=-1).values
    if window is not None:
        first = torch.maximum(first, index - (window - 1))
    return first


def _rows_per_call(length: int, heads: int, head_dim: int, extent: int) -> int:
    """The most batch rows a call over rows of padded ``length`` takes within the 32-bit index range and the
    relative-gradient budget, at least one. Per row, the kernel's largest tensors hold ``length * heads`` times the
    wider of ``extent`` and ``head_dim`` elements (the relative logits and their fp32 gradient, or the query and
    output), the block-mask reduction runs over the tile-rounded ``length`` squared, and the fp32 relative-logit
    gradient takes ``length * heads * extent`` floats."""
    tiled = -(-length // _TILE) * _TILE
    indexed = _INDEXABLE_ELEMENTS // max(length * heads * max(extent, head_dim), tiled * tiled)
    budgeted = _RELATIVE_GRADIENT_BUDGET // (length * heads * extent * torch.float32.itemsize)
    return max(1, min(indexed, budgeted))


def _resolve_kernel_options(dtype: torch.dtype, *, mini: bool) -> dict[str, int] | None:
    """The tiles of a call on ``dtype`` inputs on this process's GPU: ``None`` for FlexAttention's defaults on fp32;
    for an Inkling-2-Mini layer on SM90, Hopper's backward tiles and its forward tiles, or with
    ``HALO_INKLING2_FLEX_FORWARD_TILES`` off the backward tiles alone; the narrower backward tiles otherwise."""
    if dtype == torch.float32:
        return None
    if not (mini and is_hopper_process()):
        return _KERNEL_OPTIONS
    if env_flag("HALO_INKLING2_FLEX_FORWARD_TILES", True):
        return _HOPPER_KERNEL_OPTIONS
    return _HOPPER_BACKWARD_KERNEL_OPTIONS


def _row_block_mask(first: torch.Tensor, valid: torch.Tensor) -> BlockMask:
    """``first`` and ``valid`` are int32 ``[seq]``, the bounds of one batch row. One mask function for every call, so
    the window and an absent padding mask are no guard of either compiled graph. ``valid`` is no bool tensor: with one
    captured, the fp32 kernel's products round to about 1e-3 on a row of several tiles."""
    length = first.shape[0]

    def mask_mod(b, h, q_idx, kv_idx):
        return (kv_idx <= q_idx) & (kv_idx >= first[q_idx]) & (valid[kv_idx] > 0)

    with torch.no_grad(), torch.autocast(first.device.type, enabled=False):
        return _compiled_block_mask(mask_mod, B=1, H=None, Q_LEN=length, KV_LEN=length, device=first.device)


def _block_mask(first: torch.Tensor, valid: torch.Tensor) -> BlockMask:
    """``first`` and ``valid`` are int32 ``[rows, seq]``, the bounds of the batch rows one Inkling-2-Mini call runs,
    under ``_row_block_mask``'s mask function with a batch axis."""
    rows, length = first.shape

    def mask_mod(b, h, q_idx, kv_idx):
        return (kv_idx <= q_idx) & (kv_idx >= first[b, q_idx]) & (valid[b, kv_idx] > 0)

    with torch.no_grad(), torch.autocast(first.device.type, enabled=False):
        return _compiled_block_mask(mask_mod, B=rows, H=None, Q_LEN=length, KV_LEN=length, device=first.device)


def _bounded_block_mask(first: torch.Tensor, valid: torch.Tensor) -> BlockMask:
    """The block mask over ``first`` and ``valid``: one row's, without a batch axis, where they are ``[seq]``, else a
    call's over their rows."""
    return _row_block_mask(first, valid) if first.dim() == 1 else _block_mask(first, valid)


def _call_bounds(
    position_ids: torch.Tensor, padding_mask: torch.Tensor | None, window: int | None, batch: int, length: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(first, valid)`` int32 ``[batch, max(length, _MIN_ROW_LENGTH)]``: the first key each query reaches and which
    keys are not padding; a padding token past ``length`` reaches itself alone."""
    first = _first_keys(position_ids, window, batch, length)
    if padding_mask is None:
        valid = torch.ones(batch, length, dtype=torch.int32, device=first.device)
    else:
        valid = padding_mask.bool().to(torch.int32)
    if length < _MIN_ROW_LENGTH:
        tail = torch.arange(length, _MIN_ROW_LENGTH, device=first.device, dtype=first.dtype)
        first = torch.cat([first, tail.expand(batch, -1)], dim=-1)
        valid = torch.nn.functional.pad(valid, (0, _MIN_ROW_LENGTH - length), value=1)
    return first, valid


def _block_masks(
    position_ids: torch.Tensor,
    padding_mask: torch.Tensor | None,
    window: int | None,
    batch: int,
    length: int,
    rows_per_call: int | None,
) -> list[BlockMask]:
    """The masks of a forward's calls in order, each over ``max(length, _MIN_ROW_LENGTH)`` tokens: a padding token past
    ``length`` reaches itself alone. Each mask holds ``rows_per_call`` batch rows on a batch axis, Inkling-2-Mini's
    calls; with ``rows_per_call`` None, one row without one, the per-row calls of every other layer. ``position_ids`` is
    ``[batch, seq]`` or one ``[1, seq]`` row every batch row shares."""
    cache = block_mask_cache(position_ids)
    key = (window, batch, length, rows_per_call)
    entry = cache.get(key)
    if entry is not None and entry[0] is padding_mask:
        return entry[1]

    first, valid = _call_bounds(position_ids, padding_mask, window, batch, length)
    # A call over part of the batch takes its bounds as tensors of their own: a graph compiled on a view guards on the
    # batch size of its base.
    if rows_per_call is None:
        bounds = [(row_first.clone(), row_valid.clone()) for row_first, row_valid in zip(first, valid, strict=True)]
    elif rows_per_call >= batch:
        bounds = [(first, valid)]
    else:
        bounds = [
            (call_first.clone(), call_valid.clone())
            for call_first, call_valid in zip(first.split(rows_per_call), valid.split(rows_per_call), strict=True)
        ]
    calls = [CallMasks(_bounded_block_mask(*bound), *bound) for bound in bounds]
    block_masks = [call.block_mask for call in calls]
    cache[key] = (padding_mask, block_masks, calls)
    return block_masks


def _rows_per_mask(length: int) -> int:
    """The most batch rows one compiled block-mask build over rows of padded ``length`` takes within the 32-bit index
    range, at least one: the reduction runs over the tile-rounded ``length`` squared per row. The kernel itself indexes
    in 64 bits and keeps no fp32 relative-logit gradient, so no other bound applies."""
    tiled = -(-length // _TILE) * _TILE
    return max(1, _INDEXABLE_ELEMENTS // (tiled * tiled))


def _kernel_masks(
    position_ids: torch.Tensor,
    padding_mask: torch.Tensor | None,
    window: int | None,
    batch: int,
    length: int,
    one_call: bool,
) -> list[CallMasks]:
    """The relative-attention kernel's calls' bounds and block masks in order, over ``max(length, _MIN_ROW_LENGTH)``
    tokens: with ``one_call`` the batch in as few calls as :func:`_rows_per_mask` allows, else a call per row; cached
    beside :func:`_block_masks`'s."""
    cache = block_mask_cache(position_ids)
    key = (_KERNEL_MASKS, window, batch, length, one_call)
    entry = cache.get(key)
    if entry is not None and entry[0] is padding_mask:
        return entry[2]
    first, valid = _call_bounds(position_ids, padding_mask, window, batch, length)
    rows_per_call = _rows_per_mask(first.shape[-1]) if one_call else 1
    if rows_per_call >= batch:
        calls = [CallMasks(_block_mask(first, valid), first, valid)]
    else:
        calls = []
        for call_first, call_valid in zip(first.split(rows_per_call), valid.split(rows_per_call), strict=True):
            call_first, call_valid = call_first.clone(), call_valid.clone()
            calls.append(CallMasks(_block_mask(call_first, call_valid), call_first, call_valid))
    cache[key] = (padding_mask, [call.block_mask for call in calls], calls)
    return calls


def _entry_calls(entry) -> list[CallMasks] | None:
    """A cache entry's :class:`CallMasks`, or None for an entry of any other form."""
    if not (isinstance(entry, tuple) and len(entry) == 3 and isinstance(entry[2], list)):
        return None
    calls = entry[2]
    known = all(isinstance(call, CallMasks) and isinstance(call.block_mask, BlockMask) for call in calls)
    return calls if known else None


def _call_tensors(call: CallMasks) -> tuple:
    """A call's bounds, then its block mask's tensors in order, None where the mask holds none."""
    tables = (value for value in call.block_mask.as_tuple() if value is None or isinstance(value, torch.Tensor))
    return (call.first, call.valid, *tables)


def _copied_call(call: CallMasks) -> CallMasks:
    first, valid = call.first.clone(), call.valid.clone()
    return CallMasks(_bounded_block_mask(first, valid), first, valid)


def stage_block_masks(source: torch.Tensor, target: torch.Tensor, padding_mask, staged: dict) -> list:
    """The keys of the masks ``source``'s forward built, each set on ``target``'s cache with ``padding_mask`` as a copy
    over bounds of its own, shared through ``staged`` by key: a CUDA graph reading masks through ``target`` builds
    none, and :func:`refill_block_masks` writes a later forward's into the copies in place. An entry of another form
    is left out, so a graph reading it builds its own."""
    cache = block_mask_cache(target)
    keys = []
    for key, entry in block_mask_cache(source).items():
        calls = _entry_calls(entry)
        if calls is None:
            continue
        own = staged.get(key)
        if own is None:
            own = staged[key] = [_copied_call(call) for call in calls]
        cache[key] = (padding_mask, [call.block_mask for call in own], own)
        keys.append(key)
    return keys


def _same_layout(a: torch.Tensor | None, b: torch.Tensor | None) -> bool:
    if a is None or b is None:
        return a is None and b is None
    return a.shape == b.shape and a.dtype == b.dtype


def _fits(calls: list, own: list) -> bool:
    """Whether ``calls`` hold tensors laid out as the staged ``own`` hold, under masks of the same lengths and blocks,
    so they copy in place."""
    return len(calls) == len(own) and all(
        call.block_mask.seq_lengths == mine.block_mask.seq_lengths
        and call.block_mask.BLOCK_SIZE == mine.block_mask.BLOCK_SIZE
        and all(_same_layout(a, b) for a, b in zip(_call_tensors(call), _call_tensors(mine), strict=True))
        for call, mine in zip(calls, own, strict=True)
    )


def refill_block_masks(source: torch.Tensor, staged: dict, keys: list, copied: dict) -> bool:
    """The masks ``source``'s forward built at ``keys``, copied into their staged copies in place and noted in
    ``copied`` by key; a key noted as copied from the same entry is skipped (the caller clears the notes where an entry
    may be rewritten in place). False, copying nothing, where a mask is missing, of another form or shaped otherwise."""
    cache = block_mask_cache(source)
    pending = []
    for key in keys:
        entry = cache.get(key)
        if entry is not None and copied.get(key) is entry:
            continue
        calls = _entry_calls(entry)
        if calls is None or not _fits(calls, staged[key]):
            return False
        pending.append((key, entry, calls))
    with torch.no_grad():
        for key, entry, calls in pending:
            for own, call in zip(staged[key], calls, strict=True):
                for target, value in zip(_call_tensors(own), _call_tensors(call), strict=True):
                    if target is not None:
                        target.copy_(value)
            copied[key] = entry
    return True


def _relative_score_mod(position_bias: torch.Tensor, *, natural: bool = False):
    """Adds the ``[rows, heads, q_len, rel_extent]`` logits' entry at each score's distance, none at or past
    ``rel_extent``; ``natural``, of the logits in the ``[rows, q_len, heads, rel_extent]`` layout."""
    extent = position_bias.shape[-1]

    def score_mod(score, b, h, q_idx, kv_idx):
        distance = q_idx - kv_idx
        index = torch.clamp(distance, 0, extent - 1)
        relative = position_bias[b, q_idx, h, index] if natural else position_bias[b, h, q_idx, index]
        return torch.where(distance < extent, score + relative, score)

    return score_mod


def _uses_natural_bias_layout(dtype: torch.dtype) -> bool:
    """Whether an Inkling-2-Mini call on ``dtype`` inputs reads the relative logits in the ``[rows, q_len, heads,
    rel_extent]`` layout the relative-logits patch computes them in, where the kernel's gradient then comes out too,
    so the patch's backward takes it without a transposing copy: on Hopper (SM90), for 16-bit inputs, unless
    ``HALO_INKLING2_FLEX_BIAS_LAYOUT`` is off. The GPU test holds the two layouts to equal values on Hopper alone, so
    other GPUs keep the transposed read."""
    return dtype != torch.float32 and is_hopper_process() and env_flag("HALO_INKLING2_FLEX_BIAS_LAYOUT", True)


def inkling2_relative_flex_mask(batch_size: int, q_length: int, kv_length: int, **kwargs) -> torch.Tensor | None:
    """The 2D padding mask the kernel reads on a full-sequence forward, as a varlen flash kernel takes it (the documents
    come off ``position_ids``); the eager mask on a KV-cache decode step, which the eager attention runs."""
    mask = flash_attention_mask if q_length == kv_length else eager_mask
    return mask(batch_size=batch_size, q_length=q_length, kv_length=kv_length, **kwargs)


def _call_inputs(
    query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, position_bias: torch.Tensor, length: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """``query``, ``key``, ``value`` and the relative logits as the calls take them: padded to ``_MIN_ROW_LENGTH``
    tokens, or contiguous."""
    padding = max(_MIN_ROW_LENGTH - length, 0)
    if padding:
        query, key, value = (torch.nn.functional.pad(t, (0, 0, 0, padding)) for t in (query, key, value))
        # Padded in the layout the relative-logits patch emits, a transposed [batch, q_len, heads, rel_extent].
        position_bias = torch.nn.functional.pad(position_bias.transpose(1, 2), (0, 0, 0, 0, 0, padding)).transpose(
            1, 2
        )
    else:
        # The compiled graph guards on strides, and the layers hand over transposed views and copies alike.
        query, key, value = query.contiguous(), key.contiguous(), value.contiguous()
    return query, key, value, position_bias


def _sink_scaled(
    out: torch.Tensor, lse: torch.Tensor, sinks: torch.Tensor, length: int, *, kernel: bool = False
) -> torch.Tensor:
    """``[B, Q, H, D]``: the calls' output and normalizer over the batch cut to ``length`` tokens, the output scaled by
    the share of the softmax mass the sink leaves it, on one launch each way where ``kernel`` says."""
    # A query with no key in reach has lse -inf, so a zero share: it attends to the sink alone, as on the eager path.
    sink_share = torch.sigmoid(lse[:, :, :length] - sinks.squeeze(-1).float())
    return (sink_scale if kernel else sink_scale_reference)(out, sink_share, length)


def _attention_by_row(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    scaling: float,
    sliding_window: int | None,
    position_bias: torch.Tensor,
    sinks: torch.Tensor,
    position_ids: torch.Tensor,
) -> torch.Tensor:
    """The attention output ``[B, Q, H, D]`` of a full-sequence forward, one call per batch row, each on a slice of
    the inputs."""
    batch, _, length, _ = query.shape
    block_masks = _block_masks(position_ids, attention_mask, sliding_window, batch, length, None)
    query, key, value, position_bias = _call_inputs(query, key, value, position_bias, length)
    records_grad = torch.is_grad_enabled() and any(t.requires_grad for t in (query, key, value, position_bias))
    if records_grad:
        # A frozen input joins as a detached leaf, so the graph never depends on which projections train.
        query, key, value, position_bias = (
            t if t.requires_grad else t.detach().requires_grad_() for t in (query, key, value, position_bias)
        )
    kernel_options = _resolve_kernel_options(query.dtype, mini=False)
    outputs, normalizers = [], []
    with torch.set_grad_enabled(records_grad), torch.autocast(query.device.type, enabled=False):
        for row, block_mask in enumerate(block_masks):
            out, aux = _compiled_flex(
                query[row : row + 1],
                key[row : row + 1],
                value[row : row + 1],
                score_mod=_relative_score_mod(position_bias[row : row + 1]),
                block_mask=block_mask,
                scale=scaling,
                enable_gqa=key.shape[1] != query.shape[1],
                return_aux=AuxRequest(lse=True),
                kernel_options=kernel_options,
            )
            outputs.append(out)
            normalizers.append(aux.lse)
    return _sink_scaled(torch.cat(outputs), torch.cat(normalizers), sinks, length)


def _attention_in_calls(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    scaling: float,
    sliding_window: int | None,
    position_bias: torch.Tensor,
    sinks: torch.Tensor,
    position_ids: torch.Tensor,
    rows_per_call: int,
) -> torch.Tensor:
    """The attention output ``[B, Q, H, D]`` of an Inkling-2-Mini full-sequence forward, its batch rows run
    ``rows_per_call`` to a call."""
    batch, _, length, _ = query.shape
    block_masks = _block_masks(position_ids, attention_mask, sliding_window, batch, length, rows_per_call)
    query, key, value, position_bias = _call_inputs(query, key, value, position_bias, length)
    records_grad = torch.is_grad_enabled() and any(t.requires_grad for t in (query, key, value, position_bias))
    if records_grad:
        # A frozen input joins as a detached leaf, so the graph never depends on which projections train. The relative
        # logits' leaf keeps their transposed layout: the compiled graph guards on the base of the view it captures.
        query, key, value = (t if t.requires_grad else t.detach().requires_grad_() for t in (query, key, value))
        if not position_bias.requires_grad:
            position_bias = position_bias.transpose(1, 2).detach().requires_grad_().transpose(1, 2)
    kernel_options = _resolve_kernel_options(query.dtype, mini=True)
    natural_bias = _uses_natural_bias_layout(query.dtype)
    if natural_bias:
        position_bias = position_bias.transpose(1, 2)
    outputs, normalizers = [], []
    with torch.set_grad_enabled(records_grad), torch.autocast(query.device.type, enabled=False):
        inputs = (query, key, value, position_bias)
        if rows_per_call >= batch:
            calls = [inputs]
        elif env_flag("HALO_INKLING2_FLEX_ROW_SPLIT", True):
            # One split per input, whose backward concatenates the calls' gradients once; a slice per call zero-fills
            # and adds a whole-batch gradient per call.
            calls = zip(*(t.split(rows_per_call) for t in inputs), strict=True)
        else:
            starts = range(0, batch, rows_per_call)
            calls = (tuple(t[start : start + rows_per_call] for t in inputs) for start in starts)
        for block_mask, (query_rows, key_rows, value_rows, bias_rows) in zip(block_masks, calls, strict=True):
            out, aux = _compiled_flex(
                query_rows,
                key_rows,
                value_rows,
                score_mod=_relative_score_mod(bias_rows, natural=natural_bias),
                block_mask=block_mask,
                scale=scaling,
                enable_gqa=key.shape[1] != query.shape[1],
                return_aux=AuxRequest(lse=True),
                kernel_options=kernel_options,
            )
            outputs.append(out)
            normalizers.append(aux.lse)
    # torch.cat copies a single tensor too.
    out, lse = (parts[0] if len(parts) == 1 else torch.cat(parts) for parts in (outputs, normalizers))
    return _sink_scaled(out, lse, sinks, length)


def _kernel_inactive_reason(
    dtype: torch.dtype, device: torch.device, heads: int, kv_heads: int, head_dim: int, extent: int
) -> str | None:
    """Why an Inkling-2-Mini call of this layout runs FlexAttention instead of Halo's relative-attention kernel, None
    where it runs the kernel: ``HALO_INKLING2_ATTENTION_KERNEL`` off, inputs the kernel does not take (CUDA, 16-bit,
    a head width its GPU test holds, a relative extent that is a multiple of 16), or a GPU other than Hopper (SM90),
    asked last, so a CPU call never reaches the driver. Measured on Hopper alone, so every other GPU keeps
    FlexAttention."""
    if not env_flag(_KERNEL_FLAG, True):
        return f"{_KERNEL_FLAG}=0"
    reason = relative_attention_unsupported(dtype, device, heads, kv_heads, head_dim, extent)
    if reason is None and not is_hopper_process():
        return "the GPU is not Hopper (SM90), the one the kernel was measured on"
    return reason


def _uses_relative_attention_kernel(
    dtype: torch.dtype, device: torch.device, heads: int, kv_heads: int, head_dim: int, extent: int
) -> bool:
    """Whether an Inkling-2-Mini call of this layout runs Halo's relative-attention kernel."""
    return _kernel_inactive_reason(dtype, device, heads, kv_heads, head_dim, extent) is None


def uses_sink_scale_kernel() -> bool:
    """Whether the relative-attention kernel's calls scale their output by the sinks on one launch each way
    (``HALO_INKLING2_SINK_SCALE_KERNEL``, on by default), read per call."""
    return env_flag(_SINK_FLAG, True)


def _attention_on_kernel(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    scaling: float,
    sliding_window: int | None,
    position_bias: torch.Tensor,
    sinks: torch.Tensor,
    position_ids: torch.Tensor,
) -> torch.Tensor:
    """The attention output ``[B, Q, H, D]`` of an Inkling-2-Mini full-sequence forward on the relative-attention
    kernel: the batch in one call where the block masks' 32-bit build allows (a call per row with
    ``HALO_INKLING2_FLEX_BATCH`` off), the relative logits read in the ``[B, Q, H, rel_extent]`` layout the
    relative-logits patch computes them in."""
    batch, _, length, _ = query.shape
    calls = _kernel_masks(position_ids, attention_mask, sliding_window, batch, length, env_flag(_ONE_CALL_FLAG, True))
    query, key, value, position_bias = _call_inputs(query, key, value, position_bias, length)
    bias = position_bias.transpose(1, 2)
    with torch.autocast(query.device.type, enabled=False):
        if len(calls) == 1:
            out, lse = relative_attention(query, key, value, bias, calls[0], scaling)
        else:
            rows = calls[0].first.shape[0]
            splits = (t.split(rows) for t in (query, key, value, bias))
            parts = [
                relative_attention(*inputs, masks, scaling)
                for masks, inputs in zip(calls, zip(*splits, strict=True), strict=True)
            ]
            out, lse = (torch.cat(tensors) for tensors in zip(*parts, strict=True))
    return _sink_scaled(out, lse, sinks, length, kernel=uses_sink_scale_kernel())


def inkling2_relative_flex_attention(
    module: torch.nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    scaling: float,
    dropout: float = 0.0,
    sliding_window: int | None = None,
    position_bias: torch.Tensor | None = None,
    sinks: torch.Tensor | None = None,
    position_ids: torch.Tensor | None = None,
    **kwargs,
) -> tuple[torch.Tensor, None]:
    """``query`` ``[B, H, Q, D]``, ``key``/``value`` ``[B, KV, Q, D]``, ``position_bias`` the compact
    ``[B, H, Q, rel_extent]`` logits, ``sinks`` ``[B, H, Q, 1]``, ``attention_mask`` the 2D padding mask or None.

    The ``score_mod`` adds the bias entry at each score's distance, none at or past ``rel_extent``, so no
    ``[q_len, kv_len]`` bias or score plane is built. The sink column, logit ``sink`` and value zero, takes the share
    ``exp(sink) / (exp(lse) + exp(sink))`` of the softmax mass, so the output is the sink-free attention scaled by
    ``sigmoid(lse - sink)``. An Inkling-2-Mini ``module`` runs its batch rows as many to a call as ``_rows_per_call``
    allows; every other caller runs one row per call.

    A KV-cache decode step (fewer queries than keys) arrives with the eager mask and the dense relative bias, and runs
    the eager attention. So does the composite's vision tower, whose config carries the same implementation name and
    whose attention passes neither a relative bias nor sinks."""
    if position_bias is None and sinks is None:
        return inkling2_modeling.eager_attention_forward(
            module, query, key, value, attention_mask, scaling, dropout=dropout, **kwargs
        )
    batch, _, length, _ = query.shape
    if key.shape[2] != length:
        return inkling2_modeling.eager_attention_forward(
            module,
            query,
            key,
            value,
            attention_mask,
            scaling,
            dropout=dropout,
            position_bias=position_bias,
            sinks=sinks,
        )
    if dropout:
        raise ValueError(f"{INKLING2_RELATIVE_FLEX} takes no attention dropout, got {dropout}.")
    if position_bias is None or sinks is None:
        raise ValueError(
            f"{INKLING2_RELATIVE_FLEX} serves Inkling 2's text attention layers, which pass both a relative bias and "
            f"sinks; this call passes one of them."
        )
    extent = position_bias.shape[-1]
    if position_bias.shape != (batch, query.shape[1], length, extent):
        raise ValueError(
            f"{INKLING2_RELATIVE_FLEX} reads the compact [batch, heads, q_len, rel_extent] relative logits, got "
            f"{tuple(position_bias.shape)}: the relative-logits patch is not active on this layer."
        )
    if position_ids is None:
        position_ids = torch.arange(length, device=query.device).unsqueeze(0)
    if attention_mask is not None and attention_mask.dim() != 2:
        raise ValueError(f"{INKLING2_RELATIVE_FLEX} takes a 2D padding mask, got shape {tuple(attention_mask.shape)}.")
    inputs = (query, key, value, attention_mask, scaling, sliding_window, position_bias, sinks, position_ids)
    if not isinstance(module, _MINI_ATTENTION_CLASSES):
        return _attention_by_row(*inputs), None
    if _uses_relative_attention_kernel(
        query.dtype, query.device, query.shape[1], key.shape[1], query.shape[-1], extent
    ):
        refusal = relative_attention_refusal(query, key, value, position_bias.transpose(1, 2))
        if refusal is None:
            return _attention_on_kernel(*inputs), None
        # FlexAttention takes what the kernel refuses (mixed dtypes, strided relative logits): the call runs there.
        message = (
            "Inkling-2-Mini runs a call on FlexAttention, whose graphs for it no load-time warm-up compiled, so its "
            "first such call compiles them; in a run of several processes, the others wait at their next collective: "
            "%s."
        )
        warn_once(logger, _warned_refusals, refusal, message, refusal)
    if env_flag(_ONE_CALL_FLAG, True):
        rows_per_call = _rows_per_call(max(length, _MIN_ROW_LENGTH), query.shape[1], query.shape[-1], extent)
    else:
        rows_per_call = 1
    return _attention_in_calls(*inputs, rows_per_call), None


def register_inkling2_relative_flex() -> str:
    if INKLING2_RELATIVE_FLEX not in ALL_ATTENTION_FUNCTIONS:
        ALL_ATTENTION_FUNCTIONS.register(INKLING2_RELATIVE_FLEX, inkling2_relative_flex_attention)
        ALL_MASK_ATTENTION_FUNCTIONS.register(INKLING2_RELATIVE_FLEX, inkling2_relative_flex_mask)
        if is_global_main_process():
            logger.info(
                f"Registered attention '{INKLING2_RELATIVE_FLEX}': Inkling 2's relative logits and sinks on compiled "
                "block-sparse FlexAttention."
            )
    return INKLING2_RELATIVE_FLEX


def _warmup_calls(model: torch.nn.Module) -> set[_WarmupCall]:
    return {
        _WarmupCall(
            module.num_heads,
            module.num_key_value_heads,
            module.head_dim,
            module.rel_extent,
            module.scaling,
            isinstance(module, _MINI_ATTENTION_CLASSES),
        )
        for module in model.modules()
        if isinstance(module, _ATTENTION_CLASSES) and module.config._attn_implementation == INKLING2_RELATIVE_FLEX
    }


def _log_flex_reasons(calls: set[_WarmupCall], dtype: torch.dtype, device: torch.device) -> None:
    """On global rank 0, one line naming why the Inkling-2-Mini calls among ``calls`` that stay on FlexAttention do."""
    reasons = {
        reason
        for call in calls
        if call.mini
        and (reason := _kernel_inactive_reason(dtype, device, call.heads, call.kv_heads, call.head_dim, call.extent))
    }
    if reasons and is_global_main_process():
        logger.info(
            "Inkling-2-Mini's attention layers run on FlexAttention, not Halo's relative-attention kernel: %s.",
            "; ".join(sorted(reasons)),
        )


def warm_inkling2_relative_flex_kernels(
    model: torch.nn.Module,
    *,
    dtype: torch.dtype,
    device: torch.device | None = None,
    calls: set[_WarmupCall] | None = None,
) -> None:
    """Compile the block-mask graphs and, per attention signature of the model (or of ``calls``, a subset of them),
    the training and forward-only graphs of a one-row call and, when an Inkling-2-Mini layer's batch rows share calls,
    of a several-row call, or the relative-attention kernel's forward and backward where those layers run it, so no
    rank compiles one mid-run. Global rank 0 logs what compiled and why Inkling-2-Mini's layers stay on FlexAttention
    where they do. Rank-local; the caller fences it."""
    calls = _warmup_calls(model) if calls is None else calls
    if not calls:
        return
    if device is None:
        device = torch.device(f"cuda:{torch.cuda.current_device()}")
    one_call = env_flag(_ONE_CALL_FLAG, True)
    on_kernel_calls = 0
    for call in sorted(calls, key=str):
        span = max(call.extent, _TILE)
        seq = 2 * span + 3  # past the relative extent (a sliding layer's window), off the tile edge; two documents
        position_ids = torch.cat([torch.arange(span), torch.arange(seq - span)]).to(device).unsqueeze(0)
        on_kernel = call.mini and _uses_relative_attention_kernel(
            dtype, device, call.heads, call.kv_heads, call.head_dim, call.extent
        )
        if on_kernel:
            on_kernel_calls += 1
            register_warmed_variant(
                variant_key(
                    dtype, position_ids.device, call.heads, call.kv_heads, call.head_dim, call.extent, call.scaling
                )
            )
        # Two rows stand for every batch of several: the graph's batch size is symbolic past one.
        batches = (1, 2) if call.mini and one_call else (1,)
        for batch, records_grad in itertools.product(batches, (True, False)):

            def zeros(*shape, records_grad=records_grad) -> torch.Tensor:
                return torch.zeros(shape, device=device, dtype=dtype, requires_grad=records_grad)

            inputs = (
                zeros(batch, call.heads, seq, call.head_dim),
                zeros(batch, call.kv_heads, seq, call.head_dim),
                zeros(batch, call.kv_heads, seq, call.head_dim),
                None,
                call.scaling,
                None,
                # Laid out as the relative-logits patch emits it: the compiled graph guards on the strides.
                zeros(batch, seq, call.heads, call.extent).transpose(1, 2),
                zeros(batch, call.heads, seq, 1),
                position_ids,
            )
            # The batch in one call, whatever rows a call of this length takes in a run: the graphs are dynamic in
            # length, the kernel's launches specialize on neither.
            if on_kernel:
                out = _attention_on_kernel(*inputs)
            elif call.mini:
                out = _attention_in_calls(*inputs, rows_per_call=batch)
            else:
                out = _attention_by_row(*inputs)
            if records_grad:
                out.sum().backward()
    if is_global_main_process():
        shapes = "one-row and several-row" if one_call and any(call.mini for call in calls) else "one-row"
        logger.info(
            f"Compiled the {INKLING2_RELATIVE_FLEX} kernels of {len(calls)} call(s) ({shapes}, training and "
            f"forward-only)"
        )
        if on_kernel_calls:
            sinks = "one launch each way" if uses_sink_scale_kernel() else f"torch's ops ({_SINK_FLAG}=0)"
            logger.info(
                f"{on_kernel_calls} of them run the relative-attention kernel, on {FORWARD_CONFIG} and "
                f"{BACKWARD_CONFIG}, and scale its output by the sinks' share on {sinks}"
            )
    _log_flex_reasons(calls, dtype, device)


def warm_single_process_relative_flex(model: torch.nn.Module) -> None:
    """In a single process with CUDA, :func:`warm_inkling2_relative_flex_kernels` of the calls that run the
    relative-attention kernel alone (Inkling-2-Mini's, on Hopper with ``HALO_INKLING2_ATTENTION_KERNEL`` on, in a
    dtype and layout it takes, with the block masks they build), at the dtype of the model's attention parameters, not
    a run's autocast dtype. Every other call compiles at its first call, as a single process does on the base; the
    loader's fenced warm-up warms every call where several processes load. Global rank 0 logs why Mini's calls that
    stay on FlexAttention do. Rank-local, no collective."""
    if get_global_world_size() > 1 or not torch.cuda.is_available():
        return
    dtype = next(
        (
            parameter.dtype
            for module in model.modules()
            if isinstance(module, _ATTENTION_CLASSES)
            for parameter in module.parameters()
            if parameter.is_floating_point()
        ),
        None,
    )
    if dtype is None:
        return
    device = torch.device("cuda", torch.cuda.current_device())
    mini_calls = {call for call in _warmup_calls(model) if call.mini}
    calls = {
        call
        for call in mini_calls
        if _uses_relative_attention_kernel(dtype, device, call.heads, call.kv_heads, call.head_dim, call.extent)
    }
    if calls:
        warm_inkling2_relative_flex_kernels(model, dtype=dtype, device=device, calls=calls)
    _log_flex_reasons(mini_calls - calls, dtype, device)
