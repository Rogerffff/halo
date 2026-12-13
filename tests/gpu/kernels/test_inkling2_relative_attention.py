#!/usr/bin/env python
"""Inkling-2-Mini's relative-attention kernel on Hopper (``--part checks``, the default): Mini's 16-bit calls run it,
one call over the batch, and with ``HALO_INKLING2_ATTENTION_KERNEL`` off FlexAttention, in a direct call and in every
attention call of the tiny Inkling-2-Mini model; on the 64 forward tiles (the wide-key-blocks switch off) with the
forward's far-block loop off its output and input gradients equal FlexAttention's in every bit over short, padded,
packed, windowed, global, frozen and several-row calls, and over a call of special values but for relative-logit
gradient entries FlexAttention holds as +0 where the kernel holds an fp32 subnormal rounded to bf16, and so do the tiny
model's logits and gradients; with the loop on, on either forward tiles, calls without far blocks keep the bits of the
loop off and calls with them, up to 16,384 tokens, move only their far rows and within rounding, its count read off
the masks past 128 listed blocks too; on the wide tiles, the default, with the loop on and off, the calls' errors
against fp64 and the tiny model's against its fp32 eager run stay within a ratio of FlexAttention's, and the sink
scaling's launches change no bit of the tiny model; the relative-logit gradient is zero wherever no score reaches it; a
batch in one call gives each row alone, and a repeat the same bits; the sink scaling on its two launches is torch's
chain's in every bit and stride; after the load-time warm-up no call compiles or warns, nor do the training steps of
the tiny Mini model in the 1-GPU LoRA recipe's form, warmed as a load warms it. ``--part timing``: on Mini's call
shapes, a layer call no slower than on FlexAttention and peaking no higher than there or on the 64 tiles, its forward on
the wide tiles no slower than on the 64 tiles, each stage's time on both forward tiles beside FlexAttention's, a
sliding layer's call on one binary with the far-block loop on and off and a global one's time with it and without on
the default tiles, the kernels of a profiled layer call on each path, and the sink scaling's time on its launches and on
torch's ops."""

import argparse
import collections
import contextlib
import copy
import functools
import itertools
import os
import statistics
import sys
from typing import NamedTuple
from unittest import mock

import torch
import triton
import triton.language as tl
from peft import LoraConfig, get_peft_model
from torch._dynamo.utils import counters as dynamo_counters
from torch.nn.attention.flex_attention import AuxRequest
from trl.trainer.utils import entropy_from_logits

from halo.hardware import is_hopper_gpu
from halo.kernels import inkling2_relative_attention as kernel
from halo.models.attention import inkling2_relative_flex as attention
from halo.models.attention.inkling2_relative_flex import (
    INKLING2_RELATIVE_FLEX,
    inkling2_relative_flex_attention,
    register_inkling2_relative_flex,
    warm_inkling2_relative_flex_kernels,
)
from halo.models.families.inkling2 import apply_inkling2_patches
from halo.models.families.inkling2_recompute_graphs import find_recompute_graphs
from halo.models.gradient_checkpointing import enable_scoped_gradient_checkpointing
from halo.models.kernel_warmups import warm_registered_kernels
from tests.common.harness import gpu_test_main, record_check
from tests.common.inkling2 import excite_messages
from tests.common.rank_log import log
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

DEV = "cuda"
KERNEL = "HALO_INKLING2_ATTENTION_KERNEL"
SINK = "HALO_INKLING2_SINK_SCALE_KERNEL"
WIDE = "HALO_INKLING2_ATTENTION_WIDE_KEY_BLOCKS"
FAR_BLOCKS = "HALO_INKLING2_ATTENTION_FAR_BLOCKS"
# Query and KV heads, head width and relative extent of Inkling-2-Mini's attention, and of the tiny Mini model's.
MINI = (24, 8, 128, 1024)
TINY = (4, 2, 32, 16)
WINDOW = 1024
MINI_FAMILY = "inkling2_loop_text"
# The kernel's error against fp64 over FlexAttention's own, on the output and on every input gradient: in root mean
# square, which rounding noise moves little, and in the largest element, which a wrong tile moves far past rounding;
# with the floors under which both are the dtype's rounding.
RMS_RATIO = 1.25
MAX_RATIO = 2.0
RMS_FLOOR = {torch.bfloat16: 1e-3, torch.float16: 1.5e-4}
MAX_FLOOR = {torch.bfloat16: 4e-3, torch.float16: 5e-4}
# The kernel's layer call, forward and backward, on Mini's call shapes, over FlexAttention's.
TIME_RATIO = 1.10
# The kernel's forward on the wide tiles over its forward on the 64 tiles, on the same call shapes: no slower.
WIDE_FORWARD_RATIO = 1.0
# The far-block loop's bar, on the default forward tiles: the forward of one global row of 16,384 tokens at least this
# many milliseconds faster with it, and a global call holding no far block at most this many milliseconds slower with it
# per 1,024 tokens of the call (rows times length over 1,024), each the median over rounds that alternate the two. A
# sliding layer's calls take the same binary either way.
FAR_FORWARD_SAVING_MS = 4.0
# An absolute budget, not a ratio: a call holding no far block is short (0.15 ms at 1 x 1,024), so the loop's fixed cost
# per program is percents of the call and nothing of the step. A Mini step runs 16 global forwards; 0.1 ms each is 0.5%
# of the shortest step measured (about 310 ms at 1 x 1,024).
FAR_SHORT_MS_PER_1024_TOKENS = 0.1
FAR_TIMING_ROUNDS = 6
# How far the far-block loop may move a call holding far blocks. Its scores, maxima and accumulators are the bits of the
# forward without it on the same tiles; only each far tile's row sum adds in another order, which moves the normalizer
# by a few fp32 units: in fp32 emulation of the 64 tiles at 4,096 and 16,384 tokens, by at most 3.4e-7 of itself and lse
# by at most 1.9e-6. The output, the accumulator over the normalizer, so moves by at most one bf16 unit, two after the
# sink scaling. Through lse and the output the backward's p and ds round apart in a few elements: with the normalizer
# moved by ten times that bound, the emulated gradients moved by at most 3.3e-4 of their root mean square and 2.3e-3 of
# their largest element. The reviewer's wrong far loops (a block too near, the last far tile dropped) move lse by about
# 0.1 in the same emulation.
FAR_OUTPUT_UNITS = 2.0
FAR_LSE_GAP = 1e-4
FAR_GRADIENT_RMS = 1e-3
FAR_GRADIENT_GAP = 1e-2
# Timed launches: untimed ones first, past compilation and the allocator's first requests, then the median of these.
WARMUP_LAUNCHES = 3
TIMED_LAUNCHES = 10
# Kernels listed per profiled layer call, by GPU time.
PROFILED_KERNELS = 12
# FlexAttention's options for the kernel's own launches on the 64 forward tiles, the reference its bits are held to:
# the forward's queries, warps and stages and the backward's tiles, the key block and the backward's warps and stages
# left to FlexAttention, which picks the kernel's.
KERNEL_TILES = {
    "BLOCK_M1": kernel.BACKWARD_CONFIG.block_m1,
    "BLOCK_N1": kernel.BACKWARD_CONFIG.block_n1,
    "BLOCK_M2": kernel.BACKWARD_CONFIG.block_m2,
    "BLOCK_N2": kernel.BACKWARD_CONFIG.block_n2,
    "fwd_BLOCK_M": kernel.FORWARD_CONFIG.block_m,
    "fwd_num_warps": kernel.FORWARD_CONFIG.warps,
    "fwd_num_stages": kernel.FORWARD_CONFIG.stages,
}


class _Case(NamedTuple):
    """One attention call: ``padding`` is ``left``, ``right`` or ``row``; ``documents`` packs one ``[1, length]`` row
    of positions every batch row shares; ``frozen`` names the inputs among ``qkvb`` that need no gradient; ``special``
    places :func:`_place_specials`'s values in the inputs."""

    heads: tuple[int, int, int, int]
    batch: int
    length: int
    window: int | None = WINDOW
    dtype: torch.dtype = torch.bfloat16
    padding: str | None = None
    documents: tuple[int, ...] | None = None
    frozen: str = ""
    special: bool = False

    def label(self) -> str:
        extras = [f"{name}={value}" for name, value in self._asdict().items() if name not in ("batch", "length")]
        return " ".join([f"{self.batch}x{self.length}", *extras])


# Rows short of a tile, at and past its edge, at and past the extent, one row and several, padded, packed, frozen, and
# special values.
_CASES = (
    _Case(MINI, 1, 1, None),
    _Case(MINI, 3, 63),
    _Case(MINI, 2, 129, None),
    _Case(MINI, 5, 1000),
    _Case(MINI, 1, 1024, None),
    _Case(MINI, 3, 1025),
    _Case(MINI, 1, 2051, None),
    _Case(MINI, 1, 4096),
    _Case(MINI, 1, 4096, None),
    _Case(MINI, 16, 1024),
    _Case(MINI, 3, 1500, None, padding="left"),
    _Case(MINI, 5, 1000, padding="right"),
    _Case(MINI, 2, 300, padding="row"),
    _Case(MINI, 2, 1500, None, documents=(500, 1, 999)),
    _Case(MINI, 3, 1024, None, frozen="b"),
    _Case(MINI, 3, 1024, frozen="qkv"),
    _Case(MINI, 4, 1024, dtype=torch.float16),
    _Case(TINY, 3, 300, 16, documents=(100, 1, 199)),
    _Case(TINY, 2, 48, None, padding="left"),
    _Case(MINI, 1, 4096, None, special=True),
    _Case(MINI, 2, 3000, None, documents=(1300, 1, 1699)),
)
# Calls whose rows hold full key blocks wholly past the extent, which the forward's far-block loop steps without the
# relative logits: global rows of 4,096, 8,192 and 16,384 tokens, two rows of 8,192, packed documents each long enough
# to hold such blocks, a left-padded batch, fp16, the special values, and the tiny model's head width.
_FAR_CASES = (
    _Case(MINI, 1, 4096, None),
    _Case(MINI, 1, 8192, None),
    _Case(MINI, 2, 8192, None),
    _Case(MINI, 1, 16384, None),
    _Case(MINI, 2, 3000, None, documents=(1300, 1, 1699)),
    _Case(MINI, 2, 3000, None, padding="left"),
    _Case(MINI, 1, 4096, None, dtype=torch.float16),
    _Case(MINI, 1, 4096, None, special=True),
    _Case(TINY, 2, 700, None),
)
# Calls whose far-block counts the count check takes: global rows of 16,384, 20,000 and 33,000 tokens (the last two list
# more than one read of 128 blocks, and no attention call here runs them), packed, padded, sliding, the tiny model.
_COUNT_CASES = (
    _Case(MINI, 1, 16384, None),
    _Case(MINI, 1, 20000, None),
    _Case(MINI, 1, 33000, None),
    _Case(MINI, 2, 3000, None, documents=(1300, 1, 1699)),
    _Case(MINI, 2, 3000, None, padding="left"),
    _Case(MINI, 1, 16384),
    _Case(TINY, 2, 700, None),
)
# Job 33's six shapes: Mini's calls at 1,024 tokens (one row and five; sliding and global alike), and one row of 4,096
# and of 16,384 on a sliding and on a global layer.
_TIMED_CASES = (
    _Case(MINI, 1, 1024),
    _Case(MINI, 5, 1024),
    _Case(MINI, 1, 4096),
    _Case(MINI, 1, 4096, None),
    _Case(MINI, 1, 16384),
    _Case(MINI, 1, 16384, None),
)
# Layer calls profiled whole: a several-row call and a long one.
_PROFILED_CASES = (_Case(MINI, 5, 1024), _Case(MINI, 1, 16384))
# The entry points a Mini attention call goes through, by the path each counts.
_COUNTED_PATHS = {
    "_attention_on_kernel": "kernel_layer",
    "relative_attention": "kernel_call",
    "_attention_by_row": "flex_layer",
    "_compiled_flex": "flex_call",
}
# The sink scaling's calls, (rows, padded length, length): long, several rows past the tile edge, padded past one
# tile, one token.
_SINK_SHAPES = ((1, 1024, 1024), (5, 1025, 1025), (2, 129, 37), (1, 129, 1))
# Batches and lengths a run may send after the warm-up: off and on the tile edge, past the extent, one row and many.
_WARMED_SHAPES = ((1, 1), (3, 63), (2, 129), (5, 1000), (16, 1024), (3, 1025), (2, 1500), (1, 3000), (1, 8192))
# The tiny Mini model of the training-step check and of its unwarmed control: head counts no other check runs, so
# every binary of theirs is their own.
_STEP_SHAPES = {
    "warmed": {"heads": 6, "kv_heads": 3, "window": 32, "extent": 64},
    "control": {"heads": 8, "kv_heads": 2, "window": 64, "extent": 128},
}
# The tiny Mini model's row lengths: 48 tokens pad to the shortest call, its padding tokens reaching themselves alone;
# 200 run past two 64-key blocks, where the wide tiles fold the softmax at other points than the 64 tiles.
TINY_LENGTHS = (48, 200)
# The 1-GPU LoRA recipe's targets, on the tiny Mini model's text tower.
LORA_TARGETS = r".*layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|relative_position_bias|o_proj)\.linear"
# Step 1 runs both graph tiers eager, step 2 captures them and step 3 replays them.
TRAINING_STEPS = 3
# A multiple of 16, as the recipes' rows are: the warm-up's rows are odd, so a kernel that specialized on the length
# would select another binary here.
STEP_LENGTH = 256
TRL_ENTROPY_KERNEL = "trl.kernels.logprob_entropy._forward_kernel"
# The Triton kernels step 1 may compile or load past the load-time warm-ups, each loaded in the 1-GPU recipe's step 1
# as well: TRL's entropy kernel, which the SFT metrics run, and Halo's MoE routing and permutation kernels, which the
# expert layer warms at its first call (_warm_expert_kernels), inside step 1.
STEP_ONE_KERNELS = frozenset(
    {
        TRL_ENTROPY_KERNEL,
        "halo.kernels.moe_route_sort._histogram_kernel",
        "halo.kernels.moe_route_sort._scan_kernel",
        "halo.kernels.moe_route_sort._place_kernel",
        "halo.kernels.moe_permute._gather_reduce_kernel",
        "halo.kernels.moe_permute._weighted_unpermute_bwd_kernel",
    }
)
_WARMED_KERNELS = (
    kernel._forward_kernel,
    kernel._delta_kernel,
    kernel._backward_kernel,
    kernel._sink_scale_kernel,
    kernel._sink_scale_backward_kernel,
)


@contextlib.contextmanager
def flag(name: str, value: str):
    previous = os.environ.get(name)
    os.environ[name] = value
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop(name)
        else:
            os.environ[name] = previous


@functools.cache
def _mini_module():
    """A module of Inkling-2-Mini's attention class, the ``module`` of a call: only its class is read."""
    cls = attention._MINI_ATTENTION_CLASSES[0]
    return cls.__new__(cls)


def _bits(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.contiguous().view({2: torch.int16, 4: torch.int32, 8: torch.int64}[tensor.element_size()])


def _place_specials(leaves: dict[str, torch.Tensor], dtype: torch.dtype) -> None:
    """In place, values at the edges of the scores' range: query rows of zeros of each sign, whose every score is its
    relative logit alone, a signed zero past the extent; keys 64 times larger, whose scores lead their rows and leave
    the others' probabilities near fp32's smallest normal; zeros, subnormals and the smallest normal among the queries',
    keys' and values' entries; and the relative logits' last distance, the entry a score at or past the extent clamps
    its read to, raised far above the rest."""
    finfo = torch.finfo(dtype)
    subnormal = finfo.smallest_normal * finfo.eps
    with torch.no_grad():
        leaves["query"][:, 0::97] = 0.0
        leaves["query"][:, 1::97] = -0.0
        leaves["key"][:, 2::89] *= 64
        leaves["key"][:, 3::89] = -0.0
        for name in ("query", "key", "value"):
            leaves[name][:, 5::83, :, 0] = subnormal
            leaves[name][:, 6::83, :, 1] = -subnormal
            leaves[name][:, 7::83, :, 2] = finfo.smallest_normal
            leaves[name][:, 8::83, :, 3] = -0.0
        leaves["relative"][..., -1] = 30.0


def _leaves(case: _Case, seed: int) -> dict[str, torch.Tensor]:
    """The call's inputs as the attention layers hand them over: ``[batch, length, heads, width]`` leaves."""
    heads, kv_heads, head_dim, extent = case.heads
    generator = torch.Generator(device=DEV).manual_seed(seed)

    def leaf(*shape: int) -> torch.Tensor:
        return torch.randn(*shape, device=DEV, generator=generator).to(case.dtype).requires_grad_(True)

    leaves = {
        "query": leaf(case.batch, case.length, heads, head_dim),
        "key": leaf(case.batch, case.length, kv_heads, head_dim),
        "value": leaf(case.batch, case.length, kv_heads, head_dim),
        "relative": leaf(case.batch, case.length, heads, extent),
        "sinks": leaf(case.batch, case.length, heads),
    }
    if case.special:
        _place_specials(leaves, case.dtype)
    for letter, name in zip("qkvb", ("query", "key", "value", "relative"), strict=True):
        if letter in case.frozen:
            leaves[name].requires_grad_(False)
    return leaves


def _weights(case: _Case, seed: int) -> torch.Tensor:
    generator = torch.Generator(device=DEV).manual_seed(seed + 1)
    return torch.randn(case.batch, case.length, case.heads[0], case.heads[2], device=DEV, generator=generator)


def _bounds(case: _Case) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """The 2D padding mask and the packed position ids of ``case``."""
    attention_mask = None
    if case.padding is not None:
        attention_mask = torch.ones(case.batch, case.length, dtype=torch.long, device=DEV)
        cut = max(1, case.length // 3)
        if case.padding == "left":
            attention_mask[-1, :cut] = 0
        elif case.padding == "right":
            attention_mask[0, -cut:] = 0
        else:
            attention_mask[-1] = 0
    position_ids = None
    if case.documents is not None:
        position_ids = torch.cat([torch.arange(n, device=DEV) for n in case.documents]).unsqueeze(0)
    return attention_mask, position_ids


def _call(case: _Case, leaves: dict[str, torch.Tensor]) -> torch.Tensor:
    attention_mask, position_ids = _bounds(case)
    out, _ = inkling2_relative_flex_attention(
        _mini_module(),
        leaves["query"].transpose(1, 2),
        leaves["key"].transpose(1, 2),
        leaves["value"].transpose(1, 2),
        attention_mask,
        case.heads[2] ** -0.5,
        sliding_window=case.window,
        position_bias=leaves["relative"].transpose(1, 2),
        sinks=leaves["sinks"].transpose(1, 2).unsqueeze(-1),
        position_ids=position_ids,
    )
    return out


def _run(case: _Case, on_kernel: bool, seed: int = 0) -> dict[str, torch.Tensor]:
    """The output and the input gradients of one layer call, on the kernel or on FlexAttention."""
    leaves = _leaves(case, seed)
    with flag(KERNEL, "1" if on_kernel else "0"):
        out = _call(case, leaves)
    (out.float() * _weights(case, seed)).sum().backward()
    return {"output": out.detach(), **{name: t.grad for name, t in leaves.items() if t.grad is not None}}


def _reference(case: _Case, seed: int = 0) -> dict[str, torch.Tensor]:
    """The same call in fp64: dense scores with the relative logit at each distance under the extent, Inkling 2's mask
    (causal, from each query's document start or window edge, onto keys not padding), and a sink column of value 0."""
    leaves = {name: t.detach().double().requires_grad_(t.requires_grad) for name, t in _leaves(case, seed).items()}
    attention_mask, position_ids = _bounds(case)
    heads, kv_heads, head_dim, extent = case.heads
    query, key, value = (leaves[name].transpose(1, 2) for name in ("query", "key", "value"))
    key, value = (t.repeat_interleave(heads // kv_heads, dim=1) for t in (key, value))
    positions = torch.arange(case.length, device=DEV)
    distance = positions[:, None] - positions[None, :]
    relative = leaves["relative"].transpose(1, 2)
    gathered = relative.gather(-1, distance.clamp(0, extent - 1).expand(case.batch, heads, -1, -1))
    scores = (query @ key.transpose(-1, -2)) * head_dim**-0.5 + torch.where(distance < extent, gathered, 0.0)
    ids = positions[None] if position_ids is None else position_ids
    first = torch.where(ids == 0, positions, 0).cummax(-1).values.expand(case.batch, -1)
    if case.window is not None:
        first = torch.maximum(first, positions - (case.window - 1))
    valid = torch.ones(case.batch, case.length, dtype=torch.bool, device=DEV)
    if attention_mask is not None:
        valid = attention_mask.bool()
    allowed = (distance >= 0)[None] & (positions[None, None, :] >= first[:, :, None]) & valid[:, None, :]
    scores = scores.masked_fill(~allowed[:, None], float("-inf"))
    combined = torch.cat([scores, leaves["sinks"].transpose(1, 2).unsqueeze(-1)], dim=-1)
    out = (torch.softmax(combined, dim=-1)[..., :-1] @ value).transpose(1, 2)
    (out * _weights(case, seed).double()).sum().backward()
    return {"output": out.detach(), **{name: t.grad for name, t in leaves.items() if t.grad is not None}}


def _natural_score_mod(bias: torch.Tensor):
    """Adds the ``[rows, q_len, heads, rel_extent]`` logits' entry at each score's distance, none at or past
    ``rel_extent``: the layout the kernel reads them in."""
    extent = bias.shape[-1]

    def score_mod(score, b, h, q_idx, kv_idx):
        distance = q_idx - kv_idx
        relative = bias[b, q_idx, h, torch.clamp(distance, 0, extent - 1)]
        return torch.where(distance < extent, score + relative, score)

    return score_mod


def _flex_on_kernel_tiles(query, key, value, bias, calls, scale: float) -> tuple[torch.Tensor, torch.Tensor]:
    """``(out, lse)`` over the batch: FlexAttention over the kernel's calls ``calls`` (their block masks and rows) on
    ``KERNEL_TILES``, reading the relative logits ``bias`` in their ``[batch, length, heads, rel_extent]`` layout."""
    rows = calls[0].first.shape[0]
    outputs, normalizers = [], []
    pieces = zip(*(t.split(rows) for t in (query, key, value, bias)), strict=True)
    for masks, (query_rows, key_rows, value_rows, bias_rows) in zip(calls, pieces, strict=True):
        out, aux = attention._compiled_flex(
            query_rows, key_rows, value_rows, score_mod=_natural_score_mod(bias_rows), block_mask=masks.block_mask,
            scale=scale, enable_gqa=key.shape[1] != query.shape[1], return_aux=AuxRequest(lse=True),
            kernel_options=KERNEL_TILES,
        )  # fmt: skip
        outputs.append(out)
        normalizers.append(aux.lse)
    out, lse = (parts[0] if len(parts) == 1 else torch.cat(parts) for parts in (outputs, normalizers))
    return out, lse


def _flex_reference(case: _Case, seed: int = 0) -> dict[str, torch.Tensor]:
    """The output and the input gradients of the layer call ``_run`` makes, on FlexAttention as the kernel launches:
    over the kernel's calls and block masks, on its 64 tiles, the relative logits read in its layout, every input a leaf
    that records a gradient, as the kernel's calls take them, and the sinks scaled on torch's ops."""
    leaves = _leaves(case, seed)
    attention_mask, position_ids = _bounds(case)
    if position_ids is None:
        position_ids = torch.arange(case.length, device=DEV).unsqueeze(0)
    calls = attention._kernel_masks(position_ids, attention_mask, case.window, case.batch, case.length, True)
    query, key, value, relative = attention._call_inputs(
        *(leaves[name].transpose(1, 2) for name in ("query", "key", "value", "relative")), case.length
    )
    # A frozen input joins as a detached leaf; the relative logits' keeps their layout.
    query, key, value = (t if t.requires_grad else t.detach().requires_grad_() for t in (query, key, value))
    if not relative.requires_grad:
        relative = relative.transpose(1, 2).detach().requires_grad_().transpose(1, 2)
    with torch.autocast(DEV, enabled=False):
        out, lse = _flex_on_kernel_tiles(query, key, value, relative.transpose(1, 2), calls, case.heads[2] ** -0.5)
    out = attention._sink_scaled(out, lse, leaves["sinks"].transpose(1, 2).unsqueeze(-1), case.length)
    (out.float() * _weights(case, seed)).sum().backward()
    return {"output": out.detach(), **{name: t.grad for name, t in leaves.items() if t.grad is not None}}


def _gap(got: torch.Tensor, reference: torch.Tensor) -> float:
    """The largest difference, as a share of the reference's largest magnitude."""
    return ((got.double() - reference.double()).abs().max() / reference.double().abs().max().clamp(min=1e-12)).item()


def _ulp_distance(got: torch.Tensor, reference: torch.Tensor) -> tuple[float, float]:
    """``(units, share)``: the largest difference in units in the last place of ``reference``'s dtype, each taken at
    the larger of the element's magnitude and 1/256 of the tensor's root mean square (so an element rounding to near
    zero after cancellation counts at the tensor's scale), and the share of elements that differ."""
    mantissa = {torch.bfloat16: 7, torch.float16: 10}[reference.dtype]
    got, reference = got.float(), reference.float()
    scale = torch.maximum(reference.abs(), reference.pow(2).mean().sqrt() / 256).clamp(min=1e-30)
    unit = torch.exp2(torch.floor(torch.log2(scale)) - mantissa)
    return ((got - reference).abs() / unit).max().item(), (got != reference).float().mean().item()


def _rms_error(got: torch.Tensor, reference: torch.Tensor) -> float:
    """The root-mean-square difference, as a share of the reference's root mean square."""
    difference = (got.double() - reference.double()).pow(2).mean().sqrt()
    return (difference / reference.double().pow(2).mean().sqrt().clamp(min=1e-12)).item()


def _direct(
    case: _Case,
    seed: int,
    rows: slice | None = None,
    far_loop: bool = True,
    forward_config: kernel.ForwardConfig | None = None,
) -> dict[str, torch.Tensor]:
    """The kernel called directly on ``rows`` of ``case``, ``[batch, length]`` bounds of its own, on the forward tiles
    ``forward_config`` (by default those a layer's call takes), its forward's far-block loop as ``far_loop`` says:
    output, normalizer and input gradients. A row short of ``_MIN_ROW_LENGTH`` is padded to it, as a layer call pads
    it, and its output and normalizer cut back."""
    rows = slice(None) if rows is None else rows
    leaves = {
        name: t[rows].detach().clone().requires_grad_(t.requires_grad) for name, t in _leaves(case, seed).items()
    }
    attention_mask, position_ids = _bounds(case)
    attention_mask = None if attention_mask is None else attention_mask[rows]
    if position_ids is None:
        position_ids = torch.arange(case.length, device=DEV).unsqueeze(0)
    batch = leaves["query"].shape[0]
    (masks,) = attention._kernel_masks(position_ids, attention_mask, case.window, batch, case.length, True)
    query, key, value, bias = attention._call_inputs(
        *(leaves[name].transpose(1, 2) for name in ("query", "key", "value", "relative")), case.length
    )
    scale = case.heads[2] ** -0.5
    tiles = attention._resolve_forward_config() if forward_config is None else forward_config
    out, lse = kernel.relative_attention(
        query, key, value, bias.transpose(1, 2), masks, scale, forward_config=tiles, far_loop=far_loop
    )
    out, lse = out[:, :, : case.length], lse[:, :, : case.length]
    weights = _weights(case, seed)[rows].transpose(1, 2)
    ((out.float() * weights).sum() + torch.where(torch.isfinite(lse), lse, 0.0).sum()).backward()
    grads = {name: t.grad for name, t in leaves.items() if t.grad is not None}
    return {"output": out.detach(), "lse": lse.detach(), **grads}


def check_mini_calls_take_the_kernel_by_the_flag(metrics: dict) -> None:
    """Mini's bf16 calls run the kernel, one call over the batch, and no FlexAttention; with the flag off the
    reverse."""
    case = _Case(MINI, 5, 1000)
    kernel_calls, flex_calls = [], []
    relative, compiled = attention.relative_attention, attention._compiled_flex

    def counted_kernel(query, *args, **kwargs):
        kernel_calls.append(query.shape[0])
        return relative(query, *args, **kwargs)

    def counted_flex(query, *args, **kwargs):
        flex_calls.append(query.shape[0])
        return compiled(query, *args, **kwargs)

    with (
        mock.patch.object(attention, "relative_attention", counted_kernel),
        mock.patch.object(attention, "_compiled_flex", counted_flex),
    ):
        _run(case, on_kernel=True)
        on = (list(kernel_calls), list(flex_calls))
        kernel_calls.clear()
        flex_calls.clear()
        _run(case, on_kernel=False)
        off = (list(kernel_calls), list(flex_calls))
    log(f"  kernel / FlexAttention calls (rows each): on {on}, off {off}")
    metrics["kernel_call_rows"] = sum(on[0])
    assert on == ([case.batch], []), f"with the flag on, kernel and FlexAttention calls were {on}"
    assert not off[0] and off[1], f"with the flag off, kernel and FlexAttention calls were {off}"


@contextlib.contextmanager
def _counted_paths():
    """Within, each call through the entry points of :data:`_COUNTED_PATHS`, counted by the path it counts as."""
    counts = collections.Counter()

    def counted(fn, path):
        def run(*args, **kwargs):
            counts[path] += 1
            return fn(*args, **kwargs)

        return run

    with contextlib.ExitStack() as stack:
        for name, path in _COUNTED_PATHS.items():
            stack.enter_context(mock.patch.object(attention, name, counted(getattr(attention, name), path)))
        yield counts


def _past_rounding(case: _Case, name: str, got: torch.Tensor, flex: torch.Tensor, expected: torch.Tensor) -> tuple:
    """``(rms ratio, largest ratio, failure)``: ``got``'s error from the fp64 ``expected`` over FlexAttention's, and a
    failure line where it passes ``RMS_RATIO`` or ``MAX_RATIO`` of FlexAttention's and the dtype's floors, else None."""
    rms, largest = _rms_error(got, expected), _gap(got, expected)
    flex_rms, flex_largest = _rms_error(flex, expected), _gap(flex, expected)
    failure = None
    if rms > max(RMS_RATIO * flex_rms, RMS_FLOOR[case.dtype]) or largest > max(
        MAX_RATIO * flex_largest, MAX_FLOOR[case.dtype]
    ):
        failure = (
            f"{case.label()} {name}: past rounding, kernel rms {rms:.2e} max {largest:.2e}, FlexAttention rms "
            f"{flex_rms:.2e} max {flex_largest:.2e}"
        )
    return rms / max(flex_rms, 1e-12), largest / max(flex_largest, 1e-12), failure


def _flushed_by_flex(got: torch.Tensor, flex: torch.Tensor) -> torch.Tensor:
    """Where ``got`` is nonzero in its bits with a magnitude at most its dtype's smallest normal, as an fp32 subnormal
    rounds to the input dtype (a subnormal, the smallest normal or -0), and FlexAttention's ``flex`` is +0."""
    tiny = got.float().abs() <= torch.finfo(got.dtype).smallest_normal
    return tiny & (_bits(flex) == 0) & (_bits(got) != 0)


def check_kernel_matches_flex_bit_for_bit(metrics: dict) -> None:
    """On the 64 forward tiles (the wide-key-blocks switch off) with the forward's far-block loop off, each case runs
    the kernel (a premise counted at the entry points), and its output and input gradients on it equal FlexAttention's
    in every bit, zero signs included, FlexAttention run on the kernel's tiles over its calls and reading the relative
    logits in its layout (``_flex_reference``):
    the same template on the same tiles, warps, stages and argument specialization runs the same floating-point
    operations in the same order, the backward's ``delta`` reduction included. On the special values, whose fp32 score
    gradients reach the subnormal range, a relative-logit gradient entry may be FlexAttention's +0 where the kernel
    stores that score gradient rounded to bf16 (:func:`_flushed_by_flex`); those entries are counted and logged, and
    every other differing bit there, and any on another case, fails. Where a bit differs, the error against fp64 tells
    rounding from a wrong tile: within ``RMS_RATIO`` of FlexAttention's root-mean-square error and ``MAX_RATIO`` of
    its largest, or under the dtype's floors, is rounding; past them is a fault, reported apart. The control: fp32
    subnormals rounded to bf16 as the kernel's store rounds them read as flushed against +0, twice the smallest normal
    and one do not."""
    smallest = torch.finfo(torch.float32).smallest_normal
    subnormals = [smallest / 2, smallest * (1 - 2**-23), -smallest * (1 - 2**-23), -smallest / 2**14, smallest / 2**14]
    probe = torch.tensor([*subnormals, 2 * smallest, 1.0], device=DEV).to(torch.bfloat16)
    control = _flushed_by_flex(probe, torch.zeros_like(probe)).tolist()
    # A subnormal, the smallest normal of each sign (rounded up), -0, +0 (no difference), then two normal values.
    assert control == [True, True, True, True, False, False, False], f"control: the flushed entries read {control}"
    failures, worst = [], {"rms": 0.0, "max": 0.0, "gap": 0.0}
    units: dict[str, float] = {}
    shares: dict[str, float] = {}
    flushed: dict[str, int] = {}
    for index, case in enumerate(_CASES):
        reference = _reference(case, seed=index)
        with _counted_paths() as paths, flag(WIDE, "0"), flag(FAR_BLOCKS, "0"):
            on = _run(case, True, seed=index)
        if not paths["kernel_call"] or paths["flex_call"]:
            failures.append(f"{case.label()}: premise, the kernel's run took the paths {dict(paths)}")
        off = _flex_reference(case, seed=index)
        for name in reference:
            distance, share = _ulp_distance(on[name], off[name])
            units[name], shares[name] = max(units.get(name, 0.0), distance), max(shares.get(name, 0.0), share)
            differ = _bits(on[name]) != _bits(off[name])
            if name == "relative" and case.special:
                entries = _flushed_by_flex(on[name], off[name])
                flushed[case.label()] = int(entries.sum())
                differ &= ~entries
            if differ.any():
                failures.append(
                    f"{case.label()} {name}: {share:.2e} of the elements differ from FlexAttention's, up to "
                    f"{distance:.1f} units in the last place"
                )
        for name, expected in reference.items():
            rms_ratio, largest_ratio, failure = _past_rounding(case, name, on[name], off[name], expected)
            worst["rms"], worst["max"] = max(worst["rms"], rms_ratio), max(worst["max"], largest_ratio)
            worst["gap"] = max(worst["gap"], _gap(on[name], off[name]))
            if failure is not None:
                failures.append(failure)
        torch.cuda.empty_cache()
    metrics["kernel_over_flex_rms_error"] = worst["rms"]
    metrics["kernel_over_flex_max_error"] = worst["max"]
    metrics["kernel_flex_gap"] = worst["gap"]
    metrics["kernel_flex_relative_flushed"] = sum(flushed.values())
    for name in units:
        metrics[f"kernel_flex_units_{name}"] = units[name]
        metrics[f"kernel_flex_differing_share_{name}"] = shares[name]
    log(f"  units in the last place from FlexAttention, the largest per tensor: {units}; differing shares: {shares}")
    log(f"  relative-logit gradient entries FlexAttention holds as +0, the kernel as a rounded subnormal: {flushed}")
    log(
        f"  {len(_CASES)} cases: worst kernel/FlexAttention error ratio rms {worst['rms']:.3f} max {worst['max']:.3f}, "
        f"largest gap {worst['gap']:.2e}"
    )
    for failure in failures:
        log(f"    {failure}")
    assert not failures, f"{len(failures)} failure(s), the first: {failures[0]}"


def check_wide_key_blocks_within_flex_error(metrics: dict) -> None:
    """On the wide forward tiles, with the forward's far-block loop on (the default) and off, each case runs the
    kernel, and its output and input gradients sit within ``RMS_RATIO`` of the root-mean-square error against fp64 of
    FlexAttention on the 64 tiles (``_flex_reference``, whose bits the kernel gives with both switches off) and within
    ``MAX_RATIO`` of its largest, or under the dtype's floors. How far they move from that reference's bits goes to
    ``metrics``, per tensor over both settings of the loop: the largest distance in units in the last place and the
    largest share of elements that differ."""
    failures, worst = [], {"rms": 0.0, "max": 0.0}
    moved: dict[str, tuple[float, float]] = {}
    for index, case in enumerate(_CASES):
        reference = _reference(case, seed=index)
        flex = _flex_reference(case, seed=index)
        for far, loop in (("1", "far loop on"), ("0", "far loop off")):
            with _counted_paths() as paths, flag(WIDE, "1"), flag(FAR_BLOCKS, far):
                wide = _run(case, True, seed=index)
            if not paths["kernel_call"] or paths["flex_call"]:
                failures.append(f"{case.label()}, {loop}: premise, the wide run took the paths {dict(paths)}")
            for name, expected in reference.items():
                distance, share = _ulp_distance(wide[name], flex[name])
                seen = moved.get(name, (0.0, 0.0))
                moved[name] = (max(seen[0], distance), max(seen[1], share))
                rms_ratio, largest_ratio, failure = _past_rounding(case, name, wide[name], flex[name], expected)
                worst["rms"], worst["max"] = max(worst["rms"], rms_ratio), max(worst["max"], largest_ratio)
                if failure is not None:
                    failures.append(f"wide tiles, {loop}: {failure}")
        torch.cuda.empty_cache()
    metrics["wide_over_flex_rms_error"], metrics["wide_over_flex_max_error"] = worst["rms"], worst["max"]
    for name, (distance, share) in moved.items():
        metrics[f"wide_from_flex_units_{name}"] = distance
        metrics[f"wide_from_flex_differing_share_{name}"] = share
    log(f"  wide tiles: worst error ratio rms {worst['rms']:.3f} max {worst['max']:.3f}; from FlexAttention {moved}")
    for failure in failures:
        log(f"    {failure}")
    assert not failures, f"{len(failures)} failure(s), the first: {failures[0]}"


def _call_masks(case: _Case) -> kernel.CallMasks:
    """The bounds and block mask of ``case``'s one kernel call."""
    attention_mask, position_ids = _bounds(case)
    if position_ids is None:
        position_ids = torch.arange(case.length, device=DEV).unsqueeze(0)
    (masks,) = attention._kernel_masks(position_ids, attention_mask, case.window, case.batch, case.length, True)
    return masks


def _far_block_counts(masks: kernel.CallMasks, extent: int) -> torch.Tensor:
    """``[rows, query blocks]``: how many of each query block's listed full key blocks lie wholly at or past ``extent``
    from it, read off the block mask in torch."""
    counts, lists = masks.block_mask.full_kv_num_blocks, masks.block_mask.full_kv_indices
    listed = torch.arange(lists.shape[-1], device=DEV) < counts[..., None]
    query_blocks = torch.arange(lists.shape[-2], device=DEV)[:, None]
    return (listed & (lists <= query_blocks - kernel._far_block_offset(extent))).sum(-1)[:, 0]


# The tensors of a direct call that run along the queries, by the dimension they run along, and those that run along
# the keys.
_QUERY_DIMS = {"output": 2, "lse": 2, "query": 1, "relative": 1}
_KEY_DIMS = {"key": 1, "value": 1}


def _near_rows_moved(case: _Case, far: torch.Tensor, on: dict, off: dict) -> list[str]:
    """The query-indexed tensors whose rows of queries with no far block differ in a bit between ``on`` and ``off``."""
    near = (far == 0).repeat_interleave(kernel.SPARSE_BLOCK, dim=-1)[:, : case.length]
    moved = []
    for name, dim in _QUERY_DIMS.items():
        if name in off:
            got, want = (t.transpose(1, 2) if dim == 2 else t for t in (on[name], off[name]))
            if not torch.equal(_bits(got[near]), _bits(want[near])):
                moved.append(name)
    return moved


def _moves(got: dict, want: dict) -> list[str]:
    """Per tensor of a direct call, where ``got`` differs from ``want`` in a bit: the share of elements, the largest
    difference as a share of ``want``'s largest finite magnitude (units in the last place for the output), and the
    first and last token, query or key, holding one."""
    moves = []
    for name, dim in {**_QUERY_DIMS, **_KEY_DIMS}.items():
        if name not in want:
            continue
        differ = _bits(got[name]) != _bits(want[name])
        tokens = differ.movedim(dim, 0).flatten(1).any(1).nonzero().flatten().tolist()
        if not tokens:
            moves.append(f"{name} equal")
            continue
        finite = torch.isfinite(want[name])
        largest = torch.where(differ, (got[name].double() - want[name].double()).abs(), 0.0).max().item()
        scale = want[name].double().abs()[finite].max().item() if finite.any() else 1.0
        units = f", {_ulp_distance(got[name], want[name])[0]:.1f} units" if name == "output" else ""
        side = "keys" if name in _KEY_DIMS else "queries"
        moves.append(
            f"{name} {differ.float().mean().item():.1e} of elements up to {largest / max(scale, 1e-30):.1e}{units}, "
            f"{side} {tokens[0]}-{tokens[-1]} ({len(tokens)})"
        )
    return moves


def _past_far_bounds(label: str, got: dict, want: dict, worst: dict) -> list[str]:
    """Failure lines where ``got`` moves from ``want`` past the far-block loop's rounding: the output past
    ``FAR_OUTPUT_UNITS``, lse past ``FAR_LSE_GAP`` or on another set of rows with keys, a gradient past
    ``FAR_GRADIENT_RMS`` of its root mean square or ``FAR_GRADIENT_GAP`` of its largest element. ``worst`` keeps the
    largest moves."""
    failures = []
    for name, expected in want.items():
        value = got[name]
        if name == "lse":
            finite = torch.isfinite(expected)
            gap = (value[finite] - expected[finite]).abs().max().item() if finite.any() else 0.0
            worst["lse_gap"] = max(worst["lse_gap"], gap)
            if gap > FAR_LSE_GAP or not torch.equal(torch.isfinite(value), finite):
                failures.append(f"{label} lse: moved {gap:.2e}")
        elif name == "output":
            units, _ = _ulp_distance(value, expected)
            worst["output_units"] = max(worst["output_units"], units)
            if units > FAR_OUTPUT_UNITS:
                failures.append(f"{label} output: moved {units:.1f} units in the last place")
        else:
            rms, gap = _rms_error(value, expected), _gap(value, expected)
            worst["gradient_rms"] = max(worst["gradient_rms"], rms)
            worst["gradient_gap"] = max(worst["gradient_gap"], gap)
            if rms > FAR_GRADIENT_RMS or gap > FAR_GRADIENT_GAP:
                failures.append(f"{label} {name}: moved {rms:.2e} of its root mean square, {gap:.2e} of its largest")
    return failures


def check_far_block_loop_moves_far_rows_by_rounding_alone(metrics: dict) -> None:
    """With the forward's far-block loop on, over ``_CASES`` and ``_FAR_CASES`` (up to one row of 16,384 tokens), far
    blocks counted off each call's block mask: a call with none gives, in every bit, what it gives with the loop off,
    directly on each forward tiles and as a layer call on the 64 tiles against FlexAttention on the kernel's tiles
    (``_flex_reference``). A call holding far blocks gives, on each forward tiles, the bits of the loop off on the rows
    of queries whose block holds none, in its output, lse and query and relative-logit gradients; it moves from the
    loop-off call on its tiles and, as a layer call on the 64 tiles, from FlexAttention within the rounding bounds
    (``FAR_*``), and up to 4,096 tokens its error from fp64 stays within ``RMS_RATIO`` and ``MAX_RATIO`` of
    FlexAttention's; each such call logs, per tensor and tiles, how far and on which queries or keys it moved from the
    loop-off call. The control, on each forward tiles: the loop taking every full block as far moves the output past
    the bound."""
    failures, far_blocks = [], {}
    worst = dict.fromkeys(("output_units", "lse_gap", "gradient_rms", "gradient_gap"), 0.0)
    forward_tiles = (("64 tiles", kernel.FORWARD_CONFIG), ("wide tiles", kernel.WIDE_FORWARD_CONFIG))
    for index, case in enumerate(dict.fromkeys((*_CASES, *_FAR_CASES))):
        far = _far_block_counts(_call_masks(case), case.heads[3])
        far_blocks[case.label()] = int(far.sum())
        if case in _FAR_CASES and not far.any():
            failures.append(f"{case.label()}: premise, no far block")
        for tiles_name, tiles in forward_tiles:
            label = f"{case.label()} on the {tiles_name}"
            on = _direct(case, index, far_loop=True, forward_config=tiles)
            off = _direct(case, index, far_loop=False, forward_config=tiles)
            if not far.any():
                failures += [
                    f"{label} {name}: differs from the loop off without a far block"
                    for name in off
                    if not torch.equal(_bits(on[name]), _bits(off[name]))
                ]
                continue
            first_far = int(far.any(0).nonzero()[0]) * kernel.SPARSE_BLOCK
            moves = "; ".join(_moves(on, off))
            log(f"  {label}: queries from {first_far} hold far blocks; against the loop off, {moves}")
            moved = _near_rows_moved(case, far, on, off)
            failures += [f"{label} {name}: a row of queries without far blocks moved" for name in moved]
            failures += _past_far_bounds(f"{label} against the loop off", on, off, worst)
        with flag(WIDE, "0"), flag(FAR_BLOCKS, "1"):
            layer = _run(case, True, seed=index)
        flex = _flex_reference(case, seed=index)
        if not far.any():
            failures += [
                f"{case.label()} {name}: differs from FlexAttention without a far block"
                for name in flex
                if not torch.equal(_bits(layer[name]), _bits(flex[name]))
            ]
        else:
            failures += _past_far_bounds(f"{case.label()} against FlexAttention", layer, flex, worst)
            if case.length <= 4096:
                for name, expected in _reference(case, seed=index).items():
                    failure = _past_rounding(case, name, layer[name], flex[name], expected)[2]
                    if failure is not None:
                        failures.append(failure)
        torch.cuda.empty_cache()
    control_case, control_units = _FAR_CASES[0], {}
    for tiles_name, tiles in forward_tiles:
        with mock.patch.object(kernel, "_far_block_offset", lambda extent: 1):
            moved_output = _direct(control_case, 0, far_loop=True, forward_config=tiles)["output"]
        loop_off = _direct(control_case, 0, far_loop=False, forward_config=tiles)["output"]
        control_units[tiles_name] = _ulp_distance(moved_output, loop_off)[0]
    metrics["far_block_failures"] = len(failures)
    metrics["far_block_control_units"] = min(control_units.values())
    metrics.update({f"far_block_worst_{name}": value for name, value in worst.items()})
    log(f"  far blocks per call: {far_blocks}")
    log(f"  largest moves with far blocks: {worst}; the control moved the output by units {control_units}")
    for failure in failures:
        log(f"    {failure}")
    assert min(control_units.values()) > FAR_OUTPUT_UNITS, (
        f"control: every full block taken as far moved the output within rounding: {control_units}"
    )
    assert not failures, f"{len(failures)} failure(s), the first: {failures[0]}"


@triton.jit
def _count_far_blocks(
    KV_NUM_BLKS, KV_IDX, COUNTS, stride_nbz, stride_idxz, stride_idxm, query_blocks, FAR_OFFSET: tl.constexpr
):
    """The forward's far-block count for mask row ``program_id(0)`` of batch row ``program_id(1)``, stored."""
    row = tl.program_id(0)
    z = tl.program_id(1)
    listed = tl.load(KV_NUM_BLKS + z * stride_nbz + row)
    count = kernel._far_blocks(KV_IDX + z * stride_idxz + row * stride_idxm, listed, row, FAR_OFFSET)
    tl.store(COUNTS + z * query_blocks + row, count)


def check_far_block_count_matches_the_masks(metrics: dict) -> None:
    """The forward's far-block count, run alone over each of ``_COUNT_CASES``' block masks, equals the count read off
    the mask in torch, rows listing more than one read of 128 blocks among them. Red when the count takes too few or
    too many blocks; too few would move no value, only send far tiles through the loop that reads the logits."""
    failures, longest, totals = [], 0, {}
    for index, case in enumerate(_COUNT_CASES):
        masks = _call_masks(case)
        expected = _far_block_counts(masks, case.heads[3])
        listed = masks.block_mask.full_kv_num_blocks.contiguous()
        lists = masks.block_mask.full_kv_indices.contiguous()
        longest = max(longest, int(listed.max()))
        counts = torch.zeros(expected.shape, dtype=torch.int32, device=DEV)
        rows, query_blocks = expected.shape
        _count_far_blocks[(query_blocks, rows)](
            listed, lists, counts, listed.stride(0), lists.stride(0), lists.stride(2), query_blocks,
            FAR_OFFSET=kernel._far_block_offset(case.heads[3]),
        )  # fmt: skip
        if not torch.equal(counts.long(), expected.long()):
            wrong = int((counts.long() != expected.long()).sum())
            failures.append(f"{case.label()}: {wrong} of {expected.numel()} counts differ from the mask's")
        totals[case.label()] = metrics[f"far_block_count_{index}"] = int(expected.sum())
    log(f"  far-block counts over {len(_COUNT_CASES)} masks, the longest listing {longest} full blocks: {totals}")
    for failure in failures:
        log(f"    {failure}")
    assert longest > 128, f"premise: no row lists more than one read of 128 blocks (the longest lists {longest})"
    assert not failures, f"{len(failures)} failure(s), the first: {failures[0]}"


def check_relative_gradient_zero_where_no_score_reaches(metrics: dict) -> None:
    """Entries no score reaches take no write: distances past a query's position, keys before its document or window
    edge, and padding keys hold exact zeros; the reached entries are not all zero."""
    case = _Case(MINI, 2, 1500, WINDOW, padding="left", documents=(700, 1, 799))
    grad = _direct(case, 3)["relative"].float()
    attention_mask, position_ids = _bounds(case)
    first, valid = attention._call_bounds(position_ids, attention_mask, case.window, case.batch, case.length)
    positions = torch.arange(case.length, device=DEV)
    key = positions[None, :, None] - torch.arange(case.heads[3], device=DEV)[None, None, :]
    reached = (key >= 0) & (key >= first[:, :, None])
    reached &= valid.bool().gather(1, key.clamp(min=0).flatten(1).expand(case.batch, -1)).view(reached.shape)
    by_distance = grad.permute(0, 1, 3, 2)
    unreached = by_distance[~reached]
    metrics["unreached_nonzero"] = int((unreached != 0).sum())
    assert unreached.numel() and not unreached.any(), f"{int((unreached != 0).sum())} unreached entries are nonzero"
    assert by_distance[reached].any(), "premise: the reached entries hold a gradient"


def check_rows_in_one_call_match_rows_alone(metrics: dict) -> None:
    """A batch in one call gives, in every bit, each of its rows called alone."""
    case = _Case(MINI, 4, 1025)
    together = _direct(case, 5)
    failures = []
    for row in range(case.batch):
        alone = _direct(case, 5, rows=slice(row, row + 1))
        failures += [
            f"row {row} {name}"
            for name, value in alone.items()
            if not torch.equal(_bits(value), _bits(together[name][row : row + 1]))
        ]
    metrics["one_call_row_failures"] = len(failures)
    assert not failures, f"{len(failures)} failure(s), the first: {failures[0]}"


def check_repeat_gives_the_same_bits(metrics: dict) -> None:
    """The same call twice gives the same bits in every output and gradient: fixed launches, no atomics."""
    case = _Case(MINI, 3, 2051, None)
    first, second = _direct(case, 9), _direct(case, 9)
    differ = [name for name in first if not torch.equal(_bits(first[name]), _bits(second[name]))]
    metrics["repeat_differs"] = len(differ)
    assert not differ, f"a repeat changed {differ}"


def _cached_keys() -> dict[str, frozenset]:
    """Each warmed kernel's binaries on this device, by its specialization key."""
    device = torch.cuda.current_device()
    return {fn.fn.__name__: frozenset(fn.device_caches[device][0]) for fn in _WARMED_KERNELS}


def _binaries() -> int:
    return sum(len(keys) for keys in _cached_keys().values())


def check_warmed_calls_compile_nothing(metrics: dict) -> None:
    """After the load-time warm-up of Mini's signature, calls of every batch and length here, on a sliding and a global
    layer, training and forward-only, compile no kernel binary (the sink scaling's among them) and no Dynamo graph, and
    note no variant the warm-up did not register, so none warns. The control: a signature the warm-up skipped compiles
    and is noted."""
    device = torch.device(DEV, torch.cuda.current_device())
    call = attention._WarmupCall(*MINI, MINI[2] ** -0.5, True, frozenset({WINDOW, None}))
    with flag(KERNEL, "1"), mock.patch.object(attention, "_warmup_calls", lambda model: {call}):
        warm_inkling2_relative_flex_kernels(None, dtype=torch.bfloat16, device=device)
    binaries, graphs = _binaries(), dynamo_counters["stats"]["unique_graphs"]
    variants = kernel.compiled_variants()
    for (batch, length), window in ((shape, window) for shape in _WARMED_SHAPES for window in (WINDOW, None)):
        case = _Case(MINI, batch, length, window)
        _run(case, on_kernel=True)
        with torch.no_grad(), flag(KERNEL, "1"):
            _call(case, {name: t.detach() for name, t in _leaves(case, 0).items()})
        torch.cuda.empty_cache()
    compiled = _binaries() - binaries
    graphs_added = dynamo_counters["stats"]["unique_graphs"] - graphs
    noted = kernel.compiled_variants() - variants
    before_control, variants = _binaries(), kernel.compiled_variants()
    _run(_Case((24, 8, 128, 512), 1, 600), on_kernel=True)
    control = _binaries() - before_control
    control_noted = kernel.compiled_variants() - variants
    metrics["binaries_after_warmup"] = compiled
    metrics["graphs_after_warmup"] = graphs_added
    metrics["variants_noted_after_warmup"] = len(noted)
    log(
        f"  past the warm-up: {compiled} binaries, {graphs_added} graphs, variants noted {sorted(noted)}; an unwarmed "
        f"extent compiled {control} and noted {len(control_noted)}"
    )
    assert control and control_noted, "control: an unwarmed extent compiled or noted nothing, so the count is blind"
    assert compiled == 0 and graphs_added == 0, f"warmed calls compiled {compiled} binaries and {graphs_added} graphs"
    assert not noted, f"warmed calls noted variants the warm-up did not register: {sorted(noted)}"


@contextlib.contextmanager
def _compiled_triton_kernels():
    """Within: ``module.name`` of each Triton kernel that compiles or loads a binary this process lacks, in order,
    from Triton's JIT cache hook."""
    runtime = triton.knobs.runtime
    previous = runtime.jit_cache_hook
    compiled: list[str] = []

    def hook(*args, **kwargs):
        info = kwargs.get("fn")
        module = getattr(info, "module", None)
        compiled.append(f"{getattr(module, '__name__', module)}.{getattr(info, 'name', info)}")
        return previous(*args, **kwargs) if previous is not None else None

    runtime.jit_cache_hook = hook
    try:
        yield compiled
    finally:
        runtime.jit_cache_hook = previous


def _step_model(shape: dict, *, warm: bool):
    """The tiny Inkling-2-Mini model in bf16 with ``shape``'s heads, sliding window and relative extent: warmed as a
    load warms it, both graph tiers set, when ``warm``; then adapted as the 1-GPU LoRA recipe adapts it, with
    reentrant checkpointing, as the trainer sets them past the load."""
    heads, kv_heads = shape["heads"], shape["kv_heads"]
    overrides = {
        "num_attention_heads": heads,
        "num_key_value_heads": kv_heads,
        "swa_num_attention_heads": heads,
        "swa_num_key_value_heads": kv_heads,
        "sliding_window_size": shape["window"],
        "rel_extent": shape["extent"],
    }
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_FAMILIES[MINI_FAMILY], overrides=overrides).to(DEV, torch.bfloat16)
    excite_messages(model)
    model.config._attn_implementation = INKLING2_RELATIVE_FLEX
    if warm:
        warm_registered_kernels(model)
    model = get_peft_model(model, LoraConfig(r=4, lora_alpha=8, lora_dropout=0.0, target_modules=LORA_TARGETS))
    enable_scoped_gradient_checkpointing(model, gradient_checkpointing_kwargs={"use_reentrant": True})
    model.train()
    return model


def _packed_row(vocab: int) -> dict:
    """One row of two documents with a padded tail, as the recipe packs them, ``STEP_LENGTH`` tokens long."""
    first_document = STEP_LENGTH // 3
    generator = torch.Generator(device=DEV).manual_seed(1)
    input_ids = torch.randint(3, vocab, (1, STEP_LENGTH), device=DEV, generator=generator)
    position_ids = torch.cat([torch.arange(first_document), torch.arange(STEP_LENGTH - first_document)]).unsqueeze(0)
    attention_mask = torch.ones(1, STEP_LENGTH, dtype=torch.long, device=DEV)
    attention_mask[:, -7:] = 0
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "position_ids": position_ids.to(DEV),
        "use_cache": False,
    }


def _training_step(model, batch: dict, optimizer) -> None:
    """A step in the SFT trainer's order: the forward, the loss, the metrics' entropy of the logits without
    gradients, the backward and the optimizer step."""
    logits = model(**batch).logits
    loss = logits.float().square().mean()
    with torch.no_grad():
        entropy_from_logits(logits[:, :-1])
    loss.backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)


def _train(model, steps: int) -> list[list[str]]:
    """``steps`` training steps on one packed row: the Triton kernels each compiled or loaded, by module."""
    optimizer = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=0.1)
    batch = _packed_row(model.config.vocab_size)
    compiled_by_step = []
    for _ in range(steps):
        with _compiled_triton_kernels() as compiled:
            _training_step(model, batch, optimizer)
            torch.cuda.synchronize()
        compiled_by_step.append(compiled)
    return compiled_by_step


@functools.cache
def _step_runs() -> dict:
    """The training-step checks' two arms, with the kernel and the sink scaling on: the binaries each of the five
    kernels gained in the warmed model's load-time warm-ups and in its ``TRAINING_STEPS`` steps, the Triton kernels
    each step compiled or loaded, the Dynamo graphs the steps compiled and its recompute tier's counts; and the
    binaries each kernel gained in one step of the control, shaped otherwise and not warmed."""
    with flag(KERNEL, "1"), flag(SINK, "1"):
        before = _cached_keys()
        model = _step_model(_STEP_SHAPES["warmed"], warm=True)
        warmed = _cached_keys()
        graphs = dynamo_counters["stats"]["unique_graphs"]
        compiled_by_step = _train(model, TRAINING_STEPS)
        graphs_added = dynamo_counters["stats"]["unique_graphs"] - graphs
        trained = _cached_keys()
        state = find_recompute_graphs(model)
        tiers = "none set" if state is None else {key: state.counts()[key] for key in ("plans", "refused", "disabled")}
        del model
        control_before = _cached_keys()
        _train(_step_model(_STEP_SHAPES["control"], warm=False), 1)
        control = _cached_keys()
    torch.cuda.empty_cache()
    return {
        "warm_added": {name: len(warmed[name] - before[name]) for name in warmed},
        "step_added": {name: sorted(map(str, trained[name] - warmed[name])) for name in trained},
        "control_added": {name: len(control[name] - control_before[name]) for name in control},
        "compiled_by_step": compiled_by_step,
        "graphs_added": graphs_added,
        "tiers": tiers,
    }


def check_training_steps_compile_nothing_past_the_warm_up(metrics: dict) -> None:
    """The tiny Inkling-2-Mini model in the 1-GPU LoRA recipe's form (bf16, its attention adapted, reentrant
    checkpointing, both graph tiers), warmed as a load warms it: three training steps on a packed row whose length is
    a multiple of 16, where the warm-up's rows are odd, each with the SFT metrics' entropy, add no binary to the
    relative-attention and sink-scaling kernels and compile no Dynamo graph; step 1 compiles or loads no Triton kernel
    off
    ``STEP_ONE_KERNELS``, and the later steps none of Halo's. Every Triton kernel the steps compile or load is logged
    by module. Red here is the product's: a binary or a kernel the load-time warm-ups left to the steps."""
    runs = _step_runs()
    compiled_by_step, step_added, graphs_added = runs["compiled_by_step"], runs["step_added"], runs["graphs_added"]
    added = sum(len(keys) for keys in step_added.values())
    off_list = sorted(set(compiled_by_step[0]) - STEP_ONE_KERNELS)
    halo_later = sorted({name for compiled in compiled_by_step[1:] for name in compiled if name.startswith("halo.")})
    metrics["binaries_added_by_training_steps"] = added
    metrics["graphs_added_by_training_steps"] = graphs_added
    metrics["kernels_compiled_by_training_steps"] = sum(len(compiled) for compiled in compiled_by_step)
    # TRL's entropy kernel, which the SFT metrics run, shares the relative-attention forward's name.
    metrics["trl_entropy_kernel_in_step_1"] = float(TRL_ENTROPY_KERNEL in compiled_by_step[0])
    log(
        f"  {TRAINING_STEPS} training steps added {added} binaries and {graphs_added} graphs; recompute graphs: "
        f"{runs['tiers']}"
    )
    for step, compiled in enumerate(compiled_by_step, start=1):
        log(f"  Triton kernels step {step} compiled or loaded: {compiled}")
    assert not added, f"the training steps added binaries past the warm-up: {step_added}"
    assert not graphs_added, f"the training steps compiled {graphs_added} Dynamo graphs past the warm-up"
    assert not off_list, f"step 1 compiled or loaded Triton kernels off STEP_ONE_KERNELS: {off_list}"
    assert not halo_later, f"steps past the first compiled or loaded Halo's Triton kernels: {halo_later}"


def check_the_warm_up_compiles_what_a_step_takes(metrics: dict) -> None:
    """The training-step check's control: one step of the tiny Mini model shaped otherwise and not warmed adds a
    binary to each of the five kernels, so that check's count is not blind to any of them, and as many to each as the
    warm-up compiled for the warmed model, so the warm-up compiles what a step takes and no more. Red here, with the
    training-step check green, is this check's expectation of a step's binaries, not a binary the steps compiled."""
    runs = _step_runs()
    warm_added, control_added = runs["warm_added"], runs["control_added"]
    metrics["control_matches_the_warm_up"] = float(control_added == warm_added)
    log(f"  the warm-up compiled {warm_added}; an unwarmed step compiled {control_added}")
    blind = sorted(name for name, count in control_added.items() if not count)
    assert not blind, f"control: an unwarmed step compiled nothing of {blind}, so the count is blind there"
    assert control_added == warm_added, f"a step takes {control_added} binaries per kernel, the warm-up {warm_added}"


def check_binaries_carry_the_pinned_configuration(metrics: dict) -> None:
    """Every binary the checks before compiled runs one of its kernel's pinned warps and stages (``None``: any stages),
    the forward each of its two tiles', which the checks before both ran: no launch picked its own."""
    device = torch.cuda.current_device()
    backward = kernel.BACKWARD_CONFIG
    forwards = {(config.warps, config.stages) for config in (kernel.FORWARD_CONFIG, kernel.WIDE_FORWARD_CONFIG)}
    allowed = {
        kernel._forward_kernel: forwards,
        kernel._delta_kernel: {(backward.delta_warps, None)},
        kernel._backward_kernel: {(backward.warps, backward.stages)},
        kernel._sink_scale_kernel: {(backward.delta_warps, None)},
        kernel._sink_scale_backward_kernel: {(backward.delta_warps, None)},
    }
    found = {}
    for fn, launches in allowed.items():
        binaries = list(fn.device_caches[device][0].values())
        found[fn.fn.__name__] = sorted({(b.metadata.num_warps, b.metadata.num_stages) for b in binaries})
        assert binaries, f"premise: {fn.fn.__name__} compiled no binary"
        shared = sorted({b.metadata.shared for b in binaries})
        metrics[f"binary_shared_least_{fn.fn.__name__}"], metrics[f"binary_shared_most_{fn.fn.__name__}"] = (
            shared[0],
            shared[-1],
        )
        log(f"  {fn.fn.__name__}: shared memory per program over its binaries {shared} bytes")
        for binary in binaries:
            launch = (binary.metadata.num_warps, binary.metadata.num_stages)
            assert launch in launches or (launch[0], None) in launches, (fn.fn.__name__, launch)
    assert set(found["_forward_kernel"]) == forwards, f"premise: the forward ran {found['_forward_kernel']}"
    log(f"  warps and stages of the compiled binaries: {found}")
    metrics["binary_configurations"] = sum(len(pairs) for pairs in found.values())


def _specials(dtype: torch.dtype) -> torch.Tensor:
    """``dtype``'s zeros of both signs, smallest subnormals, a subnormal off the smallest, smallest normal, largest
    finite values, infinities, NaN and ones."""
    finfo = torch.finfo(dtype)
    subnormal = finfo.smallest_normal * finfo.eps
    values = (0.0, -0.0, subnormal, -subnormal, 3 * subnormal, finfo.smallest_normal, finfo.max, -finfo.max)
    return torch.tensor((*values, float("inf"), float("-inf"), float("nan"), 1.0, -1.0), dtype=dtype, device=DEV)


def _special_tokens(length: int) -> tuple[int, int]:
    """Two tokens short of ``length`` (one, the same, past a single token): one under a random share, one under a
    share of exactly one."""
    return min(1, length - 1), min(3, length - 1)


def _sink_inputs(rows: int, padded: int, length: int, dtype: torch.dtype, *, special: bool, seed: int = 0):
    """``(out, lse, sinks, generator)`` of one sink scaling at Mini's heads and width. ``special`` puts ``_specials``
    into the output at two tokens whose lse is finite, the second's share exactly one (lse far above its sink),
    saturated shares elsewhere, and queries reaching no key (lse -inf) on every seventeenth token from the fifth."""
    heads, _, head_dim, _ = MINI
    generator = torch.Generator(device=DEV).manual_seed(seed)
    out = torch.randn(rows, heads, padded, head_dim, device=DEV, generator=generator).to(dtype)
    lse = torch.randn(rows, heads, padded, device=DEV, generator=generator) * (30 if special else 1)
    sinks = (torch.randn(rows, heads, length, 1, device=DEV, generator=generator) * (30 if special else 1)).to(dtype)
    if special:
        values = _specials(dtype)
        lse[..., 5::17] = float("-inf")
        for token in _special_tokens(length):
            out[:, :, token, : values.numel()] = values
        token = _special_tokens(length)[1]
        lse[..., token], sinks[..., token, :] = 60.0, -60.0
    return out, lse, sinks, generator


def _sink_chain(out, lse, sinks, grad, length: int, on_kernel: bool) -> tuple[torch.Tensor, ...]:
    """The scaled output and the gradients of the output, its normalizer and the sinks, as the attention scales."""
    leaves = [t.detach().requires_grad_() for t in (out, lse, sinks)]
    result = attention._sink_scaled(*leaves, length, kernel=on_kernel)
    return (result, *torch.autograd.grad(result, leaves, grad))


def _extents(t: torch.Tensor) -> tuple[tuple[int, int], ...]:
    """``t``'s (size, stride) over its dimensions of more than one element, the ones a reduction reads."""
    return tuple((size, stride) for size, stride in zip(t.shape, t.stride(), strict=True) if size > 1)


def check_sink_scaling_is_torchs_bit_for_bit(metrics: dict) -> None:
    """The sink scaling on its two launches against torch's chain over ``_SINK_SHAPES``, bf16 and fp16, with each
    dtype's special values in the output (under a random share and a share of one) and in the gradient, the gradient
    as a layer's step hands it (contiguous) and as the warm-up's sum does (expanded): the result and the gradients of
    the output, its normalizer and the sinks are torch's in every bit and stride, and the product torch's row sum reads
    is ``MulBackward``'s in every bit and in its strides. Red when a launch rounds, flushes, fuses or lays out apart
    from torch. The control: a share one bf16 step off moves the result."""
    failures, products = [], []
    launch = kernel._scale_rows_backward

    def recorded(grad, out, share, grad_out, product, length):
        products.append(product)
        return launch(grad, out, share, grad_out, product, length)

    cases = itertools.product(_SINK_SHAPES, (torch.bfloat16, torch.float16), ("contiguous", "expanded"))
    for (rows, padded, length), dtype, layout in cases:
        label = f"{rows}x{length} of {padded}, {dtype}, {layout} gradient"
        out, lse, sinks, generator = _sink_inputs(rows, padded, length, dtype, special=True, seed=rows * length)
        shape = (rows, length, MINI[0], MINI[2])
        grad = torch.randn(shape, device=DEV, generator=generator).to(dtype)
        for token in _special_tokens(length):
            grad[:, token, :, -_specials(dtype).numel() :] = _specials(dtype)
        if layout == "expanded":
            grad = torch.ones((), device=DEV, dtype=dtype).expand(shape)
        products.clear()
        with mock.patch.object(kernel, "_scale_rows_backward", recorded):
            got = _sink_chain(out, lse, sinks, grad, length, on_kernel=True)
        want = _sink_chain(out, lse, sinks, grad, length, on_kernel=False)
        for name, g, w in zip(("result", "out", "lse", "sinks"), got, want, strict=True):
            if g.stride() != w.stride() or not torch.equal(_bits(g), _bits(w)):
                failures.append(f"{label}: {name}")
        torch_product = torch.mul(grad.transpose(1, 2).float(), out[:, :, :length].float())
        if [_extents(p) for p in products] != [_extents(torch_product)]:
            failures.append(f"{label}: product {[p.stride() for p in products]}, torch's {torch_product.stride()}")
        # Element for element: a special token's row sums to NaN, which would hide a product rounded or flushed apart.
        elif not torch.equal(_bits(products[0]), _bits(torch_product)):
            failures.append(f"{label}: the product's values")
    # One bf16 step of the share, which every unsaturated output's rounding sees.
    out, lse, sinks, _ = _sink_inputs(1, 1024, 1024, torch.bfloat16, special=False)
    share = torch.sigmoid(lse - sinks.squeeze(-1).float())
    control, reference = (
        kernel.sink_scale(out, share * (1 + 2**-7), 1024),
        kernel.sink_scale_reference(out, share, 1024),
    )
    metrics["sink_scaling_cases"] = len(_SINK_SHAPES) * 4
    log(f"  sink scaling: {metrics['sink_scaling_cases']} cases, {len(failures)} differing")
    assert not torch.equal(_bits(control), _bits(reference)), "control: a nudged share agreed"
    assert not failures, f"{len(failures)} differences, the first: {failures[0]}"


def _milliseconds(fn) -> float:
    """``fn``'s GPU time in milliseconds, the median of ``TIMED_LAUNCHES`` after ``WARMUP_LAUNCHES`` untimed."""
    for _ in range(WARMUP_LAUNCHES):
        fn()
    times = []
    for _ in range(TIMED_LAUNCHES):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize()
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end))
    return statistics.median(times)


def check_no_slower_and_no_higher_than_flex(metrics: dict) -> None:
    """On job 33's six call shapes the kernel's layer call, forward and backward, on its default forward tiles takes at
    most ``TIME_RATIO`` of FlexAttention's time and peaks no higher than FlexAttention's or than its own on
    FlexAttention's forward tiles; the time over the latter's is recorded."""
    failures = []
    # (arm, on the kernel, the wide-key-blocks switch).
    arms = (("kernel", True, "1"), ("narrow", True, "0"), ("flex", False, "1"))
    for case in _TIMED_CASES:
        times, peaks = {}, {}
        for arm, on_kernel, wide in arms:
            with flag(WIDE, wide):
                times[arm] = _layer_milliseconds(case, on_kernel)
                torch.cuda.reset_peak_memory_stats()
                base = torch.cuda.memory_allocated()
                _run(case, on_kernel)
                peaks[arm] = torch.cuda.max_memory_allocated() - base
            torch.cuda.empty_cache()
        ratio = times["kernel"] / times["flex"]
        metrics[f"time_ratio_{_shape(case)}"] = ratio
        metrics[f"time_ratio_wide_over_narrow_{_shape(case)}"] = times["kernel"] / times["narrow"]
        log(
            f"  {case.label()}: kernel / narrow tiles / FlexAttention {times['kernel']:.2f} / {times['narrow']:.2f} / "
            f"{times['flex']:.2f} ms ({ratio:.3f}), peak "
            + " / ".join(f"{peaks[arm] / 2**20:.0f}" for arm, _, _ in arms)
            + " MiB"
        )
        if ratio > TIME_RATIO:
            failures.append(f"{case.label()}: {ratio:.3f} of FlexAttention's time")
        for other in ("flex", "narrow"):
            excess = peaks["kernel"] - peaks[other]
            if excess > 0:
                failures.append(f"{case.label()}: peaks {excess / 2**20:.1f} MiB over {other}")
    assert not failures, f"{len(failures)} failure(s), the first: {failures[0]}"


def _layer_milliseconds(case: _Case, on_kernel: bool) -> float:
    """One layer call's forward and backward in milliseconds, its inputs drawn once and its gradients taken afresh
    each launch, so neither random draws nor accumulation into ``.grad`` count."""
    leaves = _leaves(case, 0)
    trained = [t for t in leaves.values() if t.requires_grad]
    weights = _weights(case, 0)

    def step():
        torch.autograd.grad(_call(case, leaves).float(), trained, weights)

    with flag(KERNEL, "1" if on_kernel else "0"):
        return _milliseconds(step)


def _shape(case: _Case) -> str:
    return f"{case.batch}x{case.length}_{'sliding' if case.window else 'global'}"


def _stage_inputs(case: _Case) -> dict:
    """One call's kernel inputs as the layer hands them over (the relative logits in the patch's layout), the output
    gradient, and the kernel's calls."""
    leaves = {name: t.detach() for name, t in _leaves(case, 0).items()}
    query, key, value = (leaves[name].transpose(1, 2).contiguous() for name in ("query", "key", "value"))
    position_ids = torch.arange(case.length, device=DEV).unsqueeze(0)
    return {
        "query": query,
        "key": key,
        "value": value,
        "bias": leaves["relative"].contiguous(),
        "grad_out": torch.randn_like(query),
        "kernel_masks": attention._kernel_masks(position_ids, None, case.window, case.batch, case.length, True),
    }


def _flex_milliseconds(inputs: dict, scale: float) -> tuple[float, float]:
    """FlexAttention's forward and backward milliseconds over the kernel's calls on its tiles, the template the kernel
    writes out, timed beside it."""
    leaves = [inputs[name].requires_grad_() for name in ("query", "key", "value", "bias")]

    def forward():
        return _flex_on_kernel_tiles(*leaves, inputs["kernel_masks"], scale)[0]

    def forward_and_backward():
        # Fresh gradients each launch, as the kernel allocates its own: none accumulates into ``.grad``.
        torch.autograd.grad(forward(), leaves, inputs["grad_out"])

    forward_ms = _milliseconds(forward)
    total_ms = _milliseconds(forward_and_backward)
    for leaf in leaves:
        leaf.requires_grad_(False)
    return forward_ms, total_ms - forward_ms


def _kernel_forward(inputs: dict, scale: float, config: kernel.ForwardConfig, far_loop: bool, saved: list):
    """A callable running the kernel's forward over the call's rows on the tiles ``config``, its far-block loop as
    ``far_loop`` says, that leaves each call's ``(out, lse2)`` in ``saved``."""
    calls = inputs["kernel_masks"]
    rows = calls[0].first.shape[0]
    pieces = list(zip(*(inputs[name].split(rows) for name in ("query", "key", "value", "bias")), strict=True))
    lists = [kernel._mask_tensors(masks.block_mask) for masks in calls]

    def forward():
        saved.clear()
        for masks, mask_lists, (query, key, value, bias) in zip(calls, lists, pieces, strict=True):
            out, lse2, _ = kernel._forward(
                query, key, value, bias, masks.first, masks.valid, mask_lists[:4], scale, config, far_loop
            )
            saved.append((out, lse2))

    return forward


def _kernel_stage_milliseconds(inputs: dict, scale: float, config: kernel.ForwardConfig, far_loop: bool) -> dict:
    """The kernel's forward, delta and backward milliseconds over the call's rows, as Mini's calls run it, the forward
    on the tiles ``config`` and its far-block loop as ``far_loop`` says."""
    calls = inputs["kernel_masks"]
    rows = calls[0].first.shape[0]
    pieces = list(
        zip(*(inputs[name].split(rows) for name in ("query", "key", "value", "bias", "grad_out")), strict=True)
    )
    lists = [kernel._mask_tensors(masks.block_mask) for masks in calls]
    saved = []
    forward = _kernel_forward(inputs, scale, config, far_loop, saved)
    forward()
    deltas = []

    def delta():
        deltas.clear()
        for (out, lse2), (*_, grad_out) in zip(saved, pieces, strict=True):
            deltas.append(kernel._delta(out, grad_out, lse2, None))

    delta()

    def backward():
        for masks, mask_lists, (_, lse2), found, (query, key, value, bias, grad_out) in zip(
            calls, lists, saved, deltas, pieces, strict=True
        ):
            kernel._backward(
                query, key, value, bias, masks.first, masks.valid, mask_lists, lse2, found, grad_out, scale
            )  # fmt: skip

    for fn in _STAGE_KERNELS:
        fn.device_caches.clear()
    times = {"forward": _milliseconds(forward), "delta": _milliseconds(delta), "backward": _milliseconds(backward)}
    return times, _binary_resources()


_STAGE_KERNELS = (kernel._forward_kernel, kernel._delta_kernel, kernel._backward_kernel)


def _binary_resources() -> dict[str, tuple[int, int, int]]:
    """Each stage kernel's one binary compiled since the caches were cleared: its registers per thread, spills and
    shared memory per program in bytes."""
    device = torch.cuda.current_device()
    resources = {}
    for stage, fn in zip(("forward", "delta", "backward"), _STAGE_KERNELS, strict=True):
        (binary,) = fn.device_caches[device][0].values()
        resources[stage] = (binary.n_regs, binary.n_spills, binary.metadata.shared)
    return resources


def report_stage_times(metrics: dict) -> None:
    """On job 33's six call shapes: FlexAttention's forward and backward, and the kernel's forward, delta and
    backward on each forward tiles (``kernel`` the 64 tiles, ``wide_key_blocks`` the default), each with the far-block
    loop as the layer's call takes it, each total over FlexAttention's and its binaries' registers, spills and shared
    memory. Recorded alone, asserting nothing; :func:`check_wide_forward_no_slower_than_narrow` reads the forwards."""
    for case in _TIMED_CASES:
        inputs = _stage_inputs(case)
        scale = case.heads[2] ** -0.5
        flex_forward, flex_backward = _flex_milliseconds(inputs, scale)
        shape = _shape(case)
        metrics[f"stage_flex_{shape}_forward_ms"] = flex_forward
        metrics[f"stage_flex_{shape}_backward_ms"] = flex_backward
        line = [f"flex {flex_forward:.2f} + {flex_backward:.2f}"]
        far_loop = attention.uses_far_block_loop(case.window, case.heads[3])
        for arm, config in (("kernel", kernel.FORWARD_CONFIG), ("wide_key_blocks", kernel.WIDE_FORWARD_CONFIG)):
            times, resources = _kernel_stage_milliseconds(inputs, scale, config, far_loop)
            for stage, ms in times.items():
                metrics[f"stage_{arm}_{shape}_{stage}_ms"] = ms
                registers, spills, shared = resources[stage]
                metrics[f"stage_{arm}_{stage}_registers"], metrics[f"stage_{arm}_{stage}_spills"] = registers, spills
                metrics[f"stage_{arm}_{stage}_shared_bytes"] = shared
            ratio = sum(times.values()) / (flex_forward + flex_backward)
            metrics[f"stage_ratio_{arm}_{shape}"] = ratio
            metrics[f"stage_forward_ratio_{arm}_{shape}"] = times["forward"] / flex_forward
            metrics[f"stage_backward_ratio_{arm}_{shape}"] = (times["delta"] + times["backward"]) / flex_backward
            line.append(
                f"{arm} {times['forward']:.2f} + {times['delta']:.2f} + {times['backward']:.2f} ({ratio:.3f}; "
                f"registers, spills and shared bytes {resources})"
            )
        log(f"  {case.label()} ms (forward + delta + backward): " + "; ".join(line))
        torch.cuda.empty_cache()


def check_wide_forward_no_slower_than_narrow(metrics: dict) -> None:
    """On each of job 33's six call shapes, the kernel's forward on the wide tiles takes at most ``WIDE_FORWARD_RATIO``
    of its time on the 64 tiles, both with the far-block loop as the layer's call takes it, as
    :func:`report_stage_times` timed them (the median of ``TIMED_LAUNCHES``)."""
    failures = []
    for case in _TIMED_CASES:
        shape = _shape(case)
        wide = metrics[f"stage_wide_key_blocks_{shape}_forward_ms"]
        narrow = metrics[f"stage_kernel_{shape}_forward_ms"]
        metrics[f"stage_forward_wide_over_narrow_{shape}"] = wide / narrow
        log(f"  {case.label()} forward ms, wide / 64 tiles: {wide:.3f} / {narrow:.3f} ({wide / narrow:.3f})")
        if wide > WIDE_FORWARD_RATIO * narrow:
            failures.append(f"{case.label()}: the wide forward takes {wide / narrow:.3f} of the 64 tiles' time")
    assert not failures, f"{len(failures)} failure(s), the first: {failures[0]}"


def _layer_variants(case: _Case, setting: str) -> set:
    """The kernel variants a forward-only layer call of ``case`` notes with the far-block switch at ``setting``."""
    noted = set()
    with flag(FAR_BLOCKS, setting), mock.patch.object(kernel, "_note_variant", noted.add), torch.no_grad():
        _call(case, {name: t.detach() for name, t in _leaves(case, 0).items()})
    return noted


def check_far_block_loop_pays(metrics: dict) -> None:
    """On job 33's sliding shapes, a layer call takes the same kernel variant with the far-block switch on and off,
    the binary without the loop. On global rows (1,024 tokens, one and five; 4,096; 8,192, one and two; 16,384), both
    arms on the default forward tiles (:func:`_resolve_forward_config`): the kernel's stages with the forward's
    far-block loop and without it, the forward binaries' registers, spills and shared memory, then the forward alone
    over ``FAR_TIMING_ROUNDS`` rounds that alternate the two, its median per arm, the milliseconds saved and the spread
    of the rounds' ratios. The row of 16,384 tokens saves at least ``FAR_FORWARD_SAVING_MS``, and a global call holding
    no far block takes at most ``FAR_SHORT_MS_PER_1024_TOKENS`` more per 1,024 of its tokens with the loop than
    without it."""
    failures = []
    for case in (case for case in _TIMED_CASES if case.window is not None):
        on, off = _layer_variants(case, "1"), _layer_variants(case, "0")
        metrics[f"stage_far_same_binary_{_shape(case)}"] = float(on == off)
        if on != off:
            failures.append(f"{case.label()}: a sliding layer's call takes {sorted(on)} on, {sorted(off)} off")
    global_cases = (
        _Case(MINI, 1, 1024, None),
        _Case(MINI, 5, 1024, None),
        _Case(MINI, 1, 4096, None),
        _Case(MINI, 1, 8192, None),
        _Case(MINI, 2, 8192, None),
        _Case(MINI, 1, 16384, None),
    )
    config = attention._resolve_forward_config()
    log(f"  far-block loop timed on the forward tiles {config}")
    for case in global_cases:
        inputs = _stage_inputs(case)
        scale = case.heads[2] ** -0.5
        shape = _shape(case)
        far = bool(_far_block_counts(inputs["kernel_masks"][0], case.heads[3]).any())
        resources, rounds = {}, {"off": [], "on": []}
        arms = (("off", False), ("on", True))
        for arm, far_loop in arms:
            times, resources[arm] = _kernel_stage_milliseconds(inputs, scale, config, far_loop)
            for stage, ms in times.items():
                metrics[f"stage_far_{arm}_{shape}_{stage}_ms"] = ms
            for name, value in zip(("registers", "spills", "shared"), resources[arm]["forward"], strict=True):
                metrics[f"stage_far_{arm}_forward_{name}"] = value
        forwards = {arm: _kernel_forward(inputs, scale, config, far_loop, []) for arm, far_loop in arms}
        for _ in range(FAR_TIMING_ROUNDS):
            for arm, forward_call in forwards.items():
                rounds[arm].append(_milliseconds(forward_call))
        forward = {arm: statistics.median(times) for arm, times in rounds.items()}
        spread = [on / off for on, off in zip(rounds["on"], rounds["off"], strict=True)]
        saved, ratio = forward["off"] - forward["on"], forward["on"] / forward["off"]
        metrics[f"stage_far_saved_{shape}_forward_ms"] = saved
        metrics[f"stage_far_ratio_{shape}_forward"] = ratio
        metrics[f"stage_far_ratio_{shape}_forward_least"] = min(spread)
        metrics[f"stage_far_ratio_{shape}_forward_most"] = max(spread)
        log(
            f"  {case.label()} {'with' if far else 'without'} far blocks, forward ms off / on, median of "
            f"{FAR_TIMING_ROUNDS} alternating rounds: {forward['off']:.3f} / {forward['on']:.3f} ({ratio:.3f}, rounds "
            f"{min(spread):.3f}-{max(spread):.3f}, {saved:.2f} saved); forward registers, spills and shared memory "
            f"{resources['off']['forward']} / {resources['on']['forward']}"
        )
        extra, budget = -saved, FAR_SHORT_MS_PER_1024_TOKENS * case.batch * case.length / 1024
        if not far and extra > budget:
            failures.append(
                f"{case.label()}: with no far block the loop adds {extra:.3f} ms to the forward, past {budget:.3f} ms"
            )
        if case == _Case(MINI, 1, 16384, None) and saved < FAR_FORWARD_SAVING_MS:
            failures.append(f"{case.label()}: the loop saves {saved:.2f} ms of the forward")
        torch.cuda.empty_cache()
    assert not failures, f"{len(failures)} failure(s), the first: {failures[0]}"


def report_sink_scaling_times(metrics: dict) -> None:
    """The sink scaling's forward and backward over a call of 4096x5's and 1024x1's shapes, on torch's chain and on
    the two launches, in milliseconds. Red when the launches are not the faster at 4096x5; 1024x1's are reported."""
    for rows, length in ((5, 4096), (1, 1024)):
        out, lse, sinks, generator = _sink_inputs(rows, length, length, torch.bfloat16, special=False)
        grad = torch.randn(rows, length, MINI[0], MINI[2], device=DEV, generator=generator).to(torch.bfloat16)
        leaves = [t.requires_grad_() for t in (out, lse, sinks)]
        times = {}
        for on_kernel in (False, True):

            def step(on_kernel=on_kernel):
                torch.autograd.grad(attention._sink_scaled(*leaves, length, kernel=on_kernel), leaves, grad)

            times[on_kernel] = _milliseconds(step)
        metrics[f"sink_scaling_{rows}x{length}_torch_ms"], metrics[f"sink_scaling_{rows}x{length}_ms"] = times.values()
        log(f"  sink scaling {rows}x{length}: torch's chain {times[False]:.3f} ms, the launches {times[True]:.3f} ms")
        # At 1024x1 the events time the host's launches mostly, which the comparison would read as the kernels'.
        if rows * length >= 4096 * 5:
            assert times[True] < times[False], f"{rows}x{length}: the launches take {times[True]:.3f} ms"
        torch.cuda.empty_cache()


def report_layer_call_profiles(metrics: dict) -> None:
    """One layer call of each ``_PROFILED_CASES`` case on each path under the profiler, past ``WARMUP_LAUNCHES``: its
    GPU kernel time and launches, and its kernels by GPU time, to set against the layer call's timed milliseconds and
    its stages'. Recorded alone, asserting nothing."""
    for case in _PROFILED_CASES:
        leaves = _leaves(case, 0)
        trained = [t for t in leaves.values() if t.requires_grad]
        weights = _weights(case, 0)
        for path, on_kernel in (("kernel", True), ("flex", False)):
            with flag(KERNEL, "1" if on_kernel else "0"):
                for _ in range(WARMUP_LAUNCHES):
                    torch.autograd.grad(_call(case, leaves).float(), trained, weights)
                torch.cuda.synchronize()
                with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as profile:
                    torch.autograd.grad(_call(case, leaves).float(), trained, weights)
                    torch.cuda.synchronize()
            kernels = [
                event for event in profile.key_averages() if event.device_type == torch.autograd.DeviceType.CUDA
            ]
            kernels.sort(key=lambda event: event.self_device_time_total, reverse=True)
            total_ms = sum(event.self_device_time_total for event in kernels) / 1000
            launches = sum(event.count for event in kernels)
            metrics[f"layer_profile_{_shape(case)}_{path}_kernel_ms"] = total_ms
            metrics[f"layer_profile_{_shape(case)}_{path}_launches"] = launches
            listed = ", ".join(
                f"{event.key[:60]} x{event.count} {event.self_device_time_total / 1000:.3f}"
                for event in kernels[:PROFILED_KERNELS]
            )
            log(f"  {case.label()} {path}: kernels {total_ms:.2f} ms in {launches} launches; {listed}")
        torch.cuda.empty_cache()


def _model_run(model, input_ids, attention_mask) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    model.zero_grad(set_to_none=True)
    logits = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).logits
    (logits.float().square().mean(-1) * attention_mask).sum().backward()
    grads = {name: p.grad.detach().double() for name, p in model.named_parameters() if p.grad is not None}
    return logits.detach().double(), grads


@functools.cache
def _tiny_mini_runs(length: int) -> dict:
    """The tiny Inkling-2-Mini model, whose looped layers run three times, forward and backward on two rows of
    ``length`` tokens, the second left-padded: its fp32 eager run, and in bf16 its run on the kernel's 64 tiles with
    the far-block loop off (``"1"``), on its default, the wide tiles with the loop on (``"wide"``), on the default
    scaling by the sinks on torch's ops (``"wide_torch_sinks"``) and on FlexAttention (``"0"``), each with the logits,
    every parameter gradient and the counts of its Mini attention modules' calls (``layer``, by a forward pre-hook) and
    of each path's entry points (:data:`_COUNTED_PATHS`)."""
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_FAMILIES[MINI_FAMILY])
    excite_messages(model)
    model = model.to(DEV)
    generator = torch.Generator(device=DEV).manual_seed(1)
    input_ids = torch.randint(3, model.config.vocab_size, (2, length), device=DEV, generator=generator)
    attention_mask = torch.ones_like(input_ids)
    attention_mask[1, :7] = 0
    real = attention_mask.bool()
    model.config._attn_implementation = "eager"
    reference_logits, reference_grads = _model_run(model, input_ids, attention_mask)
    bf16 = copy.deepcopy(model).to(torch.bfloat16)
    bf16.config._attn_implementation = INKLING2_RELATIVE_FLEX
    runs = {"eager": (reference_logits, reference_grads, None), "real": real}
    # (run, the kernel's switch, the wide tiles', the far-block loop's, the sink launches').
    for setting, on_kernel, wide, far, sink in (
        ("1", "1", "0", "0", "1"),
        ("wide", "1", "1", "1", "1"),
        ("wide_torch_sinks", "1", "1", "1", "0"),
        ("0", "0", "0", "0", "1"),
    ):
        with (
            _counted_paths() as counts,
            flag(KERNEL, on_kernel),
            flag(WIDE, wide),
            flag(FAR_BLOCKS, far),
            flag(SINK, sink),
        ):
            hooks = [
                module.register_forward_pre_hook(lambda *_: counts.update(["layer"]))
                for module in bf16.modules()
                if isinstance(module, attention._MINI_ATTENTION_CLASSES)
            ]
            logits, grads = _model_run(bf16, input_ids, attention_mask)
            for hook in hooks:
                hook.remove()
        runs[setting] = (logits, grads, dict(counts))
    return runs


def check_model_layers_take_the_kernel_by_the_flag(metrics: dict) -> None:
    """Every attention call of the tiny Inkling-2-Mini model, forward and backward, runs the kernel with the flag on,
    one kernel call each, and none runs FlexAttention; with the flag off every call runs FlexAttention and none the
    kernel. The calls are counted at the layers' attention modules and at each path's entry points, so a call that
    falls back without a word shows as a count on the other path. Both row lengths of ``TINY_LENGTHS``."""
    for length in TINY_LENGTHS:
        runs = _tiny_mini_runs(length)
        on, off = runs["1"][2], runs["0"][2]
        log(f"  {length} tokens: calls by path, flag on {on}, off {off}")
        metrics[f"tiny_{length}_layer_calls"] = on.get("layer", 0)
        metrics[f"tiny_{length}_kernel_calls"] = on.get("kernel_call", 0)
        layers = on.get("layer", 0)
        assert layers and on.get("kernel_layer") == layers and on.get("kernel_call") == layers, on
        assert not on.get("flex_layer") and not on.get("flex_call"), on
        assert off.get("layer") == layers and off.get("flex_layer") == layers, off
        assert off.get("flex_call", 0) >= layers and not off.get("kernel_layer") and not off.get("kernel_call"), off


def check_tiny_mini_on_the_kernel_matches_flex(metrics: dict) -> None:
    """On rows of 48 tokens, whose padding reaches the shortest call's padded tail, the tiny Inkling-2-Mini model's
    bf16 logits and every parameter gradient on the kernel's 64 tiles with the far-block loop off equal FlexAttention's
    in every bit; where one differs, its root-mean-square distance from the fp32 eager run within ``RMS_RATIO`` of
    FlexAttention's, or under the floor, is rounding, and past it a fault, reported apart."""
    runs = _tiny_mini_runs(TINY_LENGTHS[0])
    (reference_logits, reference_grads, _), real = runs["eager"], runs["real"]
    errors, outputs = {}, {}
    for setting in ("1", "0"):
        logits, grads, _ = runs[setting]
        outputs[setting] = {"logits": logits, **grads}
        errors[setting] = {"logits": _rms_error(logits[real], reference_logits[real])}
        errors[setting].update({name: _rms_error(grads[name], reference_grads[name]) for name in reference_grads})
    differing = [
        name for name in outputs["1"] if not torch.equal(_bits(outputs["1"][name]), _bits(outputs["0"][name]))
    ]
    metrics["tiny_kernel_flex_differing_tensors"] = len(differing)
    kernel_errors, flex_errors = errors["1"], errors["0"]
    ratios = {name: kernel_errors[name] / max(flex_errors[name], 1e-12) for name in kernel_errors}
    worst = max(ratios, key=ratios.get)
    metrics["tiny_logits_kernel_over_flex"] = ratios["logits"]
    metrics["tiny_worst_kernel_over_flex"] = ratios[worst]
    log(
        f"  rms from fp32 eager: logits kernel {kernel_errors['logits']:.2e} FlexAttention {flex_errors['logits']:.2e};"
        f" worst ratio {ratios[worst]:.3f} ({worst}: kernel {kernel_errors[worst]:.2e} FlexAttention "
        f"{flex_errors[worst]:.2e}); {len(differing)} of {len(outputs['1'])} tensors differ from FlexAttention's"
    )
    faults = [
        name
        for name in kernel_errors
        if kernel_errors[name] > max(RMS_RATIO * flex_errors[name], RMS_FLOOR[torch.bfloat16])
    ]
    assert not faults, f"{len(faults)} tensor(s) past rounding, the first {faults[0]}"
    assert not differing, f"{len(differing)} tensor(s) differ from FlexAttention's, the first {differing[0]}"


def check_tiny_mini_on_wide_key_blocks_within_flex_error(metrics: dict) -> None:
    """On the default, the wide forward tiles with the far-block loop on, and at both row lengths of ``TINY_LENGTHS``,
    the tiny Inkling-2-Mini model's every attention call runs the kernel, and its bf16 logits and every parameter
    gradient sit within ``MAX_RATIO`` of FlexAttention's root-mean-square distance from its fp32 eager run, or under the
    floor: the rounding the tiles move carries through every later call, so the bound is looser than one call's
    ``RMS_RATIO``, which a broken gradient still passes far beyond."""
    failures = []
    for length in TINY_LENGTHS:
        runs = _tiny_mini_runs(length)
        (reference_logits, reference_grads, _), real = runs["eager"], runs["real"]
        counts = runs["wide"][2]
        assert counts.get("layer") and counts.get("kernel_call") == counts["layer"], (length, counts)
        assert not counts.get("flex_call"), (length, counts)
        errors = {}
        for setting in ("wide", "0"):
            logits, grads, _ = runs[setting]
            errors[setting] = {"logits": _rms_error(logits[real], reference_logits[real])}
            errors[setting].update({name: _rms_error(grads[name], reference_grads[name]) for name in reference_grads})
        ratios = {name: errors["wide"][name] / max(errors["0"][name], 1e-12) for name in errors["wide"]}
        worst = max(ratios, key=ratios.get)
        metrics[f"tiny_{length}_logits_wide_over_flex"] = ratios["logits"]
        metrics[f"tiny_{length}_worst_wide_over_flex"] = ratios[worst]
        log(
            f"  {length} tokens, wide tiles: logits over FlexAttention {ratios['logits']:.3f}; worst ratio "
            f"{ratios[worst]:.3f} ({worst})"
        )
        failures += [
            f"{length} tokens {name}"
            for name in errors["wide"]
            if errors["wide"][name] > max(MAX_RATIO * errors["0"][name], RMS_FLOOR[torch.bfloat16])
        ]
    assert not failures, f"{len(failures)} tensor(s) past the bound, the first {failures[0]}"


def check_wide_key_blocks_and_the_sink_launches_compose(metrics: dict) -> None:
    """On the default, the wide forward tiles with the far-block loop on, and at both row lengths of ``TINY_LENGTHS``,
    the tiny Inkling-2-Mini model's logits and every parameter gradient are the same bits with the sink scaling on its
    launches and on torch's ops: the launches are torch's chain on whatever output the forward hands them. The premise,
    on the 200-token rows: the default moves some tensor off the bits of the 64 tiles with the loop off, so the
    comparison is not the 64 tiles' over again."""
    differing, moved = [], {}
    for length in TINY_LENGTHS:
        runs = _tiny_mini_runs(length)
        outputs = {
            setting: {"logits": runs[setting][0], **runs[setting][1]} for setting in ("wide", "wide_torch_sinks", "1")
        }
        differing += [
            f"{length} tokens {name}"
            for name in outputs["wide"]
            if not torch.equal(_bits(outputs["wide"][name]), _bits(outputs["wide_torch_sinks"][name]))
        ]
        moved[length] = sum(
            not torch.equal(_bits(outputs["wide"][name]), _bits(outputs["1"][name])) for name in outputs["wide"]
        )
        metrics[f"tiny_{length}_wide_moved_tensors"] = moved[length]
    metrics["tiny_wide_sink_launch_differing_tensors"] = len(differing)
    log(
        f"  wide tiles: tensors off the 64 tiles' bits by length {moved}; sink launches against torch's ops {differing}"
    )
    assert moved[TINY_LENGTHS[-1]], f"premise: the wide tiles left every tensor of {TINY_LENGTHS[-1]} tokens unmoved"
    assert not differing, f"{len(differing)} tensor(s) differ with the sink launches, the first {differing[0]}"


@gpu_test_main(exact_world_size=1, prefix="inkling2_relative_attention", partial_state=False)
def run(ctx) -> dict:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--part", choices=("checks", "timing"), default="checks")
    part = parser.parse_args().part
    if not is_hopper_gpu():
        # The launcher reads exit 0 with a SKIP line as a skip.
        log("SKIP: Inkling-2-Mini's relative-attention kernel runs on Hopper alone")
        sys.exit(0)
    apply_inkling2_patches()
    register_inkling2_relative_flex()
    checks: dict[str, bool] = {}
    metrics: dict[str, float] = {}
    if part == "timing":
        record_check(checks, "stage_times_reported", lambda: report_stage_times(metrics))
        record_check(
            checks, "wide_forward_no_slower_than_narrow", lambda: check_wide_forward_no_slower_than_narrow(metrics)
        )
        record_check(checks, "far_block_loop_pays", lambda: check_far_block_loop_pays(metrics))
        record_check(checks, "layer_call_profiles_reported", lambda: report_layer_call_profiles(metrics))
        record_check(checks, "sink_scaling_times_reported", lambda: report_sink_scaling_times(metrics))
        record_check(
            checks, "no_slower_and_no_higher_than_flex", lambda: check_no_slower_and_no_higher_than_flex(metrics)
        )
        return {"checks": checks, "metrics": metrics}
    # The warm-up check first: an earlier check's calls would compile the signature before it counts.
    record_check(checks, "warmed_calls_compile_nothing", lambda: check_warmed_calls_compile_nothing(metrics))
    record_check(
        checks,
        "training_steps_compile_nothing_past_the_warm_up",
        lambda: check_training_steps_compile_nothing_past_the_warm_up(metrics),
    )
    record_check(
        checks, "the_warm_up_compiles_what_a_step_takes", lambda: check_the_warm_up_compiles_what_a_step_takes(metrics)
    )
    record_check(
        checks, "mini_calls_take_the_kernel_by_the_flag", lambda: check_mini_calls_take_the_kernel_by_the_flag(metrics)
    )
    record_check(checks, "kernel_matches_flex_bit_for_bit", lambda: check_kernel_matches_flex_bit_for_bit(metrics))
    record_check(checks, "wide_key_blocks_within_flex_error", lambda: check_wide_key_blocks_within_flex_error(metrics))
    record_check(
        checks,
        "far_block_loop_moves_far_rows_by_rounding_alone",
        lambda: check_far_block_loop_moves_far_rows_by_rounding_alone(metrics),
    )
    record_check(checks, "far_block_count_matches_the_masks", lambda: check_far_block_count_matches_the_masks(metrics))
    record_check(
        checks,
        "relative_gradient_zero_where_no_score_reaches",
        lambda: check_relative_gradient_zero_where_no_score_reaches(metrics),
    )
    record_check(checks, "rows_in_one_call_match_rows_alone", lambda: check_rows_in_one_call_match_rows_alone(metrics))
    record_check(checks, "repeat_gives_the_same_bits", lambda: check_repeat_gives_the_same_bits(metrics))
    record_check(
        checks, "sink_scaling_is_torchs_bit_for_bit", lambda: check_sink_scaling_is_torchs_bit_for_bit(metrics)
    )
    record_check(
        checks,
        "binaries_carry_the_pinned_configuration",
        lambda: check_binaries_carry_the_pinned_configuration(metrics),
    )
    record_check(
        checks,
        "model_layers_take_the_kernel_by_the_flag",
        lambda: check_model_layers_take_the_kernel_by_the_flag(metrics),
    )
    record_check(
        checks,
        "tiny_mini_on_the_kernel_matches_flex",
        lambda: check_tiny_mini_on_the_kernel_matches_flex(metrics),
    )
    record_check(
        checks,
        "tiny_mini_on_wide_key_blocks_within_flex_error",
        lambda: check_tiny_mini_on_wide_key_blocks_within_flex_error(metrics),
    )
    record_check(
        checks,
        "wide_key_blocks_and_the_sink_launches_compose",
        lambda: check_wide_key_blocks_and_the_sink_launches_compose(metrics),
    )
    return {"checks": checks, "metrics": metrics}


if __name__ == "__main__":
    run()
