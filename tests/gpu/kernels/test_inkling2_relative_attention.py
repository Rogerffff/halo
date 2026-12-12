#!/usr/bin/env python
"""Inkling-2-Mini's relative-attention kernel on Hopper (``--part checks``, the default): Mini's 16-bit calls run it,
one call over the batch, and with ``HALO_INKLING2_ATTENTION_KERNEL`` off FlexAttention, in a direct call and in every
attention call of the tiny Inkling-2-Mini model; its output and input gradients equal FlexAttention's in every bit
over short, padded, packed, windowed, global, frozen and several-row calls, and over a call of special values but for
relative-logit gradient entries FlexAttention holds as +0 where the kernel holds an fp32 subnormal rounded to bf16, and
so do the tiny model's logits and gradients; the relative-logit gradient is zero wherever no score reaches it; a batch
in one call gives each row
alone, and a repeat the same bits; the sink scaling on its two launches is torch's chain's in every bit and stride;
after the load-time warm-up no call compiles or warns, nor do the training steps of the tiny Mini model in the 1-GPU
LoRA recipe's form, warmed as a load warms it. ``--part timing``: on Mini's call shapes, a layer call no
slower than on FlexAttention and peaking no higher, each stage's time beside FlexAttention's, the kernels of a
profiled layer call on each path, and the sink scaling's time on its launches and on torch's ops."""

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
# Timed launches: untimed ones first, past compilation and the allocator's first requests, then the median of these.
WARMUP_LAUNCHES = 3
TIMED_LAUNCHES = 10
# Kernels listed per profiled layer call, by GPU time.
PROFILED_KERNELS = 12
# FlexAttention's options for the kernel's own launches, the reference its bits are held to: the forward's queries,
# warps and stages and the backward's tiles, the key block and the backward's warps and stages left to FlexAttention,
# which picks the kernel's.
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
    over the kernel's calls and block masks, on its tiles, the relative logits read in its layout, every input a leaf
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


def _direct(case: _Case, seed: int, rows: slice | None = None) -> dict[str, torch.Tensor]:
    """The kernel called directly on ``rows`` of ``case``, ``[batch, length]`` bounds of its own: output, normalizer and
    input gradients."""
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
    query, key, value = (leaves[name].transpose(1, 2).contiguous() for name in ("query", "key", "value"))
    out, lse = kernel.relative_attention(query, key, value, leaves["relative"], masks, case.heads[2] ** -0.5)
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


def _flushed_by_flex(got: torch.Tensor, flex: torch.Tensor) -> torch.Tensor:
    """Where ``got`` is nonzero in its bits with a magnitude at most its dtype's smallest normal, as an fp32 subnormal
    rounds to the input dtype (a subnormal, the smallest normal or -0), and FlexAttention's ``flex`` is +0."""
    tiny = got.float().abs() <= torch.finfo(got.dtype).smallest_normal
    return tiny & (_bits(flex) == 0) & (_bits(got) != 0)


def check_kernel_matches_flex_bit_for_bit(metrics: dict) -> None:
    """Each case runs the kernel (a premise counted at the entry points), and its output and input gradients on it
    equal FlexAttention's in every bit, zero signs included, FlexAttention run on the kernel's tiles over its calls and
    reading the relative logits in its layout (``_flex_reference``):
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
        with _counted_paths() as paths:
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
            rms, largest = _rms_error(on[name], expected), _gap(on[name], expected)
            flex_rms, flex_largest = _rms_error(off[name], expected), _gap(off[name], expected)
            worst["rms"] = max(worst["rms"], rms / max(flex_rms, 1e-12))
            worst["max"] = max(worst["max"], largest / max(flex_largest, 1e-12))
            worst["gap"] = max(worst["gap"], _gap(on[name], off[name]))
            if rms > max(RMS_RATIO * flex_rms, RMS_FLOOR[case.dtype]) or largest > max(
                MAX_RATIO * flex_largest, MAX_FLOOR[case.dtype]
            ):
                failures.append(
                    f"{case.label()} {name}: past rounding, kernel rms {rms:.2e} max {largest:.2e}, FlexAttention rms "
                    f"{flex_rms:.2e} max {flex_largest:.2e}"
                )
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
    call = attention._WarmupCall(*MINI, MINI[2] ** -0.5, True)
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
    """Every binary the checks before compiled runs the pinned warps and stages: no launch picked its own."""
    device = torch.cuda.current_device()
    forward, backward = kernel.FORWARD_CONFIG, kernel.BACKWARD_CONFIG
    expected = {
        kernel._forward_kernel: (forward.warps, forward.stages),
        kernel._delta_kernel: (backward.delta_warps, None),
        kernel._backward_kernel: (backward.warps, backward.stages),
        kernel._sink_scale_kernel: (backward.delta_warps, None),
        kernel._sink_scale_backward_kernel: (backward.delta_warps, None),
    }
    found = {}
    for fn, (warps, stages) in expected.items():
        binaries = list(fn.device_caches[device][0].values())
        found[fn.fn.__name__] = sorted({(b.metadata.num_warps, b.metadata.num_stages) for b in binaries})
        assert binaries, f"premise: {fn.fn.__name__} compiled no binary"
        for binary in binaries:
            assert binary.metadata.num_warps == warps, (fn.fn.__name__, binary.metadata.num_warps)
            assert stages is None or binary.metadata.num_stages == stages, (fn.fn.__name__, binary.metadata.num_stages)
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
    """On job 33's six call shapes the kernel's layer call, forward and backward, takes at most ``TIME_RATIO`` of
    FlexAttention's time and peaks no higher."""
    failures = []
    for case in _TIMED_CASES:
        times, peaks = {}, {}
        for on_kernel in (True, False):
            times[on_kernel] = _layer_milliseconds(case, on_kernel)
            torch.cuda.reset_peak_memory_stats()
            base = torch.cuda.memory_allocated()
            _run(case, on_kernel)
            peaks[on_kernel] = torch.cuda.max_memory_allocated() - base
            torch.cuda.empty_cache()
        ratio = times[True] / times[False]
        metrics[f"time_ratio_{_shape(case)}"] = ratio
        log(
            f"  {case.label()}: {times[True]:.2f} / {times[False]:.2f} ms ({ratio:.3f}), peak "
            f"{peaks[True] / 2**20:.0f} / {peaks[False] / 2**20:.0f} MiB"
        )
        if ratio > TIME_RATIO:
            failures.append(f"{case.label()}: {ratio:.3f} of FlexAttention's time")
        if peaks[True] > peaks[False]:
            failures.append(f"{case.label()}: peaks {(peaks[True] - peaks[False]) / 2**20:.0f} MiB higher")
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


def _kernel_stage_milliseconds(inputs: dict, scale: float) -> dict:
    """The kernel's forward, delta and backward milliseconds over the call's rows, as Mini's calls run it."""
    calls = inputs["kernel_masks"]
    rows = calls[0].first.shape[0]
    pieces = list(
        zip(*(inputs[name].split(rows) for name in ("query", "key", "value", "bias", "grad_out")), strict=True)
    )
    lists = [kernel._mask_tensors(masks.block_mask) for masks in calls]
    saved = []

    def forward():
        saved.clear()
        for masks, mask_lists, (query, key, value, bias, _) in zip(calls, lists, pieces, strict=True):
            out, lse2, _ = kernel._forward(query, key, value, bias, masks.first, masks.valid, mask_lists[:4], scale)
            saved.append((out, lse2))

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


def _binary_resources() -> dict[str, tuple[int, int]]:
    """Each stage kernel's one binary compiled since the caches were cleared: its registers per thread and spills."""
    device = torch.cuda.current_device()
    resources = {}
    for stage, fn in zip(("forward", "delta", "backward"), _STAGE_KERNELS, strict=True):
        (binary,) = fn.device_caches[device][0].values()
        resources[stage] = (binary.n_regs, binary.n_spills)
    return resources


def report_stage_times(metrics: dict) -> None:
    """On job 33's six call shapes: FlexAttention's forward and backward, and the kernel's forward, delta and
    backward, its total over FlexAttention's and its binaries' registers and spills. Recorded alone, asserting
    nothing."""
    for case in _TIMED_CASES:
        inputs = _stage_inputs(case)
        scale = case.heads[2] ** -0.5
        flex_forward, flex_backward = _flex_milliseconds(inputs, scale)
        shape = _shape(case)
        metrics[f"stage_flex_{shape}_forward_ms"] = flex_forward
        metrics[f"stage_flex_{shape}_backward_ms"] = flex_backward
        line = [f"flex {flex_forward:.2f} + {flex_backward:.2f}"]
        times, resources = _kernel_stage_milliseconds(inputs, scale)
        for stage, ms in times.items():
            metrics[f"stage_kernel_{shape}_{stage}_ms"] = ms
            metrics[f"stage_kernel_{stage}_registers"], metrics[f"stage_kernel_{stage}_spills"] = resources[stage]
        ratio = sum(times.values()) / (flex_forward + flex_backward)
        metrics[f"stage_ratio_kernel_{shape}"] = ratio
        metrics[f"stage_forward_ratio_kernel_{shape}"] = times["forward"] / flex_forward
        metrics[f"stage_backward_ratio_kernel_{shape}"] = (times["delta"] + times["backward"]) / flex_backward
        line.append(
            f"kernel {times['forward']:.2f} + {times['delta']:.2f} + {times['backward']:.2f} ({ratio:.3f}; "
            f"registers and spills {resources})"
        )
        log(f"  {case.label()} ms (forward + delta + backward): " + "; ".join(line))
        torch.cuda.empty_cache()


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
def _tiny_mini_runs() -> dict:
    """The tiny Inkling-2-Mini model, whose looped layers run three times, forward and backward with a left-padded
    row: its fp32 eager run, and in bf16 its run with the kernel's flag on (``"1"``) and off (``"0"``), each with
    the logits, every parameter gradient and the counts of its Mini attention modules' calls (``layer``, by a
    forward pre-hook) and of each path's entry points (:data:`_COUNTED_PATHS`)."""
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_FAMILIES[MINI_FAMILY])
    excite_messages(model)
    model = model.to(DEV)
    generator = torch.Generator(device=DEV).manual_seed(1)
    input_ids = torch.randint(3, model.config.vocab_size, (2, 48), device=DEV, generator=generator)
    attention_mask = torch.ones_like(input_ids)
    attention_mask[1, :7] = 0
    real = attention_mask.bool()
    model.config._attn_implementation = "eager"
    reference_logits, reference_grads = _model_run(model, input_ids, attention_mask)
    bf16 = copy.deepcopy(model).to(torch.bfloat16)
    bf16.config._attn_implementation = INKLING2_RELATIVE_FLEX
    runs = {"eager": (reference_logits, reference_grads, None), "real": real}
    for setting in ("1", "0"):
        with _counted_paths() as counts, flag(KERNEL, setting):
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
    falls back without a word shows as a count on the other path."""
    runs = _tiny_mini_runs()
    on, off = runs["1"][2], runs["0"][2]
    log(f"  calls by path, flag on {on}, off {off}")
    metrics["tiny_layer_calls"], metrics["tiny_kernel_calls"] = on.get("layer", 0), on.get("kernel_call", 0)
    layers = on.get("layer", 0)
    assert layers and on.get("kernel_layer") == layers and on.get("kernel_call") == layers, on
    assert not on.get("flex_layer") and not on.get("flex_call"), on
    assert off.get("layer") == layers and off.get("flex_layer") == layers and off.get("flex_call", 0) >= layers, off
    assert not off.get("kernel_layer") and not off.get("kernel_call"), off


def check_tiny_mini_on_the_kernel_matches_flex(metrics: dict) -> None:
    """The tiny Inkling-2-Mini model's bf16 logits and every parameter gradient on the kernel equal FlexAttention's
    in every bit; where one differs, its root-mean-square distance from the fp32 eager run within ``RMS_RATIO`` of
    FlexAttention's, or under the floor, is rounding, and past it a fault, reported apart."""
    runs = _tiny_mini_runs()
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
    return {"checks": checks, "metrics": metrics}


if __name__ == "__main__":
    run()
