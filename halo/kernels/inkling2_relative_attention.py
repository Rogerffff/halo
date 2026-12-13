# Derived from PyTorch 2.11.0's FlexAttention Triton templates (torch/_inductor/kernel/flex/templates/common.py.jinja,
# flex_attention.py.jinja, flex_backwards.py.jinja and utilities.py.jinja) and the delta and captured-gradient steps of
# its backward lowering (torch/_inductor/kernel/flex/flex_attention.py), specialized to Inkling 2's relative-logit
# score modification and block mask. PyTorch's license, which these portions stay under:
#
# From PyTorch:
#
# Copyright (c) 2016-     Facebook, Inc            (Adam Paszke)
# Copyright (c) 2014-     Facebook, Inc            (Soumith Chintala)
# Copyright (c) 2011-2014 Idiap Research Institute (Ronan Collobert)
# Copyright (c) 2012-2014 Deepmind Technologies    (Koray Kavukcuoglu)
# Copyright (c) 2011-2012 NEC Laboratories America (Koray Kavukcuoglu)
# Copyright (c) 2011-2013 NYU                      (Clement Farabet)
# Copyright (c) 2006-2010 NEC Laboratories America (Ronan Collobert, Leon Bottou, Iain Melvin, Jason Weston)
# Copyright (c) 2006      Idiap Research Institute (Samy Bengio)
# Copyright (c) 2001-2004 Idiap Research Institute (Ronan Collobert, Samy Bengio, Johnny Mariethoz)
#
# From Caffe2:
#
# Copyright (c) 2016-present, Facebook Inc. All rights reserved.
#
# All contributions by Facebook:
# Copyright (c) 2016 Facebook Inc.
#
# All contributions by Google:
# Copyright (c) 2015 Google Inc.
# All rights reserved.
#
# All contributions by Yangqing Jia:
# Copyright (c) 2015 Yangqing Jia
# All rights reserved.
#
# All contributions by Kakao Brain:
# Copyright 2019-2020 Kakao Brain
#
# All contributions by Cruise LLC:
# Copyright (c) 2022 Cruise LLC.
# All rights reserved.
#
# All contributions by Tri Dao:
# Copyright (c) 2024 Tri Dao.
# All rights reserved.
#
# All contributions by Arm:
# Copyright (c) 2021, 2023-2025 Arm Limited and/or its affiliates
#
# All contributions from Caffe:
# Copyright(c) 2013, 2014, 2015, the respective contributors
# All rights reserved.
#
# All other contributions:
# Copyright(c) 2015, 2016 the respective contributors
# All rights reserved.
#
# Caffe2 uses a copyright model similar to Caffe: each contributor holds
# copyright over their contributions to Caffe2. The project versioning records
# all such contribution and copyright details. If a contributor wants to further
# mark their specific copyright on a particular contribution, they should
# indicate their copyright solely in the commit message of the change when it is
# committed.
#
# All rights reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# 1. Redistributions of source code must retain the above copyright
#    notice, this list of conditions and the following disclaimer.
#
# 2. Redistributions in binary form must reproduce the above copyright
#    notice, this list of conditions and the following disclaimer in the
#    documentation and/or other materials provided with the distribution.
#
# 3. Neither the names of Facebook, Deepmind Technologies, NYU, NEC Laboratories America
#    and IDIAP Research Institute nor the names of its contributors may be
#    used to endorse or promote products derived from this software without
#    specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
# ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE
# LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
# CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
# SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
# INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
# CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
# ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
# POSSIBILITY OF SUCH DAMAGE.
"""Inkling 2's relative-logit attention as Halo's own Triton kernels, CUDA only: FlexAttention's block-sparse forward
and two-program backward with the relative logits read at ``[rows, q_len, heads, rel_extent]``, their gradient
written once per entry in the input dtype, and every launch on one fixed configuration, so a call over any number of
rows times nothing and accumulates in a fixed order; and the scaling of its output by the sinks, torch's bit for bit."""

from __future__ import annotations

import functools
import logging
from typing import NamedTuple

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable
from torch.nn.attention.flex_attention import BlockMask

from halo.kernels.lowp.fake_quant_triton import mul_rn
from halo.log import warn_once

logger = logging.getLogger(__name__)

# The torch release this module was derived from, and the sha256 of the Inductor sources, under ``torch/_inductor``,
# its values follow: FlexAttention's templates, the lowering whose delta and captured-gradient steps it copies, and
# the heuristics that pick FlexAttention's tiles and its delta reduction's block size. A torch upgrade that changes one
# fails the CPU test pinning them, so the copy is reviewed against the new sources.
TORCH_RELEASE = (2, 11)
TORCH_SOURCE_SHA256 = {
    "kernel/flex/templates/common.py.jinja": "8577cc2b0405a9c1c14050effd3e2496ea2f4189708b2e364a461180ab4cfd3a",
    "kernel/flex/templates/flex_attention.py.jinja": "65e6f2cfea9061759c7900ad81c935d1051f9ca55b2b3df0deeb486671dbb3b3",
    "kernel/flex/templates/flex_backwards.py.jinja": "35ab8356ee243ccf29fc3b7b0e4c98a7c3aec7608b3afec60962329a1777d077",
    "kernel/flex/templates/utilities.py.jinja": "d128a8b647740e91ceefdedf3912caba2925e3383af0a1b56732feed8fa69bfd",
    "kernel/flex/flex_attention.py": "1ed9c8efcf9b4314daaa94c91beb2aadaeb27aaa1e4bfa45258e4aa00c1f93f4",
    "kernel/flex/common.py": "dc50118a7777d2288cc87f26e18a21d09e5a77be6ebffb5f0ee1f3a3b6bebae5",
    "template_heuristics/triton.py": "aba9984bbe085bfabee0ff6309e32dd5d8b5f4f46f83e4b233a2261255d4afe4",
    "runtime/triton_heuristics.py": "99e6cfc5bf5465674f0b6e86053a5ba5797acafbdb661d044e67b16eb5c7b4b1",
}
SUPPORTED_DTYPES = (torch.bfloat16, torch.float16)
# The head widths the GPU test holds to FlexAttention's bits: Inkling-2-Mini's and the tiny Mini model's.
TESTED_HEAD_DIMS = (32, 128)
# Triton's divisibility class: strides (in elements) and pointers (in bytes) that are multiples of this specialize
# alike.
_ALIGNMENT = 16
# The block-mask tile the calls' masks are built at (FlexAttention's default), in both directions.
SPARSE_BLOCK = 128
_SPARSE = tl.constexpr(SPARSE_BLOCK)
# FlexAttention's base-2 softmax constant, and the two its backward lowering converts the normalizer's gradient by.
_RCP_LN2 = tl.constexpr(1.44269504)
_LN2 = tl.constexpr(0.6931471805599453)
_RCP_LN2_EXACT = tl.constexpr(1.4426950408889634)
# Arguments that change per call and need not divide by 16: the length and row count, and the strides of the bounds,
# the block tables and the relative logits' batch rows. Specialized, each divisibility class would compile a binary
# mid-run. Every other stride is a multiple of 16 (``_kernel_layout`` copies a tensor where one is not) and stays
# specialized: its 16-byte alignment lets the tile loads vectorize, and gives the delta reduction the per-row
# summation order of FlexAttention's.
_FORWARD_RUNTIME = [
    "length", "stride_bz", "stride_fz", "stride_nbz", "stride_idxz", "stride_idxm",
]  # fmt: skip
_BACKWARD_RUNTIME = [
    "length", "stride_bz", "stride_fz", "stride_nbz", "stride_idxz", "stride_idxm", "stride_gbz", "stride_qnbz",
    "stride_qidxz", "stride_qidxn",
]  # fmt: skip
_DELTA_RUNTIME = ["rows", "length"]
# The sink scaling's row count, lengths and share strides change with every call; the share's need not divide by 16.
_SINK_RUNTIME = ["rows", "length", "stride_sz", "stride_sh", "stride_sm"]

# The :func:`variant_key` of every signature compiled or warmed.
_compiled_variants: set[tuple] = set()


class ForwardConfig(NamedTuple):
    block_m: int
    block_n: int
    warps: int
    stages: int


class BackwardConfig(NamedTuple):
    block_m1: int
    block_n1: int
    block_m2: int
    block_n2: int
    warps: int
    stages: int
    # Rows of ``[rows, heads, length]`` the delta reduction sums per program, and its warps.
    delta_rows: int
    delta_warps: int


# The launches FlexAttention's template runs on Hopper when handed these tiles: the forward's 64 queries a program on 4
# warps and 2 stages over 64-key blocks, the backward's (32, 128, 128, 32) on the template's sm90 warps and stages, and
# the delta reduction's 8 rows a program, in the class of block sizes Inductor's first-launch timing takes on every bf16
# shape measured. The same operations run in the same order, so a call on them gives the values of FlexAttention on
# these tiles bit for bit, but for a relative-logit gradient entry whose fp32 score gradient is subnormal, which
# FlexAttention holds as +0, and where the forward's far-block loop runs (``_forward_kernel``); and no launch times
# itself.
FORWARD_CONFIG = ForwardConfig(64, 64, 4, 2)
# The wide forward: 128 queries a program over 128-key blocks on 8 warps and 2 stages. Each query's online softmax folds
# its keys in 128-key steps instead of 64, so its output and normalizer differ from the 64 tiles' in rounding.
WIDE_FORWARD_CONFIG = ForwardConfig(128, 128, 8, 2)
BACKWARD_CONFIG = BackwardConfig(32, 128, 128, 32, 8, 3, 8, 4)


class CallMasks(NamedTuple):
    """One call's bounds and block mask: ``first`` and ``valid`` int32 ``[rows, length]`` (``[length]`` under a
    FlexAttention mask without a batch axis), the first key each query reaches and which keys are not padding, and
    ``block_mask`` built from them at :data:`SPARSE_BLOCK`."""

    block_mask: BlockMask
    first: torch.Tensor
    valid: torch.Tensor


def compiled_variants() -> frozenset[tuple]:
    return frozenset(_compiled_variants)


def relative_attention_unsupported(
    dtype: torch.dtype, device: torch.device, heads: int, kv_heads: int, head_dim: int, extent: int
) -> str | None:
    """Why the kernel cannot run this layout, dtype or device, else ``None``."""
    if dtype not in SUPPORTED_DTYPES:
        return f"the relative-attention kernel takes bf16 or fp16 Q/K/V, got {dtype}"
    if head_dim not in TESTED_HEAD_DIMS:
        return f"the relative-attention kernel runs the head widths its GPU test holds, {TESTED_HEAD_DIMS}, got {head_dim}"
    if extent % _ALIGNMENT:
        # The logits' strides are multiples of the extent, so no copy would bring them onto the binaries' alignment.
        return (
            f"the relative-attention kernel needs a relative extent that is a multiple of {_ALIGNMENT}, got {extent}"
        )
    if kv_heads < 1 or heads % kv_heads:
        return f"{heads} query heads do not group over {kv_heads} K/V heads"
    if device.type != "cuda":
        return f"the relative-attention kernel needs a CUDA device, got {device}"
    return None


def relative_attention_refusal(
    query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, bias: torch.Tensor
) -> str | None:
    """Why :func:`relative_attention` refuses these inputs, taken as it takes them, else ``None``, naming no shape:
    inputs in more than one dtype, key and value of different shapes, or relative logits off ``[rows, length, heads,
    rel_extent]`` or strided in their last dimension."""
    if not query.dtype == key.dtype == value.dtype == bias.dtype:
        return (
            f"the relative-attention kernel takes query, key, value and the relative logits in one dtype, got "
            f"{query.dtype}, {key.dtype}, {value.dtype}, {bias.dtype}"
        )
    rows, heads, length, _ = query.shape
    if key.shape != value.shape:
        return "the relative-attention kernel takes key and value of one shape"
    if tuple(bias.shape[:3]) != (rows, length, heads):
        return "the relative-attention kernel takes relative logits [rows, length, heads, rel_extent]"
    if bias.stride(-1) != 1:
        return "the relative-attention kernel takes relative logits contiguous in their last dimension"
    return None


@triton.jit
def _next_block_offset(loop_iter, col_indices, total_blocks, MULTIPLE: tl.constexpr, BLOCK: tl.constexpr):
    """FlexAttention's step to the next tile: within a mask block one tile, past its last tile to the next listed
    block."""
    cur_block_idx = loop_iter // MULTIPLE
    cur_block = tl.load(col_indices + cur_block_idx, eviction_policy="evict_last")
    next_block = tl.load(
        col_indices + cur_block_idx + 1, eviction_policy="evict_last", mask=cur_block_idx + 1 < total_blocks
    )
    needs_jump = (loop_iter + 1) % MULTIPLE == 0
    jump_to_block = (next_block - cur_block) * _SPARSE - (MULTIPLE - 1) * BLOCK
    return jump_to_block * needs_jump + (1 - needs_jump) * BLOCK


@triton.jit
def _scores(qk, m, n, bias_rows, rows, stride_bm, SM_SCALE: tl.constexpr, EXTENT: tl.constexpr):
    """Inkling 2's scores: the scaled products plus the relative logit at each score's distance, none before the query
    or at or past the extent. ``bias_rows`` points at the tile's first query row of logits and ``rows`` are the tile's
    query rows from it, so the offsets stay 32-bit while a row's logits pass 2**31 elements (87,382 tokens on
    Inkling-2-Mini). Each score reads its clamped entry, as FlexAttention's score modification does."""
    distance = m - n
    near = (distance >= 0) & (distance < EXTENT)
    row = bias_rows + rows * stride_bm
    relative = tl.load(row + tl.minimum(tl.maximum(distance, 0), EXTENT - 1))
    return qk * SM_SCALE + tl.where(near, relative.to(tl.float32), 0.0)


@triton.jit
def _reaches(m, n, first_base, valid_base):
    """Inkling 2's mask: causal, from the query's first key (document start or window edge), onto keys not padding."""
    first = tl.load(first_base + m)
    valid = tl.load(valid_base + n)
    return (n <= m) & (n >= first) & (valid > 0)


@triton.jit
def _forward_block(
    q, K, V, bias_rows, rows, first_base, valid_base, acc, l_i, m_i, offs_m, kv_base, stride_kn, stride_vn, stride_bm,
    length, SM_SCALE: tl.constexpr, EXTENT: tl.constexpr, HEAD_DIM: tl.constexpr, BLOCK_N: tl.constexpr,
    IS_FULL_BLOCKS: tl.constexpr, RELATIVE: tl.constexpr,
):  # fmt: skip
    offs_d = tl.arange(0, HEAD_DIM)
    offs_n = kv_base + tl.arange(0, BLOCK_N)
    k = tl.load(K + offs_n[:, None] * stride_kn + offs_d[None, :], mask=offs_n[:, None] < length, other=0.0)
    qk = tl.dot(q, tl.trans(k))
    m = offs_m[:, None] % length
    n = offs_n[None, :] % length
    # Off ``RELATIVE`` every score lies at or past the extent, where ``_scores`` contracts its multiply and an exact zero
    # into one FMA: the same instruction on the same operands.
    scores = _scores(qk, m, n, bias_rows, rows, stride_bm, SM_SCALE, EXTENT) if RELATIVE else tl.fma(qk, SM_SCALE, 0.0)
    scores = tl.where(offs_n[None, :] < length, scores, float("-inf"))
    if not IS_FULL_BLOCKS:
        reach = _reaches(m, n, first_base, valid_base)
        reach = tl.where(offs_n[None, :] < length, reach, False)
        scores = tl.where(reach, scores, float("-inf"))
    scores *= _RCP_LN2
    m_ij = tl.maximum(m_i, tl.max(scores, 1))
    m_ij_masked = tl.where(m_ij == float("-inf"), 0, m_ij)
    alpha = tl.math.exp2(m_i - m_ij_masked)
    p = tl.math.exp2(scores - m_ij_masked[:, None])
    l_i = l_i * alpha + tl.sum(p, 1)
    acc = acc * alpha[:, None]
    v = tl.load(V + offs_n[:, None] * stride_vn + offs_d[None, :], mask=offs_n[:, None] < length, other=0.0)
    acc = tl.dot(p.to(q.dtype), v, acc)
    return acc, l_i, m_ij


@triton.jit
def _far_blocks(kv_indices, kv_num_blocks, sparse_row, FAR_OFFSET: tl.constexpr):
    """How many of the ``kv_num_blocks`` key blocks listed, ascending, for the queries of mask row ``sparse_row`` lie
    ``FAR_OFFSET`` or more blocks before it, each of their scores at or past the extent: the list's leading blocks.
    When the first is near, none is far, and the list is read no further."""
    READ: tl.constexpr = 128
    last_far = sparse_row - FAR_OFFSET
    searched = tl.where(tl.load(kv_indices) <= last_far, kv_num_blocks, 0)
    count = 0
    for start in range(0, searched, READ):
        offs = start + tl.arange(0, READ)
        listed = offs < searched
        blocks = tl.load(kv_indices + offs, mask=listed, other=0)
        count += tl.sum((listed & (blocks <= last_far)).to(tl.int32), 0)
    return count


@triton.jit
def _forward_blocks(
    q, K, V, bias_rows, rows, first_base, valid_base, acc, l_i, m_i, offs_m, kv_indices, kv_num_blocks, far_blocks,
    stride_kn, stride_vn, stride_bm, length, SM_SCALE: tl.constexpr, EXTENT: tl.constexpr, HEAD_DIM: tl.constexpr,
    BLOCK_N: tl.constexpr,
    IS_FULL_BLOCKS: tl.constexpr, FAR_OFFSET: tl.constexpr,
):  # fmt: skip
    MULTIPLE: tl.constexpr = _SPARSE // BLOCK_N
    kv_start = tl.load(kv_indices) * _SPARSE
    block_n_end = tl.minimum(kv_num_blocks * MULTIPLE, tl.maximum(tl.cdiv(length, BLOCK_N), 1))
    kv_offset = 0
    near_start = 0
    if FAR_OFFSET > 0:
        # The list's first ``far_blocks`` blocks, every score past the extent, step first and read no relative logit;
        # the rest step on from where they stop, so the tiles run in the list's order either way. The far loop sums
        # each tile's row in its own reduction layout, another order than the loop below, so the normalizer differs in
        # rounding.
        near_start = tl.minimum(far_blocks * MULTIPLE, block_n_end)
        for start_n in range(0, near_start):
            acc, l_i, m_i = _forward_block(
                q, K, V, bias_rows, rows, first_base, valid_base, acc, l_i, m_i, offs_m, kv_start + kv_offset,
                stride_kn, stride_vn, stride_bm, length, SM_SCALE, EXTENT, HEAD_DIM, BLOCK_N, IS_FULL_BLOCKS,
                RELATIVE=False,
            )  # fmt: skip
            kv_offset += _next_block_offset(start_n, kv_indices, kv_num_blocks, MULTIPLE, BLOCK_N)
    for start_n in range(near_start, block_n_end):
        acc, l_i, m_i = _forward_block(
            q, K, V, bias_rows, rows, first_base, valid_base, acc, l_i, m_i, offs_m, kv_start + kv_offset, stride_kn,
            stride_vn, stride_bm, length, SM_SCALE, EXTENT, HEAD_DIM, BLOCK_N, IS_FULL_BLOCKS, RELATIVE=True,
        )  # fmt: skip
        kv_offset += _next_block_offset(start_n, kv_indices, kv_num_blocks, MULTIPLE, BLOCK_N)
    return acc, l_i, m_i


@triton.jit(do_not_specialize=_FORWARD_RUNTIME)
def _forward_kernel(
    Q, K, V, BIAS, FIRST, VALID, KV_NUM_BLKS, KV_IDX, FULL_KV_NUM_BLKS, FULL_KV_IDX, OUT, LSE2, LSE,
    length, stride_qz, stride_qh, stride_qm, stride_kz, stride_kh, stride_kn, stride_vz, stride_vh, stride_vn,
    stride_bz, stride_bm, stride_bh, stride_oz, stride_oh, stride_om, stride_fz, stride_nbz, stride_idxz, stride_idxm,
    HEADS: tl.constexpr, GROUPS: tl.constexpr, HEAD_DIM: tl.constexpr, EXTENT: tl.constexpr, SM_SCALE: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, FAR_OFFSET: tl.constexpr,
):  # fmt: skip
    """FlexAttention's forward. With ``FAR_OFFSET`` past 0, the full blocks that many or more mask blocks before the
    query block step first in a loop of their own that reads no relative logit: a program holding such blocks differs
    from FlexAttention in rounding in its normalizer, output and lse, every other program gives its bits."""
    q_block = tl.program_id(0)
    off_z = tl.program_id(1).to(tl.int64)
    off_h = tl.program_id(2).to(tl.int64)
    off_hkv = off_h // GROUPS
    K += off_z * stride_kz + off_hkv * stride_kh
    V += off_z * stride_vz + off_hkv * stride_vh
    bias_base = BIAS + off_z * stride_bz + off_h * stride_bh
    first_base = FIRST + off_z * stride_fz
    valid_base = VALID + off_z * stride_fz

    q_lo = q_block * BLOCK_M
    offs_m = q_lo + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)
    in_rows = offs_m < length
    # The tile's rows of relative logits; a row past the length reads the last one, its scores dropped.
    bias_rows = bias_base + q_lo.to(tl.int64) * stride_bm
    rows = (tl.minimum(offs_m, length - 1) - q_lo)[:, None]
    q_base = Q + off_z * stride_qz + off_h * stride_qh
    q = tl.load(q_base + offs_m[:, None] * stride_qm + offs_d[None, :], mask=in_rows[:, None], other=0.0)
    m_i = tl.zeros([BLOCK_M], dtype=tl.float32) - float("inf")
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

    # The mask's blocks the query block reaches in part, then those it reaches whole, as FlexAttention orders them.
    sparse_row = q_block // (_SPARSE // BLOCK_M)
    num_offset = off_z * stride_nbz + sparse_row
    idx_offset = off_z * stride_idxz + sparse_row * stride_idxm
    acc, l_i, m_i = _forward_blocks(
        q, K, V, bias_rows, rows, first_base, valid_base, acc, l_i, m_i, offs_m, KV_IDX + idx_offset,
        tl.load(KV_NUM_BLKS + num_offset), 0, stride_kn, stride_vn, stride_bm, length, SM_SCALE, EXTENT, HEAD_DIM,
        BLOCK_N, IS_FULL_BLOCKS=False, FAR_OFFSET=0,
    )  # fmt: skip
    full_kv_idx = FULL_KV_IDX + idx_offset
    full_kv_num_blocks = tl.load(FULL_KV_NUM_BLKS + num_offset)
    far_blocks = 0
    if FAR_OFFSET > 0:
        far_blocks = _far_blocks(full_kv_idx, full_kv_num_blocks, sparse_row, FAR_OFFSET)
    acc, l_i, m_i = _forward_blocks(
        q, K, V, bias_rows, rows, first_base, valid_base, acc, l_i, m_i, offs_m, full_kv_idx, full_kv_num_blocks,
        far_blocks, stride_kn, stride_vn, stride_bm, length, SM_SCALE, EXTENT, HEAD_DIM, BLOCK_N, IS_FULL_BLOCKS=True,
        FAR_OFFSET=FAR_OFFSET,
    )  # fmt: skip

    # A query with no key in reach has l 0 and m -inf: it stores a zero output and lse -inf.
    l_i = tl.where(l_i == 0.0, 1, l_i)
    acc = acc / l_i[:, None]
    out_base = OUT + off_z * stride_oz + off_h * stride_oh
    out_offsets = offs_m[:, None] * stride_om + offs_d[None, :]
    tl.store(out_base + out_offsets, acc.to(OUT.dtype.element_ty), mask=in_rows[:, None])
    lse2 = m_i + tl.math.log2(l_i)
    row = (off_z * HEADS + off_h) * length + offs_m
    tl.store(LSE2 + row, lse2, mask=in_rows)
    tl.store(LSE + row, lse2 * _LN2, mask=in_rows)


@triton.jit(do_not_specialize=_DELTA_RUNTIME)
def _delta_kernel(
    OUT, DO, GRAD_LSE, DELTA, rows, length, stride_oz, stride_oh, stride_om, stride_doz, stride_doh, stride_dom,
    HEADS: tl.constexpr, HEAD_DIM: tl.constexpr, XBLOCK: tl.constexpr,
):  # fmt: skip
    """FlexAttention's delta: the row sums of the output times its gradient in fp32, less the natural-log normalizer's
    gradient carried to base 2 and back as its lowering does."""
    row = tl.program_id(0).to(tl.int64) * XBLOCK + tl.arange(0, XBLOCK)
    in_rows = row < rows
    z = row // (HEADS * length)
    h = (row // length) % HEADS
    m = row % length
    offs_d = tl.arange(0, HEAD_DIM)
    out_offsets = (z * stride_oz + h * stride_oh + m * stride_om)[:, None] + offs_d[None, :]
    grad_offsets = (z * stride_doz + h * stride_doh + m * stride_dom)[:, None] + offs_d[None, :]
    out = tl.load(OUT + out_offsets, mask=in_rows[:, None], other=0.0).to(tl.float32)
    grad = tl.load(DO + grad_offsets, mask=in_rows[:, None], other=0.0).to(tl.float32)
    total = tl.sum(out * grad, 1)
    grad_lse2 = tl.load(GRAD_LSE + row, mask=in_rows, other=0.0) * _LN2
    tl.store(DELTA + row, total - grad_lse2 * _RCP_LN2_EXACT, mask=in_rows)


@triton.jit(do_not_specialize=_SINK_RUNTIME)
def _sink_scale_kernel(
    OUT, SHARE, RESULT, rows, length, stride_oz, stride_oh, stride_om, stride_sz, stride_sh, stride_sm, stride_rz,
    stride_rm, stride_rh, HEADS: tl.constexpr, HEAD_DIM: tl.constexpr, XBLOCK: tl.constexpr,
):  # fmt: skip
    """Each of ``rows`` output rows ``[z, h, m]`` short of ``length`` widened to fp32, times its share in one
    multiply rounded to nearest and cast to the output's dtype, as torch's broadcast product and ``to``; written at
    ``[z, m, h]`` of the ``[rows, length, heads, head_dim]`` result."""
    row = tl.program_id(0).to(tl.int64) * XBLOCK + tl.arange(0, XBLOCK)
    in_rows = row < rows
    z = row // (HEADS * length)
    h = (row // length) % HEADS
    m = row % length
    offs_d = tl.arange(0, HEAD_DIM)[None, :]
    out = tl.load(OUT + (z * stride_oz + h * stride_oh + m * stride_om)[:, None] + offs_d, mask=in_rows[:, None])
    share = tl.load(SHARE + z * stride_sz + h * stride_sh + m * stride_sm, mask=in_rows)
    scaled = mul_rn(out.to(tl.float32), share[:, None]).to(RESULT.dtype.element_ty)
    tl.store(RESULT + (z * stride_rz + m * stride_rm + h * stride_rh)[:, None] + offs_d, scaled, mask=in_rows[:, None])


@triton.jit(do_not_specialize=[*_SINK_RUNTIME, "padded"])
def _sink_scale_backward_kernel(
    GRAD, OUT, SHARE, GRAD_OUT, PRODUCT, rows, length, padded, stride_gz, stride_gm, stride_gh, stride_oz, stride_oh,
    stride_om, stride_sz, stride_sh, stride_sm, stride_dz, stride_dh, stride_dm, stride_pz, stride_ph, stride_pm,
    HEADS: tl.constexpr, HEAD_DIM: tl.constexpr, XBLOCK: tl.constexpr,
):  # fmt: skip
    """Over each of ``rows`` rows ``[z, h, m]`` of the ``padded``-token output, the two products ``MulBackward``
    forms in the eager chain, each one fp32 multiply rounded to nearest of exactly widened operands: the gradient times
    the share cast to the output's dtype into ``GRAD_OUT``, zero past ``length`` as the slice's backward leaves it, and
    the gradient times the output into ``PRODUCT``, for torch's row sum."""
    row = tl.program_id(0).to(tl.int64) * XBLOCK + tl.arange(0, XBLOCK)
    in_rows = row < rows
    z = row // (HEADS * padded)
    h = (row // padded) % HEADS
    m = row % padded
    live = in_rows & (m < length)
    offs_d = tl.arange(0, HEAD_DIM)[None, :]
    grad_rows = GRAD + (z * stride_gz + m * stride_gm + h * stride_gh)[:, None] + offs_d
    out_rows = OUT + (z * stride_oz + h * stride_oh + m * stride_om)[:, None] + offs_d
    grad = tl.load(grad_rows, mask=live[:, None], other=0.0).to(tl.float32)
    out = tl.load(out_rows, mask=live[:, None], other=0.0).to(tl.float32)
    share = tl.load(SHARE + z * stride_sz + h * stride_sh + m * stride_sm, mask=live, other=0.0)
    # Past ``length`` both factors load as zero, so the row is +0, as the slice's backward zero-fills it.
    grad_out = mul_rn(grad, share[:, None]).to(GRAD_OUT.dtype.element_ty)
    tl.store(
        GRAD_OUT + (z * stride_dz + h * stride_dh + m * stride_dm)[:, None] + offs_d, grad_out, mask=in_rows[:, None]
    )
    product = PRODUCT + (z * stride_pz + h * stride_ph + m * stride_pm)[:, None] + offs_d
    tl.store(product, mul_rn(grad, out), mask=live[:, None])


@triton.jit
def _dq_block(
    dq, q, do, Di, lse, K, V, bias_rows, grad_rows, rows, first_base, valid_base, offs_m2, kv_base, stride_kn,
    stride_vn, stride_bm, stride_gbm, length, SM_SCALE: tl.constexpr, EXTENT: tl.constexpr, HEAD_DIM: tl.constexpr,
    BLOCK_N2: tl.constexpr, IS_FULL_BLOCKS: tl.constexpr,
):  # fmt: skip
    offs_d = tl.arange(0, HEAD_DIM)
    offs_n2 = kv_base + tl.arange(0, BLOCK_N2)
    kT = tl.load(K + offs_n2[None, :] * stride_kn + offs_d[:, None], mask=offs_n2[None, :] < length, other=0.0)
    qk = tl.dot(q, kT)
    n = offs_n2[None, :] % length
    m = offs_m2[:, None] % length
    scores = _scores(qk, m, n, bias_rows, rows, stride_bm, SM_SCALE, EXTENT)
    scores = tl.where(offs_n2[None, :] < length, scores, float("-inf"))
    if not IS_FULL_BLOCKS:
        reach = _reaches(m, n, first_base, valid_base)
        scores = tl.where(reach, scores, float("-inf"))
    scores *= _RCP_LN2
    p = tl.math.exp2(scores - lse)
    vT = tl.load(V + offs_n2[None, :] * stride_vn + offs_d[:, None], mask=offs_n2[None, :] < length, other=0.0)
    dp = tl.dot(do, vT)
    ds = p * (dp - Di[:, None])
    in_bounds = (offs_m2[:, None] < length) & (offs_n2[None, :] < length)
    # The relative logit's gradient: each (query, distance) entry has this one score as its only contribution, so it
    # is written once, in the input dtype, with no fp32 buffer; adding 0.0 stores a lone -0 as +0, as FlexAttention's
    # accumulation onto a zeroed buffer does. Entries no score reaches keep the zeros the caller allocated, and a tile
    # wholly past the extent writes nothing.
    distance = offs_m2[:, None] - offs_n2[None, :]
    written = in_bounds & (distance >= 0) & (distance < EXTENT)
    tl.store(grad_rows + rows * stride_gbm + distance, (ds + 0.0).to(grad_rows.dtype.element_ty), mask=written)
    ds = tl.where(offs_n2[None, :] < length, ds, 0.0)
    if not IS_FULL_BLOCKS:
        ds = tl.where(reach, ds, 0.0)
    dq += tl.dot(ds.to(q.dtype), tl.trans(kT))
    return dq


@triton.jit
def _dq_blocks(
    dq, q, do, Di, lse, K, V, bias_rows, grad_rows, rows, first_base, valid_base, offs_m2, kv_indices, kv_num_blocks,
    stride_kn, stride_vn, stride_bm, stride_gbm, length, SM_SCALE: tl.constexpr, EXTENT: tl.constexpr,
    HEAD_DIM: tl.constexpr, BLOCK_N2: tl.constexpr, IS_FULL_BLOCKS: tl.constexpr,
):  # fmt: skip
    MULTIPLE: tl.constexpr = _SPARSE // BLOCK_N2
    kv_start = tl.load(kv_indices) * _SPARSE
    hi = tl.minimum(kv_num_blocks * MULTIPLE, tl.maximum(tl.cdiv(length, BLOCK_N2), 1))
    kv_offset = 0
    for start_n in range(0, hi):
        dq = _dq_block(
            dq, q, do, Di, lse, K, V, bias_rows, grad_rows, rows, first_base, valid_base, offs_m2, kv_start + kv_offset,
            stride_kn, stride_vn, stride_bm, stride_gbm, length, SM_SCALE, EXTENT, HEAD_DIM, BLOCK_N2, IS_FULL_BLOCKS,
        )  # fmt: skip
        kv_offset += _next_block_offset(start_n, kv_indices, kv_num_blocks, MULTIPLE, BLOCK_N2)
    return dq


@triton.jit
def _dkdv_block(
    dk, dv, k, v, Q, DO, LSE2, DELTA, bias_base, first_base, valid_base, offs_n1, m_lo, stride_qm, stride_dom,
    stride_bm, length, SM_SCALE: tl.constexpr, EXTENT: tl.constexpr, HEAD_DIM: tl.constexpr, BLOCK_M1: tl.constexpr,
    IS_FULL_BLOCKS: tl.constexpr,
):  # fmt: skip
    offs_d = tl.arange(0, HEAD_DIM)
    offs_m1 = m_lo + tl.arange(0, BLOCK_M1)
    in_rows = offs_m1 < length
    qT = tl.load(Q + offs_m1[None, :] * stride_qm + offs_d[:, None], mask=in_rows[None, :], other=0.0)
    lse = tl.load(LSE2 + offs_m1, mask=in_rows, other=0.0)
    lse = tl.where(lse == float("-inf"), 0.0, lse)
    qkT = tl.dot(k, qT)
    m = offs_m1[None, :] % length
    n = offs_n1[:, None] % length
    # The tile's rows of relative logits; a row past the length reads the last one, its scores dropped.
    rows = (tl.minimum(offs_m1, length - 1) - m_lo)[None, :]
    scores = _scores(qkT, m, n, bias_base + m_lo.to(tl.int64) * stride_bm, rows, stride_bm, SM_SCALE, EXTENT)
    scores = tl.where(in_rows[None, :], scores, float("-inf"))
    if not IS_FULL_BLOCKS:
        reach = _reaches(m, n, first_base, valid_base)
        scores = tl.where(reach, scores, float("-inf"))
    scores *= _RCP_LN2
    pT = tl.math.exp2(scores - lse[None, :])
    do = tl.load(DO + offs_m1[:, None] * stride_dom + offs_d[None, :], mask=in_rows[:, None], other=0.0)
    dv += tl.dot(pT.to(do.dtype), do)
    Di = tl.load(DELTA + offs_m1, mask=in_rows, other=0.0)
    dpT = tl.dot(v, tl.trans(do))
    dsT = pT * (dpT - Di[None, :])
    dsT = tl.where(in_rows[None, :], dsT, 0.0)
    if not IS_FULL_BLOCKS:
        dsT = tl.where(reach, dsT, 0.0)
    dk += tl.dot(dsT.to(do.dtype), tl.trans(qT))
    return dk, dv


@triton.jit
def _dkdv_blocks(
    dk, dv, k, v, Q, DO, LSE2, DELTA, bias_base, first_base, valid_base, offs_n1, q_indices, q_num_blocks, stride_qm,
    stride_dom, stride_bm, length, SM_SCALE: tl.constexpr, EXTENT: tl.constexpr, HEAD_DIM: tl.constexpr,
    BLOCK_M1: tl.constexpr, IS_FULL_BLOCKS: tl.constexpr,
):  # fmt: skip
    MULTIPLE: tl.constexpr = _SPARSE // BLOCK_M1
    m_lo = tl.load(q_indices) * _SPARSE
    hi = tl.minimum(q_num_blocks * MULTIPLE, tl.maximum(tl.cdiv(length, BLOCK_M1), 1))
    for start_m in range(0, hi):
        dk, dv = _dkdv_block(
            dk, dv, k, v, Q, DO, LSE2, DELTA, bias_base, first_base, valid_base, offs_n1, m_lo, stride_qm, stride_dom,
            stride_bm, length, SM_SCALE, EXTENT, HEAD_DIM, BLOCK_M1, IS_FULL_BLOCKS,
        )  # fmt: skip
        m_lo += _next_block_offset(start_m, q_indices, q_num_blocks, MULTIPLE, BLOCK_M1)
    return dk, dv


@triton.jit(do_not_specialize=_BACKWARD_RUNTIME)
def _backward_kernel(
    Q, K, V, BIAS, FIRST, VALID, LSE2, DELTA, DO, DQ, DK, DV, GRAD_BIAS,
    KV_NUM_BLKS, KV_IDX, FULL_KV_NUM_BLKS, FULL_KV_IDX, Q_NUM_BLKS, Q_IDX, FULL_Q_NUM_BLKS, FULL_Q_IDX,
    length, stride_qz, stride_qh, stride_qm, stride_kz, stride_kh, stride_kn, stride_vz, stride_vh, stride_vn,
    stride_bz, stride_bm, stride_bh, stride_fz, stride_nbz, stride_idxz, stride_idxm, stride_doz, stride_doh,
    stride_dom, stride_dqz, stride_dqh, stride_dqm, stride_dkz, stride_dkh, stride_dkn, stride_gbz, stride_gbm,
    stride_gbh, stride_qnbz, stride_qidxz, stride_qidxn,
    HEADS: tl.constexpr, GROUPS: tl.constexpr, HEAD_DIM: tl.constexpr, EXTENT: tl.constexpr, SM_SCALE: tl.constexpr,
    BLOCK_M1: tl.constexpr, BLOCK_N1: tl.constexpr, BLOCK_M2: tl.constexpr, BLOCK_N2: tl.constexpr,
):  # fmt: skip
    """FlexAttention's backward: of a (row, K/V head), the first ``cdiv(length, BLOCK_N1)`` programs accumulate dK and
    dV over a key tile, the rest dQ over a query tile of one query head, which also writes that tile's relative-logit
    gradient. The normalizer and delta are contiguous ``[rows, heads, length]``; dK and dV share one layout."""
    pid = tl.program_id(0)
    off_z = tl.program_id(1).to(tl.int64)
    off_hkv = tl.program_id(2).to(tl.int64)
    num_kv_blocks = tl.cdiv(length, BLOCK_N1)
    num_q_blocks = tl.cdiv(length, BLOCK_M2)
    offs_d = tl.arange(0, HEAD_DIM)
    K += off_z * stride_kz + off_hkv * stride_kh
    V += off_z * stride_vz + off_hkv * stride_vh
    first_base = FIRST + off_z * stride_fz
    valid_base = VALID + off_z * stride_fz

    if pid >= num_kv_blocks:
        off_pid = pid - num_kv_blocks
        off_hq = off_pid // num_q_blocks + off_hkv * GROUPS
        m_block = off_pid % num_q_blocks
        sparse_row = m_block // (_SPARSE // BLOCK_M2)
        num_offset = off_z * stride_nbz + sparse_row
        idx_offset = off_z * stride_idxz + sparse_row * stride_idxm
        row_offset = (off_z * HEADS + off_hq) * length
        m_lo = m_block * BLOCK_M2
        offs_m2 = m_lo + tl.arange(0, BLOCK_M2)
        in_rows = offs_m2 < length
        q_offsets = off_z * stride_qz + off_hq * stride_qh + offs_m2[:, None] * stride_qm + offs_d[None, :]
        do_offsets = off_z * stride_doz + off_hq * stride_doh + offs_m2[:, None] * stride_dom + offs_d[None, :]
        q = tl.load(Q + q_offsets, mask=in_rows[:, None], other=0.0)
        do = tl.load(DO + do_offsets, mask=in_rows[:, None], other=0.0)
        Di = tl.load(DELTA + row_offset + offs_m2, mask=in_rows, other=0.0)
        lse = tl.load(LSE2 + row_offset + offs_m2, mask=in_rows, other=0.0)
        lse = tl.where(lse == float("-inf"), 0.0, lse)[:, None]
        # The tile's rows of relative logits and of their gradient; a row past the length reads the last one, its
        # scores dropped and its gradient not written.
        bias_rows = BIAS + off_z * stride_bz + off_hq * stride_bh + m_lo.to(tl.int64) * stride_bm
        grad_rows = GRAD_BIAS + off_z * stride_gbz + off_hq * stride_gbh + m_lo.to(tl.int64) * stride_gbm
        rows = (tl.minimum(offs_m2, length - 1) - m_lo)[:, None]
        dq = tl.zeros([BLOCK_M2, HEAD_DIM], dtype=tl.float32)
        dq = _dq_blocks(
            dq, q, do, Di, lse, K, V, bias_rows, grad_rows, rows, first_base, valid_base, offs_m2, KV_IDX + idx_offset,
            tl.load(KV_NUM_BLKS + num_offset), stride_kn, stride_vn, stride_bm, stride_gbm, length, SM_SCALE, EXTENT,
            HEAD_DIM, BLOCK_N2, IS_FULL_BLOCKS=False,
        )  # fmt: skip
        dq = _dq_blocks(
            dq, q, do, Di, lse, K, V, bias_rows, grad_rows, rows, first_base, valid_base, offs_m2,
            FULL_KV_IDX + idx_offset, tl.load(FULL_KV_NUM_BLKS + num_offset), stride_kn, stride_vn, stride_bm,
            stride_gbm, length, SM_SCALE, EXTENT, HEAD_DIM, BLOCK_N2, IS_FULL_BLOCKS=True,
        )  # fmt: skip
        dq *= SM_SCALE
        dq_offsets = off_z * stride_dqz + off_hq * stride_dqh + offs_m2[:, None] * stride_dqm + offs_d[None, :]
        tl.store(DQ + dq_offsets, dq.to(DQ.dtype.element_ty), mask=in_rows[:, None])
    else:
        offs_n1 = pid * BLOCK_N1 + tl.arange(0, BLOCK_N1)
        in_keys = offs_n1 < length
        k = tl.load(K + offs_n1[:, None] * stride_kn + offs_d[None, :], mask=in_keys[:, None], other=0.0)
        v = tl.load(V + offs_n1[:, None] * stride_vn + offs_d[None, :], mask=in_keys[:, None], other=0.0)
        dk = tl.zeros([BLOCK_N1, HEAD_DIM], dtype=tl.float32)
        dv = tl.zeros([BLOCK_N1, HEAD_DIM], dtype=tl.float32)
        sparse_col = pid // (_SPARSE // BLOCK_N1)
        num_offset = off_z * stride_qnbz + sparse_col
        idx_offset = off_z * stride_qidxz + sparse_col * stride_qidxn
        for off_g in range(0, GROUPS):
            off_hq = off_hkv * GROUPS + off_g
            q_base = Q + off_z * stride_qz + off_hq * stride_qh
            do_base = DO + off_z * stride_doz + off_hq * stride_doh
            row_offset = (off_z * HEADS + off_hq) * length
            bias_base = BIAS + off_z * stride_bz + off_hq * stride_bh
            dk, dv = _dkdv_blocks(
                dk, dv, k, v, q_base, do_base, LSE2 + row_offset, DELTA + row_offset, bias_base, first_base,
                valid_base, offs_n1, Q_IDX + idx_offset, tl.load(Q_NUM_BLKS + num_offset), stride_qm, stride_dom,
                stride_bm, length, SM_SCALE, EXTENT, HEAD_DIM, BLOCK_M1, IS_FULL_BLOCKS=False,
            )  # fmt: skip
            dk, dv = _dkdv_blocks(
                dk, dv, k, v, q_base, do_base, LSE2 + row_offset, DELTA + row_offset, bias_base, first_base,
                valid_base, offs_n1, FULL_Q_IDX + idx_offset, tl.load(FULL_Q_NUM_BLKS + num_offset), stride_qm,
                stride_dom, stride_bm, length, SM_SCALE, EXTENT, HEAD_DIM, BLOCK_M1, IS_FULL_BLOCKS=True,
            )  # fmt: skip
        dk *= SM_SCALE
        key_offsets = off_z * stride_dkz + off_hkv * stride_dkh + offs_n1[:, None] * stride_dkn + offs_d[None, :]
        tl.store(DK + key_offsets, dk.to(DK.dtype.element_ty), mask=in_keys[:, None])
        tl.store(DV + key_offsets, dv.to(DV.dtype.element_ty), mask=in_keys[:, None])


def _validate_masks(masks: CallMasks, rows: int, length: int) -> None:
    block_mask = masks.block_mask
    if tuple(block_mask.BLOCK_SIZE) != (SPARSE_BLOCK, SPARSE_BLOCK):
        raise ValueError(
            f"the relative-attention kernel reads block masks of {SPARSE_BLOCK}-token blocks, got "
            f"{block_mask.BLOCK_SIZE}"
        )
    if block_mask.full_kv_num_blocks is None or block_mask.q_num_blocks is None:
        raise ValueError(
            "the relative-attention kernel reads a block mask's full blocks and its query-side lists; build it with "
            "create_block_mask, which keeps both"
        )
    bounds = (rows, length)
    if block_mask.kv_num_blocks.shape[0] != rows or masks.first.shape != bounds or masks.valid.shape != bounds:
        raise ValueError(
            f"the call's block mask and bounds cover {block_mask.kv_num_blocks.shape[0]} rows and "
            f"{tuple(masks.first.shape)}, {tuple(masks.valid.shape)} tokens, not its {rows} rows of {length}"
        )


def _mask_tensors(block_mask: BlockMask) -> tuple[torch.Tensor, ...]:
    """The block mask's partial and full key lists per query block, then its partial and full query lists per key
    block, contiguous."""
    lists = (
        block_mask.kv_num_blocks,
        block_mask.kv_indices,
        block_mask.full_kv_num_blocks,
        block_mask.full_kv_indices,
        block_mask.q_num_blocks,
        block_mask.q_indices,
        block_mask.full_q_num_blocks,
        block_mask.full_q_indices,
    )
    return tuple(t.contiguous() for t in lists)


def variant_key(
    dtype: torch.dtype,
    device: torch.device,
    heads: int,
    kv_heads: int,
    head_dim: int,
    extent: int,
    scale: float,
    forward_config: ForwardConfig,
    far_loop: bool,
) -> tuple:
    """The signature that selects the kernels' binaries: every constexpr and launch option a call sets."""
    return dtype, device, heads, kv_heads, head_dim, extent, scale, forward_config, far_loop


def register_warmed_variant(variant: tuple) -> None:
    """Note a signature the load-time warm-up is about to compile, so its first call warns of nothing."""
    _compiled_variants.add(variant)


def _note_variant(variant: tuple) -> None:
    warn_once(
        logger,
        _compiled_variants,
        variant,
        "inkling2_relative_attention compiles variant %s now, which the load-time warm-up did not cover; in a run of "
        "several processes, the others wait for this one at their next collective.",
        variant,
    )


def _kernel_layout(tensor: torch.Tensor) -> torch.Tensor:
    """``tensor``, or a contiguous copy in the same values where its last dimension is strided, or its pointer or a
    leading stride is off the alignment the binaries specialize on, which would compile a second binary."""
    aligned = tensor.stride(-1) == 1 and all(stride % _ALIGNMENT == 0 for stride in tensor.stride()[:-1])
    if aligned and tensor.data_ptr() % _ALIGNMENT == 0:
        return tensor
    return tensor.clone(memory_format=torch.contiguous_format)


def _far_block_offset(extent: int) -> int:
    """The fewest mask blocks a key block lies before a query block when every score between them is at or past
    ``extent``: the nearest query and key of blocks ``offset`` apart are ``offset * SPARSE_BLOCK - (SPARSE_BLOCK - 1)``
    tokens apart."""
    return -(-(extent + SPARSE_BLOCK - 1) // SPARSE_BLOCK)


def _forward(query, key, value, bias, first, valid, kv_lists, scale: float, config: ForwardConfig, far_loop: bool):
    """``(out, lse2, lse)``: the output in ``query``'s shape and dtype, its base-2 and natural-log normalizers, on the
    forward tiles ``config``; with ``far_loop`` the full key blocks every score of which lies past the relative extent
    step first, reading no relative logit."""
    rows, heads, length, head_dim = query.shape
    out = torch.empty_like(query, memory_format=torch.contiguous_format)
    lse2 = torch.empty(rows, heads, length, dtype=torch.float32, device=query.device)
    lse = torch.empty_like(lse2)
    kv_num, kv_idx, full_kv_num, full_kv_idx = kv_lists
    _forward_kernel[(triton.cdiv(length, config.block_m), rows, heads)](
        query, key, value, bias, first, valid, kv_num, kv_idx, full_kv_num, full_kv_idx, out, lse2, lse, length,
        *query.stride()[:3], *key.stride()[:3], *value.stride()[:3], *bias.stride()[:3], *out.stride()[:3],
        first.stride(0), kv_num.stride(0), kv_idx.stride(0), kv_idx.stride(2),
        HEADS=heads, GROUPS=heads // key.shape[1], HEAD_DIM=head_dim, EXTENT=bias.shape[-1], SM_SCALE=scale,
        BLOCK_M=config.block_m, BLOCK_N=config.block_n, num_warps=config.warps, num_stages=config.stages,
        FAR_OFFSET=_far_block_offset(bias.shape[-1]) if far_loop else 0,
    )  # fmt: skip
    return out, lse2, lse


def _delta(out, grad_out, lse2, grad_lse):
    """FlexAttention's ``delta``, fp32 ``[rows, heads, length]``, of a call's output and its contiguous gradients."""
    _, heads, length, head_dim = out.shape
    grad_lse = torch.zeros_like(lse2) if grad_lse is None else grad_lse.contiguous()
    delta = torch.empty_like(lse2)
    config = BACKWARD_CONFIG
    _delta_kernel[(triton.cdiv(lse2.numel(), config.delta_rows),)](
        out, grad_out, grad_lse, delta, lse2.numel(), length, *out.stride()[:3], *grad_out.stride()[:3],
        HEADS=heads, HEAD_DIM=head_dim, XBLOCK=config.delta_rows, num_warps=config.delta_warps,
    )  # fmt: skip
    return delta


def _backward(
    query,
    key,
    value,
    bias,
    first,
    valid,
    mask_lists,
    lse2,
    delta,
    grad_out,
    scale,
):
    """``(grad_query, grad_key, grad_value, grad_bias)``, each in its input's shape and dtype, of a call whose output
    has the contiguous gradient ``grad_out``."""
    rows, heads, length, head_dim = query.shape
    kv_heads = key.shape[1]
    config = BACKWARD_CONFIG
    grad_query = torch.empty_like(query, memory_format=torch.contiguous_format)
    grad_key = torch.empty_like(key, memory_format=torch.contiguous_format)
    grad_value = torch.empty_like(grad_key)
    # Entries no score reaches (past the extent, before the first key, onto padding) take no write and stay zero.
    grad_bias = torch.zeros(bias.shape, dtype=bias.dtype, device=bias.device)
    kv_num, kv_idx, full_kv_num, full_kv_idx, q_num, q_idx, full_q_num, full_q_idx = mask_lists
    programs = triton.cdiv(length, config.block_n1) + triton.cdiv(length, config.block_m2) * (heads // kv_heads)
    _backward_kernel[(programs, rows, kv_heads)](
        query, key, value, bias, first, valid, lse2, delta, grad_out, grad_query, grad_key, grad_value, grad_bias,
        kv_num, kv_idx, full_kv_num, full_kv_idx, q_num, q_idx, full_q_num, full_q_idx, length,
        *query.stride()[:3], *key.stride()[:3], *value.stride()[:3], *bias.stride()[:3], first.stride(0),
        kv_num.stride(0), kv_idx.stride(0), kv_idx.stride(2), *grad_out.stride()[:3], *grad_query.stride()[:3],
        *grad_key.stride()[:3], *grad_bias.stride()[:3], q_num.stride(0), q_idx.stride(0), q_idx.stride(2),
        HEADS=heads, GROUPS=heads // kv_heads, HEAD_DIM=head_dim, EXTENT=bias.shape[-1], SM_SCALE=scale,
        BLOCK_M1=config.block_m1, BLOCK_N1=config.block_n1, BLOCK_M2=config.block_m2, BLOCK_N2=config.block_n2,
        num_warps=config.warps, num_stages=config.stages,
    )  # fmt: skip
    return grad_query, grad_key, grad_value, grad_bias


class _RelativeAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, query, key, value, bias, first, valid, *rest):
        mask_lists, scale, forward_config, far_loop = rest[:8], rest[8], rest[9], rest[10]
        out, lse2, lse = _forward(
            query, key, value, bias, first, valid, mask_lists[:4], scale, forward_config, far_loop
        )
        ctx.save_for_backward(query, key, value, bias, first, valid, out, lse2, *mask_lists)
        ctx.scale = scale
        return out, lse

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out, grad_lse):
        query, key, value, bias, first, valid, out, lse2, *mask_lists = ctx.saved_tensors
        grad_out = grad_out.contiguous()
        delta = _delta(out, grad_out, lse2, grad_lse)
        grads = _backward(query, key, value, bias, first, valid, mask_lists, lse2, delta, grad_out, ctx.scale)
        # first, valid, the eight block lists, the scale, the forward's tiles and the far-block switch take none.
        return *grads, *([None] * 13)


def relative_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    bias: torch.Tensor,
    masks: CallMasks,
    scale: float,
    *,
    forward_config: ForwardConfig = FORWARD_CONFIG,
    far_loop: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(out, lse)``: ``out`` ``[rows, heads, length, head_dim]`` in ``query``'s dtype and ``lse`` its fp32
    natural-log normalizer ``[rows, heads, length]``, for ``query`` ``[rows, heads, length, head_dim]``,
    ``key``/``value`` ``[rows, kv_heads, length, head_dim]`` and ``bias`` the relative logits ``[rows, length, heads,
    rel_extent]`` (last dimension contiguous): a score at distance ``d < rel_extent`` adds ``bias[r, q, h, d]``, one at
    or past it nothing. ``masks`` bounds each query's keys. The forward runs on the tiles ``forward_config``, by
    default the 64 tiles on which the call follows FlexAttention's bits. With ``far_loop`` it steps the full key blocks
    wholly past ``rel_extent`` first, reading no relative logit; a call holding such blocks then differs in rounding
    from the call without the loop, every other call gives its bits. Raises ``ValueError`` where
    :func:`relative_attention_unsupported` or :func:`relative_attention_refusal` gives a reason, or ``masks`` does not
    cover the call."""
    rows, heads, length, head_dim = query.shape
    reason = relative_attention_unsupported(
        query.dtype, query.device, heads, key.shape[1], head_dim, bias.shape[-1]
    ) or relative_attention_refusal(query, key, value, bias)
    if reason is not None:
        raise ValueError(
            f"{reason}: query {tuple(query.shape)}, key {tuple(key.shape)}, value {tuple(value.shape)}, relative logits "
            f"{tuple(bias.shape)} with strides {bias.stride()}"
        )
    _validate_masks(masks, rows, length)
    _note_variant(
        variant_key(
            query.dtype, query.device, heads, key.shape[1], head_dim, bias.shape[-1], scale, forward_config, far_loop
        )
    )
    query, key, value, bias = (_kernel_layout(t) for t in (query, key, value, bias))
    lists = _mask_tensors(masks.block_mask)
    first, valid = masks.first.contiguous(), masks.valid.contiguous()
    return _RelativeAttention.apply(query, key, value, bias, first, valid, *lists, scale, forward_config, far_loop)


def sink_scale_reference(out: torch.Tensor, share: torch.Tensor, length: int) -> torch.Tensor:
    """``[rows, length, heads, head_dim]``: ``out`` ``[rows, heads, padded, head_dim]`` cut to ``length`` tokens and
    scaled by ``share`` ``[rows, heads, length]`` in fp32, on torch's ops, the reference :func:`sink_scale` holds."""
    return (out[:, :, :length].float() * share.unsqueeze(-1)).to(out.dtype).transpose(1, 2).contiguous()


def _reference_grads(grad, out, share, length: int) -> tuple[torch.Tensor, torch.Tensor]:
    """The gradients of ``out`` and ``share`` :func:`sink_scale_reference`'s backward gives, its own ops run."""
    with torch.enable_grad():
        leaves = out.detach().requires_grad_(), share.detach().requires_grad_()
        return torch.autograd.grad(sink_scale_reference(*leaves, length), leaves, grad)


@functools.lru_cache(maxsize=256)
def _torch_strides(out: tuple, share: tuple, grad: tuple | None, length: int, dtype: torch.dtype) -> tuple:
    """For the ``(shape, strides)`` of ``out``, ``share`` and, in the backward, the gradient: the strides torch's chain
    gives its result or, with ``grad``, the output's gradient and ``MulBackward``'s product ``grad * out``, which its
    row sum reads; its ops run on meta tensors. A dimension of one element may take another stride in the product,
    which no reduction reads."""
    out, share = (torch.empty_strided(*t, dtype=d, device="meta") for t, d in ((out, dtype), (share, torch.float32)))
    if grad is None:
        return sink_scale_reference(out, share, length).stride()
    grad = torch.empty_strided(*grad, dtype=dtype, device="meta")
    product = torch.mul(grad.transpose(1, 2).float(), out[:, :, :length].float())
    return _reference_grads(grad, out, share, length)[0].stride(), product.stride()


def _sink_launch(rows: int, out: torch.Tensor) -> tuple[tuple[int], dict]:
    """The grid and options of a sink-scaling kernel over ``rows`` rows of ``out``: the delta reduction's rows a
    program and warps."""
    config = BACKWARD_CONFIG
    options = {"HEADS": out.shape[1], "HEAD_DIM": out.shape[-1], "XBLOCK": config.delta_rows}
    return (triton.cdiv(rows, config.delta_rows),), options | {"num_warps": config.delta_warps}


def _scale_rows(out: torch.Tensor, share: torch.Tensor, result: torch.Tensor, length: int) -> None:
    rows, out = result.numel() // out.shape[-1], _kernel_layout(out)
    grid, launch = _sink_launch(rows, out)
    _sink_scale_kernel[grid](
        out, share, result, rows, length, *out.stride()[:3], *share.stride(), *result.stride()[:3], **launch
    )


def _scale_rows_backward(grad, out, share, grad_out, product, length: int) -> None:
    rows, grad, out = grad_out.numel() // out.shape[-1], _kernel_layout(grad), _kernel_layout(out)
    grid, launch = _sink_launch(rows, out)
    _sink_scale_backward_kernel[grid](
        grad, out, share, grad_out, product, rows, length, out.shape[2], *grad.stride()[:3], *out.stride()[:3],
        *share.stride(), *grad_out.stride()[:3], *product.stride()[:3], **launch,
    )  # fmt: skip


def _layout(t: torch.Tensor) -> tuple:
    return t.shape, t.stride()


class _SinkScale(torch.autograd.Function):
    @staticmethod
    def forward(ctx, out, share, length):
        rows, heads, _, head_dim = out.shape
        strides = _torch_strides(_layout(out), _layout(share), None, length, out.dtype)
        result = torch.empty_strided((rows, length, heads, head_dim), strides, dtype=out.dtype, device=out.device)
        if result.numel():
            _scale_rows(out, share, result, length)
        ctx.save_for_backward(out, share)
        ctx.length = length
        return result

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        out, share = ctx.saved_tensors
        length = ctx.length
        strides = _torch_strides(_layout(out), _layout(share), _layout(grad), length, out.dtype)
        if any(layout[-1] != 1 for layout in strides):
            # The kernel writes a row of the head width at a time; torch lays one of these tensors out otherwise.
            return *_reference_grads(grad, out, share, length), None
        grad_out = torch.empty_strided(out.shape, strides[0], dtype=out.dtype, device=out.device)
        product = torch.empty_strided(
            (*share.shape, out.shape[-1]), strides[1], dtype=torch.float32, device=out.device
        )
        if grad_out.numel():
            _scale_rows_backward(grad, out, share, grad_out, product, length)
        # ``sum_to``'s reduction of the product onto the share's broadcast shape, then the unsqueeze's backward.
        return grad_out, product.sum(-1, keepdim=True).squeeze(-1), None


def sink_scale(out: torch.Tensor, share: torch.Tensor, length: int) -> torch.Tensor:
    """:func:`sink_scale_reference`, on one launch each way for a CUDA ``out`` (torch's ops for any other): the same
    values and gradients, in the layouts torch's chain gives them, bit for bit, torch's row sum forming the share's."""
    if not out.is_cuda:
        return sink_scale_reference(out, share, length)
    return _SinkScale.apply(out, share, length)
