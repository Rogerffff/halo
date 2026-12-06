"""The block attention residual's backward as a Triton kernel: a few learned queries attend, by a softmax across the
sources, over a token's finished blocks and partial block, each scaled by its unweighted RMS norm. One program per
token recomputes the norms and weights from the inputs and makes two passes over the width with no atomic."""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl

from halo.kernels.hyper_connection import require_shape

# The sources and queries one call takes: past them a pass would cover only a few columns of the width.
MAX_SOURCES = 16
MAX_QUERIES = 4
# Elements of a program's per-column accumulators, ``[N_PAD, Q_PAD, columns]``, and its warps. A pass covers fewer
# columns as the sources and queries grow, which bounds the registers at sixteen sources; both tuned on the GPU.
_TILE = 4096
_WARPS = 4
# Below any real logit, so a padded source's softmax weight is zero.
_PADDED_LOGIT = tl.constexpr(-1.0e20)
# The alignment Triton assumes of a pointer it specializes. Every pointer the kernel takes meets it, a view at an odd
# address being copied first, so the default specialization adds no binary mid-run and keeps the loads vectorized.
_POINTER_ALIGNMENT = 16


@triton.jit
def _source_lanes(n_blocks, Q: tl.constexpr, N_PAD: tl.constexpr, Q_PAD: tl.constexpr):
    lane = tl.arange(0, N_PAD)
    query_lane = tl.arange(0, Q_PAD)
    return lane, lane < n_blocks, lane == n_blocks, lane <= n_blocks, query_lane, query_lane < Q


@triton.jit
def _load_sources(
    blocks_ptr, partial_ptr, token, block_step, partial_step, width, cols, in_col, lane, is_block, is_partial
):
    """The token's finished blocks and its partial block at ``cols``, one fp32 ``[N_PAD, COLUMNS]`` tile with zero rows
    past the partial block."""
    blocks = tl.load(
        blocks_ptr + (token * block_step + lane[:, None]) * width + cols[None, :],
        mask=is_block[:, None] & in_col[None, :],
        other=0.0,
    ).to(tl.float32)
    partial = tl.load(partial_ptr + token * partial_step * width + cols, mask=in_col, other=0.0).to(tl.float32)
    return tl.where(is_partial[:, None], partial[None, :], blocks)


@triton.jit
def _load_rows(ptr, first, rows, in_row, width, cols, in_col):
    """Rows ``first + rows`` of a ``[*, width]`` tensor at ``cols``, in fp32."""
    cells = (first + rows[:, None]).to(tl.int64) * width + cols[None, :]
    return tl.load(ptr + cells, mask=in_row[:, None] & in_col[None, :], other=0.0).to(tl.float32)


@triton.jit
def _source_weights(dots, rstd, in_source, scale):
    """``[N_PAD, Q_PAD]`` softmax across the sources of ``scale * rstd * dots``, zero on the padded sources."""
    logits = tl.where(in_source[:, None], dots * (rstd * scale)[:, None], _PADDED_LOGIT)
    probs = tl.where(in_source[:, None], tl.exp(logits - tl.max(logits, axis=0)[None, :]), 0.0)
    return probs / tl.sum(probs, axis=0)[None, :]


# The source count and a token's step in rows change with the call site (a slice of a wider block stack among them);
# specialized, each would compile its own binary mid-run. The width, a model's constant, stays specialized, so a row's
# start is provably aligned.
@triton.jit(do_not_specialize=["n_blocks", "block_step", "partial_step"])
def _block_attention_residual_bwd_kernel(
    grad_ptr,
    blocks_ptr,
    partial_ptr,
    query_ptr,
    dblocks_ptr,
    dpartial_ptr,
    n_blocks,
    block_step,
    partial_step,
    width,
    eps,
    scale,
    Q: tl.constexpr,
    N_PAD: tl.constexpr,
    Q_PAD: tl.constexpr,
    COLUMNS: tl.constexpr,
):
    # With w = softmax_j(scale * r_j x_j . q_k), out_k = sum_j w_jk r_j x_j and g_k = dL/dout_k: dL/dw_jk is
    # r_j x_j . g_k, the logit gradient d_jk = w_jk (dL/dw_jk - sum_i w_ik dL/dw_ik), and dx_j = r_j (sum_k w_jk g_k
    # + scale sum_k d_jk q_k) - c_j x_j with c_j = r_j^3 / width * (sum_k w_jk x_j . g_k + scale sum_k d_jk x_j . q_k).
    token = tl.program_id(0).to(tl.int64)
    lane, is_block, is_partial, in_source, query_lane, in_query = _source_lanes(n_blocks, Q, N_PAD, Q_PAD)
    square_cols = tl.zeros((N_PAD, COLUMNS), dtype=tl.float32)
    dot_cols = tl.zeros((N_PAD, Q_PAD, COLUMNS), dtype=tl.float32)
    grad_dot_cols = tl.zeros((N_PAD, Q_PAD, COLUMNS), dtype=tl.float32)
    for start in range(0, width, COLUMNS):
        cols = start + tl.arange(0, COLUMNS)
        in_col = cols < width
        sources = _load_sources(
            blocks_ptr, partial_ptr, token, block_step, partial_step, width, cols, in_col, lane, is_block, is_partial
        )
        query = _load_rows(query_ptr, 0, query_lane, in_query, width, cols, in_col)
        grad = _load_rows(grad_ptr, token * Q, query_lane, in_query, width, cols, in_col)
        square_cols += sources * sources
        dot_cols += sources[:, None, :] * query[None, :, :]
        grad_dot_cols += sources[:, None, :] * grad[None, :, :]
    rstd = tl.rsqrt(tl.sum(square_cols, axis=1) / width + eps)
    dots = tl.sum(dot_cols, axis=2)
    grad_dots = tl.sum(grad_dot_cols, axis=2)
    weights = _source_weights(dots, rstd, in_source, scale)
    weight_grads = rstd[:, None] * grad_dots
    logit_grads = weights * (weight_grads - tl.sum(weights * weight_grads, axis=0)[None, :])
    norm_term = (
        rstd * rstd * rstd / width * (tl.sum(weights * grad_dots, axis=1) + scale * tl.sum(logit_grads * dots, axis=1))
    )
    grad_mix = weights * rstd[:, None]
    query_mix = logit_grads * (rstd * scale)[:, None]
    for start in range(0, width, COLUMNS):
        cols = start + tl.arange(0, COLUMNS)
        in_col = cols < width
        sources = _load_sources(
            blocks_ptr, partial_ptr, token, block_step, partial_step, width, cols, in_col, lane, is_block, is_partial
        )
        dsources = -norm_term[:, None] * sources
        # One query at a time: Triton 3.6 gives wrong values for a sum over the middle axis of [16, q, columns].
        for k in tl.static_range(Q):
            chosen = query_lane == k
            grad_row = tl.load(grad_ptr + (token * Q + k) * width + cols, mask=in_col, other=0.0).to(tl.float32)
            query_row = tl.load(query_ptr + k * width + cols, mask=in_col, other=0.0).to(tl.float32)
            grad_weight = tl.sum(tl.where(chosen[None, :], grad_mix, 0.0), axis=1)
            query_weight = tl.sum(tl.where(chosen[None, :], query_mix, 0.0), axis=1)
            dsources += grad_weight[:, None] * grad_row[None, :] + query_weight[:, None] * query_row[None, :]
        block_cells = (token * n_blocks + lane[:, None]) * width + cols[None, :]
        tl.store(
            dblocks_ptr + block_cells,
            dsources.to(dblocks_ptr.dtype.element_ty),
            mask=is_block[:, None] & in_col[None, :],
        )
        dpartial = tl.sum(tl.where(is_partial[:, None], dsources, 0.0), axis=0)
        tl.store(dpartial_ptr + token * width + cols, dpartial.to(dpartial_ptr.dtype.element_ty), mask=in_col)


def _launch(n_sources: int, n_queries: int, width: int) -> dict:
    # Two source lanes at least, so a lone partial block shares the two-source binary.
    n_pad = triton.next_power_of_2(max(n_sources, 2))
    q_pad = triton.next_power_of_2(n_queries)
    columns = min(_TILE // (n_pad * q_pad), triton.next_power_of_2(width))
    return {"Q": n_queries, "N_PAD": n_pad, "Q_PAD": q_pad, "COLUMNS": columns, "num_warps": _WARPS}


def _token_rows(x: torch.Tensor, width: int) -> tuple[torch.Tensor, int]:
    """``[..., rows, width]`` ``x`` as ``[tokens, rows, width]`` with its rows ``width`` apart and an aligned start,
    and the rows from one token to the next: a view where the layout allows (a slice of a wider block stack), else a
    copy. The token count is spelled out, as ``-1`` cannot be inferred for a token with no finished block."""
    flat = x.reshape(math.prod(x.shape[:-2]), *x.shape[-2:])
    if (
        flat.stride(-1) != 1
        or (flat.shape[1] > 1 and flat.stride(1) != width)
        or (flat.shape[0] > 1 and flat.stride(0) % width)
        or flat.data_ptr() % _POINTER_ALIGNMENT
    ):
        flat = flat.clone(memory_format=torch.contiguous_format)
    return flat, flat.stride(0) // width


def _aligned(x: torch.Tensor) -> torch.Tensor:
    if x.is_contiguous() and not x.data_ptr() % _POINTER_ALIGNMENT:
        return x
    return x.clone(memory_format=torch.contiguous_format)


def block_attention_residual_backward(
    grad_out: torch.Tensor, blocks: torch.Tensor, partial: torch.Tensor, query: torch.Tensor, eps: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """The gradients of ``blocks`` and ``partial``, each in its own shape and dtype, of the
    ``softmax_j(n(x_j) . query_k / sqrt(H))``-weighted sum of ``n(x_j)`` over the sources ``x = cat(blocks, partial)``,
    ``n(x) = x * rsqrt(mean(x^2) + eps)``, for its ``[..., q, H]`` gradient ``grad_out``: ``[..., m, H]`` ``blocks``,
    ``[..., H]`` ``partial`` and a ``[q, H]`` ``query``, each bf16, fp16 or fp32. Computes no gradient for the query;
    raises past ``MAX_SOURCES`` sources or ``MAX_QUERIES`` queries."""
    width = partial.shape[-1]
    require_shape(blocks, (*partial.shape[:-1], blocks.shape[-2], width), "blocks")
    require_shape(query, (query.shape[0], width), "query")
    require_shape(grad_out, (*partial.shape[:-1], query.shape[0], width), "grad_out")
    if blocks.shape[-2] + 1 > MAX_SOURCES or not 1 <= query.shape[0] <= MAX_QUERIES:
        raise ValueError(
            f"block_attention_residual_backward takes up to {MAX_SOURCES} sources and 1 to {MAX_QUERIES} queries, "
            f"not {blocks.shape[-2] + 1} and {query.shape[0]}: run such a residual on its matmul form"
        )
    block_rows, block_step = _token_rows(blocks, width)
    partial_rows, partial_step = _token_rows(partial.unsqueeze(-2), width)
    query, grad_out = _aligned(query), _aligned(grad_out)
    tokens, n_blocks = block_rows.shape[:2]
    dblocks = torch.empty(tokens, n_blocks, width, device=blocks.device, dtype=blocks.dtype)
    dpartial = torch.empty(tokens, width, device=partial.device, dtype=partial.dtype)
    if tokens:
        _block_attention_residual_bwd_kernel[(tokens,)](
            grad_out, block_rows, partial_rows, query, dblocks, dpartial, n_blocks, block_step, partial_step, width,
            eps, width**-0.5, **_launch(n_blocks + 1, query.shape[0], width),
        )  # fmt: skip
    return dblocks.view(blocks.shape), dpartial.view(partial.shape)


def warm_block_attention_residual_kernels(
    device: torch.device,
    block_dtype: torch.dtype,
    partial_dtype: torch.dtype,
    query_dtype: torch.dtype,
    width: int,
    n_queries: int,
    eps: float,
    max_sources: int,
) -> None:
    """Compile the backward kernel for ``n_queries`` queries of ``width`` over up to ``max_sources`` sources (at most
    ``MAX_SOURCES``), one binary per power-of-two bound of the source count, on a token of zeros and the fp32 gradient
    the matmul form's output takes. Rank-local."""
    query = torch.zeros(n_queries, width, device=device, dtype=query_dtype)
    grad_out = torch.zeros(1, n_queries, width, device=device)
    bounds = {
        _launch(sources, n_queries, width)["N_PAD"]: sources for sources in range(1, min(max_sources, MAX_SOURCES) + 1)
    }
    for sources in bounds.values():
        blocks = torch.zeros(1, sources - 1, width, device=device, dtype=block_dtype)
        partial = torch.zeros(1, width, device=device, dtype=partial_dtype)
        block_attention_residual_backward(grad_out, blocks, partial, query, eps)
