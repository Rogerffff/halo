"""Triton kernels for the block attention residual: the forward's squares and normalized sources read in place; the
backward's products of the normalized sources' gradient with the sources, and each source's gradient in the layout
autograd's cat backward hands on; and its matmuls of a small inner dimension in one fixed order. Every row reduction
stays the caller's torch op, each elementwise step rounds once where autograd's op rounds, and a lone query's outer
products are formed as a single product plus zero, the rounding of the cuBLAS kernels vouched for."""

from __future__ import annotations

import functools
import math
from collections.abc import Callable
from typing import NamedTuple

import torch
import triton
import triton.language as tl

from halo.kernels.lowp.fake_quant_triton import mul_rn
from halo.kernels.rounded_arithmetic import add_rn
from halo.kernels.tanh_gated_mix import row_stride

# One program's tile: rows of the ``[tokens * sources, width]`` stack, and columns, a power of two as ``tl.arange``
# takes.
_BLOCK_ROWS = 8
_MAX_BLOCK_COLUMNS = 256
_WARPS = 4
# The alignment Triton assumes of a pointer it specializes. Every pointer a kernel takes meets it, a misaligned operand
# being copied first, so no call compiles a binary the warm-up did not and the loads stay vectorized.
_POINTER_ALIGNMENT = 16
# A grid's second and third dimensions take at most this many programs.
_MAX_GRID_ROWS = 65535
# The multiple of elements a source read in place keeps between its tokens: the kernels take the stride divided by it,
# so the loads stay provably aligned while the stride stays out of the binaries' keys.
_TOKEN_STRIDE_MULTIPLE = 16
_TOKEN_STRIDE = tl.constexpr(_TOKEN_STRIDE_MULTIPLE)


class SplitSources(NamedTuple):
    """A call's sources where the kernels read them in place, each in its own dtype: the ``[..., n - 1, H]`` finished
    blocks and the ``[..., H]`` partial block, standing for their fp32 ``[..., n, H]`` stack."""

    blocks: torch.Tensor
    partial: torch.Tensor

    @property
    def shape(self) -> torch.Size:
        return torch.Size((*self.partial.shape[:-1], self.blocks.shape[-2] + 1, self.partial.shape[-1]))

    @property
    def device(self) -> torch.device:
        return self.partial.device


class OuterProductFactors(NamedTuple):
    """A lone query's normalized-source gradient as the factors of its two outer products: per row ``r`` of the
    ``[tokens * n, H]`` source stack, ``weights[r] * grad_rows[r // n]`` from the output and ``logit_grads[r] *
    query`` from the logits. ``weights`` and ``logit_grads`` hold one fp32 value per row, ``grad_rows`` is the fp32
    ``[tokens, 1, H]`` gradient of the output and ``query`` the fp32 ``[1, H]`` query, each in any layout."""

    weights: torch.Tensor
    grad_rows: torch.Tensor
    logit_grads: torch.Tensor
    query: torch.Tensor


@triton.jit
def _tile(n_rows, WIDTH: tl.constexpr, BLOCK_ROWS: tl.constexpr, BLOCK_COLUMNS: tl.constexpr):
    """This program's rows (int64) and columns, the row mask, the cells of a ``[n_rows, WIDTH]`` tensor and their
    mask."""
    rows = tl.program_id(0).to(tl.int64) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    cols = tl.program_id(1) * BLOCK_COLUMNS + tl.arange(0, BLOCK_COLUMNS)
    in_row = rows < n_rows
    return rows, cols, in_row, rows[:, None] * WIDTH + cols[None, :], in_row[:, None] & (cols < WIDTH)[None, :]


@triton.jit
def _single_product(a, b):
    """``a * b`` as cuBLAS's K=1 kernels round it on the GPUs the caller enables: rounded once, any zero +0."""
    return add_rn(mul_rn(a, b), tl.full([], 0.0, tl.float32))


@triton.jit
def _outer_normed_gradient(
    weights_ptr, grad_rows_ptr, logit_grads_ptr, query_ptr, rows, cols, in_row, mask, n_sources, WIDTH: tl.constexpr
):
    """The normalized sources' gradient of a lone query at the tile: its two outer products, added as autograd's
    engine adds them (two terms, so the order they arrive in is moot)."""
    weight = tl.load(weights_ptr + rows, mask=in_row, other=0.0)
    logit_grad = tl.load(logit_grads_ptr + rows, mask=in_row, other=0.0)
    grad = tl.load(grad_rows_ptr + (rows // n_sources)[:, None] * WIDTH + cols[None, :], mask=mask, other=0.0)
    query = tl.load(query_ptr + cols, mask=cols < WIDTH, other=0.0)
    return add_rn(_single_product(weight[:, None], grad), _single_product(logit_grad[:, None], query[None, :]))


@triton.jit
def _sources(
    stacked_ptr, partial_ptr, rows, cols, cells, mask, n_sources, blocks_units, partial_units,
    WIDTH: tl.constexpr, SPLIT: tl.constexpr,
):  # fmt: skip
    """The tile's sources in fp32: the stack's cells, or, ``SPLIT``, row ``r``'s token ``r // n`` and source ``r % n``
    read off the finished blocks at ``stacked_ptr`` or, the last source, the partial block, each upcast exactly."""
    # One return, past the branches: Triton generates a constexpr branch's return and then the code after the ``if``,
    # whose load of the 16-bit blocks would be a second return of another dtype.
    if SPLIT:
        token = rows // n_sources
        source = rows - token * n_sources
        in_blocks = (source < n_sources - 1)[:, None]
        blocks_cells = (token * blocks_units * _TOKEN_STRIDE + source * WIDTH)[:, None] + cols[None, :]
        partial_cells = (token * partial_units * _TOKEN_STRIDE)[:, None] + cols[None, :]
        from_blocks = tl.load(stacked_ptr + blocks_cells, mask=mask & in_blocks, other=0.0).to(tl.float32)
        from_partial = tl.load(partial_ptr + partial_cells, mask=mask & ~in_blocks, other=0.0).to(tl.float32)
        sources = tl.where(in_blocks, from_blocks, from_partial)
    else:
        sources = tl.load(stacked_ptr + cells, mask=mask, other=0.0)
    return sources


# The row and source counts and the token strides change with every call; specialized, each would compile its own
# binary mid-run. The width, a model's constant, stays specialized, so the loads are provably aligned and vectorize.
@triton.jit(do_not_specialize=["n_rows", "n_sources", "blocks_units", "partial_units"])
def _source_rows_kernel(
    blocks_ptr, partial_ptr, rstd_ptr, out_ptr, n_rows, n_sources, blocks_units, partial_units,
    WIDTH: tl.constexpr, NORMED: tl.constexpr, BLOCK_ROWS: tl.constexpr, BLOCK_COLUMNS: tl.constexpr,
):  # fmt: skip
    rows, cols, in_row, cells, mask = _tile(n_rows, WIDTH, BLOCK_ROWS, BLOCK_COLUMNS)
    x = _sources(blocks_ptr, partial_ptr, rows, cols, cells, mask, n_sources, blocks_units, partial_units, WIDTH, True)
    # One rounding, as torch's ``square`` and its broadcast product of fp32 operands each round.
    factor = tl.load(rstd_ptr + rows, mask=in_row, other=0.0)[:, None] if NORMED else x
    tl.store(out_ptr + cells, mul_rn(x, factor), mask=mask)


@triton.jit(do_not_specialize=["n_rows", "n_sources", "blocks_units", "partial_units"])
def _norm_products_kernel(
    stacked_ptr, partial_ptr, output_term_ptr, logits_term_ptr, weights_ptr, grad_rows_ptr, logit_grads_ptr,
    query_ptr, products_ptr, n_rows, n_sources, blocks_units, partial_units,
    WIDTH: tl.constexpr, OUTER: tl.constexpr, SPLIT: tl.constexpr, BLOCK_ROWS: tl.constexpr,
    BLOCK_COLUMNS: tl.constexpr,
):  # fmt: skip
    rows, cols, in_row, cells, mask = _tile(n_rows, WIDTH, BLOCK_ROWS, BLOCK_COLUMNS)
    if OUTER:
        normed_grad = _outer_normed_gradient(
            weights_ptr, grad_rows_ptr, logit_grads_ptr, query_ptr, rows, cols, in_row, mask, n_sources, WIDTH
        )
    else:
        output_term = tl.load(output_term_ptr + cells, mask=mask, other=0.0)
        normed_grad = add_rn(output_term, tl.load(logits_term_ptr + cells, mask=mask, other=0.0))
        tl.store(output_term_ptr + cells, normed_grad, mask=mask)
    # ``MulBackward0``'s gradient of the norm factor, ``grad * sources``, ahead of its row sum.
    stacked = _sources(
        stacked_ptr, partial_ptr, rows, cols, cells, mask, n_sources, blocks_units, partial_units, WIDTH, SPLIT
    )
    tl.store(products_ptr + cells, mul_rn(normed_grad, stacked), mask=mask)


@triton.jit(
    do_not_specialize=["n_rows", "n_sources", "blocks_units", "partial_units", "write_blocks", "write_partial"]
)
def _source_gradients_kernel(
    stacked_ptr, partial_ptr, normed_grad_ptr, weights_ptr, grad_rows_ptr, logit_grads_ptr, query_ptr, rstd_ptr,
    square_grads_ptr, stack_out_ptr, blocks_out_ptr, partial_out_ptr, n_rows, n_sources, blocks_units,
    partial_units, write_blocks, write_partial, WIDTH: tl.constexpr, OUTER: tl.constexpr, SPLIT: tl.constexpr,
    BLOCKS_TO_STACK: tl.constexpr, PARTIAL_TO_STACK: tl.constexpr, BLOCK_ROWS: tl.constexpr,
    BLOCK_COLUMNS: tl.constexpr,
):  # fmt: skip
    rows, cols, in_row, cells, mask = _tile(n_rows, WIDTH, BLOCK_ROWS, BLOCK_COLUMNS)
    if OUTER:
        normed_grad = _outer_normed_gradient(
            weights_ptr, grad_rows_ptr, logit_grads_ptr, query_ptr, rows, cols, in_row, mask, n_sources, WIDTH
        )
    else:
        normed_grad = tl.load(normed_grad_ptr + cells, mask=mask, other=0.0)
    stacked = _sources(
        stacked_ptr, partial_ptr, rows, cols, cells, mask, n_sources, blocks_units, partial_units, WIDTH, SPLIT
    )
    rstd = tl.load(rstd_ptr + rows, mask=in_row, other=0.0)
    square_grad = tl.load(square_grads_ptr + rows, mask=in_row, other=0.0)
    # The product's gradient ``grad * r`` plus the square's ``g_sq * (2 * x)`` (pow's backward; ``2 * x`` is exact).
    grad = add_rn(
        mul_rn(normed_grad, rstd[:, None]), mul_rn(square_grad[:, None], mul_rn(stacked, tl.full([], 2.0, tl.float32)))
    )
    token = rows // n_sources
    source = rows - token * n_sources
    is_partial = (source == n_sources - 1)[:, None]
    to_blocks = mask & ~is_partial & (write_blocks != 0)
    to_partial = mask & is_partial & (write_partial != 0)
    # One rounding, to nearest even, for each cast: autograd's ``to`` of the fp32 gradient.
    if BLOCKS_TO_STACK:
        tl.store(stack_out_ptr + cells, grad.to(stack_out_ptr.dtype.element_ty), mask=to_blocks)
    else:
        block_cells = (token * (n_sources - 1) + source)[:, None] * WIDTH + cols[None, :]
        tl.store(blocks_out_ptr + block_cells, grad.to(blocks_out_ptr.dtype.element_ty), mask=to_blocks)
    if PARTIAL_TO_STACK:
        tl.store(stack_out_ptr + cells, grad.to(stack_out_ptr.dtype.element_ty), mask=to_partial)
    else:
        partial_cells = token[:, None] * WIDTH + cols[None, :]
        tl.store(partial_out_ptr + partial_cells, grad.to(partial_out_ptr.dtype.element_ty), mask=to_partial)


# The batch and row counts and the small factor's strides change with every call; specialized, each would compile its
# own binary mid-run. The width, a model's constant, stays specialized, so the rows' loads are provably aligned and
# vectorize, and so does the inner dimension, a source or query count of the model, two or more: the sum unrolls in
# its order.
@triton.jit(do_not_specialize=["n_batch", "m_rows", "a_batch", "a_row", "a_inner", "b_batch_rows"])
def _ordered_matmul_kernel(
    a_ptr, b_ptr, out_ptr, n_batch, m_rows, a_batch, a_row, a_inner, b_batch_rows,
    INNER: tl.constexpr, WIDTH: tl.constexpr, BLOCK_ROWS: tl.constexpr, BLOCK_COLUMNS: tl.constexpr,
):  # fmt: skip
    batch, cols, in_batch, _, mask = _tile(n_batch, WIDTH, BLOCK_ROWS, BLOCK_COLUMNS)
    row = tl.program_id(2)
    a_row_ptr = a_ptr + batch * a_batch + row * a_row
    b_rows = b_ptr + (batch * b_batch_rows * WIDTH)[:, None] + cols[None, :]
    # The first product as it is, with no +0 ahead of it, so a -0 keeps its sign.
    acc = mul_rn(tl.load(a_row_ptr, mask=in_batch, other=0.0)[:, None], tl.load(b_rows, mask=mask, other=0.0))
    for k in tl.static_range(1, INNER):
        a_k = tl.load(a_row_ptr + k * a_inner, mask=in_batch, other=0.0)
        acc = add_rn(acc, mul_rn(a_k[:, None], tl.load(b_rows + k * WIDTH, mask=mask, other=0.0)))
    tl.store(out_ptr + ((batch * m_rows + row) * WIDTH)[:, None] + cols[None, :], acc, mask=mask)


def _launch(n_rows: int, width: int) -> tuple[tuple[int, int], dict]:
    columns = min(_MAX_BLOCK_COLUMNS, triton.next_power_of_2(width))
    grid = (triton.cdiv(n_rows, _BLOCK_ROWS), triton.cdiv(width, columns))
    return grid, {"WIDTH": width, "BLOCK_ROWS": _BLOCK_ROWS, "BLOCK_COLUMNS": columns, "num_warps": _WARPS}


def _is_aligned(x: torch.Tensor) -> bool:
    return x.is_contiguous() and not x.data_ptr() % _POINTER_ALIGNMENT


def _operand(x: torch.Tensor, shape: tuple[int, ...]) -> torch.Tensor:
    """``x`` read as a contiguous ``shape``: a view where ``x`` is contiguous at an aligned address, else a copy."""
    return x.view(shape) if _is_aligned(x) else x.reshape(shape).clone(memory_format=torch.contiguous_format)


def _written(x: torch.Tensor, shape: tuple[int, ...]) -> torch.Tensor:
    if not _is_aligned(x):
        raise ValueError(
            f"block attention residual kernels write in place only to a contiguous tensor at a "
            f"{_POINTER_ALIGNMENT}-byte-aligned address, got strides {x.stride()} at {x.data_ptr():#x}: pass the "
            f"fresh output of the matmul"
        )
    return x.view(shape)


# One per device and dtype: a launch never reads or writes it, so every launch can pass the same one.
@functools.cache
def _unused(device: torch.device, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    return torch.empty(0, device=device, dtype=dtype)


def _cast_copy(source: torch.Tensor, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    """An empty ``dtype`` tensor on ``device`` laid out as ``.to``, autograd's cast, lays out its copy of ``source``, a
    meta view of the sources' stack: ``source``'s own strides where it is dense, as on one token, else dense ones. Its
    elements sit in row-major order either way, as the kernel writes them."""
    like = source.to(dtype)
    return torch.empty_strided(like.shape, like.stride(), dtype=dtype, device=device)


def split_sources_refusal(sources: SplitSources) -> str | None:
    """Why the kernels cannot read ``sources`` in place, else ``None``, naming no shape: each part's rows contiguous,
    the finished blocks' ``H`` apart, its tokens one stride apart, a multiple of 16 elements, from a 16-byte-aligned
    address."""
    width = sources.partial.shape[-1]
    for name, part, inner in (("finished blocks", sources.blocks, 2), ("partial block", sources.partial, 1)):
        if not part.numel():
            continue
        if part.stride(-1) != 1 or (inner == 2 and part.shape[-2] > 1 and part.stride(-2) != width):
            return f"{name} whose rows are not contiguous"
        stride = row_stride(part, inner)
        if stride is None or stride % _TOKEN_STRIDE_MULTIPLE:
            return f"{name} whose tokens lie no one multiple of {_TOKEN_STRIDE_MULTIPLE} elements apart"
        if part.data_ptr() % _POINTER_ALIGNMENT:
            return f"{name} at an address off {_POINTER_ALIGNMENT} bytes"
    return None


def _source_operands(sources: torch.Tensor | SplitSources, n_rows: int, width: int) -> tuple:
    """``(stack or finished blocks, partial block, the blocks' and the partial block's token strides in units of
    _TOKEN_STRIDE_MULTIPLE elements, split)`` as the kernels read the sources: the fp32 stack, or ``SplitSources``.
    Raises ``ValueError`` on split sources ``split_sources_refusal`` turns down, which would read other cells or
    compile a binary the warm-up did not."""
    if not isinstance(sources, SplitSources):
        return _operand(sources, (n_rows, width)), _unused(sources.device), 0, 0, False
    reason = split_sources_refusal(sources)
    if reason is not None:
        raise ValueError(f"block attention residual kernels cannot read {reason} in place: stack them in fp32 first")
    blocks, partial = sources
    blocks_units = row_stride(blocks, 2) // _TOKEN_STRIDE_MULTIPLE if blocks.numel() else 0
    if not blocks.numel():
        blocks = _unused(blocks.device, blocks.dtype)
    return blocks, partial, blocks_units, row_stride(partial) // _TOKEN_STRIDE_MULTIPLE, True


def source_products(sources: SplitSources, rstd: torch.Tensor | None = None) -> torch.Tensor:
    """Each source upcast times its row's ``[..., n, 1]`` fp32 norm factor ``rstd`` or, without one, itself, fp32 and
    contiguous at the stack's ``[..., n, H]`` shape: the values and layout of ``stacked * rstd``, or of
    ``stacked.square()`` whose row means the caller takes, for ``stacked = cat([blocks, partial[..., None, :]],
    -2).float()``, without that stack."""
    shape = sources.shape
    n_rows, width = math.prod(shape[:-1]), shape[-1]
    out = torch.empty(shape, device=sources.device, dtype=torch.float32)
    if n_rows:
        blocks, partial, blocks_units, partial_units, _ = _source_operands(sources, n_rows, width)
        grid, launch = _launch(n_rows, width)
        _source_rows_kernel[grid](
            blocks, partial, _unused(sources.device) if rstd is None else _operand(rstd, (n_rows,)), out, n_rows,
            shape[-2], blocks_units, partial_units, NORMED=rstd is not None, **launch,
        )  # fmt: skip
    return out


def _factor_operands(
    normed_grad: torch.Tensor | OuterProductFactors, n_rows: int, width: int, device: torch.device
) -> tuple[torch.Tensor, ...]:
    """The outer-product factors as the kernels read them, or unused pointers for a materialized gradient."""
    if not isinstance(normed_grad, OuterProductFactors):
        return tuple(_unused(device) for _ in OuterProductFactors._fields)
    weights, grad_rows, logit_grads, query = normed_grad
    return (
        _operand(weights, (n_rows,)),
        _operand(grad_rows, (grad_rows.numel() // width, width)),
        _operand(logit_grads, (n_rows,)),
        _operand(query, (width,)),
    )


def norm_gradient_products(
    stacked: torch.Tensor | SplitSources,
    normed_grad: torch.Tensor | OuterProductFactors,
    logits_term: torch.Tensor | None = None,
) -> torch.Tensor:
    """``normed_grad * stacked``, fp32 and contiguous at the ``[..., n, H]`` shape of the fp32 sources ``stacked``, or
    of the stack ``SplitSources`` stand for: the products whose row sums give the norm factor's gradient.
    ``normed_grad`` is the normalized sources' gradient, as the output's ``[..., n, H]`` term, to which this adds the
    logits' term ``logits_term`` in place, the products then overwriting ``logits_term``; or as a lone query's
    ``OuterProductFactors``, the products then fresh."""
    shape = stacked.shape
    n_rows, width = math.prod(shape[:-1]), shape[-1]
    outer = isinstance(normed_grad, OuterProductFactors)
    if outer:
        output_term = logits_term = _unused(stacked.device)
        products = torch.empty(shape, device=stacked.device, dtype=torch.float32)
    elif logits_term is None:
        raise ValueError("norm_gradient_products adds the logits' term to the output's: pass logits_term")
    else:
        output_term, logits_term = _written(normed_grad, (n_rows, width)), _written(logits_term, (n_rows, width))
        products = logits_term
    if n_rows:
        first, partial, blocks_units, partial_units, split = _source_operands(stacked, n_rows, width)
        grid, launch = _launch(n_rows, width)
        _norm_products_kernel[grid](
            first, partial, output_term, logits_term, *_factor_operands(normed_grad, n_rows, width, stacked.device),
            products, n_rows, shape[-2], blocks_units, partial_units, OUTER=outer, SPLIT=split, **launch,
        )  # fmt: skip
    return products.view(shape)


def source_gradients(
    stacked: torch.Tensor | SplitSources,
    normed_grad: torch.Tensor | OuterProductFactors,
    rstd: torch.Tensor,
    square_grads: torch.Tensor,
    *,
    block_dtype: torch.dtype,
    partial_dtype: torch.dtype,
    need_blocks: bool,
    need_partial: bool,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """``(dblocks, dpartial)``, each ``None`` unless needed: ``normed_grad * rstd + square_grads * (2 * stacked)``
    for the fp32 ``[..., n, H]`` sources ``stacked`` (or the stack ``SplitSources`` stand for), the normalized sources'
    gradient as ``norm_gradient_products`` left it, and the ``[..., n, 1]`` fp32 norm factor and square gradient. Cast
    to the promotion of ``block_dtype`` and ``partial_dtype``, the result is split as autograd's cat backward hands it
    on: views into one ``[..., n, H]`` buffer, and for a source of another dtype a fresh tensor laid out as autograd's
    cast lays out its copy."""
    lead, (n_sources, width) = stacked.shape[:-2], stacked.shape[-2:]
    n_rows, device = math.prod(lead) * n_sources, stacked.device
    promoted = torch.promote_types(block_dtype, partial_dtype)
    blocks_to_stack, partial_to_stack = block_dtype == promoted, partial_dtype == promoted
    if (need_blocks and blocks_to_stack) or (need_partial and partial_to_stack):
        stack_out = torch.empty(stacked.shape, device=device, dtype=promoted)
    else:
        stack_out = _unused(device, promoted)
    blocks_out = partial_out = None
    fresh_blocks = need_blocks and not blocks_to_stack
    fresh_partial = need_partial and not partial_to_stack
    if fresh_blocks or fresh_partial:
        stack_layout = torch.empty(stacked.shape, device="meta", dtype=promoted)
        if fresh_blocks:
            blocks_out = _cast_copy(stack_layout.narrow(-2, 0, n_sources - 1), block_dtype, device)
        if fresh_partial:
            partial_out = _cast_copy(stack_layout.narrow(-2, n_sources - 1, 1).squeeze(-2), partial_dtype, device)
    outer = isinstance(normed_grad, OuterProductFactors)
    if n_rows:
        first, partial, blocks_units, partial_units, split = _source_operands(stacked, n_rows, width)
        grid, launch = _launch(n_rows, width)
        _source_gradients_kernel[grid](
            first, partial, _unused(device) if outer else _operand(normed_grad, (n_rows, width)),
            *_factor_operands(normed_grad, n_rows, width, device), _operand(rstd, (n_rows,)),
            _operand(square_grads, (n_rows,)), stack_out,
            _unused(device, block_dtype) if blocks_out is None else blocks_out,
            _unused(device, partial_dtype) if partial_out is None else partial_out,
            n_rows, n_sources, blocks_units, partial_units, int(need_blocks), int(need_partial),
            OUTER=outer, SPLIT=split, BLOCKS_TO_STACK=blocks_to_stack, PARTIAL_TO_STACK=partial_to_stack, **launch,
        )  # fmt: skip
    if need_blocks and blocks_out is None:
        blocks_out = stack_out.narrow(-2, 0, n_sources - 1)
    if need_partial and partial_out is None:
        partial_out = stack_out.narrow(-2, n_sources - 1, 1).squeeze(-2)
    return blocks_out, partial_out


def _validate_ordered_operands(a: torch.Tensor, b: torch.Tensor) -> None:
    """Raises ``ValueError`` unless ``a`` ``[..., M, K]`` and ``b`` ``[..., K, N]`` (or ``[K, N]``) are fp32 tensors on
    one CUDA device with ``K`` at least 1, the same batch dimensions and, for a batched ``b``, ``M`` within a grid
    dimension."""
    if a.dtype != torch.float32 or b.dtype != torch.float32 or not a.is_cuda or a.device != b.device:
        raise ValueError(
            f"ordered_matmul takes fp32 operands on one CUDA device, got {a.dtype} on {a.device} and {b.dtype} on "
            f"{b.device}: cast them, as the attention residual's .float() does"
        )
    if a.dim() < 2 or b.dim() < 2 or a.shape[-1] != b.shape[-2] or a.shape[-1] < 1:
        raise ValueError(f"ordered_matmul takes [..., M, K] by [..., K, N] with K >= 1, got {a.shape} by {b.shape}")
    if b.dim() > 2 and b.shape[:-2] != a.shape[:-2]:
        raise ValueError(f"ordered_matmul broadcasts only a [K, N] b over a's batch, got {a.shape} by {b.shape}")
    if b.dim() > 2 and a.shape[-2] > _MAX_GRID_ROWS:
        raise ValueError(f"ordered_matmul takes at most {_MAX_GRID_ROWS} rows per batch, got {a.shape[-2]}")


def _ordered_operands(a: torch.Tensor, b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, bool, list[str]]:
    """``(a, b, shared, copied)`` as the kernel reads them: ``a`` as ``[batch, rows, K]`` (a ``b`` every batch shares
    puts every row of ``a`` on the batch axis), ``b`` as contiguous rows of the width, whether ``b`` is shared, and why
    each operand that could not be read as handed over was copied."""
    *_, m_rows, inner = a.shape
    shared = b.dim() == 2
    copied = []
    view = a.reshape(-1, 1, inner) if shared else a.reshape(-1, m_rows, inner)
    if view.untyped_storage().data_ptr() != a.untyped_storage().data_ptr():
        copied.append("its left operand, whose batch dimensions do not flatten onto one stride")
    if view.data_ptr() % _POINTER_ALIGNMENT:
        copied.append(f"its left operand, off {_POINTER_ALIGNMENT} bytes")
        view = view.clone(memory_format=torch.contiguous_format)
    rows = (inner if shared else view.shape[0] * inner, b.shape[-1])
    if not _is_aligned(b):
        copied.append(f"its right operand, whose rows are not contiguous or which lies off {_POINTER_ALIGNMENT} bytes")
    return view, _operand(b, rows), shared, copied


def ordered_matmul(a: torch.Tensor, b: torch.Tensor, *, on_copy: Callable[[str], None] | None = None) -> torch.Tensor:
    """``a @ b`` for fp32 CUDA ``a`` ``[..., M, K]`` and ``b`` ``[..., K, N]``, or a ``[K, N]`` ``b`` every batch
    shares, contiguous at ``[..., M, N]``, each element summed in one fixed order: the products ``a[.., m, k] *
    b[.., k, n]``, each one fp32 multiply rounded to nearest, added one at a time from ``k = 0``, the first taken as it
    is, each add rounded to nearest, subnormals kept, so it holds the bits of torch's elementwise ``mul`` and ``add``
    in that order. One inner element's sum is its one product, a single fp32 multiply rounded to nearest, which
    torch's ``mul`` gives in the same bits, signed zeros included; so that call multiplies on torch, and the kernel
    takes two inner elements or more. The kernel reads ``a`` in any strides and ``b`` as contiguous rows; an operand
    read otherwise is copied first, the reason handed to ``on_copy``. Raises ``ValueError`` as
    ``_validate_ordered_operands`` does."""
    _validate_ordered_operands(a, b)
    *lead, m_rows, inner = a.shape
    width = b.shape[-1]
    out = torch.empty((*lead, m_rows, width), device=a.device, dtype=torch.float32)
    if not out.numel():
        return out
    if inner == 1:
        return torch.mul(a, b, out=out)
    a, b, shared, copied = _ordered_operands(a, b)
    if on_copy is not None:
        for reason in copied:
            on_copy(reason)
    n_batch, rows = a.shape[0], a.shape[1]
    grid, launch = _launch(n_batch, width)
    _ordered_matmul_kernel[(*grid, rows)](
        a, b, out, n_batch, rows, *a.stride(), 0 if shared else inner, INNER=inner, **launch
    )  # fmt: skip
    return out


def warm_block_attention_residual_kernels(
    device: torch.device, width: int, outer: bool, block_dtype: torch.dtype, partial_dtype: torch.dtype, split: bool
) -> None:
    """Compile the backward's kernels for sources of ``width`` in ``block_dtype`` and ``partial_dtype``, with a lone
    query's outer products formed in them where ``outer``, on one token of two zero sources: from their fp32 stack, or
    with ``split`` read in place, the forward's kernel then too. Rank-local."""
    per_row = torch.zeros(1, 2, 1, device=device)
    if split:
        stacked = SplitSources(
            torch.zeros(1, 1, width, device=device, dtype=block_dtype),
            torch.zeros(1, width, device=device, dtype=partial_dtype),
        )
        source_products(stacked)
        source_products(stacked, per_row)
    else:
        stacked = torch.zeros(1, 2, width, device=device)
    if outer:
        query = torch.zeros(1, width, device=device)
        normed_grad = OuterProductFactors(per_row, torch.zeros(1, 1, width, device=device), per_row, query)
        norm_gradient_products(stacked, normed_grad)
    else:
        normed_grad = torch.zeros(1, 2, width, device=device)
        norm_gradient_products(stacked, normed_grad, torch.zeros(1, 2, width, device=device))
    source_gradients(
        stacked, normed_grad, per_row, per_row, block_dtype=block_dtype, partial_dtype=partial_dtype,
        need_blocks=True, need_partial=True,
    )  # fmt: skip


def warm_ordered_matmul(device: torch.device, width: int, inner: int) -> None:
    """Compile ``ordered_matmul``'s binary for rows of ``width`` summed over ``inner`` products, two or more: every
    count and stride stays out of its key, so no other shape compiles another. Rank-local."""
    ordered_matmul(torch.zeros(1, 1, inner, device=device), torch.zeros(1, inner, width, device=device))
