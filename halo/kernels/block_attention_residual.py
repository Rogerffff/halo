"""Triton kernels for the elementwise steps of the block attention residual: the forward's squares and normalized
sources read in place off the finished blocks and the partial block; the backward's products of the normalized
sources' gradient with the sources, and each source's gradient in the layout autograd's cat backward hands on. Every
row reduction stays the caller's torch op, and each step rounds once, where and in the order autograd's op rounds; a
lone query's outer products are formed as a single product plus zero, the rounding of the cuBLAS kernels vouched for."""

from __future__ import annotations

import functools
import math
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
