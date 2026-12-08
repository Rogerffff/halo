#!/usr/bin/env python
"""The block attention residual's kernel path (the matmul form's forward, the backward on the Triton kernel) against
the fp64 and fp32 matmul forms of Inkling 2's residual over every slot and query bound, views, zero states and one used
query, then what it saves, the kernel's compile count after the warm-up and batch invariance (``--part checks``, the
default). ``--part timing`` prints milliseconds per call against the matmul form at Inkling-2-Mini's call sites,
weighted by their count per step, and a tile and warp sweep."""

import argparse
import math
import os
import statistics
from types import SimpleNamespace
from typing import NamedTuple
from unittest import mock

import torch
from transformers.models.inkling2_loop.modeling_inkling2_loop import (
    Inkling2LoopBlockAttentionResidual,
    Inkling2LoopUnweightedRMSNorm,
)
from triton.runtime.errors import OutOfResources

from halo.kernels import block_attention_residual as kernels
from halo.kernels.block_attention_residual import (
    MAX_QUERIES,
    MAX_SOURCES,
    block_attention_residual_backward,
    warm_block_attention_residual_kernels,
)
from halo.model_loading.finalization import finalize_loaded_model
from halo.models import kernel_warmups
from halo.models.families import inkling2_block_residual as residual_family
from halo.models.families.inkling2_block_residual import (
    attend_with_kernel_backward,
    is_attention_residual_fusable,
    warm_attention_residuals,
)
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import fro_rel_err
from tests.common.rank_log import log
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model
from tests.cpu.models.block_attention_residual_reference import eager_attention_residual
from tests.cpu.models.inkling2_excitation import excite_fused_paths

DEV = "cuda"
KNOB = "HALO_ATTENTION_RESIDUAL_KERNELS"
EPS = 1e-6
OUTPUTS = ("out", "d_blocks", "d_partial")
GRADIENTS = OUTPUTS[1:]
# A kernel output or gradient holds under its dtype's floor or ``STOCK_ERROR_RATIO`` times what the fp32 matmul form
# loses against fp64, whichever is larger; a wrongly computed one must miss that bound by ``CONTROL_MARGIN``.
FLOORS = {torch.float32: 2e-6, torch.bfloat16: 2e-3, torch.float16: 5e-4}
STOCK_ERROR_RATIO = 1.5
CONTROL_MARGIN = 10.0
# (blocks, partial, query): the decoder's attention input, final residual and message read; its MLP input; an fp32
# run; an fp16 run; fp32 query masters beside bf16 activations.
DTYPE_COMBOS = (
    (torch.bfloat16, torch.bfloat16, torch.bfloat16),
    (torch.bfloat16, torch.float32, torch.bfloat16),
    (torch.float32, torch.float32, torch.float32),
    (torch.float16, torch.float16, torch.float16),
    (torch.bfloat16, torch.bfloat16, torch.float32),
)
# Every power-of-two bound of the source count (the kernel's slots, 2 to 16), each with padded slots and filled.
SOURCE_COUNTS = (1, 2, 3, 4, 5, 6, 8, 9, 10, MAX_SOURCES)
QUERY_COUNTS = (1, 2, 3, MAX_QUERIES)
# Widths on and off a multiple of 16 (the kernel specializes the width), under one pass and Inkling 2's two.
WIDTHS = (64, 72, 1000, 2304, 4608)
ROWS = ((1, 1), (2, 1), (1, 2), (3, 7), (5, 37), (7, 129), (2, 1000), (1, 8192))
# Elements of the widest stacked input one case takes, which keeps the fp64 reference's graph to a few GiB.
REFERENCE_BUDGET = 2**26
LENGTHS = (1, 2, 3, 7, 31, 37, 127, 128, 129, 1000, 1024, 1025, 8192)
BATCHES = (1, 2, 3, 5, 7, 16)
GRID_WIDTH, GRID_SOURCES = 256, 5
# Inkling-2-Small's final residual over 8,192 tokens: the widest call, where the matmul form peaks highest.
PEAK_WIDTH, PEAK_SOURCES, PEAK_ROWS = 4608, 9, (1, 8192)
MINI_WIDTH, MINI_ROWS, MINI_SOURCES = 2304, (16, 1024), 5
WARM_REPS, TIMED_REPS = 5, 20
SWEEP_TILES = (2048, 4096, 8192)
SWEEP_WARPS = (1, 2, 4, 8)
_KERNEL_FUNCTIONS = (kernels._block_attention_residual_bwd_kernel,)


class MiniCall(NamedTuple):
    """One kind of attention residual call in an Inkling-2-Mini step: its sources, queries and partial block dtype,
    forwards per step (a checkpointed decoder residual runs the no-grad pass and the recompute) and calls per forward.
    The message read takes its finished block as a slice of the previous pass's stack."""

    site: str
    sources: int
    queries: int
    partial_dtype: torch.dtype
    forwards: int
    count: int
    sliced: bool = False


MINI_CALLS = (
    *(MiniCall("attention_input", n, 1, torch.bfloat16, 2, c) for n, c in ((2, 7), (3, 15), (4, 13), (5, 4))),
    *(MiniCall("attention_input", n, 3, torch.bfloat16, 2, c) for n, c in ((2, 1), (3, 3), (4, 3), (5, 1))),
    *(MiniCall("mlp_input", n, 1, torch.float32, 2, c) for n, c in ((2, 6), (3, 18), (4, 18), (5, 6))),
    MiniCall("final_input", 5, 1, torch.bfloat16, 1, 1),
    MiniCall("message_input", 2, 4, torch.bfloat16, 1, 24, sliced=True),
)
# (label, sources, queries, width, sliced): Mini's widest decoder calls, its message read and Small's final residual
# with three queries.
SWEEP_CALLS = (
    ("mini n=5 q=1", 5, 1, MINI_WIDTH, False),
    ("mini n=5 q=3", 5, 3, MINI_WIDTH, False),
    ("mini message n=2 q=4", 2, 4, MINI_WIDTH, True),
    ("small n=9 q=3", 9, 3, PEAK_WIDTH, False),
)


def knob(value: str):
    return mock.patch.dict(os.environ, {KNOB: value})


def kernel_form(blocks, partial, query):
    """The family's kernel path on a frozen residual holding ``query``, with upstream's norm at ``EPS``."""
    residual = SimpleNamespace(norm=Inkling2LoopUnweightedRMSNorm(EPS), query=query)
    return attend_with_kernel_backward(residual, blocks, partial)


def matmul_form(blocks, partial, query):
    return eager_attention_residual(blocks, partial, query, EPS)


def reference_form(blocks, partial, query):
    return eager_attention_residual(blocks, partial, query, EPS, torch.float64)


def _case(rows, sources: int, queries: int, width: int, dtypes, seed: int = 0):
    """Blocks, partial block, query and cotangent of one call: each source at its own scale so the norms differ, the
    first token's first source all zero as a padded position's, unit queries so the softmax is far from uniform."""
    block_dtype, partial_dtype, query_dtype = dtypes
    generator = torch.Generator(device=DEV).manual_seed(seed)
    scales = torch.rand(sources, 1, generator=generator, device=DEV) * 4 + 0.1
    states = torch.randn(*rows, sources, width, generator=generator, device=DEV) * scales
    states.view(-1, sources, width)[0, 0] = 0
    query = torch.randn(queries, width, generator=generator, device=DEV)
    cotangent = torch.randn(*rows, queries, width, generator=generator, device=DEV)
    blocks = states[..., :-1, :].to(block_dtype).contiguous()
    partial = states[..., -1, :].to(partial_dtype).contiguous()
    return blocks, partial, query.to(query_dtype), cotangent


def _vjp(form, blocks, partial, query, cotangent):
    """``form``'s output and the gradients of the blocks and partial block for ``cotangent``, on fresh leaves."""
    blocks, partial = (t.detach().clone().requires_grad_() for t in (blocks, partial))
    out = form(blocks, partial, query)
    return (out.detach(), *torch.autograd.grad(out, (blocks, partial), cotangent.to(out.dtype)))


def _worst_element(got: torch.Tensor, want: torch.Tensor) -> str:
    diff = (got.double() - want.double()).abs()
    index = tuple(int(i) for i in torch.unravel_index(diff.argmax(), diff.shape))
    return f"worst at {index}: {got[index].item():.6g} vs {want[index].item():.6g}"


def _bitwise_report(got: torch.Tensor, want: torch.Tensor) -> str:
    """Empty when the two are bitwise equal; else the share of elements that differ and the first one."""
    if got.shape == want.shape and torch.equal(got, want):
        return ""
    if got.shape != want.shape:
        return f"shapes {tuple(got.shape)} and {tuple(want.shape)}"
    got, want = got.reshape(-1), want.reshape(-1)
    differ = got != want
    first = int(differ.nonzero()[0])
    return (
        f"{differ.double().mean().item():.2e} of elements differ, first at flat {first}: "
        f"{got[first].item():.8g} vs {want[first].item():.8g}"
    )


def _assert_bitwise(label: str, got, want, names=OUTPUTS) -> None:
    reports = {name: _bitwise_report(g, w) for name, g, w in zip(names, got, want, strict=True)}
    failed = {name: report for name, report in reports.items() if report}
    assert not failed, f"{label}: " + "; ".join(f"{name}: {report}" for name, report in failed.items())


def _whole(form):
    return form


def _bounded_errors(case, wrap=_whole, form=kernel_form):
    """``(name, error, bound, got, want)`` per output with a nonzero fp64 reference, ``form`` run through ``wrap``."""
    reference = _vjp(wrap(reference_form), *(t.double() for t in case))
    stock = _vjp(wrap(matmul_form), *case)
    fused = _vjp(wrap(form), *case)
    dtypes = (torch.float32, case[0].dtype, case[1].dtype)
    return [
        (name, fro_rel_err(got, want), max(FLOORS[dtype], STOCK_ERROR_RATIO * fro_rel_err(base, want)), got, want)
        for name, got, base, want, dtype in zip(OUTPUTS, fused, stock, reference, dtypes, strict=True)
        if want.norm() > 0
    ]


def _miss_report(name: str, got: torch.Tensor, want: torch.Tensor, columns: int) -> str:
    """Where a miss sits: its worst element, its error per source lane (``d_blocks``) or query (``out``), and its
    passes of ``columns`` columns with the least and the most error; a zero slice of the reference scores zero."""

    def error(index) -> float:
        return fro_rel_err(got[index], want[index]) if want[index].norm() > 0 else 0.0

    where = [_worst_element(got, want)]
    if name != "d_partial":
        rows = " ".join(f"{error((..., row, slice(None))):.1e}" for row in range(got.shape[-2]))
        where.append(f"by {'lane' if name == 'd_blocks' else 'query'} {rows}")
    passes = [error((..., slice(start, start + columns))) for start in range(0, got.shape[-1], columns)]
    best, worst = min(range(len(passes)), key=passes.__getitem__), max(range(len(passes)), key=passes.__getitem__)
    where.append(f"pass {best + 1} of {len(passes)} {passes[best]:.1e}, pass {worst + 1} {passes[worst]:.1e}")
    return "; ".join(where)


def _case_misses(case, label: str, wrap=_whole) -> list[str]:
    """One line per output of ``case`` past its bound, with where its error sits."""
    blocks, partial, query, _ = case
    columns = kernels._launch(blocks.shape[-2] + 1, query.shape[0], partial.shape[-1])["COLUMNS"]
    return [
        f"{label}: {name} {error:.2e} > {bound:.2e}, {_miss_report(name, got, want, columns)}"
        for name, error, bound, got, want in _bounded_errors(case, wrap)
        if not error <= bound
    ]


def _check_case(case, label: str, wrap=_whole) -> None:
    misses = _case_misses(case, label, wrap)
    assert not misses, "\n".join(misses)


def _rows_within_budget(index: int, sources: int, width: int) -> tuple[int, int]:
    """``ROWS[index]``, or the nearest earlier entry whose stacked input fits ``REFERENCE_BUDGET``."""
    return next(rows for rows in reversed(ROWS[: index + 1]) if math.prod(rows) * sources * width <= REFERENCE_BUDGET)


def test_kernels_match_fp64_no_worse_than_the_matmul_form():
    """G1. Each source count meets every dtype combination and every query count, so each slot bound (2, 4, 8 and 16
    slots, padded and filled) runs under each query count 1 to 4; widths and rows cycle beside them. Red when a
    formula, a mask, a stride, the width's tail or a miscompiled reduction at one bound is wrong, which moves an error
    by orders of magnitude. Every case runs before the verdict, so a red run lists each geometry that misses."""
    misses, covered = [], set()
    for d, dtypes in enumerate(DTYPE_COMBOS):
        for s, sources in enumerate(SOURCE_COUNTS):
            index = d * len(SOURCE_COUNTS) + s
            queries, width = QUERY_COUNTS[(d + s) % len(QUERY_COUNTS)], WIDTHS[index % len(WIDTHS)]
            rows = _rows_within_budget(index % len(ROWS), sources, width)
            case = _case(rows, sources, queries, width, dtypes, seed=index)
            misses += _case_misses(case, f"{dtypes} n={sources} q={queries} H={width} rows={rows}")
            slots = kernels._launch(sources, queries, width)["N_PAD"]
            covered.add((slots, sources == slots, queries))
    bounds = {(2**k, filled, q) for k in range(1, 5) for filled in (False, True) for q in range(1, MAX_QUERIES + 1)}
    assert bounds <= covered, f"the grid leaves out (slots, filled, queries) {sorted(bounds - covered)}"
    assert not misses, "\n".join(misses)


def test_small_final_residual_matches_fp64():
    """G1 at Inkling-2-Small's final residual over 8,192 tokens, past the grid's budget: bf16 blocks beside an fp32
    partial block, as the decoder hands them, with a bf16 and an fp32 query, one and three queries. The widest call,
    sixteen source lanes over many passes of the width; red when a fault shows only at that scale."""
    misses = []
    for queries in (1, 3):
        for dtypes in (DTYPE_COMBOS[1], (torch.bfloat16, torch.float32, torch.float32)):
            case = _case(PEAK_ROWS, PEAK_SOURCES, queries, PEAK_WIDTH, dtypes)
            misses += _case_misses(case, f"Small's final residual {dtypes} q={queries}")
    assert not misses, "\n".join(misses)


def test_every_length_and_batch_matches_fp64():
    """G1, the row grid. Red when a token count or batch is mishandled (an index past the last token, a token read by
    the wrong program), which no single shape shows."""
    misses = []
    for b, batch in enumerate(BATCHES):
        for t, length in enumerate(LENGTHS):
            queries, dtypes = QUERY_COUNTS[(b + t) % len(QUERY_COUNTS)], DTYPE_COMBOS[(b + t) % 2]
            case = _case((batch, length), GRID_SOURCES, queries, GRID_WIDTH, dtypes, seed=b * len(LENGTHS) + t)
            misses += _case_misses(case, f"B={batch} S={length} q={queries} {dtypes}")
    assert not misses, "\n".join(misses)


def _zero_query_backward(grad_out, blocks, partial, query, eps):
    return block_attention_residual_backward(grad_out, blocks, partial, torch.zeros_like(query), eps)


def _lost_gradients(grad_out, blocks, partial, query, eps):
    return torch.zeros_like(blocks), torch.zeros_like(partial)


def test_negative_controls_miss_the_bound():
    """A backward that reads a zero query and one that loses its gradients must each miss the bound by
    ``CONTROL_MARGIN``, or G1 could not see a wrong kernel."""
    case = _case((3, 37), 5, 3, MINI_WIDTH, DTYPE_COMBOS[1])
    correct = {name: (error, bound) for name, error, bound, *_ in _bounded_errors(case)}
    assert all(error <= bound for error, bound in correct.values()), correct
    for label, fault in (("a zero query", _zero_query_backward), ("lost gradients", _lost_gradients)):
        with mock.patch.object(residual_family, "block_attention_residual_backward", fault):
            wrong = {name: error for name, error, *_ in _bounded_errors(case)}
        for name in GRADIENTS:
            assert wrong[name] > CONTROL_MARGIN * correct[name][1], f"{label}: {name} scored {wrong[name]:.2e}"


def _view_vjp(make, leaves, query, cotangent):
    """The kernel path's output and the gradients of the views ``make(*leaves)`` hands it, the leaves fresh."""
    leaves = [t.detach().clone().requires_grad_() for t in leaves]
    blocks, partial = make(*leaves)
    out = kernel_form(blocks, partial, query)
    return (out.detach(), *torch.autograd.grad(out, (blocks, partial), cotangent))


def _view_cases(width: int) -> dict:
    """``name: (leaves, make, read in place)``: views of the layouts a call can hand the kernel, and whether its
    backward reads the blocks in place (else it copies them first)."""
    generator = torch.Generator(device=DEV).manual_seed(11)

    def randn(*shape, dtype=torch.bfloat16):
        return torch.randn(*shape, generator=generator, device=DEV).to(dtype)

    stack, partial = randn(2, 37, 3, width), randn(2, 37, width)
    slice_aligned = 2 * width * torch.bfloat16.itemsize % kernels._POINTER_ALIGNMENT == 0
    return {
        "message slice": ((stack, partial), lambda s, p: (s[..., 2:, :], p), slice_aligned),
        "partial sliced from the stack": ((stack,), lambda s: (s[..., :2, :], s[..., 2, :]), True),
        "transposed blocks": ((randn(2, 3, 37, width), partial), lambda t, p: (t.transpose(1, 2), p), False),
        "every other batch row": ((randn(4, 37, 3, width), randn(4, 37, width)), lambda s, p: (s[::2], p[::2]), False),
        "misaligned storage": (
            (randn(2 * 37 * 2 * width + 1), partial),
            lambda f, p: (f[1:].view(2, 37, 2, width), p),
            False,
        ),
        "fp32 partial beside its pair": (
            (randn(2, 37, 2, width), randn(2, 37, 2 * width, dtype=torch.float32)),
            lambda s, w: (s, w[..., width:]),
            True,
        ),
    }


def test_views_and_copies_agree_bitwise():
    """G2. Red when a stride, a token step or an offset is read wrong (the view's result moves off its copy's), or
    when a view the kernel claims to read in place is copied, or one it cannot read is not."""
    for width in (1000, 1001):  # The odd width puts the message slice off the pointer alignment.
        for name, (leaves, make, in_place) in _view_cases(width).items():
            blocks, partial = make(*leaves)
            reads_in_place = kernels._token_rows(blocks, width)[0].data_ptr() == blocks.data_ptr()
            assert reads_in_place == in_place, f"{name} H={width}: read in place {reads_in_place}, expected {in_place}"
            query = torch.randn(4, width, device=DEV, dtype=torch.bfloat16)
            cotangent = torch.randn(*partial.shape[:-1], 4, width, device=DEV)
            viewed = _view_vjp(make, leaves, query, cotangent)
            copied = _vjp(kernel_form, blocks.contiguous(), partial.contiguous(), query, cotangent)
            _assert_bitwise(f"{name} H={width}", viewed, copied)
    leaves, make, _ = _view_cases(1000)["message slice"]
    stack = leaves[0].detach().clone().requires_grad_()
    blocks, partial = make(stack, leaves[1])
    query, cotangent = torch.randn(4, 1000, device=DEV), torch.randn(2, 37, 4, 1000, device=DEV)
    (stack_grad,) = torch.autograd.grad(kernel_form(blocks, partial, query), stack, cotangent)
    copied = _vjp(kernel_form, blocks.contiguous(), partial, query, cotangent)
    assert not _bitwise_report(stack_grad[..., 2:, :], copied[1]), "the slice's gradient missed its rows of the stack"
    assert not stack_grad[..., :2, :].any(), "the gradient reached rows of the stack the slice does not hold"
    perturbed = blocks.detach().clone()
    perturbed[1, 5, 0, 7] += 1
    moved = _vjp(kernel_form, perturbed, partial, query, cotangent)
    assert _bitwise_report(moved[1], copied[1]), "control: a changed input left the gradient bitwise equal"


def test_zero_states_stay_finite_and_match_fp64():
    """G3. All-zero sources (each norm 1/sqrt(eps)): the output is zero, the gradients finite and within G1's bound.
    Red when eps moves out of the square root's argument; the control drops eps and gets non-finite gradients."""
    for dtypes in DTYPE_COMBOS[:3]:
        blocks, partial, query, cotangent = _case((3, 37), 4, 3, 1000, dtypes)
        blocks, partial = torch.zeros_like(blocks), torch.zeros_like(partial)
        out, d_blocks, d_partial = _vjp(kernel_form, blocks, partial, query, cotangent)
        assert not out.any(), f"{dtypes}: zero sources gave a nonzero output"
        assert all(t.isfinite().all() for t in (d_blocks, d_partial)), f"{dtypes}: a non-finite gradient"
        _check_case((blocks, partial, query, cotangent), f"zero states {dtypes}")
        no_eps = block_attention_residual_backward(cotangent, blocks, partial, query, 0.0)
        assert not all(t.isfinite().all() for t in no_eps), f"control {dtypes}: zero sources without eps stayed finite"


def test_one_used_query_matches_fp64():
    """G4. Only the first of three queries reaches the loss, as ``attention_input(...)[0]`` reads it, and a lone query
    squeezed, as the patched forward returns it. Red when the backward mishandles the zero gradient of an unused
    query or the squeezed one."""

    def first(form):
        return lambda blocks, partial, query: form(blocks, partial, query).unbind(-2)[0]

    def squeezed(form):
        return lambda blocks, partial, query: form(blocks, partial, query).squeeze(-2)

    blocks, partial, query, cotangent = _case((3, 37), 5, 3, 1000, DTYPE_COMBOS[0])
    _check_case((blocks, partial, query, cotangent[..., 0, :]), "first of three queries", wrap=first)
    blocks, partial, query, cotangent = _case((3, 37), 5, 1, 1000, DTYPE_COMBOS[1])
    _check_case((blocks, partial, query, cotangent[..., 0, :]), "one squeezed query", wrap=squeezed)


def _saved_bytes_beyond_inputs(form, blocks, partial, query) -> int:
    """Bytes of the storages ``form``'s graph keeps for its backward other than its inputs' storages, a view's base
    among them."""
    inputs = {t.untyped_storage().data_ptr() for t in (blocks, partial, query)}
    saved: dict[int, int] = {}

    def pack(tensor):
        storage = tensor.untyped_storage()
        if storage.data_ptr() not in inputs:
            saved[storage.data_ptr()] = storage.nbytes()
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
        form(blocks, partial, query)
    return sum(saved.values())


def _peak_bytes(form, blocks, partial, query, cotangent) -> int:
    """Peak allocation above the inputs over one forward and backward."""
    blocks, partial = (t.detach().clone().requires_grad_() for t in (blocks, partial))
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    out = form(blocks, partial, query)
    torch.autograd.grad(out, (blocks, partial), cotangent)
    del out
    torch.cuda.synchronize()
    return torch.cuda.max_memory_allocated() - base


def test_the_kernels_save_only_their_inputs_and_peak_lower(metrics: dict):
    """G5. The forward keeps only its inputs for the backward, as the views it was handed: the message read's slice
    keeps the previous pass's stack alive until this call's backward, and no new tensor. Red when the forward saves a
    tensor of its own; the matmul form is the control that the count sees one. At Small's widest call the kernel path
    peaks no higher than the matmul form. A view the kernel cannot read in place (G2's misaligned or strided ones) is
    copied in the backward, never saved."""
    blocks, partial, query, _ = _case((2, 37), 5, 3, 1000, DTYPE_COMBOS[1])
    blocks.requires_grad_()
    partial.requires_grad_()
    saved = _saved_bytes_beyond_inputs(kernel_form, blocks, partial, query)
    assert saved == 0, f"the kernel path saved {saved} bytes beyond its inputs"
    assert _saved_bytes_beyond_inputs(matmul_form, blocks, partial, query) > 0, "control: the count saw nothing"
    stack = torch.randn(2, 37, 3, 1000, device=DEV, dtype=torch.bfloat16, requires_grad=True)
    sliced = _saved_bytes_beyond_inputs(kernel_form, stack[..., 2:, :], stack[..., 2, :], query)
    assert sliced == 0, f"the message read's slice saved {sliced} bytes beyond its stack"
    for queries in (1, 3):
        case = _case(PEAK_ROWS, PEAK_SOURCES, queries, PEAK_WIDTH, DTYPE_COMBOS[1])
        fused, stock = _peak_bytes(kernel_form, *case), _peak_bytes(matmul_form, *case)
        metrics[f"peak_gib.q{queries}.kernel"], metrics[f"peak_gib.q{queries}.matmul"] = fused / 2**30, stock / 2**30
        log(f"  peak above inputs, q={queries}: kernel {fused / 2**30:.3f} GiB, matmul {stock / 2**30:.3f} GiB")
        assert fused <= stock, f"q={queries}: the kernel path peaks at {fused} bytes, the matmul form at {stock}"


def _compiled_binaries() -> int:
    device = torch.cuda.current_device()
    return sum(len(fn.device_caches[device][0]) for fn in _KERNEL_FUNCTIONS)


def _clear_kernel_caches() -> None:
    for fn in _KERNEL_FUNCTIONS:
        fn.device_caches.clear()


def test_no_compile_after_the_warm_up():
    """G6. After the backward kernel's warm-up of Mini's width and queries over up to five sources, calls at token
    counts 1 to 8,192, every source count within a bound (1 among them, a token with no finished block), a slice's
    token step and a strided partial block compile nothing. Red when any of them is specialized."""
    width, bounds = MINI_WIDTH, 3  # Five sources take the bounds 2, 4 and 8.
    for dtypes in DTYPE_COMBOS[:2]:
        _clear_kernel_caches()
        for queries in QUERY_COUNTS:
            warm_block_attention_residual_kernels(torch.device(DEV), *dtypes, width, queries, EPS, MINI_SOURCES)
        warm = _compiled_binaries()
        assert warm == bounds * len(QUERY_COUNTS), f"{dtypes}: the warm-up compiled {warm} binaries"
        for queries in QUERY_COUNTS:
            for sources in range(1, MINI_SOURCES + 1):
                for rows in ((1, 1), (1, 2), (1, 37), (2, 4096)):
                    _vjp(kernel_form, *_case(rows, sources, queries, width, dtypes))
            stack = torch.randn(2, 37, 3, width, device=DEV).to(dtypes[0])
            wide = torch.randn(2, 37, 2 * width, device=DEV).to(dtypes[1])
            query = torch.randn(queries, width, device=DEV).to(dtypes[2])
            cotangent = torch.randn(2, 37, queries, width, device=DEV)
            _view_vjp(lambda s, w: (s[..., 1:, :], w[..., width:]), (stack, wide), query, cotangent)
        compiled = _compiled_binaries() - warm
        assert compiled == 0, f"{dtypes}: {compiled} binaries compiled after the warm-up"


def test_a_removed_warm_up_is_caught_by_the_count():
    """G6's control: with no warm-up the first call compiles, so the count above would fail."""
    _clear_kernel_caches()
    _vjp(kernel_form, *_case((1, 37), 3, 1, MINI_WIDTH, DTYPE_COMBOS[0]))
    assert _compiled_binaries() > 0


def _tiny_mini() -> torch.nn.Module:
    """Tiny Inkling-2-Mini in bf16 on the GPU with nonzero queries, every one frozen."""
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_FAMILIES["inkling2_loop_text"])
    excite_fused_paths(model)
    model.to(DEV, torch.bfloat16)
    for name, param in model.named_parameters():
        if name.endswith("query"):
            param.requires_grad_(False)
    return model


def test_finalizing_mini_leaves_nothing_to_compile_in_a_step():
    """G6, end to end. Red when the family warm-up misses a variant a tiny Mini step meets (the step compiles), or
    when no residual of the step runs its backward on the kernel, which would make the count vacuous."""
    model = _tiny_mini()
    kernel_warmups.register_kernel_warmup(warm_attention_residuals)
    _clear_kernel_caches()
    with knob("1"):
        finalize_loaded_model(model)
    warm = _compiled_binaries()
    assert warm > 0, "finalizing warmed no kernel"
    input_ids = torch.randint(0, model.config.vocab_size, (2, 37), device=DEV)
    backward = block_attention_residual_backward
    with knob("1"), mock.patch.object(residual_family, "block_attention_residual_backward", wraps=backward) as calls:
        model(input_ids=input_ids, labels=input_ids, use_cache=False).loss.backward()
    assert calls.call_count > 0, "no residual of the step ran its backward on the kernel"
    assert _compiled_binaries() == warm, f"{_compiled_binaries() - warm} binaries compiled in the step"


def test_a_token_reads_the_same_in_any_batch_and_repeats_bitwise():
    """G7. A row alone and as the fourth of seven gets bitwise the same gradients from the kernel, and a repeat is
    bitwise equal, so neither padding nor packing changes a token. Red when a program reads across tokens or reduces in
    a varying order; the control changes one token and must move its gradient and only its. The forward is cuBLAS's
    matmul form, whose kernel choice follows the token count, so its output is not compared across batches."""
    blocks, partial, query, cotangent = _case((7, 129), 5, 3, MINI_WIDTH, DTYPE_COMBOS[1], seed=7)
    batched = _vjp(kernel_form, blocks, partial, query, cotangent)[1:]
    alone = _vjp(kernel_form, blocks[3:4], partial[3:4], query, cotangent[3:4])[1:]
    _assert_bitwise("alone vs in a batch of seven", alone, tuple(t[3:4] for t in batched), GRADIENTS)
    _assert_bitwise("repeat", _vjp(kernel_form, blocks, partial, query, cotangent)[1:], batched, GRADIENTS)
    changed = blocks.clone()
    changed[3, 5] *= 1.5
    moved = _vjp(kernel_form, changed, partial, query, cotangent)[1]
    assert _bitwise_report(moved[3, 5], batched[0][3, 5]), "control: the changed token's gradient did not move"
    untouched = torch.ones(7, 129, dtype=torch.bool, device=DEV)
    untouched[3, 5] = False
    assert not _bitwise_report(moved[untouched], batched[0][untouched]), "control: another token's gradient moved"


def test_the_predicate_admits_frozen_cuda_calls_only():
    """The family predicate on real CUDA tensors: Inkling-2-Mini's frozen bf16 residual takes the kernel backward, and
    autocast, a trained query or the knob off keep plain autograd. Red when a device or dtype check misreads a CUDA
    tensor."""
    config = SimpleNamespace(hidden_size=1000, _attn_implementation="eager")
    module = Inkling2LoopBlockAttentionResidual(config, num_queries=3).to(DEV, torch.bfloat16).requires_grad_(False)
    blocks, partial, _, _ = _case((2, 37), 4, 3, 1000, DTYPE_COMBOS[1])
    query = module.query.view(-1, 1000)
    with knob("1"):
        assert is_attention_residual_fusable(module, blocks, partial, query)
        with torch.autocast(DEV, dtype=torch.bfloat16):
            assert not is_attention_residual_fusable(module, blocks, partial, query)
        module.query.requires_grad_(True)
        assert not is_attention_residual_fusable(module, blocks, partial, module.query.view(-1, 1000))
        module.query.requires_grad_(False)
    with knob("0"):
        assert not is_attention_residual_fusable(module, blocks, partial, query)


def _timed_call(form, blocks, partial, query, cotangent) -> tuple[float, float]:
    """Median forward and backward milliseconds of ``form`` over ``TIMED_REPS`` runs after ``WARM_REPS``, by CUDA
    events, so a gap the host leaves between launches counts."""
    forward, backward = [], []
    for rep in range(WARM_REPS + TIMED_REPS):
        events = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
        events[0].record()
        out = form(blocks, partial, query)
        events[1].record()
        torch.autograd.grad(out, (blocks, partial), cotangent)
        events[2].record()
        torch.cuda.synchronize()
        if rep >= WARM_REPS:
            forward.append(events[0].elapsed_time(events[1]))
            backward.append(events[1].elapsed_time(events[2]))
    return statistics.median(forward), statistics.median(backward)


def _timing_inputs(rows, sources: int, queries: int, width: int, partial_dtype: torch.dtype, sliced: bool):
    """Leaves of one timed call; a sliced call's blocks are the last ``sources - 1`` of a three-source stack, as the
    message read's are."""
    generator = torch.Generator(device=DEV).manual_seed(sources * 10 + queries)
    if sliced:
        stack = torch.randn(*rows, 3, width, generator=generator, device=DEV).to(torch.bfloat16).requires_grad_()
        blocks = stack[..., 4 - sources :, :]
    else:
        blocks = torch.randn(*rows, sources - 1, width, generator=generator, device=DEV)
        blocks = blocks.to(torch.bfloat16).requires_grad_()
    partial = torch.randn(*rows, width, generator=generator, device=DEV).to(partial_dtype).requires_grad_()
    query = torch.randn(queries, width, generator=generator, device=DEV).to(torch.bfloat16)
    return blocks, partial, query, torch.randn(*rows, queries, width, generator=generator, device=DEV)


def _gradient_gap(inputs) -> float:
    """Relative gap of the blocks' bf16 gradient, the kernel path against the matmul form."""
    return fro_rel_err(_vjp(kernel_form, *inputs)[1], _vjp(matmul_form, *inputs)[1])


def test_mini_call_sites_timed(metrics: dict):
    """Milliseconds per call at each of Mini's call sites over 16,384 tokens, kernel against the matmul form, and the
    per-step total weighted by forwards and count: the first reading of what fusion leaves. Its check is that the timed
    calls agree; the timings are metrics, not bounds."""
    totals = {"kernel": 0.0, "matmul": 0.0}
    log(f"  {'site':<16} n q  partial   kernel fwd/bwd ms   matmul fwd/bwd ms   calls/step")
    for call in MINI_CALLS:
        inputs = _timing_inputs(MINI_ROWS, call.sources, call.queries, MINI_WIDTH, call.partial_dtype, call.sliced)
        gap = _gradient_gap(inputs)
        assert gap < FLOORS[torch.bfloat16], f"{call}: the timed kernel gradient is {gap:.2e} off the matmul form"
        key = f"{call.site}.n{call.sources}.q{call.queries}"
        for name, form in (("kernel", kernel_form), ("matmul", matmul_form)):
            forward, backward = _timed_call(form, *inputs)
            metrics[f"ms.{key}.{name}.fwd"], metrics[f"ms.{key}.{name}.bwd"] = forward, backward
            totals[name] += call.count * (call.forwards * forward + backward)
        partial_name = str(call.partial_dtype).removeprefix("torch.")
        log(
            f"  {call.site:<16} {call.sources} {call.queries}  {partial_name:<8}"
            f"  {metrics[f'ms.{key}.kernel.fwd']:7.3f} / {metrics[f'ms.{key}.kernel.bwd']:7.3f}"
            f"   {metrics[f'ms.{key}.matmul.fwd']:7.3f} / {metrics[f'ms.{key}.matmul.bwd']:7.3f}"
            f"   {call.count} x {call.forwards} fwd"
        )
    metrics["ms_per_step.kernel"], metrics["ms_per_step.matmul"] = totals["kernel"], totals["matmul"]
    metrics["retained"] = totals["kernel"] / totals["matmul"]
    log(
        f"  per step: kernel {totals['kernel']:.1f} ms, matmul {totals['matmul']:.1f} ms, "
        f"retained {metrics['retained']:.3f}"
    )


def _spills() -> int:
    """Most registers spilled by a binary compiled so far."""
    device = torch.cuda.current_device()
    return max(kernel.n_spills for fn in _KERNEL_FUNCTIONS for kernel in fn.device_caches[device][0].values())


def test_tile_and_warp_sweep(metrics: dict):
    """Forward and backward milliseconds and register spills of the kernel path per tile and warp count, the inputs
    to the choice of ``_TILE`` and ``_WARPS``. A configuration that fails to build is recorded, not raised; one that
    builds must still agree with the matmul form."""
    for label, sources, queries, width, sliced in SWEEP_CALLS:
        inputs = _timing_inputs(MINI_ROWS, sources, queries, width, torch.bfloat16, sliced)
        stock = _timed_call(matmul_form, *inputs)
        log(f"  {label}: matmul {stock[0]:.3f} / {stock[1]:.3f} ms")
        for tile in SWEEP_TILES:
            for warps in SWEEP_WARPS:
                key = f"sweep.{label}.tile{tile}.warps{warps}"
                _clear_kernel_caches()
                with mock.patch.object(kernels, "_TILE", tile), mock.patch.object(kernels, "_WARPS", warps):
                    try:
                        gap = _gradient_gap(inputs)
                        forward, backward = _timed_call(kernel_form, *inputs)
                    except OutOfResources as error:
                        metrics[f"{key}.error"] = str(error)
                        log(f"    tile {tile:5d} warps {warps}: failed to build ({error})")
                        continue
                assert gap < FLOORS[torch.bfloat16], f"{key}: the gradient is {gap:.2e} off the matmul form"
                metrics[f"{key}.fwd"], metrics[f"{key}.bwd"], metrics[f"{key}.spills"] = forward, backward, _spills()
                log(
                    f"    tile {tile:5d} warps {warps}: {forward:.3f} / {backward:.3f} ms, "
                    f"{metrics[f'{key}.spills']} spilled registers"
                )
    _clear_kernel_caches()


@gpu_test_main(exact_world_size=1, prefix="block_attention_residual_kernels", partial_state=False)
def run(ctx) -> dict:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--part", choices=("checks", "timing"), default="checks")
    args = parser.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    checks: dict[str, bool] = {}
    metrics: dict = {}
    if args.part == "timing":
        record_check(checks, "mini_call_sites_timed", lambda: test_mini_call_sites_timed(metrics))
        record_check(checks, "tile_and_warp_sweep", lambda: test_tile_and_warp_sweep(metrics))
        return {"checks": checks, "metrics": metrics}
    record_check(checks, "g1_matches_fp64", test_kernels_match_fp64_no_worse_than_the_matmul_form)
    record_check(checks, "g1_small_final_residual", test_small_final_residual_matches_fp64)
    record_check(checks, "g1_lengths_and_batches", test_every_length_and_batch_matches_fp64)
    record_check(checks, "g1_negative_controls", test_negative_controls_miss_the_bound)
    record_check(checks, "g2_views_bitwise", test_views_and_copies_agree_bitwise)
    record_check(checks, "g3_zero_states", test_zero_states_stay_finite_and_match_fp64)
    record_check(checks, "g4_one_used_query", test_one_used_query_matches_fp64)
    record_check(checks, "g5_saved_and_peak", lambda: test_the_kernels_save_only_their_inputs_and_peak_lower(metrics))
    record_check(checks, "g6_no_compile_after_warm_up", test_no_compile_after_the_warm_up)
    record_check(checks, "g6_removed_warm_up_compiles", test_a_removed_warm_up_is_caught_by_the_count)
    record_check(checks, "g6_finalizing_mini_warms", test_finalizing_mini_leaves_nothing_to_compile_in_a_step)
    record_check(checks, "g7_batch_invariant", test_a_token_reads_the_same_in_any_batch_and_repeats_bitwise)
    record_check(checks, "predicate_on_cuda", test_the_predicate_admits_frozen_cuda_calls_only)
    return {"checks": checks, "metrics": metrics}


if __name__ == "__main__":
    run()
