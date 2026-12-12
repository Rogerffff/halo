#!/usr/bin/env python
"""The norm and mix kernels behind Inkling-2-Mini's message gate, held to eager autograd bit for bit: each launch
against its torch form (every bf16 and fp16 value, sampled fp32, every layout and shape), the autograd premises the
norm's backward copies, the gate's output and every gradient, dispatch, saved bytes and compiles, and the tiny Mini's
loss, logits and gradients against the knob-off step (packed, padded, LoRA, checkpointing, decoding, FSDP2)."""

import contextlib
import copy
import itertools
import os
import statistics
import sys
from typing import NamedTuple
from unittest import mock

import torch
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling
from peft import LoraConfig, get_peft_model, inject_adapter_in_model
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
from torch.distributed.tensor import DTensor

from halo.hardware import is_hopper_gpu
from halo.kernels import tanh_gated_mix as kernels
from halo.kernels.tanh_gated_mix import tanh_gated_mix, unit_rms_concat, warm_tanh_gated_mix_kernels
from halo.model_loading.finalization import finalize_loaded_model
from halo.models import kernel_warmups
from halo.models.families import inkling2 as inkling2_family
from halo.models.families import inkling2_message_gate as family
from halo.models.families.inkling2 import apply_inkling2_patches
from halo.models.families.inkling2_message_gate import (
    fused_message_gate_forward,
    is_message_gate_fusable,
    warm_message_gate,
)
from tests.common.harness import gpu_test_main, record_check
from tests.common.inkling2 import TINY_INKLING2_LOOP_TEXT
from tests.common.numerics import fro_rel_err
from tests.common.rank_log import log, logged_messages
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model
from tests.cpu.models.inkling2_excitation import excite_fused_paths
from tests.cpu.models.tanh_gated_mix_reference import (
    TORCH_LAUNCH_FORMS,
    autograd_norm_gradients,
    build_message_gate,
    message_gate_inputs,
    stock_message_gate_forward,
    stock_tanh_gated_mix,
    stock_unit_rms_concat,
    truth_message_gate,
)

DEV = "cuda"
KNOB = "HALO_INKLING2_MESSAGE_GATE_KERNELS"
SHARED_KNOB = "HALO_INKLING2_MESSAGE_GATE_SHARED_HIDDEN_NORM"
EPS = 1e-6
MINI_HIDDEN, MINI_RANK = 2304, 64
# The fp64 reference check: a gradient holds under its dtype's floor or ``STOCK_ERROR_RATIO`` times what the eager
# path loses against fp64, whichever is larger; a wrongly computed one must miss that bound by ``CONTROL_MARGIN``.
FLOORS = {torch.float32: 2e-6, torch.bfloat16: 2e-3, torch.float16: 5e-4}
STOCK_ERROR_RATIO = 1.5
CONTROL_MARGIN = 10.0
LENGTHS = (1, 2, 3, 7, 31, 37, 127, 128, 129, 1000, 1024, 1025, 8192)
BATCHES = (1, 2, 3, 5, 7, 16)
# Elements of the widest [rows, hidden] tensor a case takes at Mini's width; past it a case runs at a width off a
# multiple of 16 in one block, which keeps the fp64 graphs to a few GiB.
REFERENCE_BUDGET = 2**24
NARROW_HIDDEN, NARROW_RANK = 72, 8
# (batch, length) for the dtype rows past the main one: one row, a few, odd, one past a power of two, a long row.
SHORT_ROWS = ((1, 1), (2, 3), (5, 37), (7, 129), (3, 1025), (1, 8192))
# (down_proj, gate projections): the main row's cast weights, fp32 masters, upstream's fp32 pins beside a bf16
# down_proj, an fp16 run.
PROJECTION_DTYPES = {
    "bf16": (torch.bfloat16, torch.bfloat16),
    "fp32": (torch.float32, torch.float32),
    "mixed": (torch.bfloat16, torch.float32),
    "fp16": (torch.float16, torch.float16),
}
GATE_PROJECTIONS = ("down_proj", "forget_gate_proj", "message_gate_proj")
INPUT_GRADIENTS = ("source", "messages")
# (scale of h, scale of m): no message, no hidden state, both zero (a padding position), tiny beside unit, huge beside
# tiny.
EDGE_SCALES = ((1.0, 0.0), (0.0, 1.0), (0.0, 0.0), (1e-5, 1.0), (1e4, 1e-4))
EDGE_ROWS = (3, 13)
MIX_OUTPUTS = ("out", "da", "db", "dh", "dm")
DOCUMENTS = (20, 33, 11)
LEFT_PAD = 7
PREFILL, DECODE_STEPS = 20, 2
LORA_RANK = 4
TIMING_ROWS = 16384
WARM_REPS, TIMED_REPS = 5, 20
# Bytes each call must move per [rows, hidden] element, every tensor once: bf16 normalized rows and gates, fp32 h, m
# and their gradients; the norm's backward writes and rereads its products and writes four gradients.
NOMINAL_BYTES = {"concat.fwd": 12, "concat.bwd": 56, "mix.fwd": 16, "mix.bwd": 28}
_KERNEL_FUNCTIONS = (
    kernels._unit_rms_concat_fwd_kernel,
    kernels._norm_products_kernel,
    kernels._norm_gradients_kernel,
    kernels._tanh_gated_mix_fwd_kernel,
    kernels._tanh_gated_mix_bwd_kernel,
)


def knob(value: str):
    return mock.patch.dict(os.environ, {KNOB: value})


@contextlib.contextmanager
def counted_kernel_calls():
    """Both kernel entry points of the family module wrapped in counting mocks, around whatever they are now."""
    with (
        mock.patch.object(family, "unit_rms_concat", wraps=family.unit_rms_concat) as concat,
        mock.patch.object(family, "tanh_gated_mix", wraps=family.tanh_gated_mix) as mix,
    ):
        yield concat, mix


class _MixRecorder:
    """Stands in for the family's mix call: runs the kernel and keeps each output. From call ``shift_from`` on it adds
    2^-6 of the message, the forward error of the controls: a change of direction the RMSNorm after every gate keeps,
    where a uniform scale would cancel."""

    def __init__(self, shift_from: int | None = None):
        self.outputs: list[torch.Tensor] = []
        self._shift_from = shift_from

    def __call__(self, a, b, h, m):
        out = tanh_gated_mix(a, b, h, m)
        if self._shift_from is not None and len(self.outputs) >= self._shift_from:
            out = out + 2**-6 * m
        self.outputs.append(out.detach().clone())
        return out


def shifted_mix(shift_from: int = 0):
    return mock.patch.object(family, "tanh_gated_mix", _MixRecorder(shift_from))


def skewed_forget_gradient():
    """A backward error of the controls: the mix's forget gradient off by 2^-6, the forward untouched."""
    original = kernels._TanhGatedMix.backward

    def skewed(ctx, grad_out):
        da, db, dh, dm = original(ctx, grad_out)
        return da * (1 + 2**-6), db, dh, dm

    return mock.patch.object(kernels._TanhGatedMix, "backward", skewed)


def presummed_norm_pair():
    """A backward error of the controls: the norm hands each input its two gradients added together, rounding the
    pair once before it meets what reached the input earlier."""
    original = kernels._norm_backward_gradients

    def presummed(*arguments):
        x_mul, x_pow, y_mul, y_pow = original(*arguments)
        return x_mul + x_pow, torch.zeros_like(x_pow), y_mul + y_pow, torch.zeros_like(y_pow)

    return mock.patch.object(kernels, "_norm_backward_gradients", presummed)


def _fp64_row_sums(products: torch.Tensor, rstd: torch.Tensor) -> torch.Tensor:
    """The square's gradient with each row summed in fp64, rounded once, where torch sums in fp32 in its own order."""
    row_sums = products.double().sum(-1, keepdim=True).float()
    return row_sums.mul(-0.5).mul(rstd.pow(3)).div(products.shape[-1])


def fp64_row_sums():
    """A backward error of the controls: the norm's row sums rounded once in fp64."""
    return mock.patch.object(kernels, "square_gradient", _fp64_row_sums)


def _without_the_round_trip(gate, h, m):
    """The kernel path with the fp32 round trip after ``down_proj`` left out, an identity forward where the three
    projections share a dtype."""
    down = gate.down_proj(family.unit_rms_concat(h, m, gate.norm.eps, gate.down_proj.weight.dtype))
    return family.tanh_gated_mix(gate.forget_gate_proj(down), gate.message_gate_proj(down), h, m)


def dropped_round_trip():
    """A backward error of the controls: the model's gates on ``_without_the_round_trip``."""
    return mock.patch.object(inkling2_family, "fused_message_gate_forward", _without_the_round_trip)


def assert_turns_red(check, label: str) -> None:
    try:
        check()
    except AssertionError:
        return
    raise AssertionError(f"{label}: the check stayed green with the error injected")


def _generator(seed: int) -> torch.Generator:
    return torch.Generator(device=DEV).manual_seed(seed)


def _randn(*shape, seed: int, dtype=torch.float32) -> torch.Tensor:
    return torch.randn(*shape, generator=_generator(seed), device=DEV).to(dtype)


def _row_shapes():
    """``(batch, length, hidden)`` over every batch and length, at Mini's width within the reference budget."""
    for batch in BATCHES:
        for length in LENGTHS:
            wide = batch * length * MINI_HIDDEN <= REFERENCE_BUDGET
            yield batch, length, MINI_HIDDEN if wide else NARROW_HIDDEN


def _rank_for(hidden: int) -> int:
    return MINI_RANK if hidden == MINI_HIDDEN else NARROW_RANK


def _views(layout: str, source: torch.Tensor, messages: torch.Tensor):
    """``(h, m)`` as the looped layer of ``layout`` cuts them from its tensors."""
    return (source.unbind(-2)[1] if layout == "full" else source), messages.unbind(-2)[2]


def _rows(x: torch.Tensor) -> torch.Tensor:
    return x.view(-1, x.shape[-1])


_BITS = {2: torch.int16, 4: torch.int32, 8: torch.int64}


def _differing(got: torch.Tensor, want: torch.Tensor) -> torch.Tensor:
    """Flat mask of the elements whose bits differ, NaN payloads aside; a zero's sign counts."""
    bits = _BITS[got.element_size()]
    got, want = got.detach().contiguous().view(-1), want.detach().contiguous().view(-1)
    return (got.view(bits) != want.view(bits)) & ~(got.isnan() & want.isnan())


def _bit_report(got: torch.Tensor, want: torch.Tensor) -> str:
    """Empty when the two hold the same bits; else how many differ and the first five, with their bits."""
    if got.shape != want.shape or got.dtype != want.dtype:
        return f"{tuple(got.shape)} {got.dtype} vs {tuple(want.shape)} {want.dtype}"
    differ = _differing(got, want)
    count = int(differ.sum())
    if not count:
        return ""
    size, bits = got.element_size(), _BITS[got.element_size()]
    flat_got, flat_want = got.detach().contiguous().view(-1), want.detach().contiguous().view(-1)
    mask = (1 << (8 * size)) - 1

    def show(values: torch.Tensor, i: int) -> str:
        return f"{values[i].item()!r} (0x{values.view(bits)[i].item() & mask:0{2 * size}x})"

    first = [f"[{i}] {show(flat_got, i)} vs {show(flat_want, i)}" for i in differ.nonzero().flatten()[:5].tolist()]
    return f"{count} of {flat_got.numel()} differ: " + "; ".join(first)


def _assert_bitwise(label: str, got, want, names=MIX_OUTPUTS) -> None:
    reports = {name: _bit_report(g, w) for name, g, w in zip(names, got, want, strict=True)}
    failed = {name: report for name, report in reports.items() if report}
    assert not failed, f"{label}: " + " | ".join(f"{name}: {report}" for name, report in failed.items())


def _mix_vjp(form, bases, rows_of, grad):
    """Output of the mix of ``rows_of(*bases)`` and the gradients of ``bases`` for ``grad``."""
    bases = [t.detach().clone().requires_grad_() for t in bases]
    out = form(*rows_of(*bases))
    return (out.detach(), *torch.autograd.grad(out, bases, grad))


def _as_given(*tensors):
    return tensors


def _spread(rows: int, hidden: int, seed: int) -> torch.Tensor:
    """fp32 values of both signs over 80 binades, a sixteenth of them zero and a sixteenth subnormal."""
    generator = _generator(seed)
    exponents = torch.randint(-40, 40, (rows, hidden), generator=generator, device=DEV).float()
    values = torch.randn(rows, hidden, generator=generator, device=DEV) * torch.exp2(exponents)
    pick = torch.randint(0, 16, (rows, hidden), generator=generator, device=DEV)
    subnormal = values.sign() * torch.rand(rows, hidden, generator=generator, device=DEV) * 2**-126
    return torch.where(pick == 0, 0.0, torch.where(pick == 1, subnormal, values))


def _every_half_value(dtype: torch.dtype) -> torch.Tensor:
    """All 65,536 bit patterns of a 16-bit float as [256, 256], infinities and NaNs among them."""
    return torch.arange(-(2**15), 2**15, dtype=torch.int32, device=DEV).to(torch.int16).view(dtype).view(256, 256)


def _exhaustive_case(dtype: torch.dtype):
    """``a`` takes every value of ``dtype``, ``b`` every value in another order; ``h``, ``m`` and the cotangent spread
    over the fp32 range, every fourth cotangent row scaled by 2^-120 so products land on subnormals."""
    a = _every_half_value(dtype)
    b = a.reshape(-1).roll(4099).view(256, 256)
    h, m, grad = (_spread(256, 256, seed) for seed in (1, 2, 3))
    grad[::4] *= 2**-120
    return (a, b, h, m), grad


def test_the_mix_is_the_eager_tail_bit_for_bit_over_every_half_value(dtype: torch.dtype):
    """Kernel B: forward and all four gradients hold the eager tail's bits for every bf16 or fp16 gate value. Red when
    the kernel contracts a product into a fused multiply-add, flushes a subnormal, takes another tanh than torch's, or
    rounds tanh's derivative another way (each shows here as a count and the first differing bits)."""
    bases, grad = _exhaustive_case(dtype)
    got = _mix_vjp(tanh_gated_mix, bases, _as_given, grad)
    want = _mix_vjp(stock_tanh_gated_mix, bases, _as_given, grad)
    _assert_bitwise(f"every {dtype} value", got, want)


def test_the_comparison_sees_one_flipped_bit():
    """The control of the bit-for-bit checks: one finite element off by its lowest bit is reported."""
    bases, grad = _exhaustive_case(torch.bfloat16)
    want = _mix_vjp(stock_tanh_gated_mix, bases, _as_given, grad)
    flipped = want[0].clone().view(-1)
    first = int(flipped.isfinite().nonzero()[0])
    flipped.view(torch.int32)[first] ^= 1
    assert _bit_report(flipped.view_as(want[0]), want[0]), "a flipped bit went unreported"


def test_tanh_derivative_form(metrics: dict):
    """Which form of ``1 - t * t`` matches torch's ``tanh_backward``: a fused multiply-add (nvcc's contraction) or a
    rounded product then a subtraction. ``TANH_GRAD_FMA`` must name the one with no differing bit; both counts are
    logged. Red when the module's choice is the other form."""
    bases, grad = _exhaustive_case(torch.bfloat16)
    want = _mix_vjp(stock_tanh_gated_mix, bases, _as_given, grad)
    mismatches = {}
    for contract in (True, False):
        with mock.patch.object(kernels, "TANH_GRAD_FMA", contract):
            got = _mix_vjp(tanh_gated_mix, bases, _as_given, grad)
        mismatches[contract] = sum(int(_differing(g, w).sum()) for g, w in zip(got[1:3], want[1:3], strict=True))
        metrics[f"tanh_grad_mismatches.{'fma' if contract else 'rounded'}"] = mismatches[contract]
    log(f"  tanh derivative: fma {mismatches[True]} differing elements, rounded product {mismatches[False]}")
    assert mismatches[kernels.TANH_GRAD_FMA] == 0, (
        f"TANH_GRAD_FMA={kernels.TANH_GRAD_FMA} leaves {mismatches[kernels.TANH_GRAD_FMA]} differing da/db elements; "
        f"the other form leaves {mismatches[not kernels.TANH_GRAD_FMA]}"
    )


def _fp32_specials() -> torch.Tensor:
    tiny = torch.finfo(torch.float32).tiny
    values = [0.0, -0.0, float("inf"), -float("inf"), float("nan"), tiny, -tiny, tiny / 2, 2**-149, -(2**-149)]
    values += [1e-20, -1e-20, 0.5, -0.5, 1.0, -1.0, 9.0, -9.0, 20.0, -20.0, 1e30, -1e30]
    return torch.tensor(values, device=DEV)


def test_the_mix_is_the_eager_tail_bit_for_bit_on_sampled_fp32_gates():
    """fp32 gates (fp32 masters) over 2^22 random bit patterns each, the specials included. Red as above."""
    count = 2**22
    a, b = (
        torch.randint(-(2**31), 2**31, (count,), generator=_generator(seed), device=DEV, dtype=torch.int64)
        .to(torch.int32)
        .view(torch.float32)
        for seed in (4, 5)
    )
    specials = _fp32_specials()
    a[: specials.numel()] = specials
    b[specials.numel() : 2 * specials.numel()] = specials
    a, b = a.view(4096, 1024), b.view(4096, 1024)
    h, m, grad = (_spread(4096, 1024, seed) for seed in (6, 7, 8))
    got = _mix_vjp(tanh_gated_mix, (a, b, h, m), _as_given, grad)
    want = _mix_vjp(stock_tanh_gated_mix, (a, b, h, m), _as_given, grad)
    _assert_bitwise("sampled fp32 gates", got, want)


def _bit_reports(got: dict, want: dict) -> list[str]:
    """``name: report`` for each tensor of ``want`` whose bits ``got`` does not hold, after checking both hold one
    set of names."""
    if got.keys() != want.keys():
        return [f"names: {sorted(got)} against {sorted(want)}"]
    reports = {name: _bit_report(got[name], tensor) for name, tensor in want.items()}
    return [f"{name}: {report}" for name, report in reports.items() if report]


def _assert_same(label: str, got: dict, want: dict) -> None:
    reports = _bit_reports(got, want)
    assert not reports, f"{label}: " + " | ".join(reports)


def _mix_layout_case(batch: int, length: int, hidden: int, layout: str, gate_dtype: torch.dtype, seed: int):
    source, messages, _, _ = message_gate_inputs(batch, length, hidden, layout, seed=seed, device=DEV)
    source[0, 0].zero_()  # a padding position's row: h and m both zero
    messages[-1, -1].zero_()
    a, b = (_randn(batch * length, hidden, seed=seed + k, dtype=gate_dtype) * 2 for k in (1, 2))
    grad = _randn(batch * length, hidden, seed=seed + 3)
    return (a, b, source, messages), grad


def test_the_mix_reads_every_layout_and_shape_bit_for_bit():
    """Every batch and length (bf16 gates) and the short list (fp16 and fp32 gates), ``h`` contiguous or at row stride
    3H, ``m`` at 4H, a zero row, then misaligned starts with odd row strides and an empty input: the eager tail's bits
    throughout, so no stride, offset or tail mask is misread. Red when a row offset or a column mask is wrong."""
    cases = [(torch.bfloat16, *shape) for shape in _row_shapes()]
    cases += [
        (dtype, batch, length, MINI_HIDDEN) for dtype in (torch.float16, torch.float32) for batch, length in SHORT_ROWS
    ]
    for dtype, batch, length, hidden in cases:
        for layout in ("sliding", "full"):
            bases, grad = _mix_layout_case(batch, length, hidden, layout, dtype, seed=batch * 7 + length)

            def rows_of(a, b, source, messages, layout=layout):
                return (a, b, *(_rows(x) for x in _views(layout, source, messages)))

            got = _mix_vjp(tanh_gated_mix, bases, rows_of, grad)
            want = _mix_vjp(stock_tanh_gated_mix, bases, rows_of, grad)
            _assert_bitwise(f"{dtype} B={batch} S={length} H={hidden} {layout}", got, want)
    rows, hidden = 37, 1000
    bases = (
        _randn(rows, hidden + 1, seed=11, dtype=torch.bfloat16),
        _randn(rows, hidden + 5, seed=12, dtype=torch.bfloat16),
        _randn(rows, hidden + 1, seed=13),
        _randn(rows, hidden + 3, seed=14),
    )

    def misaligned(a, b, h, m):
        return a[:, 1:], b[:, 5:], h[:, 1:], m[:, 3:]

    grad = _randn(rows, hidden, seed=15)
    got = _mix_vjp(tanh_gated_mix, bases, misaligned, grad)
    _assert_bitwise("misaligned", got, _mix_vjp(stock_tanh_gated_mix, bases, misaligned, grad))
    empty = torch.zeros(0, hidden, device=DEV)
    assert tanh_gated_mix(empty, empty, empty, empty).shape == (0, hidden)
    assert unit_rms_concat(empty, empty, EPS, torch.bfloat16).shape == (0, 2 * hidden)


def _spread_like(x: torch.Tensor, seed: int) -> torch.Tensor:
    """``_spread`` values in ``x``'s shape, the fp32 specials in its first row."""
    values = _spread(x.numel() // x.shape[-1], x.shape[-1], seed).view(x.shape)
    specials = _fp32_specials()
    values.view(-1, x.shape[-1])[0, : specials.numel()] = specials
    return values


def _norm_inputs(batch: int, length: int, hidden: int, layout: str, seed: int, *, spread: bool = False):
    """``(source, messages)`` of a looped layer at ``layout``, a zero row in each (a padding position), with
    ``spread`` the values of ``_spread_like`` instead of normal ones."""
    source, messages, _, _ = message_gate_inputs(batch, length, hidden, layout, seed=seed, device=DEV)
    if spread:
        source.copy_(_spread_like(source, seed + 1))
        messages.copy_(_spread_like(messages, seed + 2))
    source[0, 0].zero_()
    messages[-1, -1].zero_()
    return source, messages


def _as_tuple(outputs) -> tuple:
    return (outputs,) if isinstance(outputs, torch.Tensor) else tuple(outputs)


def _launch_reports(grad: torch.Tensor, h: torch.Tensor, m: torch.Tensor, out_dtype: torch.dtype) -> list[str]:
    """Each norm launch against its torch form on ``h``, ``m`` and the joined rows' gradient ``grad``, the row factors
    and square gradients from the module's torch ops: ``launch.output: report`` for each output off its form's bits."""
    x_rstd, y_rstd = kernels.row_rstd(h, EPS), kernels.row_rstd(m, EPS)
    products = kernels._norm_backward_products(grad, h, m)
    x_square, y_square = (kernels.square_gradient(*pair) for pair in zip(products, (x_rstd, y_rstd), strict=True))
    calls = {
        "_unit_rms_concat_forward": ((h, m, x_rstd, y_rstd, out_dtype), ("normed",)),
        "_norm_backward_products": ((grad, h, m), ("x", "y")),
        "_norm_backward_gradients": (
            (grad, h, m, x_rstd, y_rstd, x_square, y_square),
            ("x_product", "x_square", "y_product", "y_square"),
        ),
    }
    reports = []
    for name, (arguments, outputs) in calls.items():
        got, want = (_as_tuple(form(*arguments)) for form in (getattr(kernels, name), TORCH_LAUNCH_FORMS[name]))
        reports += _bit_reports(
            {f"{name}.{o}": t for o, t in zip(outputs, got, strict=True)},
            {f"{name}.{o}": t for o, t in zip(outputs, want, strict=True)},
        )
    return reports


def test_the_norm_launches_are_their_torch_forms_over_every_layout_and_shape(out_dtype: torch.dtype):
    """The norm's three launches (forward, products, gradients) hold their torch forms' bits for every batch and length
    (bf16 rows) or the short list, both layouts, spread inputs with zeros, subnormals and the fp32 specials, a zero
    row each, then misaligned views. Red when a launch rounds another way, flushes a subnormal, or misreads a stride,
    an offset or a column mask."""
    shapes = list(_row_shapes()) if out_dtype == torch.bfloat16 else [(b, s, MINI_HIDDEN) for b, s in SHORT_ROWS]
    failures = []
    for batch, length, hidden in shapes:
        for layout in ("sliding", "full"):
            source, messages = _norm_inputs(batch, length, hidden, layout, seed=length, spread=True)
            grad = _randn(batch, length, 2 * hidden, seed=length + 3, dtype=out_dtype)
            reports = _launch_reports(grad, *_views(layout, source, messages), out_dtype)
            if reports:
                failures.append(f"B={batch} S={length} H={hidden} {layout}: {reports[:3]}")
    rows, hidden = 37, 1000
    buffer = _spread(rows, hidden + 4, seed=16)
    grad = _randn(rows, 2 * hidden, seed=17, dtype=out_dtype)
    reports = _launch_reports(grad, buffer[:, 1 : hidden + 1], buffer[:, 3 : hidden + 3], out_dtype)
    if reports:
        failures.append(f"misaligned: {reports[:3]}")
    assert not failures, f"{len(failures)} cases: {failures[:5]}"


def test_the_norm_launches_take_every_gradient_value():
    """The products and gradients launches against their torch forms for a joined rows' gradient holding every bf16
    and every fp16 value, and 2^21 sampled fp32 bit patterns, on spread inputs. Red when a launch reads a subnormal,
    infinite or NaN gradient another way than torch's cast and multiply."""
    x, y = (_spread(256, 256, seed) for seed in (18, 19))
    failures = []
    for dtype in (torch.bfloat16, torch.float16):
        values = _every_half_value(dtype)
        grad = torch.cat([values, values.reshape(-1).roll(4099).view(256, 256)], -1)
        failures += [f"{dtype}: {report}" for report in _launch_reports(grad, x, y, dtype)]
    count = 2**21
    sampled = torch.randint(-(2**31), 2**31, (count,), generator=_generator(20), device=DEV, dtype=torch.int64)
    grad = sampled.to(torch.int32).view(torch.float32).view(1024, 2048)
    x, y = (_spread(1024, 1024, seed) for seed in (21, 22))
    failures += [f"fp32: {report}" for report in _launch_reports(grad, x, y, torch.float32)]
    assert not failures, failures[:5]


def _concat_vjp(form, layout, source, messages, out_dtype, cotangent) -> dict:
    """The normalized rows and the gradients of the two input tensors for one cotangent on the rows."""
    source, messages = (t.detach().clone().requires_grad_() for t in (source, messages))
    normed = form(*_views(layout, source, messages), EPS, out_dtype)
    normed.backward(cotangent.to(normed.dtype))
    return {"normed": normed.detach(), "source": source.grad, "messages": messages.grad}


def test_the_norms_are_the_eager_norms_bit_for_bit(out_dtype: torch.dtype):
    """``unit_rms_concat`` against upstream's norms joined and cast: the normalized rows and both inputs' gradients
    hold the eager bits for every batch and length (bf16 rows) or the short list, both layouts, a zero row in each
    input. Red when a row factor, a stride, the cast's rounding, a row sum or a gradient's grouping is wrong."""
    shapes = list(_row_shapes()) if out_dtype == torch.bfloat16 else [(b, s, MINI_HIDDEN) for b, s in SHORT_ROWS]
    failures = []
    for batch, length, hidden in shapes:
        for layout in ("sliding", "full"):
            source, messages = _norm_inputs(batch, length, hidden, layout, seed=length)
            cotangent = _randn(batch, length, 2 * hidden, seed=21)
            got = _concat_vjp(unit_rms_concat, layout, source, messages, out_dtype, cotangent)
            want = _concat_vjp(stock_unit_rms_concat, layout, source, messages, out_dtype, cotangent)
            reports = _bit_reports(got, want)
            if reports:
                failures.append(f"B={batch} S={length} H={hidden} {layout}: {reports}")
    assert not failures, f"{len(failures)} cases: {failures[:5]}"


def _per_node_gradients(layout, source, messages, grad, out_dtype):
    """What eager autograd hands ``h`` and ``m`` through upstream's norms joined and cast, one gradient per node, read
    off a view per node: ``(h through its product, h through its square, m through its product, m through its
    square)``."""
    source, messages = (t.detach().clone().requires_grad_() for t in (source, messages))
    views = [_views(layout, source, messages) for _ in range(2)]
    (h_product, m_product), (h_square, m_square) = views
    for view in (h_product, m_product, h_square, m_square):
        view.retain_grad()

    def norm(product, square):
        return product * torch.rsqrt(square.square().mean(-1, keepdim=True) + EPS)

    torch.cat([norm(h_product, h_square), norm(m_product, m_square)], -1).to(out_dtype).backward(grad)
    return h_product.grad, h_square.grad, m_product.grad, m_square.grad


def test_the_premises_of_the_norms_backward_hold_on_cuda(out_dtype: torch.dtype):
    """What the norm's backward copies from autograd, against autograd on CUDA for spread fp32 inputs at row stride 3H
    and 4H and a gradient of the joined rows in ``out_dtype``: each node's gradient (read off a view per node) is
    ``autograd_norm_gradients``'s and the gradients launch's, its row factor's gradient summed by ``square_gradient``
    over a contiguous product at the input's shape; and an input accumulates ``(earlier + product) + square``. The
    controls, fp64 row sums and the other grouping, each differ. Red names the premise that broke."""
    source, messages = _norm_inputs(3, 37, MINI_HIDDEN, "full", seed=23, spread=True)
    h, m = _views("full", source, messages)
    grad = _randn(3, 37, 2 * MINI_HIDDEN, seed=24, dtype=out_dtype)
    names = ("h_product", "h_square", "m_product", "m_square")
    eager = dict(zip(names, _per_node_gradients("full", source, messages, grad, out_dtype), strict=True))
    halves = grad.float().split(MINI_HIDDEN, -1)
    mirror = autograd_norm_gradients(halves[0], h, EPS) + autograd_norm_gradients(halves[1], m, EPS)
    _assert_same("autograd_norm_gradients", dict(zip(eager, mirror, strict=True)), eager)
    x_rstd, y_rstd = kernels.row_rstd(h, EPS), kernels.row_rstd(m, EPS)
    products = kernels._norm_backward_products(grad, h, m)
    squares = [kernels.square_gradient(p, rstd) for p, rstd in zip(products, (x_rstd, y_rstd), strict=True)]
    launched = kernels._norm_backward_gradients(grad, h, m, x_rstd, y_rstd, *squares)
    _assert_same("the gradients launch", dict(zip(eager, launched, strict=True)), eager)
    with fp64_row_sums():
        squares = [kernels.square_gradient(p, rstd) for p, rstd in zip(products, (x_rstd, y_rstd), strict=True)]
    rounded_once = kernels._norm_backward_gradients(grad, h, m, x_rstd, y_rstd, *squares)
    assert _bit_report(rounded_once[1], eager["h_square"]), "control: fp64 row sums agreed"
    x = h.detach().clone().requires_grad_()
    tail = _spread(3 * 37, MINI_HIDDEN, seed=25).view_as(x)
    norm = inkling2_loop_modeling.Inkling2LoopUnweightedRMSNorm(EPS)
    (accumulated,) = torch.autograd.grad((norm(x), x * 1.0), (x,), (halves[0], tail))
    product, square = autograd_norm_gradients(halves[0], h, EPS)
    report = _bit_report(accumulated, (tail + product) + square)
    assert not report, f"accumulation: {report}"
    assert _bit_report(accumulated, tail + (product + square)), "control: the other grouping agreed"


def test_offsets_past_two_to_the_31_elements():
    """Rows read at element offsets past 2^31 (an 8 GiB fp32 buffer, row stride 2^30 + 64) give the bits of their
    contiguous copies, forward and backward, in both functions. Red when a row offset is computed in 32 bits."""
    rows, hidden = 3, 64
    stride = 2**30 + hidden
    buffer = torch.zeros(2 * stride + 4 * hidden, device=DEV)
    views = [buffer.as_strided((rows, hidden), (stride, 1), offset) for offset in (0, 2 * hidden)]
    for seed, view in enumerate(views):
        view.copy_(_randn(rows, hidden, seed=31 + seed))
    buffer.requires_grad_()
    h, m = (buffer.as_strided((rows, hidden), (stride, 1), offset) for offset in (0, 2 * hidden))
    copies = [t.detach().contiguous().requires_grad_() for t in (h, m)]
    a, b = (_randn(rows, hidden, seed=33 + k, dtype=torch.bfloat16).requires_grad_() for k in range(2))
    grad = _randn(rows, hidden, seed=35)
    results = []
    for x, y in ((h, m), copies):
        out = tanh_gated_mix(a, b, x, y)
        results.append((out, *torch.autograd.grad(out, (a, b, x, y), grad)))
    _assert_bitwise("mix past 2^31", *results)
    cotangent = _randn(rows, 2 * hidden, seed=36, dtype=torch.bfloat16)
    results = []
    for x, y in ((h, m), copies):
        normed = unit_rms_concat(x, y, EPS, torch.bfloat16)
        results.append((normed, *torch.autograd.grad(normed, (x, y), cotangent)))
    _assert_bitwise("norms past 2^31", *results, names=("normed", "dx", "dy"))


def _gate(hidden: int, config: str, *, trained: bool = True, seed: int = 0) -> torch.nn.Module:
    gate = build_message_gate(hidden, _rank_for(hidden), *PROJECTION_DTYPES[config], eps=EPS, seed=seed).to(DEV)
    return gate.requires_grad_(trained)


def _gate_vjp(forward, gate, layout, source, messages, cotangent) -> dict:
    """Output and the gradients of the two input tensors and the gate's trained weights."""
    gate.zero_grad(set_to_none=True)
    source, messages = (t.detach().clone().requires_grad_() for t in (source, messages))
    out = forward(gate, *_views(layout, source, messages))
    out.backward(cotangent.to(out.dtype))
    results = {"out": out.detach(), "source": source.grad, "messages": messages.grad}
    return results | {name: p.grad for name, p in gate.named_parameters() if p.grad is not None}


def _gate_pair(gate, layout, source, messages, forward=fused_message_gate_forward) -> tuple[dict, dict]:
    """``(kernel path, eager path)`` outputs and gradients for one cotangent."""
    cotangent = _randn(*_views(layout, source, messages)[0].shape, seed=41)
    return (
        _gate_vjp(forward, gate, layout, source, messages, cotangent),
        _gate_vjp(stock_message_gate_forward, gate, layout, source, messages, cotangent),
    )


def test_the_gate_is_the_eager_gate_bit_for_bit(metrics: dict):
    """The whole gate on the kernel path, fully trained: its output, with grad and without, and every gradient, the
    inputs' and each projection's, hold the eager forward's bits for every batch and length on the main row's bf16
    projections and the short list on fp32, mixed and fp16 ones, both layouts, a zero row in each input; each call
    runs both kernels once. Red when the kernel path computes another gate, groups or drops a gradient, or falls back
    (the call counts)."""
    cases = [("bf16", *shape) for shape in _row_shapes()]
    cases += [(config, b, s, MINI_HIDDEN) for config in ("fp32", "mixed", "fp16") for b, s in SHORT_ROWS]
    failures = []
    for config, batch, length, hidden in cases:
        gate = _gate(hidden, config)
        for layout in ("sliding", "full"):
            source, messages = _norm_inputs(batch, length, hidden, layout, seed=batch + length)
            with counted_kernel_calls() as (concat, mix):
                fused, stock = _gate_pair(gate, layout, source, messages)
            assert concat.call_count == mix.call_count == 1, f"{config} {layout}: the kernels did not both run"
            reports = _bit_reports(fused, stock)
            with torch.no_grad():
                plain = fused_message_gate_forward(gate, *_views(layout, source, messages))
            report = _bit_report(plain, stock["out"])
            if report:
                reports.append(f"out without grad: {report}")
            if reports:
                failures.append(f"{config} B={batch} S={length} H={hidden} {layout}: {reports[:3]}")
    metrics["gate_bitwise_cases"] = 2 * len(cases)
    assert not failures, f"{len(failures)} cases: {failures[:5]}"


def test_edge_inputs_are_the_eager_gate_bit_for_bit(metrics: dict):
    """No message, no hidden state, both zero, and scales far apart, for every projection dtype and layout: the output
    and every gradient hold the eager forward's bits. Where the eager path overflows, as fp16 projections beside an
    ``h`` of 1e4 do (the forget projection's output gradient, ``grad * h`` times tanh's slope, passes fp16's 65,504),
    the kernel path overflows on the same elements to the same values; such cases are logged."""
    failures, overflows = [], []
    for config in PROJECTION_DTYPES:
        gate = _gate(MINI_HIDDEN, config)
        for scale in EDGE_SCALES:
            for layout in ("sliding", "full"):
                source, messages, _, _ = message_gate_inputs(*EDGE_ROWS, MINI_HIDDEN, layout, scale=scale, device=DEV)
                fused, stock = _gate_pair(gate, layout, source, messages)
                overflowing = sorted(name for name, value in stock.items() if not value.isfinite().all())
                if overflowing:
                    overflows.append(f"{config} scale={scale} {layout}: {overflowing}")
                reports = _bit_reports(fused, stock)
                if reports:
                    failures.append(f"{config} scale={scale} {layout}: {reports[:3]}")
    metrics["gate_edge_eager_overflows"] = overflows
    log(f"  edge cases the eager path overflows on: {overflows}")
    assert not failures, failures[:5]


def test_negative_controls_of_the_gate_are_caught():
    """A negated forget projection changes the output's bits; a mix backward that loses ``h``'s gradient changes
    ``h``'s; a pre-summed norm pair and fp64 row sums keep the output and the projections' gradients and change both
    inputs'."""
    gate = _gate(MINI_HIDDEN, "bf16")
    source, messages = _norm_inputs(2, 37, MINI_HIDDEN, "full", seed=42)
    fused, stock = _gate_pair(gate, "full", source, messages)
    _assert_same("unfaulted", fused, stock)
    flipped = copy.deepcopy(gate)
    with torch.no_grad():
        flipped.forget_gate_proj.weight.neg_()
    assert _bit_report(_gate_pair(flipped, "full", source, messages)[0]["out"], stock["out"]), "a negated forget"
    original = kernels._TanhGatedMix.backward

    def lost_h(ctx, grad_out):
        da, db, dh, dm = original(ctx, grad_out)
        return da, db, torch.zeros_like(dh), dm

    with mock.patch.object(kernels._TanhGatedMix, "backward", lost_h):
        lost, _ = _gate_pair(gate, "full", source, messages)
    assert _bit_report(lost["source"], stock["source"]), "a lost h gradient"
    for label, fault in (("a pre-summed norm pair", presummed_norm_pair), ("fp64 row sums", fp64_row_sums)):
        with fault():
            wrong, _ = _gate_pair(gate, "full", source, messages)
        moved = {name for name in stock if _bit_report(wrong[name], stock[name])}
        assert moved == set(INPUT_GRADIENTS), f"{label} moved {sorted(moved)}"


def _sliding_layer(forward, gates, source, messages) -> dict:
    """A sliding layer's q, k and v gates on one ``h`` beside their own messages, each output's gradient fixed: the
    outputs and the gradients of ``h``, the messages and every gate weight."""
    for gate in gates:
        gate.zero_grad(set_to_none=True)
    source, messages = (t.detach().clone().requires_grad_() for t in (source, messages))
    outputs = [forward(gate, source, m) for gate, m in zip(gates, messages.unbind(-2)[:3], strict=True)]
    torch.autograd.backward(outputs, [_randn(*out.shape, seed=43 + k) for k, out in enumerate(outputs)])
    results = {f"out{k}": out.detach() for k, out in enumerate(outputs)}
    results |= {"source": source.grad, "messages": messages.grad}
    for k, gate in enumerate(gates):
        results |= {f"{k}.{name}": p.grad for name, p in gate.named_parameters() if p.grad is not None}
    return results


def test_gates_sharing_h_are_the_eager_gates_bit_for_bit():
    """A sliding layer's q, k and v gates read one ``h``, whose gradient adds nine contributions, gate after gate:
    each gate's mix, its norm's product and its square. On the kernels they arrive one at a time in eager order, so
    every output and gradient holds the eager bits, on bf16 and fp32 projections, with ``h``'s row factor computed
    once (``HALO_INKLING2_MESSAGE_GATE_SHARED_HIDDEN_NORM`` on) or once per gate, with grad on and in the
    no-grad first pass alike, beside each message's own; a pre-summed norm pair moves ``h``'s gradient."""
    source, messages = _norm_inputs(2, 129, MINI_HIDDEN, "sliding", seed=44)
    for config, shared in itertools.product(("bf16", "fp32"), ("1", "0")):
        gates = [_gate(MINI_HIDDEN, config, seed=k) for k in range(3)]
        # (the factors of h, every factor): once and once per message where shared, else one each per gate.
        counts = (1, 4) if shared == "1" else (0, 6)
        for grad in (True, False):
            with (
                counted_kernel_calls() as (concat, mix),
                mock.patch.dict(os.environ, {SHARED_KNOB: shared}),
                mock.patch.object(family, "row_rstd", wraps=family.row_rstd) as hidden_factors,
                mock.patch.object(kernels, "row_rstd", wraps=kernels.row_rstd) as gate_factors,
            ):
                if grad:
                    fused = _sliding_layer(fused_message_gate_forward, gates, source, messages)
                else:
                    # A fresh h, as each first pass makes one: a factor held on ``source`` would serve this pass.
                    hidden = source.detach().clone()
                    with torch.no_grad():
                        first_pass = [
                            fused_message_gate_forward(gate, hidden, message)
                            for gate, message in zip(gates, messages.unbind(-2)[:3], strict=True)
                        ]
            assert concat.call_count == mix.call_count == 3
            got = (hidden_factors.call_count, hidden_factors.call_count + gate_factors.call_count)
            assert got == counts, f"{config} shared {shared} grad {grad}: row factors {got}, not {counts}"
        with torch.no_grad():
            stock_first_pass = [
                stock_message_gate_forward(gate, source, message)
                for gate, message in zip(gates, messages.unbind(-2)[:3], strict=True)
            ]
        assert all(torch.equal(got, want) for got, want in zip(first_pass, stock_first_pass, strict=True))
        stock = _sliding_layer(stock_message_gate_forward, gates, source, messages)
        _assert_same(f"{config} shared h, shared factor {shared}", fused, stock)
        with presummed_norm_pair():
            summed = _sliding_layer(fused_message_gate_forward, gates, source, messages)
        assert _bit_report(summed["source"], stock["source"]), f"{config}: control: a pre-summed pair agreed"


def _adapted_gate(config: str) -> torch.nn.Module:
    """A gate with a LoRA adapter, nonzero both ways, on each of its three projections."""
    gate = _gate(MINI_HIDDEN, config)
    lora = LoraConfig(r=LORA_RANK, lora_alpha=8, target_modules=list(GATE_PROJECTIONS), init_lora_weights=False)
    return inject_adapter_in_model(lora, gate)


def test_adapters_on_every_projection_keep_the_eager_bits():
    """A LoRA adapter on each projection, every projection dtype: the output and every gradient, the adapters'
    included, hold the eager bits. On bf16 projections the control leaves out the fp32 round trip between them: each
    adapter's gradient then meets the other projection's before its base layer's, and ``h``'s gradient moves."""
    source, messages = _norm_inputs(2, 37, MINI_HIDDEN, "full", seed=45)
    for config in PROJECTION_DTYPES:
        gate = _adapted_gate(config)
        with counted_kernel_calls() as (concat, mix):
            fused, stock = _gate_pair(gate, "full", source, messages)
        assert concat.call_count == mix.call_count == 1, f"{config}: the adapted gate fell back"
        _assert_same(f"{config} adapters", fused, stock)
        assert sum("lora_B" in name for name in stock) == len(GATE_PROJECTIONS), f"{config}: premise: adapters train"
        if config == "bf16":
            dropped, _ = _gate_pair(gate, "full", source, messages, forward=_without_the_round_trip)
            assert not _bit_report(dropped["out"], stock["out"]), "premise: the round trip is an identity forward"
            assert _bit_report(dropped["source"], stock["source"]), "control: the dropped round trip agreed"


def _truth_vjp(gate, layout, source, messages, cotangent) -> dict:
    source, messages = (t.detach().double().requires_grad_() for t in (source, messages))
    names = [f"{name}.weight" for name in GATE_PROJECTIONS]
    weights = [getattr(gate, name).weight for name in GATE_PROJECTIONS]
    leaves = [w.detach().double().requires_grad_(w.requires_grad) for w in weights]
    out = truth_message_gate(*_views(layout, source, messages), *leaves, gate.norm.eps)
    out.backward(cotangent.double())
    results = {"out": out.detach(), "source": source.grad, "messages": messages.grad}
    return results | {name: leaf.grad for name, leaf in zip(names, leaves, strict=True) if leaf.requires_grad}


def _fp64_errors(gate, fused: dict, stock: dict, truth: dict) -> dict[str, tuple[float, float]]:
    """``{quantity: (kernel path error, bound)}`` against fp64 for the output, the inputs and each trained projection,
    the eager path setting each bound."""
    dtypes = {"out": torch.float32, "source": torch.float32, "messages": torch.float32}
    dtypes |= {f"{name}.weight": getattr(gate, name).weight.dtype for name in GATE_PROJECTIONS}
    errors = {}
    for name, dtype in dtypes.items():
        if truth[name].norm() > 0:
            bound = max(FLOORS[dtype], STOCK_ERROR_RATIO * fro_rel_err(stock[name], truth[name]))
            errors[name] = (fro_rel_err(fused[name], truth[name]), bound)
    return errors


def test_the_gate_matches_fp64():
    """The independent reference: on the main row's bf16 projections, over the short list and both layouts, the
    output and every gradient on the kernel path are within their bound of the fp64 gate. The control, a negated
    forget projection measured against the unnegated gate's truth, misses the output's bound by ``CONTROL_MARGIN``."""
    failures = []
    for batch, length in SHORT_ROWS:
        gate = _gate(MINI_HIDDEN, "bf16")
        for layout in ("sliding", "full"):
            source, messages = _norm_inputs(batch, length, MINI_HIDDEN, layout, seed=46)
            fused, stock = _gate_pair(gate, layout, source, messages)
            truth = _truth_vjp(gate, layout, source, messages, _randn(*fused["out"].shape, seed=41))
            errors = _fp64_errors(gate, fused, stock, truth)
            misses = [f"{name} {error:.2e} > {bound:.2e}" for name, (error, bound) in errors.items() if error > bound]
            if misses:
                failures.append(f"B={batch} S={length} {layout}: {misses}")
    assert not failures, failures[:5]
    flipped = copy.deepcopy(gate)
    with torch.no_grad():
        flipped.forget_gate_proj.weight.neg_()
    wrong, _ = _gate_pair(flipped, layout, source, messages)
    error, bound = _fp64_errors(gate, wrong, stock, truth)["out"]
    assert error > CONTROL_MARGIN * bound, f"control: a negated forget projection is {error / bound:.1f} times off"


def test_the_predicate_admits_cuda_gates_in_any_grad_mode_and_autocast():
    """On real CUDA tensors the gate is served with grad, without it, in inference mode and under bf16 or fp16
    autocast; the knob off, bf16 inputs not upcast and a transposed view are not. Red when a device, dtype or layout
    check misreads a CUDA tensor, or when dispatch starts to read grad mode or autocast."""
    gate = _gate(MINI_HIDDEN, "bf16")
    h, m = message_gate_inputs(2, 37, MINI_HIDDEN, "full", device=DEV)[2:]
    with knob("1"):
        contexts = (
            contextlib.nullcontext(),
            torch.no_grad(),
            torch.inference_mode(),
            torch.autocast(DEV, dtype=torch.bfloat16),
            torch.autocast(DEV, dtype=torch.float16),
        )
        for context in contexts:
            with context:
                assert is_message_gate_fusable(gate, h, m), f"refused under {context}"
        assert not is_message_gate_fusable(gate, h.bfloat16(), m)
        assert not is_message_gate_fusable(gate, h.transpose(0, 1), m.transpose(0, 1))
    with knob("0"):
        assert not is_message_gate_fusable(gate, h, m)


def test_the_module_call_dispatches_on_the_knob():
    """Through ``gate(h, m)``, the patched forward's dispatch: knob on, both kernels once; knob off, none; the eager
    forward's bits both ways. Red when the patched forward stops dispatching (the counts)."""
    gate = _gate(MINI_HIDDEN, "bf16")
    h, m = message_gate_inputs(2, 37, MINI_HIDDEN, "full", device=DEV)[2:]
    want = stock_message_gate_forward(gate, h, m)
    for value in ("1", "0"):
        with knob(value), counted_kernel_calls() as (concat, mix):
            out = gate(h, m)
        assert concat.call_count == mix.call_count == int(value), f"knob {value}"
        report = _bit_report(out, want)
        assert not report, f"knob {value}: {report}"


def _one_path_counts(gate, h, m) -> tuple[int, torch.Tensor, torch.Tensor]:
    with knob("1"), counted_kernel_calls() as (concat, mix):
        with torch.no_grad():
            first = gate(h, m)
        recompute = gate(h, m)
    assert concat.call_count == mix.call_count
    return concat.call_count, first, recompute.detach()


def test_a_checkpoints_no_grad_pass_and_its_recompute_take_one_path():
    """A reentrant checkpoint's first pass runs under ``no_grad`` and its recompute with grad: both take the kernels
    and give the eager forward's bits. The control makes dispatch read grad mode; the count then sees one kernel pass,
    not two."""
    gate = _gate(MINI_HIDDEN, "bf16")
    h, m = message_gate_inputs(2, 37, MINI_HIDDEN, "full", device=DEV)[2:]
    calls, first, recompute = _one_path_counts(gate, h, m)
    assert calls == 2, f"{calls} of 2 passes took the kernels"
    want = stock_message_gate_forward(gate, h, m).detach()
    for label, out in (("no-grad pass", first), ("recompute", recompute)):
        report = _bit_report(out, want)
        assert not report, f"{label}: {report}"
    original = inkling2_family.is_message_gate_fusable

    def grad_dependent(*arguments):
        return torch.is_grad_enabled() and original(*arguments)

    with mock.patch.object(inkling2_family, "is_message_gate_fusable", grad_dependent):
        calls, _, _ = _one_path_counts(gate, h, m)
    assert calls == 1, "control: a grad-dependent dispatch went unseen"


class _SubclassedNorm(inkling2_loop_modeling.Inkling2LoopUnweightedRMSNorm):
    pass


def test_unservable_gates_run_the_eager_forward_bit_for_bit():
    """A subclassed or hooked norm, an fp64 ``down_proj``, transposed views, the knob off and a CPU gate: no kernel
    runs and the output and every gradient hold the eager forward's bits. Red when dispatch admits one of them."""
    source, messages, _, _ = message_gate_inputs(2, 37, MINI_HIDDEN, "full", device=DEV)
    cotangent = _randn(2, 37, MINI_HIDDEN, seed=51)

    def subclassed(gate):
        gate.norm.__class__ = _SubclassedNorm

    def hooked(gate):
        gate.norm.register_forward_hook(lambda *_: None)

    def fp64_down(gate):
        gate.down_proj.double()

    cases = {"subclassed norm": subclassed, "hooked norm": hooked, "fp64 down_proj": fp64_down, "knob off": None}
    for label, mutate in cases.items():
        gate = _gate(MINI_HIDDEN, "bf16")
        if mutate is not None:
            mutate(gate)
        with knob("0" if mutate is None else "1"), counted_kernel_calls() as (concat, mix):
            got = _gate_vjp(lambda g, h, m: g(h, m), gate, "full", source, messages, cotangent)
        assert concat.call_count == mix.call_count == 0, f"{label}: a kernel ran"
        want = _gate_vjp(stock_message_gate_forward, gate, "full", source, messages, cotangent)
        _assert_bitwise(label, list(got.values()), list(want.values()), names=list(want))
    for label, gate, h, m in (
        ("transposed", _gate(MINI_HIDDEN, "bf16"), *_views("full", source.transpose(0, 1), messages.transpose(0, 1))),
        ("cpu", _gate(MINI_HIDDEN, "bf16").cpu(), *(x.cpu() for x in _views("full", source, messages))),
    ):
        with knob("1"), counted_kernel_calls() as (concat, mix):
            out = gate(h, m)
        assert concat.call_count == mix.call_count == 0, f"{label}: a kernel ran"
        assert not _bit_report(out, stock_message_gate_forward(gate, h, m)), label


def test_projections_the_mix_cannot_read_take_the_eager_tail():
    """A forget projection in fp32 beside a message projection in bf16: the norms run on their kernels, the tail
    eagerly; the output and every gradient hold the eager bits."""
    gate = _gate(MINI_HIDDEN, "fp32")
    gate.message_gate_proj.bfloat16()
    source, messages = _norm_inputs(2, 37, MINI_HIDDEN, "full", seed=47)
    with counted_kernel_calls() as (concat, mix):
        fused, stock = _gate_pair(gate, "full", source, messages)
    assert concat.call_count == 1 and mix.call_count == 0
    _assert_same("eager tail", fused, stock)


def test_autocast_keeps_the_kernel_path_on_the_eager_bits():
    """Autocast reaches only the three projections, which keep their calls: under bf16 and fp16 autocast the module
    call on the kernels gives the eager forward's output and every gradient bit for bit. Red when the kernel path
    recasts what autocast returns or skips an autocast cast."""
    source, messages = _norm_inputs(2, 37, MINI_HIDDEN, "full", seed=48)
    cotangent = _randn(2, 37, MINI_HIDDEN, seed=52)
    for autocast_dtype in (torch.bfloat16, torch.float16):
        for config in ("bf16", "fp32", "mixed"):
            gate = _gate(MINI_HIDDEN, config)
            results = {}
            for value in ("0", "1"):
                with knob(value), counted_kernel_calls() as (concat, mix), torch.autocast(DEV, dtype=autocast_dtype):
                    results[value] = _gate_vjp(lambda g, h, m: g(h, m), gate, "full", source, messages, cotangent)
                assert concat.call_count == mix.call_count == int(value), f"{config}: knob {value} dispatch"
            _assert_same(f"{config} under {autocast_dtype} autocast", results["1"], results["0"])


def _saved_bytes_beyond_inputs(run, kept) -> int:
    """Bytes of the storages ``run``'s graph keeps for its backward other than the storages of ``kept``."""
    excluded = {t.untyped_storage().data_ptr() for t in kept}
    saved: dict[int, int] = {}

    def pack(tensor):
        storage = tensor.untyped_storage()
        if storage.data_ptr() not in excluded:
            saved[storage.data_ptr()] = storage.nbytes()
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
        run()
    return sum(saved.values())


def _peak_bytes(forward, gate, layout, source, messages, cotangent) -> int:
    source, messages = (t.detach().clone().requires_grad_() for t in (source, messages))
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    out = forward(gate, *_views(layout, source, messages))
    out.backward(cotangent)
    del out
    torch.cuda.synchronize()
    return torch.cuda.max_memory_allocated() - base


def test_the_kernel_path_saves_a_third_of_the_eager_path(metrics: dict):
    """Per token of a frozen bf16 gate the kernel path keeps the two gates (4H bytes) and two fp32 row factors, against
    the eager path's three fp32 [rows, H] tensors. Red when the mix kernel saves tanh's output or the norm kernel the
    normalized rows. Peaks over one step at 16,384 tokens are logged for frozen and trained gates."""
    batch, length = 2, 37
    for trained in (False, True):
        gate = _gate(MINI_HIDDEN, "bf16", trained=trained)
        source, messages, _, _ = message_gate_inputs(batch, length, MINI_HIDDEN, "full", device=DEV)
        source.requires_grad_()
        messages.requires_grad_()
        kept = [source, messages, *gate.parameters()]
        saved = {
            name: _saved_bytes_beyond_inputs(lambda f=forward: f(gate, *_views("full", source, messages)), kept)
            for name, forward in (("kernel", fused_message_gate_forward), ("eager", stock_message_gate_forward))
        }
        per_token = {name: value / (batch * length) for name, value in saved.items()}
        key = "trained" if trained else "frozen"
        for name, value in per_token.items():
            metrics[f"saved_bytes_per_token.{key}.{name}"] = value
        log(f"  saved per token, {key}: kernel {per_token['kernel']:.0f} B, eager {per_token['eager']:.0f} B")
        if not trained:
            assert per_token["kernel"] <= 4 * MINI_HIDDEN + 8, per_token
            assert per_token["eager"] >= 2 * per_token["kernel"], per_token
    for trained in (False, True):
        gate = _gate(MINI_HIDDEN, "bf16", trained=trained)
        source, messages, _, _ = message_gate_inputs(1, TIMING_ROWS, MINI_HIDDEN, "sliding", device=DEV)
        cotangent = _randn(1, TIMING_ROWS, MINI_HIDDEN, seed=53)
        key = "trained" if trained else "frozen"
        for name, forward in (("kernel", fused_message_gate_forward), ("eager", stock_message_gate_forward)):
            peak = _peak_bytes(forward, gate, "sliding", source, messages, cotangent) / 2**30
            metrics[f"peak_gib.{key}.{name}"] = peak
        kernel_peak, eager_peak = metrics[f"peak_gib.{key}.kernel"], metrics[f"peak_gib.{key}.eager"]
        log(f"  peak above inputs at 16,384 tokens, {key}: kernel {kernel_peak:.3f} GiB, eager {eager_peak:.3f} GiB")


def test_runs_repeat_bitwise():
    gate = _gate(MINI_HIDDEN, "bf16")
    source, messages, _, _ = message_gate_inputs(7, 129, MINI_HIDDEN, "full", device=DEV)
    cotangent = _randn(7, 129, MINI_HIDDEN, seed=54)
    first = _gate_vjp(fused_message_gate_forward, gate, "full", source, messages, cotangent)
    second = _gate_vjp(fused_message_gate_forward, gate, "full", source, messages, cotangent)
    _assert_same("repeat", second, first)


def _compiled_binaries() -> int:
    device = torch.cuda.current_device()
    return sum(len(fn.device_caches[device][0]) for fn in _KERNEL_FUNCTIONS)


def _clear_kernel_caches() -> None:
    for fn in _KERNEL_FUNCTIONS:
        fn.device_caches.clear()


# Triton specializes an integer on divisibility by 16 and on 1: row counts on and off both.
ROW_COUNTS = ((1, 1), (1, 37), (1, 512), (3, 171), (1, 2049), (1, 8192))


def test_no_compile_after_the_warm_up():
    """After one warm-up at Mini's width, every projection dtype, row count, layout, a misaligned view, a frozen gate
    and a no-grad forward compile nothing, and the width and row strides are runtime arguments. Red when a shape, a
    stride, an alignment or a dtype the warm-up skips is specialized."""
    _clear_kernel_caches()
    warm_tanh_gated_mix_kernels(torch.device(DEV, torch.cuda.current_device()), MINI_HIDDEN, EPS)
    warm = _compiled_binaries()
    assert warm == len(_KERNEL_FUNCTIONS) * len(kernels.SUPPORTED_DTYPES), f"the warm-up compiled {warm} binaries"
    for config in PROJECTION_DTYPES:
        for trained in (True, False):
            gate = _gate(MINI_HIDDEN, config, trained=trained)
            for rows in ROW_COUNTS:
                cotangent = _randn(*rows, MINI_HIDDEN, seed=55)
                for layout in ("sliding", "full"):
                    source, messages, _, _ = message_gate_inputs(*rows, MINI_HIDDEN, layout, device=DEV)
                    _gate_vjp(fused_message_gate_forward, gate, layout, source, messages, cotangent)
            buffer = _randn(37, MINI_HIDDEN + 3, seed=56)
            h, m = buffer[:, 1 : MINI_HIDDEN + 1], buffer[:, 3:]
            with torch.no_grad():
                fused_message_gate_forward(gate, h, m)
    compiled = _compiled_binaries() - warm
    assert compiled == 0, f"{compiled} binaries compiled after the warm-up"
    for fn in _KERNEL_FUNCTIONS:
        for param in fn.params:
            if param.name == "hidden" or param.name.endswith("_row_stride"):
                assert not param.is_constexpr and param.do_not_specialize, f"{fn.__name__}.{param.name} specializes"
            if param.name.endswith("_ptr"):
                assert param.do_not_specialize_on_alignment, f"{fn.__name__}.{param.name} specializes its alignment"


def test_a_removed_warm_up_is_caught_by_the_count():
    """The control: with no warm-up the first call compiles, so the count above would fail."""
    _clear_kernel_caches()
    gate = _gate(MINI_HIDDEN, "bf16")
    source, messages, _, _ = message_gate_inputs(1, 37, MINI_HIDDEN, "full", device=DEV)
    _gate_vjp(fused_message_gate_forward, gate, "full", source, messages, _randn(1, 37, MINI_HIDDEN, seed=57))
    assert _compiled_binaries() > 0


def _message_gates(model) -> list[torch.nn.Module]:
    return [module for module in model.modules() if isinstance(module, inkling2_loop_modeling.Inkling2LoopMessageGate)]


def _tiny_mini(dtype: torch.dtype = torch.float32) -> torch.nn.Module:
    """The tiny Inkling-2-Mini on the GPU with every fused path excited off its zero init."""
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_FAMILIES["inkling2_loop_text"])
    excite_fused_paths(model)
    return model.to(DEV, dtype)


def _gate_calls_per_forward(model) -> int:
    return len(_message_gates(model)) * (TINY_INKLING2_LOOP_TEXT["loop_num_passes"] - 1)


def _batch(kind: str) -> dict:
    """``packed``: three documents in one row, positions restarting at each; ``padded``: two rows, the second
    left-padded."""
    generator = _generator(61)
    vocab = TINY_INKLING2_LOOP_TEXT["vocab_size"]
    if kind == "packed":
        input_ids = torch.randint(3, vocab, (1, sum(DOCUMENTS)), generator=generator, device=DEV)
        position_ids = torch.cat([torch.arange(n, device=DEV) for n in DOCUMENTS])[None]
        return {"input_ids": input_ids, "position_ids": position_ids, "labels": input_ids}
    input_ids = torch.randint(3, vocab, (2, 37), generator=generator, device=DEV)
    attention_mask = torch.ones_like(input_ids)
    attention_mask[1, :LEFT_PAD] = 0
    labels = input_ids.masked_fill(attention_mask == 0, -100)
    return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}


class _Step(NamedTuple):
    loss: torch.Tensor
    logits: torch.Tensor
    grads: dict[str, torch.Tensor]


def _step(model, batch: dict, mode: str, *, passes: int = 1, inject=None) -> _Step:
    """Loss, logits and gradients of one step. In mode ``1`` every message gate call ran both kernels (``passes`` times
    per forward where a checkpoint recomputes), so a silent fallback, which gives the eager bits, cannot pass for the
    kernels."""
    model.zero_grad(set_to_none=True)
    with inject or contextlib.nullcontext(), knob(mode), counted_kernel_calls() as (concat, mix):
        output = model(use_cache=False, **batch)
        output.loss.backward()
    expected = _gate_calls_per_forward(model) * passes if mode == "1" else 0
    assert concat.call_count == mix.call_count == expected, f"{mix.call_count} of {expected} gate calls on the kernels"
    grads = {n: p.grad.full_tensor() if isinstance(p.grad, DTensor) else p.grad for n, p in model.named_parameters()}
    grads = {n: g.detach().clone() for n, g in grads.items() if g is not None}
    return _Step(output.loss.detach(), output.logits.detach(), grads)


def _eager_step(model, batch: dict, *, passes: int = 1) -> _Step:
    """The knob-off step, once a second one has repeated it bit for bit: the ground of the exact comparisons, which a
    model that does not repeat itself would fail through no fault of the kernels."""
    stock, again = _step(model, batch, "0", passes=passes), _step(model, batch, "0", passes=passes)
    _assert_steps_agree(again, stock, "two knob-off steps")
    return stock


def _assert_forward_matches(run: _Step, stock: _Step, label: str) -> None:
    assert torch.equal(run.loss, stock.loss), f"{label}: loss {run.loss.item()!r} against {stock.loss.item()!r}"
    report = _bit_report(run.logits, stock.logits)
    assert not report, f"{label}: logits {report}"


def _assert_steps_agree(run: _Step, stock: _Step, label: str) -> None:
    _assert_forward_matches(run, stock, label)
    _assert_same(f"{label} gradients", run.grads, stock.grads)


def _assert_backward_fault_is_caught(model, batch, stock, label, fault, *, passes: int = 1) -> None:
    """``fault`` leaves the loss and logits and moves some gradient off the knob-off step's bits."""
    wrong = _step(model, batch, "1", passes=passes, inject=fault)
    _assert_forward_matches(wrong, stock, f"{label} under a backward fault")
    assert_turns_red(lambda: _assert_same(label, wrong.grads, stock.grads), label)


def _assert_controls_are_caught(model, batch: dict, stock: _Step, label: str, *, passes: int = 1) -> None:
    """A mix shifted by 2^-6 of its message fails the exact forward comparison; the mix's forget gradient skewed by
    2^-6 and a pre-summed norm pair each keep the forward and fail the exact gradient comparison."""
    shifted = _step(model, batch, "1", passes=passes, inject=shifted_mix())
    assert_turns_red(lambda: _assert_forward_matches(shifted, stock, label), f"{label} shifted mix")
    for name, fault in (("skewed forget gradient", skewed_forget_gradient), ("pre-summed pair", presummed_norm_pair)):
        _assert_backward_fault_is_caught(model, batch, stock, f"{label} {name}", fault(), passes=passes)


def test_the_fp32_model_is_the_eager_model_bit_for_bit(model, kind: str):
    """The tiny Mini in fp32 on a packed and a padded batch, every gate call on the kernels: the loss, the logits and
    every gradient are the knob-off step's bits, with the controls caught."""
    batch = _batch(kind)
    stock = _eager_step(model, batch)
    _assert_steps_agree(_step(model, batch, "1"), stock, kind)
    _assert_controls_are_caught(model, batch, stock, kind)


def _lost_gate_gradients():
    original = kernels._TanhGatedMix.backward

    def lost(ctx, grad_out):
        da, db, dh, dm = original(ctx, grad_out)
        return torch.zeros_like(da), torch.zeros_like(db), dh, dm

    return mock.patch.object(kernels._TanhGatedMix, "backward", lost)


def _untrained_adapters(run: _Step) -> list[str]:
    """The adapters of ``run`` left without a gradient, after checking each gate projection carries some."""
    adapters = {name: grad for name, grad in run.grads.items() if "lora_B" in name}
    trained = {name.split("_message_gate.")[1].split(".")[0] for name in adapters if "_message_gate." in name}
    assert trained == set(GATE_PROJECTIONS), trained
    return sorted(name for name, grad in adapters.items() if not grad.abs().sum() > 0)


def test_bf16_lora_on_the_gates_and_attention_is_the_eager_model_bit_for_bit():
    """The tiny Mini in bf16 with LoRA, nonzero both ways, on all three gate projections and the query projection: the
    loss, the logits and every gradient are the knob-off step's bits, and every adapter takes a gradient. Controls: a
    shifted mix fails the forward; leaving out the fp32 round trip between the projections keeps it and moves the
    gradients (a zero ``lora_B`` would add exact zeros, which no grouping moves); losing both gates' gradients in the
    mix's backward leaves every gate adapter without one (the down projection's gradient arrives through the other
    two)."""
    torch.manual_seed(3)
    targets = rf".*_message_gate\.({'|'.join(GATE_PROJECTIONS)})|.*\.q_proj\.linear"
    lora = LoraConfig(r=LORA_RANK, lora_alpha=8, target_modules=targets, init_lora_weights=False)
    peft_model = get_peft_model(_tiny_mini(torch.bfloat16).train(), lora)
    batch = _batch("packed")
    stock = _eager_step(peft_model, batch)
    run = _step(peft_model, batch, "1")
    _assert_steps_agree(run, stock, "lora")
    untrained = _untrained_adapters(run)
    assert not untrained, f"adapters without a gradient: {untrained[:4]}"
    shifted = _step(peft_model, batch, "1", inject=shifted_mix())
    assert_turns_red(lambda: _assert_forward_matches(shifted, stock, "lora"), "lora shifted mix")
    _assert_backward_fault_is_caught(peft_model, batch, stock, "lora dropped round trip", dropped_round_trip())
    lost = _untrained_adapters(_step(peft_model, batch, "1", inject=_lost_gate_gradients()))
    bare = {name.split("_message_gate.")[1].split(".")[0] for name in lost if "_message_gate." in name}
    assert bare == set(GATE_PROJECTIONS), f"control: lost gate gradients left {sorted(bare)} bare"


def test_checkpointing_is_the_eager_model_bit_for_bit(model, reentrant: bool):
    """Checkpointed, every gate call runs the kernels in the forward and again in the recompute (a reentrant first
    pass under ``no_grad``): the loss, the logits and every gradient are the knob-off checkpointed step's bits, and
    every recomputed gate output the bits of one the forward computed. Controls: those of
    ``_assert_controls_are_caught``, a mix shifted in the recompute only (the recomputed outputs) and, for the
    reentrant mode, a grad-dependent dispatch (the count)."""
    batch = _batch("packed")
    model.train()
    calls = _gate_calls_per_forward(model)
    label = f"reentrant={reentrant}"
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": reentrant})

    def checkpointed(stock: _Step, recorder: _MixRecorder, inject=None) -> None:
        with mock.patch.object(family, "tanh_gated_mix", recorder):
            run = _step(model, batch, "1", passes=2, inject=inject)
        forward, recomputed = recorder.outputs[:calls], recorder.outputs[calls:]
        unmatched = sum(not any(torch.equal(out, kept) for kept in forward) for out in recomputed)
        assert not unmatched, f"{label}: {unmatched} of {len(recomputed)} recomputed gate outputs match no forward one"
        _assert_steps_agree(run, stock, label)

    try:
        stock = _eager_step(model, batch, passes=2)
        checkpointed(stock, _MixRecorder())
        _assert_controls_are_caught(model, batch, stock, label, passes=2)
        assert_turns_red(lambda: checkpointed(stock, _MixRecorder(shift_from=calls)), f"{label} recompute shifted")
        if reentrant:
            original = inkling2_family.is_message_gate_fusable
            grad_dependent = mock.patch.object(
                inkling2_family,
                "is_message_gate_fusable",
                lambda *arguments: torch.is_grad_enabled() and original(*arguments),
            )
            assert_turns_red(
                lambda: checkpointed(stock, _MixRecorder(), grad_dependent), f"{label} grad-dependent dispatch"
            )
    finally:
        model.gradient_checkpointing_disable()


def _decode(model, input_ids, mode: str, inject=None):
    """Logits of a prefill and ``DECODE_STEPS`` greedy steps through the KV cache, every gate call on the kernels in
    mode ``1``."""
    logits = []
    with inject or contextlib.nullcontext(), knob(mode), counted_kernel_calls() as (concat, mix), torch.no_grad():
        step = model(input_ids=input_ids[:, :PREFILL], use_cache=True)
        logits.append(step.logits[:, -1])
        for _ in range(DECODE_STEPS):
            tokens = step.logits[:, -1:].argmax(-1)
            step = model(input_ids=tokens, past_key_values=step.past_key_values, use_cache=True)
            logits.append(step.logits[:, -1])
    expected = _gate_calls_per_forward(model) * (1 + DECODE_STEPS) if mode == "1" else 0
    assert concat.call_count == mix.call_count == expected, f"{mix.call_count} of {expected} decode gate calls"
    return torch.stack(logits)


def _assert_decodes_match(fused, stock) -> None:
    assert torch.equal(fused, stock), f"logits {fro_rel_err(fused, stock):.2e} off the knob-off decode's"


def test_kv_cache_decoding_matches_the_eager_gates(model):
    """The fp32 tiny Mini decoding through its cache (one row per sequence at each step, no grad): the logits of every
    step, and so the greedy tokens, are the knob-off decode's bits, once a second knob-off decode repeats them. The
    control shifts the kernel mix."""
    model.eval()
    input_ids = _batch("padded")["input_ids"]
    stock = _decode(model, input_ids, "0")
    assert torch.equal(_decode(model, input_ids, "0"), stock), "knob-off decodes differ"
    _assert_decodes_match(_decode(model, input_ids, "1"), stock)
    shifted = _decode(model, input_ids, "1", inject=shifted_mix())
    assert_turns_red(lambda: _assert_decodes_match(shifted, stock), "decode shifted mix")


class _GateBlock(torch.nn.Module):
    def __init__(self, gate: torch.nn.Module):
        super().__init__()
        self.gate = gate

    def forward(self, hidden_states, message):
        return self.gate(hidden_states, message)


def _block_step(block, source, messages, cotangent, mode: str, inject=None) -> dict:
    source, messages = (t.detach().clone().requires_grad_() for t in (source, messages))
    with inject or contextlib.nullcontext(), knob(mode), counted_kernel_calls() as (concat, mix):
        out = block(*_views("full", source, messages))
        out.backward(cotangent)
    assert concat.call_count == mix.call_count == int(mode), f"knob {mode}: {mix.call_count} kernel calls"
    results = {"out": out.detach(), "source": source.grad, "messages": messages.grad}
    return results | {
        n: p.grad.full_tensor() if isinstance(p.grad, DTensor) else p.grad for n, p in block.named_parameters()
    }


def test_fsdp2_mixed_precision_keeps_the_eager_gate_bits(reshard: bool):
    """FSDP2 with bf16 compute over fp32 masters hands the gate unsharded bf16 weights, which the kernel path reads as
    its dtype: the output and every gradient, reduced in fp32, are the knob-off step's bits under the same wrap. The
    controls shift the mix (the output), and skew its forget gradient or pre-sum the norm's pair (the gradients)."""
    sharded = _GateBlock(_gate(256, "fp32"))
    policy = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32, cast_forward_inputs=False)
    fully_shard(sharded, mesh=DeviceMesh(DEV, [0]), reshard_after_forward=reshard, mp_policy=policy)
    assert isinstance(sharded.gate.down_proj.weight, DTensor)
    source, messages = _norm_inputs(2, 37, 256, "full", seed=62)
    cotangent = _randn(2, 37, 256, seed=63)
    stock = _block_step(sharded, source, messages, cotangent, "0")
    _assert_same(f"reshard={reshard}", _block_step(sharded, source, messages, cotangent, "1"), stock)
    for name, fault in (
        ("shifted mix", shifted_mix),
        ("skewed forget gradient", skewed_forget_gradient),
        ("pre-summed pair", presummed_norm_pair),
    ):
        wrong = _block_step(sharded, source, messages, cotangent, "1", fault())
        assert_turns_red(lambda: _assert_same("", wrong, stock), f"fsdp2 reshard={reshard} {name}")


def test_fsdp2_model_is_the_eager_model_bit_for_bit(model):
    """The fp32 tiny Mini with every decoder layer and the root under FSDP2, resharding after the forward or not: the
    gates read their unsharded weights through their module calls, and the loss, the logits and every gradient are the
    knob-off step's bits under the same wrap, with the controls caught."""
    batch = _batch("padded")
    mesh = DeviceMesh(DEV, [0])
    for reshard in (False, True):
        sharded = copy.deepcopy(model)
        for layer in sharded.model.layers:
            fully_shard(layer, mesh=mesh, reshard_after_forward=reshard)
        fully_shard(sharded, mesh=mesh, reshard_after_forward=reshard)
        assert isinstance(_message_gates(sharded)[0].down_proj.weight, DTensor)
        stock = _eager_step(sharded, batch)
        _assert_steps_agree(_step(sharded, batch, "1"), stock, f"reshard={reshard}")
    _assert_controls_are_caught(sharded, batch, stock, "fsdp2")


def test_finalizing_mini_leaves_nothing_to_compile_in_a_step():
    """Finalization warms the gate kernels on the current device from the config, rank 0 logs that the gates take
    them, and a training step that runs them compiles nothing. Red when the family warm-up misses a variant a tiny
    Mini step meets; ``test_a_removed_warm_up_is_caught_by_the_count`` is the control."""
    model = _tiny_mini(torch.bfloat16)
    kernel_warmups.register_kernel_warmup(warm_message_gate)
    _clear_kernel_caches()
    with knob("1"), logged_messages(family.logger) as lines:
        finalize_loaded_model(model)
    warm = _compiled_binaries()
    assert warm == len(_KERNEL_FUNCTIONS) * len(kernels.SUPPORTED_DTYPES), f"finalizing warmed {warm} binaries"
    assert any("run on the tanh-gated mix kernels" in line for line in lines), lines
    _step(model.train(), _batch("packed"), "1")
    assert _compiled_binaries() == warm, f"{_compiled_binaries() - warm} binaries compiled in the step"


def _timed(forward, backward) -> tuple[float, float]:
    """Median forward and backward milliseconds over ``TIMED_REPS`` runs after ``WARM_REPS``, by CUDA events, so a gap
    the host leaves between launches counts."""
    forward_ms, backward_ms = [], []
    for rep in range(WARM_REPS + TIMED_REPS):
        events = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
        events[0].record()
        outputs = forward()
        events[1].record()
        backward(outputs)
        events[2].record()
        torch.cuda.synchronize()
        if rep >= WARM_REPS:
            forward_ms.append(events[0].elapsed_time(events[1]))
            backward_ms.append(events[1].elapsed_time(events[2]))
    return statistics.median(forward_ms), statistics.median(backward_ms)


def test_timing_at_minis_width(metrics: dict):
    """Milliseconds per call at 16,384 tokens and H = 2304 with bf16 gates and normalized rows (``h`` contiguous,
    ``m`` at row stride 4H): each function's forward and backward with the GB/s its nominal bytes give, the eager ops
    it replaces, the whole gate both ways, with the kernel path's speedup over the eager one, and three gates on one
    hidden state, its row factor shared or computed per gate. The backward times include the engine's adds of each
    gradient into ``h`` and ``m``, which both paths make. Metrics, not bounds."""
    rows, hidden = TIMING_ROWS, MINI_HIDDEN
    source, messages, _, _ = message_gate_inputs(1, rows, hidden, "sliding", device=DEV)
    source.requires_grad_()
    messages.requires_grad_()
    h, m = _rows(source), _rows(messages.unbind(-2)[2])
    a, b = (_randn(rows, hidden, seed=71 + k, dtype=torch.bfloat16).requires_grad_() for k in range(2))
    grad = _randn(rows, hidden, seed=73)
    rows_grad = _randn(rows, 2 * hidden, seed=74, dtype=torch.bfloat16)

    def concat_backward(normed):
        torch.autograd.grad(normed, (source, messages), rows_grad)

    def mix_backward(out):
        torch.autograd.grad(out, (a, b, source, messages), grad)

    forms = {
        "concat.kernel": (lambda: unit_rms_concat(h, m, EPS, torch.bfloat16), concat_backward),
        "concat.eager": (lambda: stock_unit_rms_concat(h, m, EPS, torch.bfloat16), concat_backward),
        "mix.kernel": (lambda: tanh_gated_mix(a, b, h, m), mix_backward),
        "mix.eager": (lambda: stock_tanh_gated_mix(a, b, h, m), mix_backward),
    }
    gate = _gate(hidden, "bf16")
    params = list(gate.parameters())
    for name, forward in (("gate.kernel", fused_message_gate_forward), ("gate.eager", stock_message_gate_forward)):
        forms[name] = (
            lambda f=forward: f(gate, h.view(1, rows, hidden), m.view(1, rows, hidden)),
            lambda out: torch.autograd.grad(out, [source, messages, *params], grad.view(1, rows, hidden)),
        )
    for name, (forward, backward) in forms.items():
        metrics[f"ms.{name}.fwd"], metrics[f"ms.{name}.bwd"] = _timed(forward, backward)
    # A sliding loop layer's q, k and v gates on one hidden state, its row factor shared or computed per gate.
    gates = [_gate(hidden, "bf16", seed=k) for k in range(3)]
    gate_params = [p for g in gates for p in g.parameters()]

    def three_gates():
        x, y = h.view(1, rows, hidden), m.view(1, rows, hidden)
        return [fused_message_gate_forward(g, x, y) for g in gates]

    def three_backward(outs):
        torch.autograd.grad(outs, [source, messages, *gate_params], [grad.view(1, rows, hidden)] * len(outs))

    for name, shared in (("three_gates.shared", "1"), ("three_gates.unshared", "0")):
        with mock.patch.dict(os.environ, {SHARED_KNOB: shared}):
            metrics[f"ms.{name}.fwd"], metrics[f"ms.{name}.bwd"] = _timed(three_gates, three_backward)
    log(
        "  three gates on one h, fwd / bwd ms: shared row factor "
        f"{metrics['ms.three_gates.shared.fwd']:.3f} / {metrics['ms.three_gates.shared.bwd']:.3f}, per gate "
        f"{metrics['ms.three_gates.unshared.fwd']:.3f} / {metrics['ms.three_gates.unshared.bwd']:.3f}"
    )
    for call in ("concat", "mix", "gate"):
        for direction in ("fwd", "bwd"):
            eager, kernel = metrics[f"ms.{call}.eager.{direction}"], metrics[f"ms.{call}.kernel.{direction}"]
            metrics[f"speedup.{call}.{direction}"] = eager / kernel
            if call != "gate":
                nominal = NOMINAL_BYTES[f"{call}.{direction}"] * rows * hidden
                metrics[f"gbps.{call}.{direction}"] = nominal / (kernel * 1e6)
    log("  form              fwd ms     bwd ms   speedup fwd / bwd   GB/s fwd / bwd")
    for name in sorted(forms):
        call, path = name.split(".")
        line = f"  {name:<14} {metrics[f'ms.{name}.fwd']:8.3f}   {metrics[f'ms.{name}.bwd']:8.3f}"
        if path == "kernel":
            line += f"   {metrics[f'speedup.{call}.fwd']:6.2f} / {metrics[f'speedup.{call}.bwd']:6.2f}"
            if call != "gate":
                line += f"   {metrics[f'gbps.{call}.fwd']:6.0f} / {metrics[f'gbps.{call}.bwd']:6.0f}"
        log(line)


@gpu_test_main(exact_world_size=1, prefix="tanh_gated_mix", partial_state=False)
def run(ctx) -> dict:
    if not is_hopper_gpu():
        # The launcher reads exit 0 with a SKIP line as a skip.
        log("SKIP: the message gate's kernels serve Inkling-2-Mini on Hopper alone")
        sys.exit(0)
    apply_inkling2_patches()
    checks: dict[str, bool] = {}
    metrics: dict = {}
    for dtype in (torch.bfloat16, torch.float16):
        record_check(
            checks,
            f"mix_bitwise_every_value[{dtype}]",
            lambda: test_the_mix_is_the_eager_tail_bit_for_bit_over_every_half_value(dtype),
        )
    record_check(checks, "bit_comparison_control", test_the_comparison_sees_one_flipped_bit)
    record_check(checks, "tanh_derivative_form", lambda: test_tanh_derivative_form(metrics))
    record_check(checks, "mix_bitwise_fp32_sampled", test_the_mix_is_the_eager_tail_bit_for_bit_on_sampled_fp32_gates)
    record_check(checks, "mix_layouts_bitwise", test_the_mix_reads_every_layout_and_shape_bit_for_bit)
    for out_dtype in kernels.SUPPORTED_DTYPES:
        record_check(
            checks,
            f"norm_launches_torch_forms[{out_dtype}]",
            lambda: test_the_norm_launches_are_their_torch_forms_over_every_layout_and_shape(out_dtype),
        )
        record_check(
            checks, f"norms_eager_bits[{out_dtype}]", lambda: test_the_norms_are_the_eager_norms_bit_for_bit(out_dtype)
        )
        record_check(
            checks,
            f"norm_backward_premises[{out_dtype}]",
            lambda: test_the_premises_of_the_norms_backward_hold_on_cuda(out_dtype),
        )
    record_check(checks, "norm_launches_every_gradient_value", test_the_norm_launches_take_every_gradient_value)
    record_check(checks, "offsets_past_2_31", test_offsets_past_two_to_the_31_elements)
    record_check(checks, "gate_eager_bits", lambda: test_the_gate_is_the_eager_gate_bit_for_bit(metrics))
    record_check(checks, "gate_edge_inputs", lambda: test_edge_inputs_are_the_eager_gate_bit_for_bit(metrics))
    record_check(checks, "gate_negative_controls", test_negative_controls_of_the_gate_are_caught)
    record_check(checks, "gates_sharing_h", test_gates_sharing_h_are_the_eager_gates_bit_for_bit)
    record_check(checks, "gate_adapters", test_adapters_on_every_projection_keep_the_eager_bits)
    record_check(checks, "gate_fp64_reference", test_the_gate_matches_fp64)
    record_check(checks, "predicate_on_cuda", test_the_predicate_admits_cuda_gates_in_any_grad_mode_and_autocast)
    record_check(checks, "module_call_dispatch", test_the_module_call_dispatches_on_the_knob)
    record_check(checks, "grad_modes_take_one_path", test_a_checkpoints_no_grad_pass_and_its_recompute_take_one_path)
    record_check(checks, "unservable_gates_eager", test_unservable_gates_run_the_eager_forward_bit_for_bit)
    record_check(checks, "eager_tail_after_projections", test_projections_the_mix_cannot_read_take_the_eager_tail)
    record_check(checks, "autocast_eager_bits", test_autocast_keeps_the_kernel_path_on_the_eager_bits)
    record_check(checks, "saved_bytes", lambda: test_the_kernel_path_saves_a_third_of_the_eager_path(metrics))
    record_check(checks, "repeatable", test_runs_repeat_bitwise)
    record_check(checks, "no_compile_after_warm_up", test_no_compile_after_the_warm_up)
    record_check(checks, "removed_warm_up_compiles", test_a_removed_warm_up_is_caught_by_the_count)
    model = _tiny_mini(torch.float32)
    for kind in ("packed", "padded"):
        record_check(
            checks, f"model_fp32[{kind}]", lambda: test_the_fp32_model_is_the_eager_model_bit_for_bit(model, kind)
        )
    record_check(checks, "model_bf16_lora", test_bf16_lora_on_the_gates_and_attention_is_the_eager_model_bit_for_bit)
    for reentrant in (True, False):
        record_check(
            checks,
            f"checkpointing[reentrant={reentrant}]",
            lambda: test_checkpointing_is_the_eager_model_bit_for_bit(model, reentrant),
        )
    record_check(checks, "kv_cache_decode", lambda: test_kv_cache_decoding_matches_the_eager_gates(model))
    for reshard in (False, True):
        record_check(
            checks,
            f"fsdp2_gate[reshard={reshard}]",
            lambda: test_fsdp2_mixed_precision_keeps_the_eager_gate_bits(reshard),
        )
    record_check(checks, "fsdp2_model", lambda: test_fsdp2_model_is_the_eager_model_bit_for_bit(model))
    record_check(checks, "finalizing_warms", test_finalizing_mini_leaves_nothing_to_compile_in_a_step)
    record_check(checks, "timing", lambda: test_timing_at_minis_width(metrics))
    return {"checks": checks, "metrics": metrics}


if __name__ == "__main__":
    run()
