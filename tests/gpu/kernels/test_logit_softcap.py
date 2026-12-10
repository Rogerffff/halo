#!/usr/bin/env python
"""The logit softcap kernel against upstream's Inkling-2-Mini head steps on CUDA. First the premises its bit-for-bit
claim rests on (each forward step on every bf16 value, tanh_backward's form); then the logits and their gradient bit
for bit on every bf16 logit, realistic rows at the vocabulary's width, the shape list, a call past 2**31 elements,
views and strided cotangents, under autocast and without a gradient, the error against fp64, saved bytes, the head's
peak under an in-place loss, time, compiles after the warm-up, the dispatch, and the tiny Inkling-2-Mini models: one
launch per forward each way and the knob-off bits. Inkling-2-Small's heads launch nothing."""

import os
import time
from unittest import mock

import torch
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling
import triton
import triton.language as tl

from halo.hardware import is_hopper_process
from halo.kernels import logit_softcap as kernels
from halo.kernels.logit_softcap import _softcap, _softcap_grad, logit_softcap, warm_logit_softcap_kernels
from halo.kernels.rounded_arithmetic import fp32_scalar_and_reciprocal
from halo.models.families import inkling2_logit_softcap as family
from halo.models.families.inkling2 import apply_inkling2_patches
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import max_abs_rel_err
from tests.common.rank_log import log
from tests.common.tiny_models import TINY_MOE_FAMILIES, TINY_MOE_VLM_FAMILIES, tiny_family_model
from tests.cpu.models.inkling2_excitation import excite_fused_paths
from tests.cpu.models.logit_softcap_reference import InPlaceGradientLoss, oracle
from tests.cpu.models.softcapped_glu_reference import (
    bf16_patterns,
    bits_equal,
    mismatch_report,
    saved_tensor_bytes,
    special_values,
)

DEVICE = torch.device("cuda")
BF16 = torch.bfloat16
KNOB = "HALO_INKLING2_LOGIT_SOFTCAP_KERNELS"
# The release's bound, then one whose reciprocal is exact and one far below the logits.
CAPS = (30.0, 4.0, 0.7)
# Inkling-2-Mini's unpadded vocabulary, no multiple of the kernel's block.
VOCAB = 200058
LENGTHS = (1, 2, 3, 7, 37, 129)
BATCHES = (1, 2, 3, 5, 7, 16)
BF16_FLOOR = 2e-3
STOCK_ERROR_RATIO = 1.5
CONTROL_MARGIN = 10.0
# Rows past 2**31 elements at the vocabulary's width: int64 offsets, and the arguments still 32-bit.
PAST_2_31_ROWS = 10736
# Rows of each slice the upstream reference and the inputs take at a time.
_PAST_2_31_SLICE = 1024
# The timed and the peak-measured head: rows at the vocabulary's width.
TIMED_ROWS = 4096
TIMING_WARMUPS, TIMING_REPEATS = 2, 10
_PROBE_BLOCK = 1024
_KERNEL_FUNCTIONS = (kernels._logit_softcap_fwd_kernel, kernels._logit_softcap_bwd_kernel)
MINI, SMALL = "inkling2_loop_text", "inkling2_text"
# Why the kernel-level checks skip a GPU other than Hopper: the model's gate keeps the kernel off it too.
OFF_HOPPER = (
    "not a Hopper GPU; the kernel serves Hopper alone and is verified on H200 only. Run these checks on a GPU before "
    "the gate admits it."
)


@triton.jit
def _forward_probe(x_ptr, t_ptr, y_ptr, n, cap, inv_cap, BLOCK: tl.constexpr):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    t, y = _softcap(tl.load(x_ptr + offs, mask=mask, other=0.0), cap, inv_cap)
    tl.store(t_ptr + offs, t, mask=mask)
    tl.store(y_ptr + offs, y, mask=mask)


@triton.jit
def _backward_probe(x_ptr, grad_ptr, out_ptr, n, cap, inv_cap, FMA: tl.constexpr, BLOCK: tl.constexpr):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    tl.store(
        out_ptr + offs, _softcap_grad(tl.load(grad_ptr + offs, mask=mask, other=0.0), x, cap, inv_cap, FMA), mask=mask
    )


def _probe_grid(n: int) -> tuple[int]:
    return (triton.cdiv(n, _PROBE_BLOCK),)


def _vjp(forward, logits, grad):
    """The capped logits and the logits' gradient of ``forward(logits)`` for ``grad``."""
    logits = logits.detach().clone().requires_grad_()
    out = forward(logits)
    out.backward(grad)
    return out.detach(), logits.grad


def _kernel(cap=CAPS[0]):
    return lambda logits: logit_softcap(logits, cap)


def _upstream(cap=CAPS[0]):
    module = inkling2_loop_modeling.Inkling2LoopSoftcap(cap)
    return lambda logits: inkling2_loop_modeling.Inkling2LoopSoftcap.forward(module, logits.float())


def _compare(label: str, got, want, inputs: dict, metrics: dict) -> list[str]:
    failures = []
    for name, a, b in zip(("logits", "d_logits"), got, want, strict=True):
        if a.shape != b.shape or a.dtype != b.dtype:
            failures.append(f"{label} {name}: {tuple(a.shape)} {a.dtype} against {tuple(b.shape)} {b.dtype}")
            continue
        report = mismatch_report(a, b, inputs)
        if report["mismatched"]:
            metrics[f"{label}.{name}"] = report
            failures.append(
                f"{label} {name}: {report['mismatched']} of {report['total']} differ, {report['first'][:2]}"
            )
    return failures


def _bitwise_case(label: str, logits, grad, metrics: dict, cap=CAPS[0]) -> list[str]:
    got, want = _vjp(_kernel(cap), logits, grad), _vjp(_upstream(cap), logits, grad)
    return _compare(label, got, want, {"logits": logits, "grad": grad}, metrics)


def _assert_none(failures: list[str]) -> None:
    assert not failures, f"{len(failures)} differences:\n  " + "\n  ".join(failures[:12])


def _inputs(shape, seed: int, *, scale: float = 12.0):
    """bf16 logits with a heavy tail into both saturations and an fp32 cotangent of a cross-entropy's size."""
    generator = torch.Generator(device=DEVICE).manual_seed(seed)
    logits = torch.randn(shape, generator=generator, device=DEVICE) * scale
    tail = torch.rand(shape, generator=generator, device=DEVICE) < 0.02
    logits = torch.where(tail, logits * 20, logits).to(BF16)
    return logits, torch.randn(shape, generator=generator, device=DEVICE) * 1e-5


def test_premises_every_step_on_every_bf16_logit(metrics: dict) -> None:
    """The kernel's ``tanh(x / cap)`` and ``cap * t`` on every bf16 value against torch's ops on CUDA, and its
    backward against autograd's nodes under both forms of ``tanh_backward``: ``TANH_GRAD_FMA`` must name the one that
    matches everywhere and the other must differ somewhere (the control)."""
    x = bf16_patterns(DEVICE).float()
    n = x.numel()
    failures, mismatched = [], {}
    grad = torch.randn(n, device=DEVICE) * torch.logspace(-8, 4, n, device=DEVICE)
    for cap in CAPS:
        scalars = fp32_scalar_and_reciprocal(cap)
        t, y = torch.empty_like(x), torch.empty_like(x)
        _forward_probe[_probe_grid(n)](x, t, y, n, *scalars, BLOCK=_PROBE_BLOCK)
        want_t = torch.tanh(x / cap)
        for name, got, want in (("t", t, want_t), ("y", y, want_t * cap)):
            report = mismatch_report(got, want, {"x": x})
            if report["mismatched"]:
                failures.append(f"cap={cap} {name}: {report['mismatched']} differ, {report['first'][:2]}")
        want_grad = torch.ops.aten.tanh_backward(grad * cap, want_t) / cap
        for fma in (True, False):
            got = torch.empty_like(x)
            _backward_probe[_probe_grid(n)](x, grad, got, n, *scalars, FMA=fma, BLOCK=_PROBE_BLOCK)
            mismatched[(cap, fma)] = mismatch_report(got, want_grad, {"x": x, "grad": grad})["mismatched"]
    metrics["premise.backward_mismatches"] = {f"cap={c},fma={f}": m for (c, f), m in mismatched.items()}
    _assert_none(failures)
    assert all(mismatched[(cap, kernels.TANH_GRAD_FMA)] == 0 for cap in CAPS), mismatched
    assert any(mismatched[(cap, not kernels.TANH_GRAD_FMA)] for cap in CAPS), "the two forms agree everywhere"


def test_every_bf16_logit_and_extreme_cotangents_bit_for_bit(metrics: dict) -> None:
    """Every bf16 value as a logit under each bound, against Gaussian cotangents and against extreme ones (zeros of
    both signs, a subnormal, 3e38, infinities); then the extreme logits against every cotangent."""
    patterns = bf16_patterns(DEVICE)
    failures = []
    for cap in CAPS:
        _, grad = _inputs(patterns.shape, 7)
        failures += _bitwise_case(f"every bf16 logit[{cap}]", patterns, grad, metrics, cap)
    extremes = torch.tensor((0.0, -0.0, 1e-39, 3e38, -3e38, float("inf"), float("-inf"), 1.0), device=DEVICE)
    logits = patterns[:, None].expand(-1, extremes.numel()).contiguous()
    failures += _bitwise_case("extreme cotangents", logits, extremes.expand_as(logits).contiguous(), metrics)
    values = special_values(DEVICE)
    _, grad = _inputs((values.numel(), 64), 8)
    failures += _bitwise_case("extreme logits", values[:, None].expand(-1, 64).contiguous(), grad, metrics)
    _assert_none(failures)


def test_the_shape_list_bit_for_bit(metrics: dict) -> None:
    """Every batch x length at the vocabulary's width as ``[batch, length, vocab]``, element counts with no tail, a
    tail of one and a tail of one short of a block, and no element. Red if the unmasked path, the tail's mask or the
    grid's edge drops or repeats an element."""
    failures = []
    for batch in BATCHES:
        for length in LENGTHS:
            failures += _bitwise_case(
                f"shape[{batch}x{length}]", *_inputs((batch, length, VOCAB), batch * 100 + length), metrics
            )
    block = kernels._BLOCK
    for n in (block, 3 * block, 3 * block + 1, 4 * block - 1, 1, 7):
        failures += _bitwise_case(f"elements[{n}]", *_inputs((n,), n), metrics)
    empty = torch.empty(2, 0, VOCAB, device=DEVICE, dtype=BF16)
    got = _vjp(_kernel(), empty, empty.float())
    assert [(tuple(t.shape), t.dtype) for t in got] == [((2, 0, VOCAB), torch.float32), ((2, 0, VOCAB), BF16)]
    _assert_none(failures)


def _past_2_31_head() -> tuple[torch.Tensor, torch.Tensor]:
    """bf16 logits and an fp32 cotangent past 2**31 elements, filled a slice at a time so no fp32 copy of the whole
    logits is made."""
    logits = torch.empty(PAST_2_31_ROWS, VOCAB, device=DEVICE, dtype=BF16)
    grad = torch.empty(PAST_2_31_ROWS, VOCAB, device=DEVICE)
    for index, rows in enumerate(torch.arange(PAST_2_31_ROWS).split(_PAST_2_31_SLICE)):
        logits[rows], grad[rows] = _inputs((rows.numel(), VOCAB), index)
    return logits, grad


def test_a_call_past_2_31_elements_bit_for_bit(metrics: dict) -> None:
    """A head of more elements than a 32-bit offset reaches: the kernel's logits and gradient against upstream's steps
    run a slice of rows at a time, so the offsets past 2**31 land where upstream's do, and the call compiles no binary
    beyond the small ones'. About 26 GB at its peak (the logits, the cotangent, the result and the gradient), within
    an 80 GB card; the 1024x16 whole-model comparison runs the same offsets on the real head."""
    warm_logit_softcap_kernels(DEVICE, BF16)
    binaries = _compiled_binaries()
    logits, grad = _past_2_31_head()
    assert logits.numel() > 2**31
    logits.requires_grad_()
    out = logit_softcap(logits, CAPS[0])
    (d_logits,) = torch.autograd.grad(out, logits, grad)
    out = out.detach()
    failures = []
    for rows in torch.arange(PAST_2_31_ROWS).split(_PAST_2_31_SLICE):
        first, last = int(rows[0]), int(rows[-1]) + 1
        want = _vjp(_upstream(), logits.detach()[first:last], grad[first:last])
        got = (out[first:last], d_logits[first:last])
        failures += _compare(f"past_2_31 rows {first}:{last}", got, want, {}, metrics)
    metrics["past_2_31"] = {"elements": logits.numel(), "new_binaries": _compiled_binaries() - binaries}
    _assert_none(failures)
    assert _compiled_binaries() == binaries, "a call past 2**31 elements compiled another binary"


def _strided_vjp(forward, logits, grad, layout: str):
    rows, width = logits.shape
    if layout == "strided cotangent":
        return _vjp(forward, logits, torch.cat([grad.new_zeros(rows, 3), grad], dim=-1)[:, 3:])
    if layout == "expanded cotangent":
        return _vjp(forward, logits, grad[:1].expand(rows, -1))
    buffer = torch.zeros(rows, width + 5, device=DEVICE, dtype=BF16)
    buffer[:, 1 : width + 1] = logits  # "sliced logits": a row-strided view off 16-byte alignment
    buffer.requires_grad_()
    out = forward(buffer[:, 1 : width + 1])
    out.backward(grad)
    return out.detach(), buffer.grad[:, 1 : width + 1]


LAYOUTS = ("strided cotangent", "expanded cotangent", "sliced logits")


def test_views_and_strided_cotangents_bit_for_bit(metrics: dict) -> None:
    logits, grad = _inputs((37, VOCAB), 21)
    failures = []
    for layout in LAYOUTS:
        got, want = _strided_vjp(_kernel(), logits, grad, layout), _strided_vjp(_upstream(), logits, grad, layout)
        failures += _compare(layout, got, want, {"logits": logits, "grad": grad}, metrics)
    _assert_none(failures)


def test_autocast_and_gradient_free_calls_keep_the_bits(metrics: dict) -> None:
    """Under a bf16 autocast both forms run as without one; under ``no_grad``, ``inference_mode`` and on frozen logits
    no autograd Function runs and the output is the gradient path's. The control: with a gradient to record, the trap
    on the Function fires."""
    logits, grad = _inputs((5, VOCAB), 51)
    with torch.autocast("cuda", dtype=BF16):
        failures = _compare("autocast", _vjp(_kernel(), logits, grad), _vjp(_upstream(), logits, grad), {}, metrics)
    want = _upstream()(logits)
    outputs = {}
    with mock.patch.object(kernels._LogitSoftcap, "apply", side_effect=AssertionError("the Function ran")):
        with torch.no_grad():
            outputs["no_grad"] = logit_softcap(logits.detach().requires_grad_(), CAPS[0])
        with torch.inference_mode():
            outputs["inference_mode"] = logit_softcap(logits, CAPS[0])
        outputs["frozen"] = logit_softcap(logits, CAPS[0])
        try:
            logit_softcap(logits.detach().requires_grad_(), CAPS[0])
        except AssertionError:
            outputs["control"] = None
    assert "control" in outputs, "the trap did not fire on a call that records a gradient"
    for name in ("no_grad", "inference_mode", "frozen"):
        assert outputs[name].grad_fn is None and bits_equal(outputs[name], want).all(), name
    _assert_none(failures)


def _worst(candidate, reference) -> float:
    return max(max_abs_rel_err(a, b) for a, b in zip(candidate, reference, strict=True))


def test_error_against_fp64_no_worse_than_upstream(metrics: dict) -> None:
    """Holds whether or not the bits match. The controls, a bound 10% off and a backward that returns zeros, must miss
    the bound by ``CONTROL_MARGIN``."""
    logits, grad = _inputs((64, 4096), 31)
    reference = oracle(logits, grad, CAPS[0])
    fused = _worst(_vjp(_kernel(), logits, grad), reference)
    stock = _worst(_vjp(_upstream(), logits, grad), reference)
    bound = max(BF16_FLOOR, STOCK_ERROR_RATIO * stock)
    wrong_cap = _worst(_vjp(_kernel(CAPS[0] * 1.1), logits, grad), reference)
    with mock.patch.object(kernels, "_backward", lambda x, g, cap: torch.zeros_like(x)):
        lost = _worst(_vjp(_kernel(), logits, grad), reference)
    metrics["error_vs_fp64"] = {
        "kernel": fused,
        "upstream": stock,
        "bound": bound,
        "wrong_cap": wrong_cap,
        "lost": lost,
    }
    assert fused <= bound, f"kernel {fused:.3e} > bound {bound:.3e} (upstream {stock:.3e})"
    assert wrong_cap > CONTROL_MARGIN * bound and lost > CONTROL_MARGIN * bound, metrics["error_vs_fp64"]


def test_the_graph_keeps_only_the_bf16_logits(metrics: dict) -> None:
    """The kernel's graph keeps the bf16 logits alive and allocates nothing for the backward; upstream's keeps the
    fp32 ``tanh`` output, 4 bytes per logit (the meter's control)."""
    logits, _ = _inputs((64, VOCAB), 41)
    logits.requires_grad_()
    kernel_new, kernel_held = saved_tensor_bytes(_kernel(), logits)
    upstream_new, _ = saved_tensor_bytes(_upstream(), logits)
    metrics["saved_bytes_per_logit"] = {
        "kernel_new": kernel_new / logits.numel(),
        "upstream_new": upstream_new / logits.numel(),
    }
    assert upstream_new >= 4 * logits.numel(), f"the meter saw {upstream_new} B upstream"
    assert kernel_new == 0 and kernel_held == logits.untyped_storage().nbytes()


def _head_peak(forward, rows: int) -> float:
    """GiB allocated past the bf16 logits at the peak of the head's forward, an in-place loss as Liger's and the
    backward to the bf16 logits' gradient."""
    logits, _ = _inputs((rows, VOCAB), 61)
    target = torch.randint(0, VOCAB, (rows,), device=DEVICE)
    logits.requires_grad_()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    InPlaceGradientLoss.apply(forward(logits), target).backward()
    torch.cuda.synchronize()
    return (torch.cuda.max_memory_allocated() - base) / 2**30


def test_the_heads_peak_drops_by_one_fp32_copy(metrics: dict) -> None:
    """At 4,096 rows of the vocabulary, forward, an in-place loss and backward: upstream's peak holds three fp32 copies
    of the logits past the bf16 ones, the kernel's two (the result, then the incoming gradient beside the bf16
    gradient it writes, and the loss's own transients in both). Red if the kernel's peak is not lower by at least 90%
    of one fp32 copy."""
    copy = TIMED_ROWS * VOCAB * 4 / 2**30
    kernel, upstream = _head_peak(_kernel(), TIMED_ROWS), _head_peak(_upstream(), TIMED_ROWS)
    metrics["head_peak_gib"] = {"kernel": kernel, "upstream": upstream, "fp32_copy": copy}
    log(f"  head peak past the bf16 logits: {metrics['head_peak_gib']}")
    assert kernel <= upstream - 0.9 * copy, metrics["head_peak_gib"]


def _forward_backward_ms(forward, logits, grad) -> float:
    times = []
    for repeat in range(TIMING_WARMUPS + TIMING_REPEATS):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        torch.autograd.grad(forward(logits), logits, grad)
        end.record()
        torch.cuda.synchronize()
        if repeat >= TIMING_WARMUPS:
            times.append(start.elapsed_time(end))
    return sorted(times)[len(times) // 2]


def test_the_kernel_takes_less_time_than_upstream(metrics: dict) -> None:
    logits, grad = _inputs((TIMED_ROWS, VOCAB), 81)
    logits.requires_grad_()
    timings = {"kernel_ms": _forward_backward_ms(_kernel(), logits, grad)}
    timings["upstream_ms"] = _forward_backward_ms(_upstream(), logits, grad)
    metrics[f"forward_backward_ms_{TIMED_ROWS}x{VOCAB}"] = timings
    log(f"  forward + backward: {timings}")
    assert timings["kernel_ms"] < timings["upstream_ms"], timings


def _compiled_binaries() -> int:
    device = torch.cuda.current_device()
    return sum(len(fn.device_caches[device][0]) for fn in _KERNEL_FUNCTIONS)


def _clear_kernel_caches() -> None:
    for fn in _KERNEL_FUNCTIONS:
        fn.device_caches.clear()


def test_no_compile_after_the_warm_up_for_any_shape_or_layout(metrics: dict) -> None:
    """After ``warm_logit_softcap_kernels`` no element count (no tail, any tail, one element), layout or gradient mode
    compiles a binary, and the control with no warm-up compiles at its first call."""
    _clear_kernel_caches()
    _vjp(_kernel(), *_inputs((3, 5), 1))
    assert _compiled_binaries() > 0, "an unwarmed first call compiled nothing: the count cannot see a compile"
    _clear_kernel_caches()
    start = time.perf_counter()
    warm_logit_softcap_kernels(DEVICE, BF16)
    torch.cuda.synchronize()
    metrics["warm_up_seconds"] = time.perf_counter() - start
    warm = _compiled_binaries()
    metrics["binaries_after_warm_up"] = warm
    block = kernels._BLOCK
    for shape in ((1,), (2,), (16,), (block,), (block + 1,), (2, 3, VOCAB), (7, VOCAB), (16, VOCAB)):
        logits, grad = _inputs(shape, sum(shape))
        for cap in CAPS:
            _vjp(_kernel(cap), logits, grad)
        with torch.no_grad():
            logit_softcap(logits, CAPS[0])
        if len(shape) == 2:
            for layout in LAYOUTS:
                _strided_vjp(_kernel(), logits, grad, layout)
    assert warm > 0 and _compiled_binaries() == warm, f"{_compiled_binaries() - warm} binaries after the warm-up"
    for fn in _KERNEL_FUNCTIONS:
        sizes = [p for p, n in zip(fn.params, fn.arg_names, strict=True) if n in ("whole_blocks", "tail")]
        assert len(sizes) == 2 and not any(param.is_constexpr for param in sizes), f"{fn.__name__} compiles per size"


def test_a_one_rounding_change_fails_the_bitwise_comparison(metrics: dict) -> None:
    """Control for every bit-for-bit check: the backward with tanh_backward's other form differs from upstream."""
    with mock.patch.object(kernels, "TANH_GRAD_FMA", not kernels.TANH_GRAD_FMA):
        failures = _bitwise_case("control", *_inputs((64, VOCAB), 10), {})
    metrics["control_other_tanh_backward_form"] = failures[:2]
    assert failures, "the comparison did not see tanh_backward's other form"


def _model(name: str, *, composite: bool = False, attention: str = "eager"):
    torch.manual_seed(0)
    model = tiny_family_model((TINY_MOE_VLM_FAMILIES if composite else TINY_MOE_FAMILIES)[name])
    excite_fused_paths(model)
    model.to(device=DEVICE, dtype=BF16)
    getattr(model.config, "text_config", model.config)._attn_implementation = attention
    return model


def _step(model, input_ids, knob: str, loss: str, mask=None) -> dict:
    """One step with the knob at ``knob``: ``mask`` left-pads rows, their padding out of the loss."""
    model.zero_grad(set_to_none=True)
    labels = input_ids if mask is None else input_ids.masked_fill(mask == 0, -100)
    with (
        mock.patch.dict(os.environ, {KNOB: knob}),
        mock.patch.object(kernels, "_forward", wraps=kernels._forward) as forward,
        mock.patch.object(kernels, "_backward", wraps=kernels._backward) as backward,
    ):
        if loss == "labels":
            out = model(input_ids=input_ids, attention_mask=mask, labels=labels, use_cache=False)
            value, logits = out.loss, out.logits.detach().clone()
        else:
            out = model(input_ids=input_ids, attention_mask=mask, use_cache=False)
            logits = out.logits.detach().clone()
            value = InPlaceGradientLoss.apply(out.logits.view(-1, out.logits.shape[-1]), input_ids.view(-1))
        value.backward()
    grads = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}
    return {
        "loss": value.detach(),
        "logits": logits,
        "grads": grads,
        "calls": {"forward": forward.call_count, "backward": backward.call_count},
    }


def _differences(run: dict, reference: dict) -> list[str]:
    found = [key for key in ("loss", "logits") if not torch.equal(run[key], reference[key])]
    if run["grads"].keys() != reference["grads"].keys():
        found.append("the parameters holding a gradient")
    return found + [f"gradient of {n}" for n, g in reference["grads"].items() if not torch.equal(run["grads"][n], g)]


def test_the_tiny_models_keep_the_knob_off_bits(metrics: dict) -> None:
    """The tiny Inkling-2-Mini text and composite models in bf16, under the model's loss and an in-place loss as
    Liger's, batches of 1, 3 and 7 rows, left-padded rows, and with reentrant checkpointing: on Hopper one forward and
    one backward launch per step, on another GPU none, and the loss, logits and every gradient equal to the knob-off
    step's wherever two knob-off steps repeat, which at least one scenario must. Inkling-2-Small's text model launches
    nothing and keeps its bits. The control, on Hopper: a bound 1% off moves Mini's logits."""
    failures, repeats = [], []
    launches = int(is_hopper_process())
    scenarios = [
        (MINI, False, False, "labels", (3, 37), False),
        (MINI, False, True, "labels", (3, 37), False),
        (MINI, False, True, "labels", (3, 37), True),
        (MINI, False, False, "in place", (1, 9), False),
        (MINI, False, False, "in place", (7, 5), False),
        ("inkling2_loop", True, False, "in place", (3, 37), False),
        ("inkling2_loop", True, True, "labels", (3, 37), True),
        (SMALL, False, False, "labels", (3, 37), False),
    ]
    for name, composite, reentrant, loss, rows, padded in scenarios:
        label = f"{name} reentrant={reentrant} loss={loss} rows={rows} padded={padded}"
        model = _model(name, composite=composite)
        if reentrant:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
            model.train()
        vocab = getattr(model.config, "text_config", model.config).vocab_size
        input_ids = torch.randint(0, vocab, rows, generator=torch.Generator().manual_seed(sum(rows))).to(DEVICE)
        mask = None
        if padded:
            mask = torch.ones_like(input_ids)
            for row in range(1, rows[0]):
                mask[row, : row * rows[1] // (2 * rows[0])] = 0
        off, off_again, on = (_step(model, input_ids, knob, loss, mask) for knob in ("0", "0", "1"))
        repeats.append(not _differences(off, off_again))
        expected = {"forward": 0, "backward": 0} if name == SMALL else {"forward": launches, "backward": launches}
        metrics[f"model.{label}"] = {"on": on["calls"], "repeats": repeats[-1]}
        if on["calls"] != expected or off["calls"] != {"forward": 0, "backward": 0}:
            failures.append(f"{label}: launches {on['calls']} against {expected}, knob off {off['calls']}")
        if not _differences(off, off_again):
            failures += [f"{label}: {item}" for item in _differences(on, off)]
    model = _model(MINI)
    input_ids = torch.randint(0, model.config.vocab_size, (3, 37), generator=torch.Generator().manual_seed(2)).to(
        DEVICE
    )
    reference = _step(model, input_ids, "0", "labels")
    with mock.patch.object(family, "logit_softcap", lambda logits, cap: logit_softcap(logits, cap * 1.01)):
        control = _step(model, input_ids, "1", "labels")
    assert torch.equal(control["logits"], reference["logits"]) is not bool(launches), "the wrong-bound control"
    assert any(repeats), "no scenario's two knob-off steps repeated: every model comparison was skipped"
    _assert_none(failures)


def _kernel_checks(metrics: dict) -> dict:
    """The kernel-level checks by name: the kernel against torch's ops, whatever gate the model puts around it."""
    return {
        "premises": lambda: test_premises_every_step_on_every_bf16_logit(metrics),
        "no_compile_after_warm_up": lambda: test_no_compile_after_the_warm_up_for_any_shape_or_layout(metrics),
        "every_bf16_logit": lambda: test_every_bf16_logit_and_extreme_cotangents_bit_for_bit(metrics),
        "shape_list": lambda: test_the_shape_list_bit_for_bit(metrics),
        "views": lambda: test_views_and_strided_cotangents_bit_for_bit(metrics),
        "autocast_and_no_grad": lambda: test_autocast_and_gradient_free_calls_keep_the_bits(metrics),
        "error_vs_fp64": lambda: test_error_against_fp64_no_worse_than_upstream(metrics),
        "saved_bytes": lambda: test_the_graph_keeps_only_the_bf16_logits(metrics),
        "head_peak": lambda: test_the_heads_peak_drops_by_one_fp32_copy(metrics),
        "faster_than_upstream": lambda: test_the_kernel_takes_less_time_than_upstream(metrics),
        "one_rounding_control": lambda: test_a_one_rounding_change_fails_the_bitwise_comparison(metrics),
        "past_2_31": lambda: test_a_call_past_2_31_elements_bit_for_bit(metrics),
    }


@gpu_test_main(exact_world_size=1, prefix="logit_softcap", partial_state=False)
def run(ctx) -> dict:
    """The kernel-level checks run on Hopper alone, where the model takes the kernel; elsewhere they are skipped with
    their reason, as the model's gate skips the kernel, and the model-level check asserts it launches nothing."""
    apply_inkling2_patches()
    checks: dict[str, bool] = {}
    metrics: dict = {}
    if is_hopper_process():
        for name, check in _kernel_checks(metrics).items():
            record_check(checks, name, check)
    else:
        metrics["kernel_checks_skipped"] = OFF_HOPPER
        log(f"  kernel-level checks skipped: {OFF_HOPPER}")
    record_check(checks, "tiny_models", lambda: test_the_tiny_models_keep_the_knob_off_bits(metrics))
    return {"checks": checks, "metrics": metrics}


if __name__ == "__main__":
    run()
