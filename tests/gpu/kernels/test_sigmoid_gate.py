#!/usr/bin/env python
"""The sigmoid gate kernel against upstream's Inkling-2-Mini output gate on CUDA. First the premises its bit-for-bit
claim rests on (the sigmoid on every bf16 value, sigmoid_backward's form); then output and both gradients bit for bit
on realistic, exhaustive and extreme inputs, the shape list, views and strided cotangents, under autocast and without a
gradient, the error against fp64, saved bytes and time, compiles after the warm-up, the dispatch, and the tiny
Inkling-2-Mini model: one launch per gate call each way and the knob-off bits. Inkling-2-Small's gates launch
nothing."""

import functools
import os
import time
from unittest import mock

import torch
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling
import triton
import triton.language as tl
from transformers.models.inkling2.configuration_inkling2 import Inkling2TextConfig
from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig

from halo.hardware import is_hopper_process
from halo.kernels import sigmoid_gate as kernels
from halo.kernels.rounded_arithmetic import sigmoid_rn
from halo.kernels.sigmoid_gate import sigmoid_gate, warm_sigmoid_gate_kernels
from halo.models.attention.inkling2_relative_flex import INKLING2_RELATIVE_FLEX, register_inkling2_relative_flex
from halo.models.families import inkling2_output_gate as family
from halo.models.families.inkling2 import UPSTREAM_LOOP_GATED_OUTPUT_PROJECTION_FORWARD, apply_inkling2_patches
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import max_abs_rel_err
from tests.common.rank_log import log
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model
from tests.cpu.models.inkling2_excitation import excite_fused_paths
from tests.cpu.models.sigmoid_gate_reference import gate_vjp, identity_projection_gate, oracle
from tests.cpu.models.softcapped_glu_reference import (
    bf16_patterns,
    bits_equal,
    exhaustive_sets,
    mismatch_report,
    realistic_inputs,
    saved_tensor_bytes,
    special_values,
)

DEVICE = torch.device("cuda")
BF16 = torch.bfloat16
KNOB = "HALO_INKLING2_OUTPUT_GATE_KERNELS"
# Inkling-2-Mini's gate width (24 heads of 128), then widths off the 128-column tile.
MINI_WIDTH = 3072
ODD_WIDTHS = (1, 37, 129, 1000)
LENGTHS = (1, 2, 3, 7, 31, 37, 127, 128, 129, 1000, 1024, 1025)
BATCHES = (1, 2, 3, 5, 7, 16)
BF16_FLOOR = 2e-3
STOCK_ERROR_RATIO = 1.5
CONTROL_MARGIN = 10.0
# What upstream's graph keeps per element at the least (two fp32 tensors): the saved-bytes meter's control.
UPSTREAM_SAVED_FLOOR = 8
TIMED_TOKENS = 16384
TIMING_WARMUPS, TIMING_REPEATS = 3, 20
_PROBE_BLOCK = 1024
_KERNEL_FUNCTIONS = (kernels._sigmoid_gate_fwd_kernel, kernels._sigmoid_gate_bwd_kernel)
MINI, SMALL = "inkling2_loop_text", "inkling2_text"
# Why the kernel-level checks skip a GPU other than Hopper: the model's gate keeps the kernel off it too.
OFF_HOPPER = (
    "not a Hopper GPU; the kernel serves Hopper alone and is verified on H200 only. Run these checks on a GPU before "
    "the gate admits it."
)


@triton.jit
def _sigmoid_probe(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    tl.store(out_ptr + offs, sigmoid_rn(tl.load(x_ptr + offs, mask=mask, other=0.0)), mask=mask)


@functools.cache
def _upstream_module() -> torch.nn.Module:
    return identity_projection_gate(inkling2_loop_modeling.Inkling2LoopGatedOutputProjection, Inkling2LoopTextConfig())


def _upstream(x, gate):
    return UPSTREAM_LOOP_GATED_OUTPUT_PROJECTION_FORWARD(_upstream_module(), x, gate)


def _compare(label: str, got, want, inputs: dict, metrics: dict) -> list[str]:
    failures = []
    for name, a, b in zip(("out", "d_x", "d_gate"), got, want, strict=True):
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


def _bitwise_case(label: str, x, gate, grad, metrics: dict) -> list[str]:
    got = gate_vjp(sigmoid_gate, x, gate, grad)
    want = gate_vjp(_upstream, x, gate, grad)
    return _compare(label, got, want, {"x": x, "gate": gate, "grad": grad}, metrics)


def _assert_none(failures: list[str]) -> None:
    assert not failures, f"{len(failures)} differences:\n  " + "\n  ".join(failures[:12])


def _inputs(rows: int, width: int, seed: int, *, scale: float = 3.0):
    """Gate logits with heavy tails into both saturations, attention outputs and a cotangent, as ``[rows, width]``."""
    gate, x, grad = realistic_inputs(rows, width, BF16, seed, device=DEVICE, gate_scale=scale, up_scale=1.0)
    return x, gate, grad


def test_premises_sigmoid_and_its_backward(metrics: dict) -> None:
    """The kernel's sigmoid on every bf16 value is torch's, and torch's sigmoid_backward is ``(g * (1 - s)) * s``
    rounded per op, as the backward kernel runs it. Red on any value where either departs."""
    patterns = bf16_patterns(DEVICE).float()
    got = torch.empty_like(patterns)
    _sigmoid_probe[(triton.cdiv(patterns.numel(), _PROBE_BLOCK),)](patterns, got, patterns.numel(), BLOCK=_PROBE_BLOCK)
    report = mismatch_report(got, torch.sigmoid(patterns), {"x": patterns})
    metrics["premise.sigmoid_every_bf16"] = report["mismatched"]
    s = torch.sigmoid(patterns)
    grad = torch.randn(patterns.numel(), device=DEVICE) * torch.logspace(-6, 6, patterns.numel(), device=DEVICE)
    backward = mismatch_report(torch.ops.aten.sigmoid_backward(grad, s), (grad * (1 - s)) * s, {"g": grad, "s": s})
    metrics["premise.sigmoid_backward_per_op"] = backward["mismatched"]
    assert report["mismatched"] == 0, report["first"]
    assert backward["mismatched"] == 0, backward["first"]


def test_realistic_inputs_bit_for_bit(metrics: dict) -> None:
    failures = []
    for seed, scale, width in ((10, 3.0, MINI_WIDTH), (11, 0.05, MINI_WIDTH), (12, 30.0, 1000)):
        x, gate, grad = _inputs(4099, width, seed, scale=scale)
        failures += _bitwise_case(f"realistic[{seed},{scale},{width}]", x, gate, grad, metrics)
    _assert_none(failures)


def test_every_bf16_gate_and_attention_value_bit_for_bit(metrics: dict) -> None:
    """Every bf16 gate logit against 64 attention values and every bf16 attention value against 64 logits, with
    cotangents of 1 and -0 among them; then the extreme values (zeros, subnormals, saturations, infinities, NaN)
    against each other under cotangents from a subnormal to 3e38."""
    failures = []
    for name, (gate, x, grad) in exhaustive_sets(DEVICE).items():
        failures += _bitwise_case(f"exhaustive[{name}]", x, gate, grad, metrics)
    values = special_values(DEVICE)
    gate = values[:, None].expand(-1, values.numel()).contiguous()
    x = values[None, :].expand(values.numel(), -1).contiguous()
    for go in (1.0, 0.37, -1e-3, 1e-39, 3e38, -0.0):
        failures += _bitwise_case(f"extreme[grad={go}]", x, gate, torch.full_like(x, go), metrics)
    _assert_none(failures)


def test_the_shape_list_bit_for_bit(metrics: dict) -> None:
    """Every batch x length at Mini's width as ``[batch, length, width]``, short row counts at odd widths, and no rows.
    Red if a mask, the int64 row offset or the grid's edge drops or repeats an element."""
    failures = []
    for batch in BATCHES:
        for length in LENGTHS:
            x, gate, grad = _inputs(batch * length, MINI_WIDTH, batch * 10_000 + length)
            shape = (batch, length, MINI_WIDTH)
            failures += _bitwise_case(f"shape[{batch}x{length}]", *(t.view(shape) for t in (x, gate, grad)), metrics)
    for width in ODD_WIDTHS:
        for rows in (1, 2, 3, 7, 129):
            failures += _bitwise_case(f"shape[{rows}x{width}]", *_inputs(rows, width, rows * width), metrics)
    empty = torch.empty(0, 5, MINI_WIDTH, device=DEVICE, dtype=BF16)
    assert [tuple(t.shape) for t in gate_vjp(sigmoid_gate, empty, empty, empty)] == [(0, 5, MINI_WIDTH)] * 3
    _assert_none(failures)


def _strided_vjp(forward, x, gate, grad, layout: str):
    """``gate_vjp`` with the operands, or the cotangent, at the strides ``layout`` names."""
    rows, width = x.shape
    if layout == "strided cotangent":
        return gate_vjp(forward, x, gate, torch.cat([grad.new_zeros(rows, 5), grad], dim=-1)[:, 5:])
    if layout == "expanded cotangent":
        return gate_vjp(forward, x, gate, grad[:1].expand(rows, -1))
    if layout == "every other row":
        buffers = [torch.zeros(2 * rows, width, device=DEVICE, dtype=BF16) for _ in range(2)]
        buffers[0][::2], buffers[1][1::2] = x, gate
        views = (lambda b: b[::2], lambda b: b[1::2])
    else:  # "padded rows": both operands sliced out of wider rows, the gate off 16-byte alignment
        buffers = [torch.zeros(rows, width + pad, device=DEVICE, dtype=BF16) for pad in (8, 3)]
        buffers[0][:, :width], buffers[1][:, 3:] = x, gate
        views = (lambda b: b[:, :width], lambda b: b[:, 3:])
    for buffer in buffers:
        buffer.requires_grad_()
    out = forward(views[0](buffers[0]), views[1](buffers[1]))
    out.backward(grad)
    return out.detach(), views[0](buffers[0].grad), views[1](buffers[1].grad)


LAYOUTS = ("strided cotangent", "expanded cotangent", "every other row", "padded rows")


def test_views_and_strided_cotangents_bit_for_bit(metrics: dict) -> None:
    """Operands at other row strides and alignments and cotangents that arrive strided or expanded. Red if the kernel
    read a stride or an offset wrong."""
    x, gate, grad = _inputs(1031, MINI_WIDTH, 21)
    failures = []
    for layout in LAYOUTS:
        got, want = _strided_vjp(sigmoid_gate, x, gate, grad, layout), _strided_vjp(_upstream, x, gate, grad, layout)
        failures += _compare(layout, got, want, {"x": x, "gate": gate, "grad": grad}, metrics)
    _assert_none(failures)


def test_autocast_and_gradient_free_calls_keep_the_bits(metrics: dict) -> None:
    """Under a bf16 autocast both forms run as without one; under ``no_grad``, ``inference_mode`` and on frozen
    operands no autograd Function runs and the output is the gradient path's. The control: with a gradient to record,
    the trap on the Function fires."""
    x, gate, grad = _inputs(37, MINI_WIDTH, 51)
    with torch.autocast("cuda", dtype=BF16):
        failures = _compare(
            "autocast", gate_vjp(sigmoid_gate, x, gate, grad), gate_vjp(_upstream, x, gate, grad), {}, metrics
        )
    want = _upstream(x, gate)
    trap = mock.patch.object(kernels._SigmoidGate, "apply", side_effect=AssertionError("the Function ran"))
    outputs = {}
    with trap:
        with torch.no_grad():
            outputs["no_grad"] = sigmoid_gate(x.requires_grad_(), gate)
        with torch.inference_mode():
            outputs["inference_mode"] = sigmoid_gate(x.detach(), gate.detach())
        outputs["frozen"] = sigmoid_gate(x.detach(), gate.detach())
        try:
            sigmoid_gate(x.detach().requires_grad_(), gate)
        except AssertionError:
            outputs["control"] = None
    assert "control" in outputs, "the trap did not fire on a call that records a gradient"
    for name in ("no_grad", "inference_mode", "frozen"):
        assert outputs[name].grad_fn is None and bits_equal(outputs[name], want).all(), name
    _assert_none(failures)


def _worst(candidate, reference) -> float:
    return max(max_abs_rel_err(a, b) for a, b in zip(candidate, reference, strict=True))


def test_error_against_fp64_no_worse_than_upstream(metrics: dict) -> None:
    """Holds whether or not the bits match. The controls, operands swapped and a backward that returns zeros, must
    miss the bound by ``CONTROL_MARGIN``."""
    x, gate, grad = _inputs(2048, MINI_WIDTH, 31)
    reference = oracle(x, gate, grad)
    fused = _worst(gate_vjp(sigmoid_gate, x, gate, grad), reference)
    stock = _worst(gate_vjp(_upstream, x, gate, grad), reference)
    bound = max(BF16_FLOOR, STOCK_ERROR_RATIO * stock)
    swapped = _worst(gate_vjp(lambda a, b: sigmoid_gate(b, a), x, gate, grad), reference)
    with mock.patch.object(kernels, "_backward", lambda x, gate, g: (torch.zeros_like(x), torch.zeros_like(gate))):
        lost = _worst(gate_vjp(sigmoid_gate, x, gate, grad), reference)
    metrics["error_vs_fp64"] = {"kernel": fused, "upstream": stock, "bound": bound, "swapped": swapped, "lost": lost}
    assert fused <= bound, f"kernel {fused:.3e} > bound {bound:.3e} (upstream {stock:.3e})"
    assert swapped > CONTROL_MARGIN * bound and lost > CONTROL_MARGIN * bound, metrics["error_vs_fp64"]


def test_the_graph_keeps_only_the_operands(metrics: dict) -> None:
    """The kernel's graph keeps the two bf16 operands alive and allocates nothing for the backward. Upstream's count,
    two fp32 tensors, is the meter's control."""
    x, gate, _ = _inputs(512, MINI_WIDTH, 41)
    x, gate = x.requires_grad_(), gate.requires_grad_()
    elements = x.numel()
    kernel_new, kernel_held = saved_tensor_bytes(sigmoid_gate, x, gate)
    upstream_new, _ = saved_tensor_bytes(_upstream, x, gate)
    metrics["saved_bytes_per_element"] = {"kernel_new": kernel_new / elements, "upstream_new": upstream_new / elements}
    assert upstream_new >= UPSTREAM_SAVED_FLOOR * elements, f"the meter saw {upstream_new / elements} B/elem upstream"
    assert kernel_new == 0 and kernel_held == 2 * 2 * elements


def _forward_backward_ms(forward, x, gate, grad) -> float:
    times = []
    for repeat in range(TIMING_WARMUPS + TIMING_REPEATS):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        torch.autograd.grad(forward(x, gate), (x, gate), grad)
        end.record()
        torch.cuda.synchronize()
        if repeat >= TIMING_WARMUPS:
            times.append(start.elapsed_time(end))
    return sorted(times)[len(times) // 2]


def test_the_kernel_takes_less_time_than_upstream(metrics: dict) -> None:
    x, gate, grad = _inputs(TIMED_TOKENS, MINI_WIDTH, 81)
    x, gate = x.requires_grad_(), gate.requires_grad_()
    timings = {"kernel_ms": _forward_backward_ms(sigmoid_gate, x, gate, grad)}
    timings["upstream_ms"] = _forward_backward_ms(_upstream, x, gate, grad)
    metrics[f"forward_backward_ms_{TIMED_TOKENS}x{MINI_WIDTH}"] = timings
    log(f"  forward + backward: {timings}")
    assert timings["kernel_ms"] < timings["upstream_ms"], timings


def _compiled_binaries() -> int:
    device = torch.cuda.current_device()
    return sum(len(fn.device_caches[device][0]) for fn in _KERNEL_FUNCTIONS)


def _clear_kernel_caches() -> None:
    for fn in _KERNEL_FUNCTIONS:
        fn.device_caches.clear()


# Triton specializes an integer on 1 and on divisibility by 16, and a pointer on 16-byte alignment.
COMPILE_ROWS = (1, 2, 16, 17, 37, 512, 4100)
COMPILE_WIDTHS = (MINI_WIDTH, 1536, 37, 16, 1)


def test_no_compile_after_the_warm_up_for_any_shape_or_layout(metrics: dict) -> None:
    """After ``warm_sigmoid_gate_kernels`` no row count, width, layout or gradient mode compiles a binary, and the
    control with no warm-up compiles at its first call. Red if a size or stride argument were specialized."""
    _clear_kernel_caches()
    gate_vjp(sigmoid_gate, *_inputs(37, 37, 61))
    assert _compiled_binaries() > 0, "an unwarmed first call compiled nothing: the count cannot see a compile"
    _clear_kernel_caches()
    start = time.perf_counter()
    warm_sigmoid_gate_kernels(DEVICE, BF16, MINI_WIDTH)
    torch.cuda.synchronize()
    metrics["warm_up_seconds"] = time.perf_counter() - start
    warm = _compiled_binaries()
    metrics["binaries_after_warm_up"] = warm
    for rows in COMPILE_ROWS:
        for width in COMPILE_WIDTHS:
            x, gate, grad = _inputs(rows, width, rows + width)
            for layout in LAYOUTS:
                _strided_vjp(sigmoid_gate, x, gate, grad, layout)
            with torch.no_grad():
                sigmoid_gate(x, gate)
    assert warm > 0 and _compiled_binaries() == warm, f"{_compiled_binaries() - warm} binaries after the warm-up"
    for fn in _KERNEL_FUNCTIONS:
        sizes = [p for p, n in zip(fn.params, fn.arg_names, strict=True) if n in ("n_rows", "width") or "stride" in n]
        assert sizes and not any(param.is_constexpr for param in sizes), f"{fn.__name__} compiles per size"


def _other_order_backward(x, gate, grad_out):
    """The backward with the sigmoid's two factors taken in the other order, one rounding apart."""
    s = torch.sigmoid(gate.float())
    grad = grad_out.float()
    return (grad * s).to(x.dtype), (((grad * x.float()) * s) * (1 - s)).to(gate.dtype)


def test_a_one_rounding_change_fails_the_bitwise_comparison(metrics: dict) -> None:
    """Control for every bit-for-bit check: a backward one rounding apart per element differs from upstream on
    realistic inputs."""
    x, gate, grad = _inputs(4099, MINI_WIDTH, 10)
    with mock.patch.object(kernels, "_backward", _other_order_backward):
        failures = _bitwise_case("control", x, gate, grad, {})
    metrics["control_other_order"] = failures[:3]
    assert failures, "the comparison did not see a one-rounding change"


def test_the_patched_gates_dispatch_on_cuda(metrics: dict) -> None:
    """Inkling-2-Mini's patched gate runs a CUDA bf16 call on the kernel once on Hopper (on another GPU not at all)
    and returns upstream's bits; with the knob off it runs upstream without it. Inkling-2-Small's gate, which keeps
    upstream's forward, runs the same call without the kernel. Red if the patch did not reach Mini's class or reached
    Small's, or if the Hopper gate let another GPU through."""
    x, gate, grad = _inputs(129, MINI_WIDTH, 71)
    mini = identity_projection_gate(inkling2_loop_modeling.Inkling2LoopGatedOutputProjection, Inkling2LoopTextConfig())
    with mock.patch.object(family, "sigmoid_gate", wraps=sigmoid_gate) as kernel:
        got = gate_vjp(mini, x, gate, grad)
    hopper = is_hopper_process()
    assert kernel.call_count == int(hopper), f"Mini's gate ran the kernel {kernel.call_count} times, Hopper {hopper}"
    failures = _compare("Mini's gate", got, gate_vjp(_upstream, x, gate, grad), {}, metrics)
    with mock.patch.dict(os.environ, {KNOB: "0"}), mock.patch.object(family, "sigmoid_gate") as kernel:
        gate_vjp(mini, x, gate, grad)
    assert kernel.call_count == 0, f"Mini's gate ran the kernel with {KNOB}=0"
    small = identity_projection_gate(inkling2_modeling.Inkling2GatedOutputProjection, Inkling2TextConfig())
    with mock.patch.object(family, "sigmoid_gate", wraps=sigmoid_gate) as kernel:
        gate_vjp(small, x, gate, grad)
    assert kernel.call_count == 0, f"Small's gate ran the kernel {kernel.call_count} times"
    _assert_none(failures)


def _model(name: str, attention: str) -> torch.nn.Module:
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_FAMILIES[name])
    excite_fused_paths(model)
    model.to(device=DEVICE, dtype=BF16)
    model.config._attn_implementation = attention
    return model


def _gate_calls(model) -> int:
    """Output-gate calls of one forward: each decoder-layer call runs its attention's gate once."""
    config = model.config
    looped = config.loop_layer_index_end - config.loop_layer_index_start if hasattr(config, "loop_num_passes") else 0
    return config.num_hidden_layers + looped * (getattr(config, "loop_num_passes", 1) - 1)


def _step(model, batch: dict, knob: str) -> dict:
    model.zero_grad(set_to_none=True)
    with (
        mock.patch.dict(os.environ, {KNOB: knob}),
        mock.patch.object(kernels, "_forward", wraps=kernels._forward) as forward,
        mock.patch.object(kernels, "_backward", wraps=kernels._backward) as backward,
    ):
        out = model(**batch, use_cache=False)
        out.loss.backward()
    grads = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}
    calls = {"forward": forward.call_count, "backward": backward.call_count}
    return {"loss": out.loss.detach(), "logits": out.logits.detach(), "grads": grads, "calls": calls}


def _differences(run: dict, reference: dict) -> list[str]:
    found = [key for key in ("loss", "logits") if not torch.equal(run[key], reference[key])]
    if run["grads"].keys() != reference["grads"].keys():
        found.append("the parameters holding a gradient")
    return found + [f"gradient of {n}" for n, g in reference["grads"].items() if not torch.equal(run["grads"][n], g)]


def _batch(model, rows=(3, 37), *, layout: str = "plain") -> dict:
    """``rows`` of token ids with their labels; ``packed``: two documents in the one row a packed batch holds;
    ``padded``: every row but the first left-padded, its padding out of the loss."""
    generator = torch.Generator().manual_seed(rows[0] * 100 + rows[1])
    input_ids = torch.randint(3, model.config.vocab_size, rows, generator=generator)
    batch = {"input_ids": input_ids, "labels": input_ids.clone()}
    if layout == "packed":
        cut = rows[1] // 3
        batch["position_ids"] = torch.cat([torch.arange(cut), torch.arange(rows[1] - cut)]).expand(rows[0], -1)
    elif layout == "padded":
        mask = torch.ones_like(input_ids)
        for row in range(1, rows[0]):
            mask[row, : row * rows[1] // (2 * rows[0])] = 0
        batch["attention_mask"] = mask
        batch["labels"] = input_ids.masked_fill(mask == 0, -100)
    return {key: value.to(DEVICE) for key, value in batch.items()}


def test_the_tiny_models_keep_the_knob_off_bits(metrics: dict) -> None:
    """The tiny Inkling-2-Mini model in bf16, on eager attention with and without reentrant checkpointing and on
    ``inkling2_relative_flex`` with it, on rows of one document, left-padded rows, a packed row and batches of 3, 5 and
    7: on Hopper one forward launch per gate call (two under checkpointing, the first pass and the recompute) and one
    backward launch per call, on another GPU none, and the loss, logits and every gradient equal to the knob-off
    step's wherever two knob-off steps repeat, which at least one scenario must. The tiny Inkling-2-Small launches
    nothing and keeps its bits. The control, on Hopper: an operand swap in the kernel call moves Mini's logits."""
    register_inkling2_relative_flex()
    failures = []
    rows = (((3, 37), "plain"), ((3, 37), "padded"), ((1, 129), "packed"), ((5, 7), "plain"), ((7, 2), "plain"))
    scenarios = [("eager", reentrant, *row) for reentrant in (False, True) for row in rows]
    scenarios += [(INKLING2_RELATIVE_FLEX, True, *row) for row in rows[:3]]
    hopper, repeats = is_hopper_process(), []
    for name in (MINI, SMALL):
        for attention, reentrant, shape, layout in scenarios:
            label = f"{name} {attention} reentrant={reentrant} rows={shape} {layout}"
            model = _model(name, attention)
            if reentrant:
                model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
                model.train()
            batch = _batch(model, shape, layout=layout)
            off, off_again, on = _step(model, batch, "0"), _step(model, batch, "0"), _step(model, batch, "1")
            repeats.append(not _differences(off, off_again))
            calls = _gate_calls(model) if name == MINI and hopper else 0
            expected = {"forward": calls * (2 if reentrant else 1), "backward": calls}
            metrics[f"model.{label}"] = {
                "on": on["calls"],
                "expected": expected,
                "repeats": not _differences(off, off_again),
            }
            if on["calls"] != expected or off["calls"] != {"forward": 0, "backward": 0}:
                failures.append(f"{label}: launches {on['calls']} against {expected}, knob off {off['calls']}")
            if not _differences(off, off_again):
                failures += [f"{label}: {item}" for item in _differences(on, off)]
    model = _model(MINI, "eager")
    batch = _batch(model)
    reference = _step(model, batch, "0")
    with mock.patch.object(family, "sigmoid_gate", lambda x, gate: sigmoid_gate(gate, x)):
        control = _step(model, batch, "1")
    assert torch.equal(control["logits"], reference["logits"]) is not hopper, "the swapped-operand control"
    assert any(repeats), "no scenario's two knob-off steps repeated: every model comparison was skipped"
    _assert_none(failures)


def _kernel_checks(metrics: dict) -> dict:
    """The kernel-level checks by name: the kernel against torch's ops, whatever gate the model puts around it."""
    return {
        "premises": lambda: test_premises_sigmoid_and_its_backward(metrics),
        "no_compile_after_warm_up": lambda: test_no_compile_after_the_warm_up_for_any_shape_or_layout(metrics),
        "realistic": lambda: test_realistic_inputs_bit_for_bit(metrics),
        "exhaustive": lambda: test_every_bf16_gate_and_attention_value_bit_for_bit(metrics),
        "shape_list": lambda: test_the_shape_list_bit_for_bit(metrics),
        "views": lambda: test_views_and_strided_cotangents_bit_for_bit(metrics),
        "autocast_and_no_grad": lambda: test_autocast_and_gradient_free_calls_keep_the_bits(metrics),
        "error_vs_fp64": lambda: test_error_against_fp64_no_worse_than_upstream(metrics),
        "saved_bytes": lambda: test_the_graph_keeps_only_the_operands(metrics),
        "faster_than_upstream": lambda: test_the_kernel_takes_less_time_than_upstream(metrics),
        "one_rounding_control": lambda: test_a_one_rounding_change_fails_the_bitwise_comparison(metrics),
    }


@gpu_test_main(exact_world_size=1, prefix="sigmoid_gate", partial_state=False)
def run(ctx) -> dict:
    """The kernel-level checks run on Hopper alone, where the model takes the kernel; elsewhere they are skipped with
    their reason, as the model's gate skips the kernel, and the model-level checks assert it launches nothing."""
    apply_inkling2_patches()
    checks: dict[str, bool] = {}
    metrics: dict = {}
    if is_hopper_process():
        for name, check in _kernel_checks(metrics).items():
            record_check(checks, name, check)
    else:
        metrics["kernel_checks_skipped"] = OFF_HOPPER
        log(f"  kernel-level checks skipped: {OFF_HOPPER}")
    record_check(checks, "dispatch", lambda: test_the_patched_gates_dispatch_on_cuda(metrics))
    record_check(checks, "tiny_models", lambda: test_the_tiny_models_keep_the_knob_off_bits(metrics))
    return {"checks": checks, "metrics": metrics}


if __name__ == "__main__":
    run()
