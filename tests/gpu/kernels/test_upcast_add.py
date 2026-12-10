#!/usr/bin/env python
"""The upcast-add kernel against upstream's Inkling-2-Mini decoder-layer sums on CUDA: the fp32 sum of two bf16
tensors and the fp32 residual plus a bf16 tensor rounded to bf16, their sums and gradients bit for bit on every bf16
value, extreme values, the shape list and element counts with and without a tail, without a gradient and under
autocast; the control that a sum rounded through bf16 fails; compiles after the warm-up; and the tiny Inkling-2-Mini
model: one launch per sum and the knob-off bits. Inkling-2-Small's layers launch nothing."""

import os
import time
from unittest import mock

import torch

from halo.hardware import is_hopper_process
from halo.kernels import upcast_add as kernels
from halo.kernels.upcast_add import fp32_sum, rounded_sum, warm_upcast_add_kernels
from halo.models.attention.inkling2_relative_flex import INKLING2_RELATIVE_FLEX, register_inkling2_relative_flex
from halo.models.families.inkling2 import apply_inkling2_patches
from tests.common.harness import gpu_test_main, record_check
from tests.common.rank_log import log
from tests.common.tiny_models import TINY_MOE_FAMILIES, TINY_MOE_VLM_FAMILIES, tiny_family_model
from tests.cpu.models.inkling2_excitation import excite_fused_paths
from tests.cpu.models.softcapped_glu_reference import bf16_patterns, bits_equal, mismatch_report, special_values
from tests.cpu.models.upcast_add_reference import upstream_residual_output, upstream_residual_sum

DEVICE = torch.device("cuda")
BF16, FP32 = torch.bfloat16, torch.float32
KNOB = "HALO_INKLING2_RESIDUAL_ADD_KERNELS"
# Inkling-2-Mini's hidden width.
HIDDEN = 2304
LENGTHS = (1, 2, 3, 7, 37, 129, 1000, 1025)
BATCHES = (1, 2, 3, 5, 7, 16)
TIMED_TOKENS = 16384
TIMING_WARMUPS, TIMING_REPEATS = 3, 20
_KERNEL_FUNCTIONS = (kernels._upcast_add_kernel,)
MINI, SMALL = "inkling2_loop_text", "inkling2_text"
# Why the kernel-level checks skip a GPU other than Hopper: the model's gate keeps the kernel off it too.
OFF_HOPPER = (
    "not a Hopper GPU; the kernel serves Hopper alone and is verified on H200 only. Run these checks on a GPU before "
    "the gate admits it."
)


def _vjp(forward, a, b, grad):
    """The sum and both gradients of ``forward(a, b)`` for ``grad``."""
    a, b = a.detach().clone().requires_grad_(), b.detach().clone().requires_grad_()
    out = forward(a, b)
    out.backward(grad)
    return out.detach(), a.grad, b.grad


def _upstream_output(a, b):
    return upstream_residual_output(a, b, b.dtype)


def _compare(label: str, got, want, inputs: dict, metrics: dict) -> list[str]:
    failures = []
    for name, x, y in zip(("sum", "d_a", "d_b"), got, want, strict=True):
        if x.shape != y.shape or x.dtype != y.dtype or x.stride() != y.stride():
            failures.append(f"{label} {name}: {tuple(x.shape)} {x.dtype} {x.stride()} against {y.dtype} {y.stride()}")
            continue
        report = mismatch_report(x, y, inputs)
        if report["mismatched"]:
            metrics[f"{label}.{name}"] = report
            failures.append(
                f"{label} {name}: {report['mismatched']} of {report['total']} differ, {report['first'][:2]}"
            )
    return failures


def _both_sums(label: str, half_a, half_b, residual, grad32, grad16, metrics: dict) -> list[str]:
    """``fp32_sum`` against upstream's upcast sum, and ``rounded_sum`` against upstream's output sum."""
    inputs = {"a": half_a, "b": half_b}
    failures = _compare(
        f"{label} fp32_sum",
        _vjp(fp32_sum, half_a, half_b, grad32),
        _vjp(upstream_residual_sum, half_a, half_b, grad32),
        inputs,
        metrics,
    )
    failures += _compare(
        f"{label} rounded_sum",
        _vjp(rounded_sum, residual, half_b, grad16),
        _vjp(_upstream_output, residual, half_b, grad16),
        {"residual": residual, "b": half_b},
        metrics,
    )
    return failures


def _assert_none(failures: list[str]) -> None:
    assert not failures, f"{len(failures)} differences:\n  " + "\n  ".join(failures[:12])


def _inputs(shape, seed: int):
    generator = torch.Generator(device=DEVICE).manual_seed(seed)

    def normal(scale):
        return torch.randn(shape, generator=generator, device=DEVICE) * scale

    half_a, half_b = normal(3).to(BF16), normal(0.5).to(BF16)
    return half_a, half_b, normal(3), normal(1e-3), normal(1e-3).to(BF16)


def test_every_bf16_value_and_extreme_values_bit_for_bit(metrics: dict) -> None:
    """Every bf16 value against 64 partners on either side of each sum, and the extreme values (zeros of both signs,
    subnormals, the largest values, infinities, NaN) against each other, under fp32 residuals that cancel, overflow and
    vanish. Red if the add rounds anywhere but once, flushes a subnormal or the store rounds off torch's cast."""
    patterns = bf16_patterns(DEVICE)
    _, partners, residual, grad32, grad16 = _inputs((64,), 1)
    swept = patterns[:, None].expand(-1, 64).contiguous()
    fixed = partners[None, :].expand(patterns.numel(), -1).contiguous()
    residual = residual[None, :].expand_as(swept).contiguous()
    grad32 = torch.randn(swept.shape, device=DEVICE) * 1e-3
    grad16 = grad32.to(BF16)
    failures = _both_sums("every bf16 a", swept, fixed, residual, grad32, grad16, metrics)
    failures += _both_sums("every bf16 b", fixed, swept, swept.float().neg(), grad32, grad16, metrics)
    values = special_values(DEVICE)
    a = values[:, None].expand(-1, values.numel()).contiguous()
    b = values[None, :].expand(values.numel(), -1).contiguous()
    for go in (1.0, -0.0, 1e-39, 3e38):
        grad = torch.full(a.shape, go, device=DEVICE)
        failures += _both_sums(f"extreme[grad={go}]", a, b, a.float() * 7, grad, grad.to(BF16), metrics)
    _assert_none(failures)


def test_the_shape_list_bit_for_bit(metrics: dict) -> None:
    """Every batch x length at Mini's width as ``[batch, length, hidden]``, element counts with no tail, a tail of one
    and one short of a block, and no element."""
    failures = []
    for batch in BATCHES:
        for length in LENGTHS:
            failures += _both_sums(
                f"shape[{batch}x{length}]", *_inputs((batch, length, HIDDEN), batch * 7 + length), metrics
            )
    block = kernels._BLOCK
    for n in (1, 7, block, 3 * block, 3 * block + 1, 4 * block - 1):
        failures += _both_sums(f"elements[{n}]", *_inputs((n,), n), metrics)
    empty = torch.empty(2, 0, HIDDEN, device=DEVICE, dtype=BF16)
    assert fp32_sum(empty, empty).shape == (2, 0, HIDDEN) and rounded_sum(empty.float(), empty).dtype == BF16
    _assert_none(failures)


def test_a_sum_rounded_through_bf16_fails_the_comparison(metrics: dict) -> None:
    """Control for every bit-for-bit check: torch's add of the two bf16 tensors, which rounds the sum to bf16 before
    the upcast, differs from upstream's fp32 sum on realistic inputs."""
    half_a, half_b, _, grad32, _ = _inputs((64, HIDDEN), 3)
    with mock.patch.object(kernels, "_upcast_add", lambda a, b, dtype: (a + b).to(dtype)):
        failures = _compare(
            "control",
            _vjp(fp32_sum, half_a, half_b, grad32),
            _vjp(upstream_residual_sum, half_a, half_b, grad32),
            {},
            {},
        )
    metrics["control_rounded_through_bf16"] = failures[:2]
    assert failures, "the comparison did not see a sum rounded through bf16"


def test_gradient_free_calls_and_autocast_keep_the_bits(metrics: dict) -> None:
    """Under ``no_grad`` and on frozen operands no autograd Function runs and the sums are the gradient path's; under
    a bf16 autocast both forms run as without one."""
    half_a, half_b, residual, grad32, grad16 = _inputs((5, 37, HIDDEN), 4)
    with torch.autocast("cuda", dtype=BF16):
        failures = _both_sums("autocast", half_a, half_b, residual, grad32, grad16, metrics)
    with mock.patch.object(kernels._Fp32Sum, "apply", side_effect=AssertionError("ran")):
        with torch.no_grad():
            total = fp32_sum(half_a.requires_grad_(), half_b)
        frozen = fp32_sum(half_a.detach(), half_b)
    assert total.grad_fn is None and frozen.grad_fn is None
    want = upstream_residual_sum(half_a.detach(), half_b)
    assert bits_equal(total, want).all() and bits_equal(frozen, want).all()
    _assert_none(failures)


def _forward_backward_ms(forward, a, b, grad) -> float:
    times = []
    for repeat in range(TIMING_WARMUPS + TIMING_REPEATS):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        torch.autograd.grad(forward(a, b), (a, b), grad)
        end.record()
        torch.cuda.synchronize()
        if repeat >= TIMING_WARMUPS:
            times.append(start.elapsed_time(end))
    return sorted(times)[len(times) // 2]


def test_the_kernel_takes_less_time_than_upstream(metrics: dict) -> None:
    half_a, half_b, residual, grad32, grad16 = _inputs((TIMED_TOKENS, HIDDEN), 81)
    half_a, half_b, residual = (t.requires_grad_() for t in (half_a, half_b, residual))
    timings = {
        "fp32_sum_ms": _forward_backward_ms(fp32_sum, half_a, half_b, grad32),
        "upstream_sum_ms": _forward_backward_ms(upstream_residual_sum, half_a, half_b, grad32),
        "rounded_sum_ms": _forward_backward_ms(rounded_sum, residual, half_b, grad16),
        "upstream_output_ms": _forward_backward_ms(_upstream_output, residual, half_b, grad16),
    }
    metrics[f"forward_backward_ms_{TIMED_TOKENS}x{HIDDEN}"] = timings
    log(f"  forward + backward: {timings}")
    assert timings["fp32_sum_ms"] < timings["upstream_sum_ms"], timings
    assert timings["rounded_sum_ms"] < timings["upstream_output_ms"], timings


def _compiled_binaries() -> int:
    device = torch.cuda.current_device()
    return sum(len(fn.device_caches[device][0]) for fn in _KERNEL_FUNCTIONS)


def test_no_compile_after_the_warm_up_for_any_element_count(metrics: dict) -> None:
    """After ``warm_upcast_add_kernels`` no element count, view or gradient mode compiles a binary (and a view the
    kernel copies first sums to upstream's bits), and the control with no warm-up compiles at its first call."""
    for fn in _KERNEL_FUNCTIONS:
        fn.device_caches.clear()
    _vjp(fp32_sum, *_inputs((3,), 1)[:2], torch.ones(3, device=DEVICE))
    assert _compiled_binaries() > 0, "an unwarmed first call compiled nothing: the count cannot see a compile"
    for fn in _KERNEL_FUNCTIONS:
        fn.device_caches.clear()
    start = time.perf_counter()
    warm_upcast_add_kernels(DEVICE, BF16)
    torch.cuda.synchronize()
    metrics["warm_up_seconds"] = time.perf_counter() - start
    warm = _compiled_binaries()
    block = kernels._BLOCK
    for shape in ((1,), (16,), (block,), (block + 1,), (3, 37, HIDDEN), (7, 2, HIDDEN)):
        half_a, half_b, residual, grad32, grad16 = _inputs(shape, sum(shape))
        _both_sums("compile", half_a, half_b, residual, grad32, grad16, {})
        with torch.no_grad():
            rounded_sum(residual, half_b)
            # Views off 16-byte alignment and off contiguity take a copy, not another binary.
            a, b = half_a.view(-1)[1:], half_b.view(-1)[1:]
            assert bits_equal(fp32_sum(a, b), upstream_residual_sum(a, b)).all()
            if half_a.dim() == 3:
                a, b = half_a[..., 1:], half_b[..., 1:]
                assert bits_equal(fp32_sum(a, b), upstream_residual_sum(a, b)).all()
    metrics["binaries_after_warm_up"] = warm
    assert warm == 2 and _compiled_binaries() == warm, f"{_compiled_binaries()} binaries against the warm-up's {warm}"
    sizes = [
        p
        for p, n in zip(kernels._upcast_add_kernel.params, kernels._upcast_add_kernel.arg_names, strict=True)
        if n in ("whole_blocks", "tail")
    ]
    assert len(sizes) == 2 and not any(param.is_constexpr for param in sizes)


def _model(name: str, *, composite: bool = False, attention: str = "eager"):
    torch.manual_seed(0)
    model = tiny_family_model((TINY_MOE_VLM_FAMILIES if composite else TINY_MOE_FAMILIES)[name])
    excite_fused_paths(model)
    model.to(device=DEVICE, dtype=BF16)
    getattr(model.config, "text_config", model.config)._attn_implementation = attention
    return model


def _sums_per_forward(model) -> int:
    """The kernel's launches in one forward of ``model`` on one-document rows: each decoder-layer call sums twice off a
    block boundary and once on it, and a looped layer runs once per pass."""
    config = getattr(model.config, "text_config", model.config)
    calls = list(range(config.num_hidden_layers))
    if hasattr(config, "loop_num_passes"):
        looped = range(config.loop_layer_index_start, config.loop_layer_index_end)
        calls += [index for index in looped for _ in range(config.loop_num_passes - 1)]
    return sum(1 + bool(index % config.n_layers_per_attn_res_block) for index in calls)


def _step(model, batch: dict, knob: str) -> dict:
    model.zero_grad(set_to_none=True)
    with (
        mock.patch.dict(os.environ, {KNOB: knob}),
        mock.patch.object(kernels, "_upcast_add", wraps=kernels._upcast_add) as launches,
    ):
        out = model(**batch, use_cache=False)
        out.loss.backward()
    grads = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}
    return {"loss": out.loss.detach(), "logits": out.logits.detach(), "grads": grads, "launches": launches.call_count}


def _differences(run: dict, reference: dict) -> list[str]:
    found = [key for key in ("loss", "logits") if not torch.equal(run[key], reference[key])]
    if run["grads"].keys() != reference["grads"].keys():
        found.append("the parameters holding a gradient")
    return found + [f"gradient of {n}" for n, g in reference["grads"].items() if not torch.equal(run["grads"][n], g)]


def _batch(model, rows, *, layout: str = "plain") -> dict:
    """``rows`` of token ids with their labels; ``packed``: two documents in the one row a packed batch holds;
    ``padded``: every row but the first left-padded, its padding out of the loss."""
    vocab = getattr(model.config, "text_config", model.config).vocab_size
    input_ids = torch.randint(3, vocab, rows, generator=torch.Generator().manual_seed(rows[0] * 100 + rows[1]))
    batch = {"input_ids": input_ids, "labels": input_ids.clone()}
    if layout == "packed":
        cut = rows[1] // 3
        batch["position_ids"] = torch.cat([torch.arange(cut), torch.arange(rows[1] - cut)])[None]
    elif layout == "padded":
        mask = torch.ones_like(input_ids)
        for row in range(1, rows[0]):
            mask[row, : row * rows[1] // (2 * rows[0])] = 0
        batch["attention_mask"] = mask
        batch["labels"] = input_ids.masked_fill(mask == 0, -100)
    return {key: value.to(DEVICE) for key, value in batch.items()}


def test_the_tiny_models_keep_the_knob_off_bits(metrics: dict) -> None:
    """The tiny Inkling-2-Mini text and composite models in bf16, eager with and without reentrant checkpointing and
    ``inkling2_relative_flex`` with it, on rows of one document, left-padded rows, a packed row and batches of 3, 5 and
    7. On Hopper the kernel launches once per sum on a row of one document or a padded one: twice per layer call off a
    block boundary and once on it, for the first pass and again for the recompute under checkpointing (a count from
    the config, since the recompute calls the layers past their hooks); on a packed row no more than that, as a
    channel-major operand runs upstream's sum. On another GPU it launches nothing. The loss, logits and every gradient
    equal the knob-off step's wherever two knob-off steps repeat, which at least one scenario must. Inkling-2-Small
    launches nothing. The control, on Hopper: a sum rounded through bf16 moves Mini's logits."""
    register_inkling2_relative_flex()
    failures, repeats = [], []
    hopper = is_hopper_process()
    scenarios = [
        (MINI, False, "eager", False, (3, 37), "plain"),
        (MINI, False, "eager", True, (3, 37), "plain"),
        (MINI, False, "eager", True, (3, 37), "padded"),
        (MINI, False, "eager", True, (5, 7), "plain"),
        (MINI, False, "eager", True, (7, 2), "plain"),
        (MINI, False, "eager", True, (1, 129), "packed"),
        (MINI, False, INKLING2_RELATIVE_FLEX, True, (3, 37), "plain"),
        (MINI, False, INKLING2_RELATIVE_FLEX, True, (3, 37), "padded"),
        ("inkling2_loop", True, "eager", True, (3, 37), "padded"),
        (SMALL, False, "eager", True, (3, 37), "plain"),
    ]
    for name, composite, attention, reentrant, rows, layout in scenarios:
        label = f"{name} {attention} reentrant={reentrant} rows={rows} {layout}"
        model = _model(name, composite=composite, attention=attention)
        if reentrant:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
            model.train()
        batch = _batch(model, rows, layout=layout)
        off, off_again, on = (_step(model, batch, knob) for knob in ("0", "0", "1"))
        repeats.append(not _differences(off, off_again))
        expected = _sums_per_forward(model) * (2 if reentrant else 1) if name != SMALL and hopper else 0
        metrics[f"model.{label}"] = {"launches": on["launches"], "expected": expected, "repeats": repeats[-1]}
        counted = on["launches"] <= expected if layout == "packed" else on["launches"] == expected
        if off["launches"] or not counted:
            failures.append(f"{label}: {on['launches']} launches against {expected}, knob off {off['launches']}")
        if repeats[-1]:
            failures += [f"{label}: {item}" for item in _differences(on, off)]
    model = _model(MINI)
    batch = _batch(model, (3, 37))
    reference = _step(model, batch, "0")
    with mock.patch.object(kernels, "_upcast_add", lambda a, b, dtype: (a + b).to(dtype)):
        control = _step(model, batch, "1")
    assert torch.equal(control["logits"], reference["logits"]) is not hopper, "the sum-through-bf16 control"
    assert any(repeats), "no scenario's two knob-off steps repeated: every model comparison was skipped"
    _assert_none(failures)


def _kernel_checks(metrics: dict) -> dict:
    """The kernel-level checks by name: the kernel against torch's ops, whatever gate the model puts around it."""
    return {
        "no_compile_after_warm_up": lambda: test_no_compile_after_the_warm_up_for_any_element_count(metrics),
        "every_bf16_and_extremes": lambda: test_every_bf16_value_and_extreme_values_bit_for_bit(metrics),
        "shape_list": lambda: test_the_shape_list_bit_for_bit(metrics),
        "rounded_through_bf16_control": lambda: test_a_sum_rounded_through_bf16_fails_the_comparison(metrics),
        "no_grad_and_autocast": lambda: test_gradient_free_calls_and_autocast_keep_the_bits(metrics),
        "faster_than_upstream": lambda: test_the_kernel_takes_less_time_than_upstream(metrics),
    }


@gpu_test_main(exact_world_size=1, prefix="upcast_add", partial_state=False)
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
