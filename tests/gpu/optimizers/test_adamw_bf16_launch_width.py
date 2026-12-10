#!/usr/bin/env python
"""AdamWBF16's multi-tensor launch writes, on this GPU, what one tensor per launch and the per-parameter reference
write, bit for bit: past one launch's cap, at odd sizes and counts, in both decay groups, under a deferred clip scale and
through a non-finite step the device flag skips. Also times one step of a LoRA r16 adapter set at both widths."""

import statistics
import time
from collections.abc import Iterator
from contextlib import contextmanager
from unittest import mock

import torch
import torch.nn as nn

from halo.optimizers import adamw_bf16
from halo.optimizers.adamw_bf16 import _MAX_TENSORS_PER_LAUNCH, AdamWBF16, _tensors_per_launch
from tests.common.adamw_bf16_reference import PerParameterAdamWBF16
from tests.common.harness import gpu_test_main, record_check

# One LoRA r16 layer's adapters at hidden 2304, A then B of five projections: element counts all multiples of 16, so
# every adapter shares one launch key.
_LORA_LAYER = (
    (16, 2304),
    (3072, 16),
    (16, 2304),
    (1024, 16),
    (16, 2304),
    (1024, 16),
    (16, 2304),
    (384, 16),
    (16, 3072),
    (2304, 16),
)
# 260 adapters: a full launch goes out mid-step and 4 follow it.
_COMPARED_LAYERS = 26
# (shape, grad dtype) beside the adapters: seven sizes off a multiple of 16 (one key), fp32 grads at two keys, and an
# empty parameter.
_OTHERS = (
    ((33, 65), torch.bfloat16),
    ((4099,), torch.bfloat16),
    ((1,), torch.bfloat16),
    ((3, 1031), torch.bfloat16),
    ((1023,), torch.bfloat16),
    ((17,), torch.bfloat16),
    ((2 * 16 * 1024 + 5,), torch.bfloat16),
    ((2048,), torch.float32),
    ((3, 1024), torch.float32),
    ((5,), torch.float32),
    ((0,), torch.bfloat16),
)
_STEPS = 6
_SCALED_STEPS = {2, 5}
# Its gradients hold a NaN and an inf, and the device flag skips it. From it on the fused sides step under the flag, as
# the step guard steps them, so both kernel variants run.
_NONFINITE_STEP = 3
# The first adapters hold no gradient on this step, leaving 255: one launch where the other steps take two.
_SPARSE_STEP = 4
_SPARSE_ADAPTERS = 5
# Inkling-2-Mini's LoRA row: 24 layers, 240 adapters.
_TIMED_LAYERS = 24
_TIMED_STEPS = 20
# Cycles the stream sleeps while the host enqueues a timed step, so the events time the GPU alone.
_SLEEP_CYCLES = 1 << 27


def _shapes(layers: int) -> list[tuple[tuple[int, ...], torch.dtype]]:
    return [(shape, torch.bfloat16) for shape in _LORA_LAYER * layers]


def _build(optimizer_cls, shapes: list[tuple[tuple[int, ...], torch.dtype]]):
    """bf16 params at ``shapes`` on the GPU, alternately in a decayed group and an undecayed one at its own lr and
    betas, so one launch holds tensors of both."""
    generator = torch.Generator().manual_seed(0)
    params = []
    for shape, grad_dtype in shapes:
        p = nn.Parameter((torch.randn(shape, generator=generator) * 0.02).to(device="cuda", dtype=torch.bfloat16))
        p.grad_dtype = grad_dtype
        params.append(p)
    groups = [
        {
            "params": params[parity::2],
            "param_names": [f"p{i}" for i in range(parity, len(params), 2)],
            **extra,
        }
        for parity, extra in ((0, {"weight_decay": 0.1}), (1, {"weight_decay": 0.0, "lr": 3e-3, "betas": (0.8, 0.99)}))
    ]
    return params, optimizer_cls(groups, lr=1e-2)


def _grads(params: list[nn.Parameter], step: int) -> list[torch.Tensor | None]:
    generator = torch.Generator(device="cuda").manual_seed(100 + step)
    grads: list[torch.Tensor | None] = [
        torch.randn(p.shape, generator=generator, device="cuda").to(p.grad_dtype) for p in params
    ]
    if step == _NONFINITE_STEP:
        grads[0].view(-1)[0] = float("nan")
        grads[-2].view(-1)[-1] = float("inf")
    if step == _SPARSE_STEP:
        grads[:_SPARSE_ADAPTERS] = [None] * _SPARSE_ADAPTERS
    return grads


def _step(optimizer: AdamWBF16, params: list[nn.Parameter], grads: list, step: int, *, flagged: bool) -> None:
    for p, grad in zip(params, grads, strict=True):
        p.grad = None if grad is None else grad.clone()
    if step in _SCALED_STEPS:
        optimizer.defer_grad_scale(torch.tensor(0.3, device="cuda"))
    skipped = step == _NONFINITE_STEP
    if flagged:
        optimizer.skip_next_step_if(torch.tensor(skipped, device="cuda"))
    optimizer.step()
    if flagged:
        optimizer.settle_step(skipped=skipped)


@contextmanager
def _launch_width(width: int) -> Iterator[list[tuple[int, int]]]:
    """Every launch in the body steps at most ``width`` tensors from a ``width``-row table, whatever this GPU's own
    width; yields each launch's tensor count and table size."""
    launches: list[tuple[int, int]] = []
    launch_fused = adamw_bf16._launch_fused

    def recorded(updates, *args):
        launches.append((len(updates), args[-1]))
        launch_fused(updates, *args)

    with (
        mock.patch.object(adamw_bf16, "_tensors_per_launch", lambda device: width),
        mock.patch.object(adamw_bf16, "_launch_fused", recorded),
    ):
        yield launches


def _bits(tensor: torch.Tensor) -> torch.Tensor:
    """A bf16 tensor's bits, signed zeros and NaN payloads included."""
    return tensor.detach().view(torch.int16)


def _differences(side: tuple, reference: tuple, label: str) -> list[str]:
    (params, optimizer), (reference_params, reference_optimizer) = side, reference
    found = []
    for i, (p, q) in enumerate(zip(params, reference_params, strict=True)):
        if not torch.equal(_bits(p), _bits(q)):
            found.append(f"{label}: param p{i} {tuple(p.shape)}")
        state, expected = optimizer.state[p], reference_optimizer.state[q]
        if state.get("step") != expected.get("step"):
            found.append(f"{label}: p{i} step {state.get('step')} != {expected.get('step')}")
        for key in ("exp_avg", "exp_avg_sq"):
            if key not in state and key not in expected:
                continue
            if key not in state or key not in expected or not torch.equal(_bits(state[key]), _bits(expected[key])):
                found.append(f"{label}: p{i} {key}")
    return found


def _check_widths_match_the_reference(metrics: dict) -> None:
    shapes = _shapes(_COMPARED_LAYERS) + list(_OTHERS)
    reference = _build(PerParameterAdamWBF16, shapes)
    sides = {"multi": (_build(AdamWBF16, shapes), _MAX_TENSORS_PER_LAUNCH), "single": (_build(AdamWBF16, shapes), 1)}
    initial = [p.detach().clone() for p in reference[0]]
    launches: dict[str, list[list[tuple[int, int]]]] = {name: [] for name in sides}
    found = []
    for step in range(1, _STEPS + 1):
        grads = _grads(reference[0], step)
        for name, ((params, optimizer), width) in sides.items():
            before = [_bits(p).clone() for p in params] if step == _NONFINITE_STEP else []
            with _launch_width(width) as recorded:
                _step(optimizer, params, grads, step, flagged=step >= _NONFINITE_STEP)
            launches[name].append(recorded)
            if step == _NONFINITE_STEP:
                found += [
                    f"{name}: p{i} moved on the skipped step"
                    for i, (p, old) in enumerate(zip(params, before, strict=True))
                    if not torch.equal(_bits(p), old)
                ]
        if step != _NONFINITE_STEP:
            _step(reference[1], reference[0], grads, step, flagged=False)
        for name, (side, _) in sides.items():
            found += _differences(side, reference, f"step {step} {name}")
        found += _differences(sides["multi"][0], sides["single"][0], f"step {step} multi vs single")
    assert not found, found[:20]

    adapters = len(_LORA_LAYER) * _COMPARED_LAYERS
    multi_counts = [sorted(n for n, _ in step_launches) for step_launches in launches["multi"]]
    metrics["multi_launch_counts_per_step"] = [len(counts) for counts in multi_counts]
    metrics["single_launch_counts_per_step"] = [len(step_launches) for step_launches in launches["single"]]
    assert {table for step_launches in launches["multi"] for _, table in step_launches} == {_MAX_TENSORS_PER_LAUNCH}
    assert {pair for step_launches in launches["single"] for pair in step_launches} == {(1, 1)}
    assert _MAX_TENSORS_PER_LAUNCH in multi_counts[0] and adapters - _MAX_TENSORS_PER_LAUNCH in multi_counts[0], (
        f"premise: the adapters did not take a full launch and a partial one: {multi_counts[0]}"
    )
    assert adapters - _SPARSE_ADAPTERS in multi_counts[_SPARSE_STEP - 1], (
        f"premise: the sparse step did not take its adapters in one launch: {multi_counts[_SPARSE_STEP - 1]}"
    )
    still = [
        i for i, (p, p0) in enumerate(zip(reference[0], initial, strict=True)) if p.numel() and torch.equal(p, p0)
    ]
    assert not still, f"premise: params {still} never moved, so their equality proves nothing"


def _timed_step_ms(width: int) -> dict[str, float]:
    """Medians over :data:`_TIMED_STEPS` steps of the row's adapters under an unset skip flag, as the row steps them:
    the host's enqueue, and the GPU's time behind a sleep that holds the stream while the host enqueues. Steps whose
    host finished after the sleep time the host too; ``host_ahead_share`` counts the others."""
    params, optimizer = _build(AdamWBF16, _shapes(_TIMED_LAYERS))
    for p in params:
        p.grad = torch.randn_like(p)
    unset = torch.tensor(False, device="cuda")
    host, gpu, ahead = [], [], 0
    with _launch_width(width):
        for i in range(-3, _TIMED_STEPS):
            torch.cuda.synchronize()
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            torch.cuda._sleep(_SLEEP_CYCLES)
            start.record()
            begin = time.perf_counter()
            optimizer.skip_next_step_if(unset)
            optimizer.step()
            enqueued = time.perf_counter()
            end.record()
            reached = start.query()
            end.synchronize()
            optimizer.settle_step(skipped=False)
            if i >= 0:
                host.append((enqueued - begin) * 1e3)
                gpu.append(start.elapsed_time(end))
                ahead += not reached
    return {
        "host_ms": statistics.median(host),
        "gpu_ms": statistics.median(gpu),
        "host_ahead_share": ahead / _TIMED_STEPS,
    }


def _time_both_widths(metrics: dict) -> None:
    metrics["default_tensors_per_launch"] = _tensors_per_launch(torch.device("cuda", torch.cuda.current_device()))
    for name, width in (("multi", _MAX_TENSORS_PER_LAUNCH), ("single", 1)):
        for key, value in _timed_step_ms(width).items():
            metrics[f"row_adapters_{name}_{key}"] = value


@gpu_test_main(exact_world_size=1, prefix="adamw_bf16_launch_width", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    metrics: dict = {}
    record_check(checks, "widths_match_the_reference", lambda: _check_widths_match_the_reference(metrics))
    record_check(checks, "row_adapters_timed", lambda: _time_both_widths(metrics))
    return {"checks": checks, "metrics": metrics}


if __name__ == "__main__":
    run()
