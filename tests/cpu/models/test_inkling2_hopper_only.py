#!/usr/bin/env python
"""Inkling-2-Mini's kernels and CUDA graphs serve Hopper alone. On a CUDA device of another architecture every
load-time warm-up the family registers compiles nothing and says once on rank 0 that the GPU is not Hopper, and a
step whose activations report CUDA reaches no kernel, logs no warning and keeps the bits of the same step on plain CPU
tensors. The warm-ups come from the family's registration and the kernels from whatever the step reaches, so a kernel
added later is held to both without a list to extend; every Mini module that reads a switch must register a warm-up."""

import ast
import importlib
import inspect
import logging
import pkgutil
import re

import pytest
import torch

from halo.hardware import is_hopper_process
from halo.models import families, kernel_warmups
from halo.models.attention import inkling2_relative_flex as relative_flex
from halo.models.families import inkling2 as inkling2_family
from halo.models.families import inkling2_short_convolution as short_convolution
from tests.common.fake_cuda import CudaLike
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model
from tests.cpu.models.inkling2_excitation import excite_fused_paths

MINI = "inkling2_loop_text"
# What every warm-up's line names a GPU other than Hopper by.
OFF_HOPPER = "Hopper (SM90)"
HOPPER, BLACKWELL = (9, 0), (10, 0)
_SWITCH_NAME = re.compile(r"HALO_[A-Z0-9_]+")


@pytest.fixture
def registered(monkeypatch) -> list:
    """The warm-ups the family's patches register, the registry emptied first."""
    monkeypatch.setattr(kernel_warmups, "_warmups", [])
    inkling2_family.apply_inkling2_patches()
    relative_flex.register_inkling2_relative_flex()
    return list(kernel_warmups._warmups)


def _cuda_device(monkeypatch, capability: tuple[int, int]) -> None:
    """One CUDA device of ``capability`` that has not initialized: ``is_hopper_process``, the gate every module of the
    family reads, then answers from the capability."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: capability)


def _mini() -> torch.nn.Module:
    """The tiny bf16 Inkling-2-Mini, its convolutions, norm scales and residual queries frozen as under LoRA."""
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_FAMILIES[MINI])
    excite_fused_paths(model)
    for name, parameter in model.named_parameters():
        if name.endswith(("conv1d.weight", "norm.scale", ".query")):
            parameter.requires_grad_(False)
    return model.to(torch.bfloat16)


def _mini_modules() -> list:
    """Inkling-2-Mini's modules: ``inkling2_*`` under ``halo.models.families`` and the relative-flex attention."""
    names = [info.name for info in pkgutil.iter_modules(families.__path__) if info.name.startswith("inkling2_")]
    return [relative_flex] + [importlib.import_module(f"{families.__name__}.{name}") for name in names]


@pytest.mark.parametrize(("capability", "hopper"), [(HOPPER, True), (BLACKWELL, False)], ids=["sm90", "sm100"])
def test_the_device_fixture_flips_the_one_gate_every_module_reads(monkeypatch, capability, hopper):
    _cuda_device(monkeypatch, capability)
    assert is_hopper_process() is hopper


def test_off_hopper_every_registered_warm_up_compiles_nothing_and_says_why_once(monkeypatch, caplog, registered):
    """On a CUDA device that is not Hopper each warm-up the family registers returns without touching the device,
    which this host does not have (any compile, allocation or stream there raises), and logs one rank-0 INFO line
    that names a GPU other than Hopper. Red when a kernel or graph of Mini's warms off Hopper, or a warm-up stays
    silent about why it does not."""
    assert len({warmup.__module__ for warmup in registered}) >= 10, "premise: the family registers its warm-ups"
    _cuda_device(monkeypatch, BLACKWELL)
    model = _mini()
    model.config._attn_implementation = relative_flex.INKLING2_RELATIVE_FLEX
    silent = {}
    for warmup in registered:
        caplog.clear()
        with caplog.at_level(logging.INFO):
            warmup(model)
        lines = [r.getMessage() for r in caplog.records if r.name == warmup.__module__ and r.levelno == logging.INFO]
        if len(lines) != 1 or OFF_HOPPER not in lines[0]:
            silent[warmup.__qualname__] = lines
    assert not silent, silent


def _step(model: torch.nn.Module, embeds: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    model.zero_grad(set_to_none=True)
    logits = model(inputs_embeds=embeds, use_cache=False).logits
    logits.float().square().mean().backward()
    grads = {name: p.grad.as_subclass(torch.Tensor) for name, p in model.named_parameters() if p.grad is not None}
    return logits.detach().as_subclass(torch.Tensor), grads


@pytest.fixture
def mini_step(monkeypatch, registered):
    """The tiny Inkling-2-Mini on the eager attention, upstream's convolution taken for causal-conv1d's kernel, the
    attention residuals' queries reporting CUDA to the family's check as a frozen parameter on the GPU does (the matmul
    form reads its own plain view), and a step's input embeddings."""
    monkeypatch.setattr(short_convolution, "_upstream_runs_the_package", lambda module: True)
    queries = inkling2_family.attention_residual_queries
    monkeypatch.setattr(
        inkling2_family,
        "attention_residual_queries",
        lambda module, loop_layer_idx=None: queries(module, loop_layer_idx).as_subclass(CudaLike),
    )
    model = _mini()
    model.config._attn_implementation = "eager"
    input_ids = torch.randint(3, model.config.vocab_size, (2, 9), generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        embeds = model.get_input_embeddings()(input_ids)
    return model, embeds


def _forget_warned_reasons(monkeypatch) -> None:
    """Empty each Mini module's record of the reasons it warned once about (its module-level mutable sets), so a
    reason an earlier test in the process logged is logged again."""
    for module in _mini_modules():
        for name, value in list(vars(module).items()):
            if isinstance(value, set):
                monkeypatch.setattr(module, name, set())


def test_off_hopper_a_step_whose_activations_report_cuda_reaches_no_kernel(monkeypatch, caplog, mini_step):
    """A forward and backward whose activations and residual queries report CUDA, on a CUDA device that is not
    Hopper: each check that admits a call to one of Halo's kernels sees a CUDA call and refuses it off Hopper as an
    expected fallback, so no kernel launches (a launch on these CPU tensors raises), nothing logs a warning, and the
    logits and gradients are those of the same step on plain CPU tensors, which no check admits. Red when a kernel's
    check lets a CUDA call through off Hopper, or refuses it with a reason it logs."""
    model, embeds = mini_step
    want = _step(model, embeds)
    _cuda_device(monkeypatch, BLACKWELL)
    _forget_warned_reasons(monkeypatch)
    with caplog.at_level(logging.WARNING):
        logits, grads = _step(model, embeds.as_subclass(CudaLike))
    assert not [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]
    assert torch.equal(logits, want[0])
    assert grads.keys() == want[1].keys() and all(torch.equal(grads[name], want[1][name]) for name in grads)


def test_on_hopper_the_same_step_reaches_a_kernel(monkeypatch, mini_step):
    """The control: on a Hopper device the step's CUDA-reporting activations pass a kernel's check, and the kernel's
    launch on CPU tensors raises."""
    model, embeds = mini_step
    _cuda_device(monkeypatch, HOPPER)
    with pytest.raises((RuntimeError, ValueError)):
        _step(model, embeds.as_subclass(CudaLike))


def _reads_a_switch(module) -> bool:
    """Whether ``module``'s source holds a ``HALO_`` variable's whole name as a string, as a switch it reads does."""
    tree = ast.parse(inspect.getsource(module))
    return any(
        isinstance(node, ast.Constant) and isinstance(node.value, str) and _SWITCH_NAME.fullmatch(node.value)
        for node in ast.walk(tree)
    )


def test_every_mini_module_that_reads_a_switch_registers_a_warm_up(registered):
    """Each of Inkling-2-Mini's modules that reads a switch registers a warm-up, which the off-Hopper check above then
    holds. Red when a kernel module with a switch adds no warm-up: its gate would go unchecked off Hopper and its
    kernels compile mid-run."""
    switched = {module.__name__ for module in _mini_modules() if _reads_a_switch(module)}
    warmed = {warmup.__module__ for warmup in registered}
    assert switched, "premise: Mini's modules read switches"
    assert switched <= warmed, sorted(switched - warmed)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
