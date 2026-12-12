#!/usr/bin/env python
"""Inkling-2-Mini's softcapped SwiGLU patch on CPU: which calls take the kernel and which run upstream's forward
(silently when expected, once on rank 0 when not, alike under autocast and either grad mode), both knobs, the warm-up
and its status line, the EP layer latching the patched forward, Inkling-2-Small's activation left on upstream's
forward, and the references the GPU test reads. The kernel itself runs in
``tests/gpu/kernels/test_softcapped_glu.py``."""

import functools
import logging

import pytest
import torch
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling
from transformers.models.inkling2.configuration_inkling2 import Inkling2TextConfig
from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig

from halo.distributed.expert_parallel.moe_layer.layer import named_ep_layers
from halo.distributed.expert_parallel.parallelize import apply_ep_layers
from halo.kernels import fused_glu
from halo.kernels import softcapped_glu as kernels
from halo.kernels.rounded_arithmetic import fp32_scalar_and_reciprocal
from halo.models import kernel_warmups
from halo.models.families import inkling2_softcapped_glu as family
from halo.models.families.inkling2 import UPSTREAM_LOOP_SOFTCAPPED_SWIGLU_FORWARD, apply_inkling2_patches
from tests.common.fake_cuda import CudaLike
from tests.common.parallelism import single_process_ep_config
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model
from tests.cpu.models.inkling2_excitation import excite_fused_paths
from tests.cpu.models.softcapped_glu_reference import ClosedSoftcappedSwiGLU, bits_equal, realistic_inputs

KNOB = "HALO_SOFTCAPPED_GLU"
# Off the releases' 4 and 25, so a kernel call carrying the config's defaults instead of the module's bounds shows.
GATE_CAP, UP_CAP = 3.0, 7.5
# Inkling-2-Mini's activation alone takes the kernel; Inkling-2-Small's runs upstream's forward, never patched.
KERNEL_FAMILIES = (
    pytest.param(
        inkling2_loop_modeling.Inkling2LoopSoftcappedSwiGLU,
        Inkling2LoopTextConfig,
        UPSTREAM_LOOP_SOFTCAPPED_SWIGLU_FORWARD,
        id="mini",
    ),
)
CUDA0 = torch.device("cuda", 0)
# Off the config default and the tiny models' width, so a warm-up at another width shows.
WARM_WIDTH = 96


@pytest.fixture(autouse=True)
def _patched(monkeypatch):
    monkeypatch.setattr(kernel_warmups, "_warmups", [])
    monkeypatch.setattr(family, "_warned_fallbacks", set())
    monkeypatch.setattr(fused_glu, "_FUSED_GLU_ENABLED", True)
    monkeypatch.setenv(KNOB, "1")
    # The kernel serves Hopper alone: the calls here report CUDA on a Hopper device unless a test says otherwise.
    monkeypatch.setattr(family, "is_hopper_process", lambda: True)
    apply_inkling2_patches()


@pytest.fixture
def kernel_calls(monkeypatch):
    """The kernel replaced by a recorder returning one sentinel tensor, which the patched forward must hand back."""
    calls = []
    sentinel = torch.zeros(())

    def record(gate, up, gate_cap, up_cap):
        calls.append((gate, up, gate_cap, up_cap))
        return sentinel

    monkeypatch.setattr(family, "softcapped_glu", record)
    return calls, sentinel


def _record_warmups(monkeypatch) -> list[tuple]:
    """A CUDA device the host lacks, with the kernel warm-up recording what it would compile."""
    calls = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(family, "warm_softcapped_glu_kernels", lambda *arguments: calls.append(arguments))
    return calls


def _module(cls, config_cls) -> torch.nn.Module:
    return cls(config_cls(mlp_gate_softcap=GATE_CAP, mlp_up_softcap=UP_CAP))


def _activation_model(cls, config_cls) -> torch.nn.Module:
    """Two activations under a config, as a loaded model holds them."""
    config = config_cls(mlp_gate_softcap=GATE_CAP, mlp_up_softcap=UP_CAP, moe_intermediate_size=WARM_WIDTH)
    model = torch.nn.ModuleList([cls(config), cls(config)])
    model.config = config
    return model


def _operands(dtype=torch.bfloat16, rows=5, width=6, *, cuda=True) -> tuple[torch.Tensor, torch.Tensor]:
    """``gate, up`` as the EP layer hands them over: the halves of one ``[rows, 2 * width]`` block."""
    gate, up, _ = realistic_inputs(rows, width, dtype, seed=rows * width + 1)
    block = torch.cat([gate, up], dim=-1)
    return (block.as_subclass(CudaLike) if cuda else block).chunk(2, dim=-1)


def _plain(t: torch.Tensor) -> torch.Tensor:
    return t.as_subclass(torch.Tensor)


def _assert_upstream_result(out, module, upstream, gate, up) -> None:
    want = upstream(module, _plain(gate), _plain(up))
    assert out.shape == want.shape and out.dtype == want.dtype
    assert bits_equal(_plain(out), want).all(), "the fallback did not return upstream's result bit for bit"


def _warnings(caplog) -> list[str]:
    return [record.getMessage() for record in caplog.records if record.name == family.__name__]


def _status_lines(caplog) -> list[str]:
    return [
        record.getMessage()
        for record in caplog.records
        if record.name == family.__name__ and record.levelno == logging.INFO
    ]


@pytest.mark.parametrize(("cls", "config_cls", "upstream"), KERNEL_FAMILIES)
def test_a_cuda_bf16_call_runs_the_kernel_on_the_modules_bounds(kernel_calls, cls, config_cls, upstream):
    """Red without the patch: upstream's forward never calls the kernel."""
    calls, sentinel = kernel_calls
    module = _module(cls, config_cls)
    gate, up = _operands()
    assert module(gate, up) is sentinel
    assert len(calls) == 1
    called_gate, called_up, gate_cap, up_cap = calls[0]
    assert called_gate is gate and called_up is up
    assert (gate_cap, up_cap) == (GATE_CAP, UP_CAP)


EXPECTED_FALLBACKS = (
    pytest.param(lambda: _operands(cuda=False), id="cpu"),
    pytest.param(lambda: _operands(rows=0), id="empty"),
    pytest.param(lambda: _operands(torch.float32), id="fp32"),
    pytest.param(lambda: _operands(torch.float16), id="fp16"),
    pytest.param(lambda: (_operands()[0], _plain(_operands()[1])), id="up off cuda"),
)


@pytest.mark.parametrize("build", EXPECTED_FALLBACKS)
@pytest.mark.parametrize(("cls", "config_cls", "upstream"), KERNEL_FAMILIES)
def test_expected_fallbacks_run_upstream_silently(kernel_calls, caplog, build, cls, config_cls, upstream):
    """Red if the predicate let one of these through (a kernel call) or logged it (a warning in every CPU run)."""
    calls, _ = kernel_calls
    module = _module(cls, config_cls)
    gate, up = build()
    with caplog.at_level(logging.WARNING, logger=family.__name__):
        out = module(gate, up)
    assert calls == []
    _assert_upstream_result(out, module, upstream, gate, up)
    assert _warnings(caplog) == []


@pytest.mark.parametrize(("cls", "config_cls", "upstream"), KERNEL_FAMILIES)
def test_off_hopper_a_cuda_bf16_call_runs_upstream_silently(
    kernel_calls, caplog, monkeypatch, cls, config_cls, upstream
):
    """On a GPU other than Hopper the call the kernel takes on Hopper runs upstream's forward and logs nothing. Red
    when the predicate lets it through off Hopper, where the kernel is unverified."""
    monkeypatch.setattr(family, "is_hopper_process", lambda: False)
    calls, _ = kernel_calls
    module = _module(cls, config_cls)
    gate, up = _operands()
    with caplog.at_level(logging.WARNING, logger=family.__name__):
        out = module(gate, up)
    assert calls == []
    _assert_upstream_result(out, module, upstream, gate, up)
    assert _warnings(caplog) == []


def _broadcast_up(module):
    gate, up = _operands()
    return gate, up[:, :1]


def _fp16_up(module):
    return _operands()[0], _operands(torch.float16)[1]


def _hooked_softcap(module):
    module.up_softcap.register_forward_hook(lambda *_: None)
    return _operands()


def _replaced_softcap(module):
    module.gate_softcap = torch.nn.Tanh()
    return _operands()


def _tensor_bound(module):
    module.up_softcap.softcap = torch.tensor(UP_CAP)
    return _operands()


UNEXPECTED_FALLBACKS = (
    pytest.param(_broadcast_up, "which differ", id="broadcast up"),
    pytest.param(_fp16_up, "which differ", id="fp16 up"),
    pytest.param(_hooked_softcap, "hook on a softcap", id="hooked softcap"),
    pytest.param(_replaced_softcap, "not upstream's module", id="replaced softcap"),
    pytest.param(_tensor_bound, "not a Python number", id="tensor bound"),
)


@pytest.mark.parametrize(("build", "reason"), UNEXPECTED_FALLBACKS)
@pytest.mark.parametrize(("cls", "config_cls", "upstream"), KERNEL_FAMILIES)
def test_unexpected_fallbacks_run_upstream_and_warn_once(
    kernel_calls, caplog, build, reason, cls, config_cls, upstream
):
    """Red if the kernel took a call it would get wrong (it skips the softcap modules and their hooks, and takes
    Python bounds and operands of one shape and dtype), or if the reason went unlogged or logged per call."""
    calls, _ = kernel_calls
    module = _module(cls, config_cls)
    gate, up = build(module)
    with caplog.at_level(logging.WARNING, logger=family.__name__):
        out = module(gate, up)
        module(gate, up)
    assert calls == []
    _assert_upstream_result(out, module, upstream, gate, up)
    warnings = _warnings(caplog)
    assert len(warnings) == 1 and reason in warnings[0], warnings


@pytest.mark.parametrize("knob", ["HALO_SOFTCAPPED_GLU=0", "HALO_FUSED_GLU=0"])
@pytest.mark.parametrize(("cls", "config_cls", "upstream"), KERNEL_FAMILIES)
def test_either_knob_off_runs_upstream(kernel_calls, caplog, monkeypatch, knob, cls, config_cls, upstream):
    """Red if a knob stopped reaching the dispatch: this CUDA bf16 call takes the kernel with both on."""
    calls, _ = kernel_calls
    if knob == "HALO_FUSED_GLU=0":
        monkeypatch.setattr(fused_glu, "_FUSED_GLU_ENABLED", False)
    else:
        monkeypatch.setenv(KNOB, "0")
    module = _module(cls, config_cls)
    gate, up = _operands()
    with caplog.at_level(logging.WARNING, logger=family.__name__):
        out = module(gate, up)
    assert not family.uses_softcapped_glu_kernel()
    assert calls == []
    _assert_upstream_result(out, module, upstream, gate, up)
    assert _warnings(caplog) == []


def test_the_family_patches_register_the_warmup_once():
    """Red if ``apply_inkling2_patches`` stopped registering it, or registered it only on a first call."""
    apply_inkling2_patches()
    assert kernel_warmups._warmups.count(family.warm_softcapped_swiglu) == 1


@pytest.mark.parametrize(("cls", "config_cls", "upstream"), KERNEL_FAMILIES)
def test_the_warmup_compiles_once_on_the_current_device_at_the_config_width(
    monkeypatch, caplog, cls, config_cls, upstream
):
    """Red if a model holding the activation (twice here) warmed nothing, warmed per module, on another device or at
    another width than the config's, or loaded without the rank-0 line saying the kernel serves it."""
    warmed = _record_warmups(monkeypatch)
    with caplog.at_level(logging.INFO, logger=family.__name__):
        family.warm_softcapped_swiglu(_activation_model(cls, config_cls))
    assert warmed == [(CUDA0, torch.bfloat16, WARM_WIDTH)]
    lines = _status_lines(caplog)
    assert len(lines) == 1 and "runs on Halo's kernel" in lines[0] and str(WARM_WIDTH) in lines[0], lines


@pytest.mark.parametrize(
    "case",
    ["HALO_SOFTCAPPED_GLU=0", "HALO_FUSED_GLU=0", "no CUDA", "a GPU other than Hopper (SM90)", "no activation"],
)
def test_the_warmup_does_nothing_off_or_without_the_activation(monkeypatch, caplog, case):
    """Red if a switched-off kernel compiled, on a GPU other than Hopper among others, or the load said nothing about
    why it is off; a model without the activation is another family's, about which the line stays silent."""
    warmed = _record_warmups(monkeypatch)
    model = _activation_model(inkling2_loop_modeling.Inkling2LoopSoftcappedSwiGLU, Inkling2LoopTextConfig)
    if case == "HALO_SOFTCAPPED_GLU=0":
        monkeypatch.setenv(KNOB, "0")
    elif case == "HALO_FUSED_GLU=0":
        monkeypatch.setattr(fused_glu, "_FUSED_GLU_ENABLED", False)
    elif case == "no CUDA":
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    elif case == "a GPU other than Hopper (SM90)":
        monkeypatch.setattr(family, "is_hopper_process", lambda: False)
    else:
        model = torch.nn.Linear(2, 2)
    with caplog.at_level(logging.INFO, logger=family.__name__):
        family.warm_softcapped_swiglu(model)
    assert warmed == []
    lines = _status_lines(caplog)
    if case == "no activation":
        assert lines == []
    else:
        assert len(lines) == 1 and "upstream's forward" in lines[0] and case in lines[0], lines


@pytest.mark.parametrize(("cls", "config_cls", "upstream"), KERNEL_FAMILIES)
def test_the_predicate_takes_a_call_under_an_autocast_to_the_operand_dtype(
    kernel_calls, caplog, monkeypatch, cls, config_cls, upstream
):
    """The EP layer runs its expert FFN under an autocast to its output dtype, and upstream's forward ignores autocast,
    so the kernel takes that call. An autocast to another dtype runs upstream's forward and says so once. The control
    is the predicate that falls back whenever autocast is on: it leaves the kernel no call under the EP layer."""
    calls, sentinel = kernel_calls
    module = _module(cls, config_cls)
    gate, up = _operands()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        assert family.is_softcapped_glu_fusable(module, gate, up)
        assert module(gate, up) is sentinel
    assert len(calls) == 1
    with caplog.at_level(logging.WARNING, logger=family.__name__), torch.autocast("cpu", dtype=torch.float16):
        assert not family.is_softcapped_glu_fusable(module, gate, up)
        _assert_upstream_result(module(gate, up), module, upstream, gate, up)
    warnings = _warnings(caplog)
    assert len(calls) == 1 and len(warnings) == 1 and "autocast to torch.float16" in warnings[0], warnings
    monkeypatch.setattr(family, "_matches_autocast", lambda x: not torch.is_autocast_enabled(x.device.type))
    with torch.autocast("cpu", dtype=torch.bfloat16):
        assert not family.is_softcapped_glu_fusable(module, gate, up)


def _grad_dependent_reason(original):
    def reason(module, gate, up):
        return original(module, gate, up) or (None if torch.is_grad_enabled() else family._EXPECTED_FALLBACK)

    return reason


@pytest.mark.parametrize(("cls", "config_cls", "upstream"), KERNEL_FAMILIES)
def test_the_dispatch_is_the_same_with_and_without_grad(kernel_calls, monkeypatch, cls, config_cls, upstream):
    """A reentrant checkpoint runs a layer's first pass under ``no_grad`` and its recompute with grad: both must take
    one path, or the recompute's activations differ from the ones the forward used. Red if the dispatch read grad
    mode, as the control's predicate does."""
    calls, _ = kernel_calls
    module = _module(cls, config_cls)

    def taken(build) -> list[bool]:
        verdicts = []
        for mode in (torch.no_grad, torch.enable_grad):
            gate, up = build()
            before = len(calls)
            with mode():
                module(gate.detach().requires_grad_(), up.detach().requires_grad_())
            verdicts.append(len(calls) > before)
        return verdicts

    assert taken(_operands) == [True, True]
    assert taken(lambda: _operands(cuda=False)) == [False, False]
    monkeypatch.setattr(family, "_unfusable_reason", _grad_dependent_reason(family._unfusable_reason))
    assert taken(_operands) == [False, True]


def _ep_layers(name: str) -> tuple[torch.nn.Module, list]:
    """A tiny ``name`` model with its MoE blocks replaced by EP layers, built after the patches as a run builds
    them."""
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_FAMILIES[name])
    excite_fused_paths(model)
    apply_ep_layers(model, single_process_ep_config())
    return model, [layer for _, layer in named_ep_layers(model)]


def test_the_ep_layer_latches_the_patched_forward(kernel_calls, monkeypatch):
    """The patches apply before the model and its EP layers are built, so each of Inkling-2-Mini's layers latches the
    patched forward as its combine: on CPU it runs upstream bit for bit, on a CUDA bf16 call the kernel. Red if the
    latch kept upstream's forward (no kernel call, as the control's latch shows) or the patch moved the CPU result.
    The warm-up finds the activation inside the layers."""
    calls, sentinel = kernel_calls
    upstream = UPSTREAM_LOOP_SOFTCAPPED_SWIGLU_FORWARD
    model, layers = _ep_layers("inkling2_loop_text")
    assert layers and model.config.moe_intermediate_size != WARM_WIDTH
    for layer in layers:
        latched = layer._fused_glu_mul.__func__
        assert latched is type(layer.act_fn).forward and latched.__wrapped__ is upstream
        gate, up = _operands(cuda=False)
        assert bits_equal(layer._glu_combine(gate, up), upstream(layer.act_fn, gate, up)).all()
    assert calls == []
    assert layers[0]._glu_combine(*_operands()) is sentinel
    monkeypatch.setattr(layers[0], "_fused_glu_mul", functools.partial(upstream, layers[0].act_fn))
    assert layers[0]._glu_combine(*_operands()) is not sentinel and len(calls) == 1
    warmed = _record_warmups(monkeypatch)
    family.warm_softcapped_swiglu(model)
    assert warmed == [(CUDA0, torch.bfloat16, model.config.moe_intermediate_size)]


def test_smalls_activation_runs_upstream_on_a_call_minis_takes_to_the_kernel(kernel_calls, caplog, monkeypatch):
    """Inkling-2-Small's activation keeps upstream's forward: on a CUDA bf16 call that Mini's activation of the same
    bounds takes to the kernel, Small's consults neither the predicate nor the kernel and logs nothing. Red when the
    patches reach Small's class; Mini's call is the control."""
    calls, sentinel = kernel_calls
    checked = []
    predicate = family.is_softcapped_glu_fusable
    monkeypatch.setattr(family, "is_softcapped_glu_fusable", lambda *a: checked.append(a) or predicate(*a))
    small = _module(inkling2_modeling.Inkling2SoftcappedSwiGLU, Inkling2TextConfig)
    mini = _module(inkling2_loop_modeling.Inkling2LoopSoftcappedSwiGLU, Inkling2LoopTextConfig)
    gate, up = _operands()
    with caplog.at_level(logging.WARNING, logger=family.__name__):
        out = small(gate, up)
        assert len(calls) == len(checked) == 0
        assert mini(gate, up) is sentinel
        assert len(calls) == len(checked) == 1
    upstream = inkling2_modeling.Inkling2SoftcappedSwiGLU.forward
    assert not hasattr(upstream, "__wrapped__"), "Small's class carries a patched forward"
    _assert_upstream_result(out, small, upstream, gate, up)
    assert _warnings(caplog) == []


def test_smalls_ep_layers_latch_upstreams_forward_and_warm_nothing(kernel_calls, monkeypatch, caplog):
    """Each of Inkling-2-Small's EP layers latches upstream's forward, never the kernel's, and the warm-up compiles
    nothing and says nothing for the model. Red when the patches reach Small's class, whose latch would then send a
    CUDA bf16 combine to the kernel; Mini's layers above are the control."""
    calls, _ = kernel_calls
    model, layers = _ep_layers("inkling2_text")
    assert layers
    upstream = inkling2_modeling.Inkling2SoftcappedSwiGLU.forward
    assert not hasattr(upstream, "__wrapped__") and upstream.__module__ == inkling2_modeling.__name__
    for layer in layers:
        assert layer._fused_glu_mul.__func__ is upstream
        gate, up = _operands()
        assert bits_equal(_plain(layer._glu_combine(gate, up)), upstream(layer.act_fn, _plain(gate), _plain(up))).all()
    assert calls == []
    warmed = _record_warmups(monkeypatch)
    with caplog.at_level(logging.INFO, logger=family.__name__):
        family.warm_softcapped_swiglu(model)
    assert warmed == [] and _status_lines(caplog) == []


def _swapped_bounds(gate, up, gate_cap, up_cap):
    """A kernel stand-in with the two bounds exchanged, the injected error."""
    module = _module(inkling2_loop_modeling.Inkling2LoopSoftcappedSwiGLU, Inkling2LoopTextConfig)
    module.gate_softcap.softcap, module.up_softcap.softcap = up_cap, gate_cap
    return UPSTREAM_LOOP_SOFTCAPPED_SWIGLU_FORWARD(module, _plain(gate), _plain(up))


def test_a_cpu_model_matches_with_the_knob_on_and_off(monkeypatch):
    """Model level: on CPU the patched forward is upstream's, so logits and gradients agree bit for bit. Red if the
    predicate sent a CPU call to the kernel, which cannot launch there; the control routes every call to a stand-in
    with the bounds swapped and the logits move."""

    def run(knob: str):
        monkeypatch.setenv(KNOB, knob)
        torch.manual_seed(0)
        model = tiny_family_model(TINY_MOE_FAMILIES["inkling2_loop_text"])
        excite_fused_paths(model)
        input_ids = torch.randint(0, model.config.vocab_size, (2, 9), generator=torch.Generator().manual_seed(1))
        logits = model(input_ids=input_ids).logits
        logits.float().square().mean().backward()
        return logits.detach(), {n: p.grad for n, p in model.named_parameters() if p.grad is not None}

    (on_logits, on_grads), (off_logits, off_grads) = run("1"), run("0")
    assert torch.equal(on_logits, off_logits)
    assert on_grads and on_grads.keys() == off_grads.keys()
    assert all(torch.equal(on_grads[n], off_grads[n]) for n in on_grads)
    monkeypatch.setattr(family, "_unfusable_reason", lambda *_: None)
    monkeypatch.setattr(family, "softcapped_glu", _swapped_bounds)
    control_logits, _ = run("1")
    assert not torch.equal(control_logits, off_logits)


def test_the_kernel_refuses_operands_that_differ():
    gate, up = _operands(cuda=False)
    with pytest.raises(ValueError, match="one shape, dtype and device"):
        kernels.softcapped_glu(gate, up[:, :1], GATE_CAP, UP_CAP)
    with pytest.raises(ValueError, match="one shape, dtype and device"):
        kernels.softcapped_glu(gate, up.half(), GATE_CAP, UP_CAP)


def test_the_kernel_takes_its_bounds_rounded_as_torch_cuda_does():
    """A division by a Python scalar on CUDA multiplies by ``1.0f / (float)cap``, computed on the host."""
    assert fp32_scalar_and_reciprocal(25.0) == (25.0, 0.03999999910593033)
    assert fp32_scalar_and_reciprocal(4) == (4.0, 0.25)
    assert fp32_scalar_and_reciprocal(1e39) == (float("inf"), 0.0)
    assert fp32_scalar_and_reciprocal(0.0)[1] == float("inf")


@pytest.mark.parametrize(("rows", "width", "scale"), [(7, 5, 3.0), (3, 4, 30.0), (16, 3, 0.3)])
def test_the_fp64_closed_form_passes_gradcheck(rows, width, scale):
    """The oracle the GPU test measures errors against: its explicit backward, on two tensors and on the halves of one
    block."""
    generator = torch.Generator().manual_seed(rows * width)
    gate = (torch.randn(rows, width, generator=generator, dtype=torch.float64) * scale).requires_grad_()
    up = (torch.randn(rows, width, generator=generator, dtype=torch.float64) * scale * 6).requires_grad_()
    assert torch.autograd.gradcheck(lambda g, u: ClosedSoftcappedSwiGLU.apply(g, u, 4.0, 25.0), (gate, up))
    block = torch.cat([gate.detach(), up.detach()], dim=-1).requires_grad_()
    assert torch.autograd.gradcheck(lambda b: ClosedSoftcappedSwiGLU.apply(*b.chunk(2, dim=-1), 4.0, 25.0), (block,))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
