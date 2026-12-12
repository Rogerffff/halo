#!/usr/bin/env python
"""Inkling-2-Mini's head-vector norm patch on CPU: which calls take the kernels and which run upstream's forward
(silently when expected, once on rank 0 when not, alike in either grad mode), the knob, the marking of the value norms,
Inkling-2-Small's norms left on upstream's forward, the warm-up and its status line, a tiny model routed through the
op-by-op mirror against upstream, the mirror itself
against upstream's autograd, and the kernels' host side: the backward layouts they write, taken from upstream's ops
on meta tensors, against upstream's on CPU, and the operands they refuse. The kernels run in
``tests/gpu/kernels/test_head_vector_norm.py``."""

import logging

import pytest
import torch
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling
from transformers.models.inkling2.configuration_inkling2 import Inkling2TextConfig
from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig

from halo.kernels import head_vector_norm as kernels
from halo.models import kernel_warmups
from halo.models.families import inkling2_head_norm as family
from halo.models.families.inkling2 import UPSTREAM_HEAD_NORM_FORWARDS, apply_inkling2_patches
from tests.common.fake_cuda import CudaLike
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model
from tests.cpu.models import head_vector_norm_reference as reference
from tests.cpu.models.head_vector_norm_reference import (
    CLIP_EPS,
    GRADIENT_LAYOUTS,
    KERNEL_INPUT_FORMS,
    NORM_KINDS,
    UPSTREAM_INPUT_FORMS,
    ReductionRecorder,
    cotangent,
    head_major,
    head_vectors,
    layout_of,
    mirror_clip,
    mirror_clip_backward,
    mirror_head_vector_l2_clip,
    mirror_head_vector_rms_norm,
    mirror_rms,
    mirror_rms_backward,
    off_alignment,
    upstream_head_norm,
)
from tests.cpu.models.inkling2_excitation import TINY_INKLING2_CLIPPING, excite_fused_paths
from tests.cpu.models.softcapped_glu_reference import bits_equal

KNOB = "HALO_INKLING2_NORM_KERNELS"
# Off the releases' 22.6 and 8, so a kernel call carrying the config's threshold instead of the module's shows.
THRESHOLD, EPS = 3.5, 1e-5
HEADS, WIDTH = 3, 16
# Inkling-2-Mini's norms alone take the kernels; Inkling-2-Small's run upstream's forward, never patched.
FAMILIES = ((inkling2_loop_modeling, "Inkling2Loop", Inkling2LoopTextConfig),)
SMALL = (inkling2_modeling, "Inkling2", Inkling2TextConfig)
CLASS_NAMES = ("L2Clip", "ScaledL2Clip", "LogScaledL2Clip", "UnweightedRMSNorm")
CLASSES = [
    pytest.param(modeling, prefix, config_cls, name, id=f"{prefix}{name}")
    for modeling, prefix, config_cls in FAMILIES
    for name in CLASS_NAMES
]
CUDA0 = torch.device("cuda", 0)
# Positions past the tests' log-scaling floor, so the log scale differs from one.
N_FLOOR = TINY_INKLING2_CLIPPING["log_scaling_n_floor"]


@pytest.fixture(autouse=True)
def _patched(monkeypatch):
    monkeypatch.setattr(kernel_warmups, "_warmups", [])
    monkeypatch.setattr(family, "_warned_fallbacks", set())
    monkeypatch.setenv(KNOB, "1")
    # The kernels serve Hopper alone: the calls here report CUDA on a Hopper device unless a test says otherwise.
    monkeypatch.setattr(family, "is_hopper_process", lambda: True)
    apply_inkling2_patches()


@pytest.fixture
def kernel_calls(monkeypatch):
    """Both kernel entry points replaced by recorders returning one sentinel tensor, which the patched forward must
    hand back."""
    calls = []
    sentinel = torch.zeros(())

    def clip(x, threshold, scale=None, tau=None):
        calls.append(("clip", x, threshold, scale, tau))
        return sentinel

    def rms(x, eps):
        calls.append(("rms", x, eps, None, None))
        return sentinel

    monkeypatch.setattr(family, "head_vector_l2_clip", clip)
    monkeypatch.setattr(family, "head_vector_rms_norm", rms)
    return calls, sentinel


def _module(modeling, prefix, config_cls, name) -> torch.nn.Module:
    cls = getattr(modeling, f"{prefix}{name}")
    if name == "L2Clip":
        return cls(THRESHOLD)
    if name == "UnweightedRMSNorm":
        module = cls(EPS)
        setattr(module, family.HEAD_VECTOR_NORM_ATTR, True)
        return module
    if name == "ScaledL2Clip":
        module = cls(HEADS, WIDTH, THRESHOLD)
    else:
        module = cls(config_cls(log_scaling_n_floor=N_FLOOR), HEADS, WIDTH, THRESHOLD)
    with torch.no_grad():
        module.scale.copy_(1 + 0.3 * torch.randn(HEADS, WIDTH, generator=torch.Generator().manual_seed(3)))
    module.scale.requires_grad_(False)
    return module


def _input(*, dtype=torch.bfloat16, batch=2, length=5, width=WIDTH, cuda=True) -> torch.Tensor:
    x = head_vectors(batch, length, HEADS, width, seed=batch * length + width, dtype=dtype)
    return x.as_subclass(CudaLike) if cuda else x


def _positions(length=5) -> torch.Tensor:
    return torch.arange(length).unsqueeze(0) + 2


def _plain(t: torch.Tensor) -> torch.Tensor:
    return t.as_subclass(torch.Tensor)


def _takes_positions(module) -> bool:
    return type(module).__name__.endswith("ScaledL2Clip")


def _call(module, x, positions=None):
    if _takes_positions(module):
        return module(x, _positions(x.shape[1]) if positions is None else positions)
    return module(x)


def _upstream(module, x):
    forward = UPSTREAM_HEAD_NORM_FORWARDS[type(module).__name__]
    if _takes_positions(module):
        return forward(module, _plain(x), _positions(x.shape[1]))
    return forward(module, _plain(x))


def _assert_upstream_result(out, module, x) -> None:
    want = _upstream(module, x).detach()
    out = _plain(out).detach()
    assert out.shape == want.shape and out.dtype == want.dtype
    assert bits_equal(out, want).all(), "the fallback did not return upstream's result bit for bit"


def _warnings(caplog) -> list[str]:
    return [record.getMessage() for record in caplog.records if record.name == family.__name__]


def _status_lines(caplog) -> list[str]:
    return [
        record.getMessage()
        for record in caplog.records
        if record.name == family.__name__ and record.levelno == logging.INFO
    ]


def _log_scale_values(config, positions) -> torch.Tensor:
    """``tau`` written from the config's description, independent of the module's code."""
    ratio = (positions + 1).float() / config.log_scaling_n_floor
    return 1.0 + config.log_scaling_alpha * torch.log(ratio.clamp(min=1.0))


@pytest.mark.parametrize(("modeling", "prefix", "config_cls", "name"), CLASSES)
def test_a_cuda_bf16_call_runs_the_kernel_on_the_modules_operands(kernel_calls, modeling, prefix, config_cls, name):
    """Red without the patch (upstream never calls the kernels), or if a call carried another threshold, eps, scale
    or log scale than upstream would apply."""
    calls, sentinel = kernel_calls
    module = _module(modeling, prefix, config_cls, name)
    x = _input()
    assert _call(module, x) is sentinel
    assert len(calls) == 1
    kind, called_x, constant, scale, tau = calls[0]
    assert called_x is x
    if name == "UnweightedRMSNorm":
        assert (kind, constant, scale, tau) == ("rms", EPS, None, None)
        return
    assert kind == "clip" and constant == THRESHOLD
    if name == "L2Clip":
        assert scale is None and tau is None
        return
    assert scale.dtype == torch.float32 and scale.is_contiguous() and torch.equal(scale, module.scale.float())
    if name == "ScaledL2Clip":
        assert tau is None
        return
    want = _log_scale_values(module.log_scale, _positions())
    assert tau.shape == (1, 5) and bits_equal(_plain(tau), want).all()
    assert (tau > 1).any(), "the log scale is one everywhere: the test would not see it dropped"


EXPECTED_FALLBACKS = {
    "cpu": lambda: _input(cuda=False),
    "empty": lambda: _input(length=0),
    "fp32": lambda: _input(dtype=torch.float32),
    "fp16": lambda: _input(dtype=torch.float16),
    "3-d": lambda: _input()[0],
}
# Upstream's log scale raises on a 3-d input, so that pair has no result to compare.
EXPECTED_CASES = [
    pytest.param(build, modeling, prefix, config_cls, name, id=f"{prefix}{name}-{case}")
    for case, build in EXPECTED_FALLBACKS.items()
    for modeling, prefix, config_cls in FAMILIES
    for name in CLASS_NAMES
    if (case, name) != ("3-d", "LogScaledL2Clip")
]


@pytest.mark.parametrize(("build", "modeling", "prefix", "config_cls", "name"), EXPECTED_CASES)
def test_expected_fallbacks_run_upstream_silently(kernel_calls, caplog, build, modeling, prefix, config_cls, name):
    """Red if the predicate let one of these through (a kernel call) or logged it (a warning in every CPU run)."""
    calls, _ = kernel_calls
    module = _module(modeling, prefix, config_cls, name)
    x = build()
    with caplog.at_level(logging.WARNING, logger=family.__name__):
        out = _call(module, x)
    assert calls == []
    _assert_upstream_result(out, module, x)
    assert _warnings(caplog) == []


@pytest.mark.parametrize(
    ("modeling", "prefix", "config_cls", "name"),
    [(*family_case[:3], name) for family_case in FAMILIES for name in CLASS_NAMES],
)
def test_off_hopper_a_call_the_kernels_serve_runs_upstream_silently(
    kernel_calls, caplog, monkeypatch, modeling, prefix, config_cls, name
):
    """On a GPU other than Hopper a call the kernels take on Hopper runs upstream's forward and logs nothing. Red
    when the predicate lets it through off Hopper, where the kernels are unverified."""
    monkeypatch.setattr(family, "is_hopper_process", lambda: False)
    calls, _ = kernel_calls
    module = _module(modeling, prefix, config_cls, name)
    x = _input()
    with caplog.at_level(logging.WARNING, logger=family.__name__):
        out = _call(module, x)
    assert calls == []
    _assert_upstream_result(out, module, x)
    assert _warnings(caplog) == []


@pytest.mark.parametrize(("modeling", "prefix", "config_cls"), [f[:3] for f in FAMILIES])
def test_an_unmarked_rms_norm_runs_upstream_silently(kernel_calls, caplog, modeling, prefix, config_cls):
    """The block residuals' and message gates' norms are upstream's class too, at widths the warm-up never compiles.
    Red if the mark stopped gating the RMS norm."""
    calls, sentinel = kernel_calls
    module = _module(modeling, prefix, config_cls, "UnweightedRMSNorm")
    delattr(module, family.HEAD_VECTOR_NORM_ATTR)
    x = _input()
    with caplog.at_level(logging.WARNING, logger=family.__name__):
        out = module(x)
    assert calls == [] and _warnings(caplog) == []
    _assert_upstream_result(out, module, x)
    setattr(module, family.HEAD_VECTOR_NORM_ATTR, True)
    assert module(x) is sentinel


def _width_twelve(module):
    if hasattr(module, "scale"):
        del module.scale
        module.scale = torch.nn.Parameter(torch.ones(HEADS, 12), requires_grad=False)
    return _input(width=12)


def _trained_scale(module):
    module.scale.requires_grad_(True)
    return _input()


def _plain_tensor_scale(module):
    scale = module.scale.detach().clone()
    del module.scale
    module.scale = scale
    return _input()


def _tensor_threshold(module):
    clip = getattr(module, "l2_clip", module)
    clip.threshold = torch.tensor(THRESHOLD)
    return _input()


def _hooked_clip(module):
    module.l2_clip.register_forward_hook(lambda *_: None)
    return _input()


def _hooked_log_scale(module):
    module.log_scale.register_forward_pre_hook(lambda *_: None)
    return _input()


def _replaced_log_scale(module):
    module.log_scale.__class__ = type("SubclassedLogScale", (type(module.log_scale),), {})
    return _input()


def _tensor_eps(module):
    module.eps = torch.tensor(EPS)
    return _input()


ALL = set(CLASS_NAMES)
SCALED = {"ScaledL2Clip", "LogScaledL2Clip"}
CLIPS = {"L2Clip", "ScaledL2Clip", "LogScaledL2Clip"}
UNEXPECTED_FALLBACKS = (
    (_width_twelve, "head width 12", ALL),
    (_trained_scale, "trained scale", SCALED),
    (_plain_tensor_scale, "not a plain parameter", SCALED),
    (_tensor_threshold, "threshold that is not a Python number", CLIPS),
    (_hooked_clip, "hook on the L2 clip or log scale", {"LogScaledL2Clip"}),
    (_hooked_log_scale, "hook on the L2 clip or log scale", {"LogScaledL2Clip"}),
    (_replaced_log_scale, "not upstream's module", {"LogScaledL2Clip"}),
    (_tensor_eps, "eps that is not a Python number", {"UnweightedRMSNorm"}),
)
UNEXPECTED_CASES = [
    pytest.param(build, reason, modeling, prefix, config_cls, name, id=f"{prefix}{name}-{build.__name__[1:]}")
    for build, reason, names in UNEXPECTED_FALLBACKS
    for modeling, prefix, config_cls in FAMILIES
    for name in CLASS_NAMES
    if name in names
]


@pytest.mark.parametrize(("build", "reason", "modeling", "prefix", "config_cls", "name"), UNEXPECTED_CASES)
def test_unexpected_fallbacks_run_upstream_and_warn_once(
    kernel_calls, caplog, build, reason, modeling, prefix, config_cls, name
):
    """Red if the kernels took a call they would get wrong (a width they do not compile, a gradient they drop, a module
    or hook they skip), or if the reason went unlogged or logged per call."""
    calls, _ = kernel_calls
    module = _module(modeling, prefix, config_cls, name)
    x = build(module)
    with caplog.at_level(logging.WARNING, logger=family.__name__):
        out = _call(module, x)
        _call(module, x)
    assert calls == []
    _assert_upstream_result(out, module, x)
    warnings = _warnings(caplog)
    assert len(warnings) == 1 and reason in warnings[0], warnings


@pytest.mark.parametrize("form", list(UPSTREAM_INPUT_FORMS))
@pytest.mark.parametrize(("modeling", "prefix", "config_cls", "name"), CLASSES)
def test_an_input_off_the_kernels_layout_runs_upstream_and_warns_once(
    kernel_calls, caplog, modeling, prefix, config_cls, name, form
):
    """The kernels read a contiguous input at a 16-byte-aligned address; any other runs upstream's forward, a packed
    sliding layer's channel-major keys and values among them. Red if the kernels took one, or the reason went unlogged
    or logged per call."""
    calls, _ = kernel_calls
    module = _module(modeling, prefix, config_cls, name)
    x = UPSTREAM_INPUT_FORMS[form](_plain(_input()))[1].as_subclass(CudaLike)
    with caplog.at_level(logging.WARNING, logger=family.__name__):
        out = _call(module, x)
        _call(module, x)
    assert calls == []
    _assert_upstream_result(out, module, x)
    warnings = _warnings(caplog)
    assert len(warnings) == 1 and "not contiguous at a 16-byte-aligned address" in warnings[0], warnings


@pytest.mark.parametrize("form", list(KERNEL_INPUT_FORMS))
@pytest.mark.parametrize(("modeling", "prefix", "config_cls", "name"), CLASSES)
def test_the_kernels_layout_runs_on_the_kernels(kernel_calls, caplog, modeling, prefix, config_cls, name, form):
    """Control for the test above: a contiguous input at an aligned address, a view of merged heads or not, takes the
    kernels without a warning."""
    calls, sentinel = kernel_calls
    module = _module(modeling, prefix, config_cls, name)
    x = KERNEL_INPUT_FORMS[form](_plain(_input()))[1].as_subclass(CudaLike)
    with caplog.at_level(logging.WARNING, logger=family.__name__):
        assert _call(module, x) is sentinel
    assert len(calls) == 1 and calls[0][1] is x
    assert _warnings(caplog) == []


@pytest.mark.parametrize(("modeling", "prefix", "config_cls", "name"), CLASSES)
def test_the_knob_off_runs_upstream(kernel_calls, caplog, monkeypatch, modeling, prefix, config_cls, name):
    """Red if the knob stopped reaching the dispatch: this CUDA bf16 call takes the kernel with it on."""
    calls, _ = kernel_calls
    monkeypatch.setenv(KNOB, "0")
    module = _module(modeling, prefix, config_cls, name)
    x = _input()
    with caplog.at_level(logging.WARNING, logger=family.__name__):
        out = _call(module, x)
    assert not family.uses_head_norm_kernels()
    assert calls == []
    _assert_upstream_result(out, module, x)
    assert _warnings(caplog) == []


def _grad_dependent_reason(original):
    def reason(module, x, position_ids=None):
        return original(module, x, position_ids) or (None if torch.is_grad_enabled() else family._EXPECTED_FALLBACK)

    return reason


def test_the_dispatch_is_the_same_with_and_without_grad(kernel_calls, monkeypatch):
    """A reentrant checkpoint runs a layer's first pass under ``no_grad`` and its recompute with grad: both must take
    one path, or the recompute's activations differ from the ones the forward used. Red if the dispatch read grad
    mode, as the control's predicate does."""
    calls, _ = kernel_calls
    module = _module(inkling2_loop_modeling, "Inkling2Loop", Inkling2LoopTextConfig, "LogScaledL2Clip")

    def taken(build) -> list[bool]:
        verdicts = []
        for mode in (torch.no_grad, torch.enable_grad):
            before = len(calls)
            with mode():
                _call(module, build().detach().requires_grad_())
            verdicts.append(len(calls) > before)
        return verdicts

    assert taken(_input) == [True, True]
    assert taken(lambda: _input(cuda=False)) == [False, False]
    monkeypatch.setattr(family, "_unfusable_reason", _grad_dependent_reason(family._unfusable_reason))
    assert taken(_input) == [False, True]


def test_the_family_patches_wrap_minis_head_norm_classes_alone_and_register_the_warmup_once():
    """Red if one of Inkling-2-Mini's classes kept upstream's forward, one of Inkling-2-Small's took a wrapper, or the
    warm-up went unregistered or registered on a first call only."""
    apply_inkling2_patches()
    for modeling, prefix, _ in FAMILIES:
        for name in CLASS_NAMES:
            forward = getattr(modeling, f"{prefix}{name}").forward
            upstream = UPSTREAM_HEAD_NORM_FORWARDS[f"{prefix}{name}"]
            assert forward is not upstream and forward.__wrapped__ is upstream
    modeling, prefix, _ = SMALL
    for name in (*CLASS_NAMES, "LogScale"):
        forward = getattr(modeling, f"{prefix}{name}").forward
        assert not hasattr(forward, "__wrapped__") and forward.__module__ == modeling.__name__, name
    assert kernel_warmups._warmups.count(family.warm_head_norms) == 1


@pytest.mark.parametrize(
    ("name", "rms_norm_cls", "marks"),
    [
        ("inkling2_text", inkling2_modeling.Inkling2UnweightedRMSNorm, False),
        ("inkling2_loop_text", inkling2_loop_modeling.Inkling2LoopUnweightedRMSNorm, True),
    ],
)
def test_a_layer_forward_marks_each_of_minis_value_norms_and_no_other_rms_norm(name, rms_norm_cls, marks):
    """Only Inkling-2-Mini's value projections' RMS norms are head-vector norms; the block residuals' and message
    gates' are not, and Inkling-2-Small's layers mark none. Red if Mini's decoder layer stopped marking, marked a norm
    of another width, or Small's marked one."""
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_FAMILIES[name])
    rms_norms = {m for m in model.modules() if isinstance(m, rms_norm_cls)}
    value_norms = {layer.self_attn.v_proj.norm for layer in model.model.layers}
    assert value_norms < rms_norms
    assert not any(getattr(m, family.HEAD_VECTOR_NORM_ATTR, False) for m in rms_norms)
    model(input_ids=torch.randint(0, 100, (1, 6)))
    marked = {m for m in rms_norms if getattr(m, family.HEAD_VECTOR_NORM_ATTR, False)}
    assert marked == (value_norms if marks else set())


def _record_warmups(monkeypatch) -> list[tuple]:
    """A CUDA device the host lacks, with the kernel warm-up recording what it would compile."""
    calls = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(family, "warm_head_vector_norm_kernels", lambda *arguments: calls.append(arguments))
    return calls


def _clip_model(**overrides) -> torch.nn.Module:
    config = Inkling2LoopTextConfig(**{"head_dim": 64, "swa_head_dim": 32, "d_rel": 8, **overrides})
    model = torch.nn.ModuleList([inkling2_loop_modeling.Inkling2LoopScaledL2Clip(2, config.d_rel, 1.0)])
    model.config = config
    return model


def test_the_warmup_compiles_each_power_of_two_width_once_on_the_current_device(monkeypatch, caplog):
    """Red if a model holding the clips warmed nothing, warmed a width twice, skipped one of the config's three head
    widths, compiled one the kernels cannot take, or loaded without the rank-0 line naming the widths."""
    warmed = _record_warmups(monkeypatch)
    with caplog.at_level(logging.INFO, logger=family.__name__):
        family.warm_head_norms(_clip_model())
        family.warm_head_norms(_clip_model(head_dim=24, swa_head_dim=8))
    assert warmed == [(CUDA0, 8), (CUDA0, 32), (CUDA0, 64), (CUDA0, 8)]
    lines = _status_lines(caplog)
    assert len(lines) == 2 and "run on Halo's kernels" in lines[0] and "(widths 8, 32, 64)" in lines[0], lines
    assert "(widths 8)" in lines[1], lines


@pytest.mark.parametrize(
    "case", ["HALO_INKLING2_NORM_KERNELS=0", "no CUDA", "a GPU other than Hopper (SM90)", "no clip"]
)
def test_the_warmup_does_nothing_off_or_without_the_clips(monkeypatch, caplog, case):
    """Red if a switched-off kernel compiled, on a GPU other than Hopper among others, or the load said nothing about
    why it is off; a model without the clips is another family's, about which the line stays silent."""
    warmed = _record_warmups(monkeypatch)
    model = _clip_model()
    if case == "HALO_INKLING2_NORM_KERNELS=0":
        monkeypatch.setenv(KNOB, "0")
    elif case == "no CUDA":
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    elif case == "a GPU other than Hopper (SM90)":
        monkeypatch.setattr(family, "is_hopper_process", lambda: False)
    else:
        model = torch.nn.Linear(2, 2)
    with caplog.at_level(logging.INFO, logger=family.__name__):
        family.warm_head_norms(model)
    assert warmed == []
    lines = _status_lines(caplog)
    if case == "no clip":
        assert lines == []
    else:
        assert len(lines) == 1 and "upstream's forward" in lines[0] and case in lines[0], lines


def _route_to_mirror(monkeypatch, *, threshold_factor=1.0) -> list[tuple]:
    """CPU calls past the CUDA check and the layout check of the dispatch, the kernels replaced by the mirror (its
    threshold scaled by ``threshold_factor``, the injected error of the control). Records each call's kind and clipped
    share. torch's CPU convolution leaves the sliding layers' keys and values channel-major, which the mirror takes as
    upstream's ops do; on CUDA a row holding one document hands them over contiguous."""
    calls = []
    original = family._unfusable_reason

    def reason(module, x, position_ids=None):
        return original(module, x.as_subclass(CudaLike), position_ids)

    def clip(x, threshold, scale=None, tau=None):
        _, n = mirror_clip(x.detach(), threshold, scale, tau)
        calls.append(("clip", (n > threshold).float().mean().item()))
        return mirror_head_vector_l2_clip(x, threshold * threshold_factor, scale, tau)

    def rms(x, eps):
        calls.append(("rms", 0.0))
        return mirror_head_vector_rms_norm(x, eps)

    monkeypatch.setattr(family, "_unfusable_reason", reason)
    monkeypatch.setattr(family, "has_kernel_layout", lambda x: True)
    monkeypatch.setattr(family, "head_vector_l2_clip", clip)
    monkeypatch.setattr(family, "head_vector_rms_norm", rms)
    return calls


def _model_run(name: str, monkeypatch, knob: str):
    monkeypatch.setenv(KNOB, knob)
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_FAMILIES[name], overrides=TINY_INKLING2_CLIPPING).to(torch.bfloat16)
    excite_fused_paths(model)
    # Frozen as under adapters: the kernels take no trained scale.
    for param_name, param in model.named_parameters():
        if param_name.endswith("norm.scale"):
            param.requires_grad_(False)
    input_ids = torch.randint(0, model.config.vocab_size, (2, 11), generator=torch.Generator().manual_seed(1))
    logits = model(input_ids=input_ids).logits
    logits.float().square().mean().backward()
    return logits.detach(), {n: p.grad for n, p in model.named_parameters() if p.grad is not None}


def test_a_cpu_model_on_the_mirror_matches_upstream_bit_for_bit(monkeypatch):
    """Model level: every head-vector norm of Inkling-2-Mini routed through the dispatch to the mirror of the kernels
    gives upstream's logits and gradients bit for bit, four calls per layer call, some vectors clipped. Red if the
    wiring dropped a norm (fewer calls), took an operand from elsewhere, or the mirror's autograd departed from
    upstream's; the control mirror clips at a larger threshold and the logits move."""
    name = "inkling2_loop_text"
    off_logits, off_grads = _model_run(name, monkeypatch, "0")
    calls = _route_to_mirror(monkeypatch)
    on_logits, on_grads = _model_run(name, monkeypatch, "1")
    assert torch.equal(on_logits, off_logits)
    assert on_grads and on_grads.keys() == off_grads.keys()
    assert all(torch.equal(on_grads[n], off_grads[n]) for n in on_grads)
    kinds = [kind for kind, _ in calls]
    assert kinds.count("clip") == 3 * kinds.count("rms") and kinds.count("rms") >= 6
    clipped = [share for kind, share in calls if kind == "clip"]
    assert 0 < sum(clipped) / len(clipped) < 1, (
        "no vector clipped, or all did: the clip's two branches are not both run"
    )
    _route_to_mirror(monkeypatch, threshold_factor=1.5)
    control_logits, _ = _model_run(name, monkeypatch, "1")
    assert not torch.equal(control_logits, off_logits)


def test_smalls_head_norms_never_reach_the_kernels(monkeypatch):
    """Inkling-2-Small's head-vector norms run upstream's forward: routed as Mini's are above, every check passing and
    the kernels replaced by the control's mirror that clips at a larger threshold, a Small model makes no kernel call
    and gives the knob-off logits and gradients bit for bit. Red when the patches reach Small's classes: its calls
    would then land on the mirror and move the logits."""
    off_logits, off_grads = _model_run("inkling2_text", monkeypatch, "0")
    calls = _route_to_mirror(monkeypatch, threshold_factor=1.5)
    on_logits, on_grads = _model_run("inkling2_text", monkeypatch, "1")
    assert calls == []
    assert torch.equal(on_logits, off_logits)
    assert on_grads and on_grads.keys() == off_grads.keys()
    assert all(torch.equal(on_grads[n], off_grads[n]) for n in on_grads)


def _tau(positions, batch_rows=1):
    config = Inkling2LoopTextConfig(log_scaling_n_floor=N_FLOOR)
    return _log_scale_values(config, positions).expand(batch_rows, -1).contiguous(), config


def _vjp(forward, x, grad):
    x = x.detach().clone().requires_grad_()
    out = forward(x)
    out.backward(grad)
    return out.detach(), x.grad


SHAPES = [(2, 9, 3, 16), (1, 33, 4, 128), (3, 5, 2, 4), (2, 7, 3, 32)]


def _mirror_and_upstream(kind, x, grad, threshold):
    """The mirror's output, input gradient and saved statistic, and upstream's output and input gradient, for ``kind``
    on ``x`` under ``grad``, a scale near one and the log scale of positions starting at 3, one row per batch row."""
    batch, length, heads, width = x.shape
    scale = 1 + 0.3 * torch.randn(heads, width, generator=torch.Generator().manual_seed(5))
    positions = torch.arange(length).unsqueeze(0).expand(batch, -1) + 3
    tau, config = _tau(positions, batch)
    options = {
        "l2_clip": {},
        "scaled_l2_clip": {"scale": scale},
        "log_scaled_l2_clip": {"scale": scale, "position_ids": positions, "config": config},
        "rms_norm": {"eps": EPS},
    }[kind]
    want = _vjp(lambda t: upstream_head_norm(kind, t, threshold=threshold, **options), x, grad)
    if kind == "rms_norm":
        out, stat = mirror_rms(x, EPS)
        return (out, mirror_rms_backward(x, grad, stat)), want, stat
    clip_scale = None if kind == "l2_clip" else scale
    clip_tau = tau if kind == "log_scaled_l2_clip" else None
    out, stat = mirror_clip(x, threshold, clip_scale, clip_tau)
    return (out, mirror_clip_backward(x, grad, stat, threshold, clip_scale, clip_tau)), want, stat


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("layout", ["token-major", "head-major"])
@pytest.mark.parametrize("kind", NORM_KINDS)
@pytest.mark.parametrize("shape", SHAPES, ids=lambda s: "x".join(map(str, s)))
def test_the_mirror_matches_upstreams_autograd_bit_for_bit(shape, kind, layout, dtype):
    """The mirror the GPU test reads node by node is upstream's forward and backward, on clipped and unclipped vectors,
    a zero vector, subnormals and huge entries, for a gradient in either layout the model hands back. fp32 inputs
    leave the final rounding out, so each fp32 step shows."""
    x = head_vectors(*shape, seed=sum(shape), dtype=dtype)
    grad = cotangent(x.shape, seed=7, dtype=dtype)
    grad = head_major(grad) if layout == "head-major" else grad
    threshold = 0.8 * shape[-1] ** 0.5
    (out, dx), (want, want_dx), stat = _mirror_and_upstream(kind, x, grad, threshold)
    if kind != "rms_norm":
        assert 0 < (stat > threshold).float().mean() < 1
    assert bits_equal(out, want).all()
    assert bits_equal(dx, want_dx).all()


@pytest.mark.parametrize("threshold", [1e-7, 5e-7])
@pytest.mark.parametrize("kind", ["l2_clip", "scaled_l2_clip", "log_scaled_l2_clip"])
def test_the_mirror_matches_upstream_on_zero_norms_inside_the_clip(kind, threshold):
    """Below a threshold of 1e-6 every vector clips, a zero-norm one too (``threshold / 1e-6 < 1``), so its gradient
    runs through the norm's backward at a zero norm, which upstream's ``LinalgVectorNormBackward0`` zeroes: the
    mirror's ``where(n == 0, 0, u / n)`` must match it bit for bit and give no NaN. The zero norms: all-zero vectors,
    and fp32 subnormals whose squares underflow."""
    x = head_vectors(2, 9, 3, 16, seed=11, dtype=torch.float32)
    x[:, 1::3] = 0.0
    grad = cotangent(x.shape, seed=12, dtype=torch.float32)
    (out, dx), (want, want_dx), stat = _mirror_and_upstream(kind, x, grad, threshold)
    zero = (stat == 0).expand_as(dx)
    assert zero.any() and (x[zero] != 0).any(), "no zero-norm vector, or none with a nonzero entry"
    assert (threshold / (stat + CLIP_EPS) <= 1).all(), "a vector escaped the clip"
    assert bits_equal(out, want).all()
    assert bits_equal(dx, want_dx).all()
    assert not dx[zero].isnan().any()


def test_the_norm_backward_grouping_is_pinned():
    """Control for the mirror test: the other grouping of the vector norm's backward, ``u * (g / n)``, differs from
    upstream on fp32 inputs, so the test above tells the two apart."""
    x = head_vectors(1, 33, 4, 128, seed=1, dtype=torch.float32)
    grad = cotangent(x.shape, seed=7, dtype=torch.float32)
    _, want = _vjp(lambda t: upstream_head_norm("l2_clip", t, threshold=8.0), x, grad)
    n = mirror_clip(x, 8.0)[1]
    assert bits_equal(mirror_clip_backward(x, grad, n, 8.0), want).all()
    assert not bits_equal(mirror_clip_backward(x, grad, n, 8.0, norm_form="self_times_ratio"), want).all()


@pytest.mark.parametrize("kind", ["l2_clip", "rms_norm"])
def test_a_width_of_one_leaves_the_product_unsummed(monkeypatch, kind):
    """At a width of one autograd's ``sum_to`` sums nothing: a -0.0 product stays -0.0 where torch's sum over the one
    entry gives +0.0, and a clipped vector's gradient keeps the sign that follows. Red if the mirror (and the kernels'
    host, which the GPU test checks) summed a width of one; the control sums it and leaves upstream's bits."""
    x = head_vectors(2, 7, 3, 1, seed=3, dtype=torch.float32).abs() + 1
    grad = torch.full(x.shape, -0.0)
    (_, dx), (_, want_dx), _ = _mirror_and_upstream(kind, x, grad, 0.5)
    assert bits_equal(dx, want_dx).all()
    if kind == "l2_clip":
        monkeypatch.setattr(reference, "_sum_to_vector", lambda product: product.sum(-1, keepdim=True))
        (_, summed), _, _ = _mirror_and_upstream(kind, x, grad, 0.5)
        assert not bits_equal(summed, want_dx).all()


def _upstream_layouts(kind, form, layout):
    """Upstream on CPU for an input in ``form`` under a cotangent in ``layout``: the layouts of what its reductions
    take, of its output, of the norm input's gradient and of the observed tensor's."""
    x = head_vectors(2, 9, 3, 8, seed=5)
    grad = GRADIENT_LAYOUTS[layout](cotangent(x.shape, seed=6))
    positions = torch.arange(9).unsqueeze(0).expand(2, -1) + 3
    tau, config = _tau(positions, 2)
    scale = 1 + 0.3 * torch.randn(3, 8, generator=torch.Generator().manual_seed(5))
    options = {
        "l2_clip": {},
        "scaled_l2_clip": {"scale": scale},
        "log_scaled_l2_clip": {"scale": scale, "position_ids": positions, "config": config},
        "rms_norm": {"eps": EPS},
    }[kind]
    observed, norm_input = KERNEL_INPUT_FORMS[form](x.detach().clone().requires_grad_())
    seen = {}
    observed.register_hook(lambda g: seen.__setitem__("observed", g))
    norm_input.register_hook(lambda g: seen.__setitem__("input", g))
    with ReductionRecorder() as recorder:
        out = upstream_head_norm(kind, norm_input, threshold=2.0, **options)
        out.backward(grad)
    (_, reduced, *_), (_, product, *_) = recorder.records
    tau_layout = (tuple(tau.shape), tau.stride()) if kind == "log_scaled_l2_clip" else None
    layouts = {
        "reduced": reduced,
        "out": layout_of(out),
        "product": product,
        "input gradient": layout_of(seen["input"]),
        "observed gradient": layout_of(seen["observed"]),
    }
    return norm_input, grad, tau_layout, layouts


def _laid_out(shape, stride):
    return layout_of(torch.empty_strided(shape, stride, device="meta"))


@pytest.mark.parametrize("layout", list(GRADIENT_LAYOUTS))
@pytest.mark.parametrize("form", list(KERNEL_INPUT_FORMS))
@pytest.mark.parametrize("kind", NORM_KINDS)
def test_the_kernels_write_upstreams_layouts(kind, form, layout):
    """On the kernels' input layout upstream's forward reduces and returns contiguous tensors, as the kernels write;
    the backward's strides the kernels take from upstream's ops on meta tensors are the ones upstream's ops give on CPU
    (the GPU test checks them on CUDA): the product torch's sum takes and the input gradient, which on a view of merged
    heads views as merged heads, so the gradient of the view's source is upstream's. Red if a layout were guessed, a
    contiguous product or input gradient among them."""
    norm_input, grad, tau_layout, want = _upstream_layouts(kind, form, layout)
    merges = kernels._merges_heads(norm_input)
    assert merges == form.endswith("view")
    shape = tuple(norm_input.shape)
    contiguous = _laid_out(shape, torch.empty(shape, device="meta").stride())
    assert want["reduced"] == contiguous and want["out"] == contiguous
    has_scale = kind in ("scaled_l2_clip", "log_scaled_l2_clip")
    product, dx = kernels._backward_strides(shape, grad.stride(), has_scale, tau_layout, kind == "rms_norm", merges)
    assert _laid_out(shape, product) == want["product"]
    if not merges:
        assert _laid_out(shape, dx) == want["input gradient"]
        return
    written = torch.empty_strided(shape, dx, device="meta")
    assert kernels._views_as_merged_heads(written)
    assert layout_of(written.view(*shape[:2], -1)) == want["observed gradient"]


def test_the_kernels_take_scalars_rounded_as_torch_cuda_does():
    assert kernels._fp32(1e-6) == 9.999999974752427e-07
    assert kernels._fp32(22.627416997969522) == 22.627416610717773
    assert kernels._fp32(8) == 8.0


def _cuda_operands(**changes):
    x = _input()
    operands = {
        "x": x,
        "scale": torch.ones(HEADS, WIDTH),
        "tau": torch.ones(1, 5),
    }
    operands.update(changes)
    return operands


@pytest.mark.parametrize(
    ("changes", "match"),
    [
        ({"x": _input(cuda=False)}, "non-empty CUDA bf16"),
        ({"x": _input(dtype=torch.float32)}, "non-empty CUDA bf16"),
        ({"x": _input(length=0)}, "non-empty CUDA bf16"),
        ({"x": _input()[0]}, "non-empty CUDA bf16"),
        ({"x": _input(width=12)}, "power of two"),
        ({"x": head_major(_plain(_input())).as_subclass(CudaLike)}, "contiguous, 16-byte-aligned"),
        ({"x": off_alignment(_plain(_input())).as_subclass(CudaLike)}, "contiguous, 16-byte-aligned"),
        ({"scale": torch.ones(HEADS, WIDTH, dtype=torch.bfloat16)}, "fp32 \\[H, D\\] scale"),
        ({"scale": torch.ones(HEADS, WIDTH + 1)}, "fp32 \\[H, D\\] scale"),
        ({"scale": torch.ones(WIDTH, HEADS).T}, "fp32 \\[H, D\\] scale"),
        ({"tau": torch.ones(3, 5)}, "log scale"),
        ({"tau": torch.ones(1, 4)}, "log scale"),
        ({"tau": torch.ones(1, 10)[:, ::2]}, "log scale"),
    ],
    ids=[
        "cpu",
        "fp32",
        "empty",
        "3-d",
        "width 12",
        "head-major",
        "off alignment",
        "bf16 scale",
        "scale width",
        "transposed scale",
        "tau rows",
        "tau len",
        "strided tau",
    ],
)
def test_the_kernels_refuse_operands_they_cannot_take(changes, match):
    operands = _cuda_operands(**changes)
    with pytest.raises(ValueError, match=match):
        kernels.head_vector_l2_clip(operands["x"], THRESHOLD, operands["scale"], operands["tau"])


def test_the_kernels_refuse_a_trained_scale_under_grad():
    """The backward returns no gradient for the scale: silently dropping a full fine-tune's would train it at zero."""
    with pytest.raises(ValueError, match="no gradient for the scale"):
        kernels.head_vector_l2_clip(_input(), THRESHOLD, torch.ones(HEADS, WIDTH, requires_grad=True))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
