#!/usr/bin/env python
"""Inkling-2-Small keeps the baseline's patches alone: each class it runs carries the baseline's forward or upstream's,
a forward and backward of the tiny model consults none of Halo's kernel checks and, with every check forced through,
reaches no kernel and keeps the knob-off bits, and the load-time warm-ups compile and log nothing for it. Each check
runs on the tiny Inkling-2-Mini too, the control that it sees the kernels where they run."""

import functools
import inspect
import logging
import sys
from types import SimpleNamespace

import pytest
import torch
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling

from halo.kernels import fused_glu
from halo.models import kernel_warmups
from halo.models.attention import inkling2_relative_flex as relative_flex
from halo.models.families import inkling2 as family
from halo.models.families import inkling2_block_residual as block_residual
from halo.models.families import inkling2_first_pass_graphs as first_pass_graphs
from halo.models.families import inkling2_head_norm as head_norm
from halo.models.families import inkling2_logit_softcap as logit_softcap
from halo.models.families import inkling2_message_gate as message_gate
from halo.models.families import inkling2_output_gate as output_gate
from halo.models.families import inkling2_recompute_graphs as recompute_graphs
from halo.models.families import inkling2_residual_add as residual_add
from halo.models.families import inkling2_short_convolution as short_convolution
from halo.models.families import inkling2_softcapped_glu as softcapped_glu
from halo.models.families.inkling2 import (
    UPSTREAM_GET_RELATIVE_DISTANCE,
    UPSTREAM_SHORT_CONVOLUTION_FORWARD,
    _block_attention_residual_forward,
    _decoder_layer_forward,
    _relative_position_bias_forward,
    _router_forward,
    apply_inkling2_patches,
)
from halo.models.families.inkling2_head_norm import build_value_norm_marking_forward
from halo.models.families.inkling2_short_convolution import (
    build_dynamic_short_convolution_forward,
    build_short_convolution_forward,
)
from halo.models.kernel_warmups import warm_registered_kernels
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model
from tests.cpu.models.inkling2_excitation import excite_fused_paths

SMALL, MINI = "inkling2_text", "inkling2_loop_text"
KNOBS = (
    "HALO_ATTENTION_RESIDUAL_KERNELS",
    "HALO_INKLING2_MESSAGE_GATE_KERNELS",
    "HALO_SOFTCAPPED_GLU",
    "HALO_SHORT_CONVOLUTION_KERNELS",
    "HALO_INKLING2_NORM_KERNELS",
    "HALO_INKLING2_OUTPUT_GATE_KERNELS",
    "HALO_INKLING2_LOGIT_SOFTCAP_KERNELS",
    "HALO_INKLING2_RESIDUAL_ADD_KERNELS",
)
# (module, name) of each check that admits a call to one of Halo's kernels, where the patched forwards look it up.
PREDICATES = (
    (family, "is_attention_residual_fusable"),
    (family, "is_message_gate_fusable"),
    (softcapped_glu, "is_softcapped_glu_fusable"),
    (short_convolution, "is_short_convolution_fusable"),
    (head_norm, "is_head_norm_fusable"),
    (output_gate, "is_output_gate_fusable"),
    (logit_softcap, "is_logit_softcap_fusable"),
    (residual_add, "is_residual_add_fusable"),
)
# (module, name, stand-in) of each kernel entry point a patched forward calls, the stand-in off the reference's values.
KERNEL_ENTRIES = (
    (
        family,
        "attend_with_kernel_backward",
        lambda module, blocks, partial, loop_layer_idx=None: (
            2 * block_residual.attention_residual_matmul_form(module, blocks, partial, loop_layer_idx)
        ),
    ),
    (family, "fused_message_gate_forward", lambda gate, hidden_states, message: 2 * hidden_states),
    (softcapped_glu, "softcapped_glu", lambda gate, up, gate_cap, up_cap: gate * up),
    (short_convolution, "causal_depthwise_conv", lambda x, weight, mask, divisor: 2 * x),
    (head_norm, "head_vector_l2_clip", lambda x, threshold, scale=None, tau=None: 2 * x),
    (head_norm, "head_vector_rms_norm", lambda x, eps: 2 * x),
    (output_gate, "sigmoid_gate", lambda x, gate: 2 * x),
    (logit_softcap, "logit_softcap", lambda logits, cap: 2 * logits.float()),
    (residual_add, "fp32_sum", lambda a, b: 2 * (a.float() + b.float())),
    (residual_add, "rounded_sum", lambda a, b: (2 * a + b.float()).to(b.dtype)),
)
# (module, name) of the call in each warm-up that works on the device: a kernel's compile or a stream's workspaces.
KERNEL_WARMERS = (
    (block_residual, "warm_block_attention_residual_kernels"),
    (block_residual, "warm_ordered_matmul"),
    (message_gate, "warm_tanh_gated_mix_kernels"),
    (softcapped_glu, "warm_softcapped_glu_kernels"),
    (short_convolution, "warm_causal_depthwise_conv_kernels"),
    (head_norm, "warm_head_vector_norm_kernels"),
    (output_gate, "warm_sigmoid_gate_kernels"),
    (logit_softcap, "warm_logit_softcap_kernels"),
    (residual_add, "warm_upcast_add_kernels"),
    (first_pass_graphs, "CudaGraphBackend"),
    (recompute_graphs, "_warm_device_thread"),
)
WARMUP_LOGGERS = {module.__name__ for module, _ in KERNEL_WARMERS}
# How many times each warmer runs for the tiny bf16 Mini on Hopper: the residuals once per partial block's dtype
# (bf16, and fp32 at the MLP input), sources read in place or stacked and a lone query's outer products formed in the
# kernels or not, and their small matmuls once per inner dimension (two to five); the convolutions once per (taps,
# channels) and the head norms once per head width, two of each in the tiny model; every other warmer once, the graph
# tiers' backend and device thread among them, which the second tier takes from the first.
MINI_WARMS = {
    "warm_block_attention_residual_kernels": 8,
    "warm_ordered_matmul": 4,
    "warm_tanh_gated_mix_kernels": 1,
    "warm_softcapped_glu_kernels": 1,
    "warm_causal_depthwise_conv_kernels": 2,
    "warm_head_vector_norm_kernels": 2,
    "warm_sigmoid_gate_kernels": 1,
    "warm_logit_softcap_kernels": 1,
    "warm_upcast_add_kernels": 1,
    "CudaGraphBackend": 1,
    "_warm_device_thread": 1,
}
# What each warmer's stand-in returns: as a backend, the capture stream the recompute's device warm-up reads.
STAND_IN_BACKEND = SimpleNamespace(stream=None)
# The classes past the family prefix whose forward the kernels serve on Mini and upstream's stays on Small.
KERNEL_CLASSES = (
    "SoftcappedSwiGLU",
    "L2Clip",
    "ScaledL2Clip",
    "LogScaledL2Clip",
    "UnweightedRMSNorm",
    "GatedOutputProjection",
)


@pytest.fixture(autouse=True)
def _patched(monkeypatch):
    monkeypatch.setattr(kernel_warmups, "_warmups", [])
    # Mini's copied head and layers run only on CUDA, so their dispatch here keeps the knob and drops the device.
    monkeypatch.setattr(logit_softcap, "uses_head_copy", lambda model: logit_softcap.uses_logit_softcap_kernel())
    monkeypatch.setattr(residual_add, "uses_layer_copy", lambda layer: residual_add.uses_residual_add_kernel())
    for knob in KNOBS:
        monkeypatch.setenv(knob, "1")
    apply_inkling2_patches()
    # Every module of the family's warm-ups serves Hopper alone and sees one, so Mini's control reaches the kernels on
    # a host without a GPU.
    for name in {warmup.__module__ for warmup in kernel_warmups._warmups}:
        if hasattr(sys.modules[name], "is_hopper_process"):
            monkeypatch.setattr(sys.modules[name], "is_hopper_process", lambda: True)


def _wrapped_codes(forward) -> list:
    """The code of ``forward`` and of each function its ``__wrapped__`` chain reaches."""
    codes = []
    while forward is not None:
        codes.append(forward.__code__)
        forward = getattr(forward, "__wrapped__", None)
    return codes


def _is_upstreams(forward, modeling) -> bool:
    return not hasattr(forward, "__wrapped__") and forward.__code__.co_filename == modeling.__file__


def _class(modeling, prefix: str, name: str) -> type:
    return getattr(modeling, f"{prefix}{name}")


def test_smalls_classes_carry_the_baseline_forwards_or_upstreams():
    """Each class Inkling-2-Small runs that the baseline patches carries the baseline's forward, its static
    convolution handing a row of one document to upstream's forward, and each class the kernels serve on Mini keeps
    upstream's. Red when one of Small's classes takes a kernel forward, as Mini's control rows show they would."""
    cls = functools.partial(_class, inkling2_modeling, "Inkling2")
    assert cls("TopKRouter").forward is _router_forward
    assert cls("BlockAttentionResidual").forward is _block_attention_residual_forward
    assert inkling2_modeling.get_relative_distance.__wrapped__ is UPSTREAM_GET_RELATIVE_DISTANCE
    assert cls("RelativePositionBias").forward.__code__ is _relative_position_bias_forward(None).__code__
    convolution = cls("ShortConvolution").forward.__wrapped__
    assert convolution.__code__ is build_short_convolution_forward(None).__wrapped__.__code__
    assert inspect.getclosurevars(convolution).nonlocals["single_document"] is UPSTREAM_SHORT_CONVOLUTION_FORWARD
    dynamic = cls("DynamicShortConvolution").forward.__wrapped__
    assert dynamic.__code__ is build_dynamic_short_convolution_forward(None).__wrapped__.__code__
    for name in KERNEL_CLASSES:
        assert _is_upstreams(cls(name).forward, inkling2_modeling), name
    mini = functools.partial(_class, inkling2_loop_modeling, "Inkling2Loop")
    for name in KERNEL_CLASSES:
        assert not _is_upstreams(mini(name).forward, inkling2_loop_modeling), name
    mini_convolution = mini("ShortConvolution").forward.__wrapped__
    assert (
        inspect.getclosurevars(mini_convolution).nonlocals["single_document"] is not UPSTREAM_SHORT_CONVOLUTION_FORWARD
    )


@pytest.mark.parametrize(("name", "marks"), [(SMALL, False), (MINI, True)])
def test_smalls_decoder_layers_run_the_baseline_forward_without_the_value_norm_mark(name, marks):
    """Each decoder layer's forward wraps the baseline's ``_decoder_layer_forward``; Inkling-2-Mini's alone adds the
    mark that sends its value norm to the kernels. Red when Small's layers take Mini's wrapper."""
    decoder = _decoder_layer_forward(None).__wrapped__.__code__
    mark = build_value_norm_marking_forward(None).__code__
    modeling, prefix = (inkling2_modeling, "Inkling2") if name == SMALL else (inkling2_loop_modeling, "Inkling2Loop")
    layers = ("SlidingDecoderLayer", "FullDecoderLayer")
    for layer in layers if name == SMALL else (*layers, "SlidingLoopDecoderLayer", "FullLoopDecoderLayer"):
        codes = _wrapped_codes(_class(modeling, prefix, layer).forward)
        assert decoder in codes and (mark in codes) is marks, layer


def _run(name: str) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Logits and every gradient of one forward and backward of the tiny ``name`` model, its degenerate starting
    values excited and its convolution and norm parameters frozen as under adapters."""
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_FAMILIES[name])
    excite_fused_paths(model)
    for param_name, param in model.named_parameters():
        if param_name.endswith(("conv1d.weight", "norm.scale", ".query")):
            param.requires_grad_(False)
    input_ids = torch.randint(0, model.config.vocab_size, (2, 9), generator=torch.Generator().manual_seed(1))
    logits = model(input_ids=input_ids).logits
    logits.float().square().mean().backward()
    return logits.detach(), {n: p.grad for n, p in model.named_parameters() if p.grad is not None}


def _knobs_off(monkeypatch, name: str) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    with monkeypatch.context() as patch:
        for knob in KNOBS:
            patch.setenv(knob, "0")
        return _run(name)


def _assert_same_bits(run, reference) -> None:
    (logits, grads), (want_logits, want_grads) = run, reference
    assert torch.equal(logits, want_logits)
    assert grads and grads.keys() == want_grads.keys()
    assert all(torch.equal(grads[n], want_grads[n]) for n in grads)


def test_a_small_forward_and_backward_consult_no_kernel_check(monkeypatch):
    """With every knob on, Inkling-2-Small's forward and backward ask none of the checks that admit a call to Halo's
    kernels and match the knob-off run bit for bit; Inkling-2-Mini's asks every one, the control. Red when a patch
    reaches one of Small's classes, which would then ask its check."""
    reference = _knobs_off(monkeypatch, SMALL)
    asked = {name: 0 for _, name in PREDICATES}
    for module, name in PREDICATES:
        check = getattr(module, name)

        def counted(*args, name=name, check=check, **kwargs):
            asked[name] += 1
            return check(*args, **kwargs)

        monkeypatch.setattr(module, name, counted)
    _assert_same_bits(_run(SMALL), reference)
    assert set(asked.values()) == {0}, asked
    _run(MINI)
    assert all(asked.values()), asked


def test_with_every_check_passing_small_reaches_no_kernel_and_keeps_its_bits(monkeypatch):
    """Every check forced to admit its call and every kernel entry point replaced by a stand-in off the reference's
    values: Inkling-2-Small's forward and backward call no stand-in and match the knob-off run bit for bit, while
    Inkling-2-Mini's calls each one and moves off its own knob-off run, the control. Red when any of Halo's kernels
    can run on Small."""
    small_reference, mini_reference = _knobs_off(monkeypatch, SMALL), _knobs_off(monkeypatch, MINI)
    reached = {name: 0 for _, name, _ in KERNEL_ENTRIES}
    for module, name in PREDICATES:
        monkeypatch.setattr(module, name, lambda *args, **kwargs: True)
    for module, name, stand_in in KERNEL_ENTRIES:

        def counted(*args, name=name, stand_in=stand_in, **kwargs):
            reached[name] += 1
            return stand_in(*args, **kwargs)

        monkeypatch.setattr(module, name, counted)
    _assert_same_bits(_run(SMALL), small_reference)
    assert set(reached.values()) == {0}, reached
    mini_logits, _ = _run(MINI)
    assert all(reached.values()), reached
    assert not torch.equal(mini_logits, mini_reference[0])


def test_every_warmups_status_line_survives_a_warning_root():
    """Each warm-up the family registers logs the record of whether a run takes its kernel, so its module's logger
    holds INFO of its own: a root left at WARNING prints it."""
    modules = {warmup.__module__ for warmup in kernel_warmups._warmups}
    expected = WARMUP_LOGGERS | {relative_flex.__name__}
    assert modules >= expected, sorted(expected - modules)
    unpinned = sorted(name for name in modules if logging.getLogger(name).level != logging.INFO)
    assert not unpinned, f"loggers without their INFO pin: {unpinned}"


@pytest.mark.parametrize(("name", "warms"), [(SMALL, False), (MINI, True)])
def test_the_warmups_compile_and_say_nothing_for_a_small_model(monkeypatch, caplog, name, warms):
    """Every registered warm-up, on a Hopper device the host lacks and with upstream's convolution on causal-conv1d:
    Inkling-2-Small's model compiles no kernel, makes no workspace and logs no status line; Inkling-2-Mini's, in bf16,
    runs each warmer as often as ``MINI_WARMS`` says, one graph-tier backend and one device warm-up among them, and
    logs one line per warm-up's module, the control. Red when a warm-up reads Small's modules, or Mini's misses or
    repeats one."""
    compiled = {warmer: 0 for _, warmer in KERNEL_WARMERS}
    monkeypatch.setattr(fused_glu, "_FUSED_GLU_ENABLED", True)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(short_convolution, "_upstream_runs_the_package", lambda module: True)

    def counted(*_, warmer: str):
        compiled[warmer] += 1
        return STAND_IN_BACKEND

    for module, warmer in KERNEL_WARMERS:
        monkeypatch.setattr(module, warmer, functools.partial(counted, warmer=warmer))
    torch.manual_seed(0)
    # bf16, the run dtype every kernel takes, the head's softcap among them.
    model = tiny_family_model(TINY_MOE_FAMILIES[name]).to(torch.bfloat16)
    with caplog.at_level(logging.INFO):
        warm_registered_kernels(model)
    lines = [record.getMessage() for record in caplog.records if record.name in WARMUP_LOGGERS]
    if warms:
        assert compiled == MINI_WARMS and len(lines) == len(WARMUP_LOGGERS), (compiled, lines)
    else:
        assert set(compiled.values()) == {0} and lines == [], (compiled, lines)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
