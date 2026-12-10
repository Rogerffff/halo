#!/usr/bin/env python
"""Inkling-2-Mini's output gate patch on CPU: which calls take the kernel and which run upstream's steps (silently when
expected, once on rank 0 when not, alike under autocast and either grad mode), the knob, the warm-up and its status
line, Inkling-2-Small's gate left on upstream's forward, the tiny model's bits with the kernel's contract standing in
for it, and the upstream forward the patch copies. The kernel itself runs in
``tests/gpu/kernels/test_sigmoid_gate.py``."""

import hashlib
import inspect
import logging
import textwrap

import pytest
import torch
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling
from transformers.models.inkling2.configuration_inkling2 import Inkling2TextConfig
from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig

from halo.kernels import sigmoid_gate as kernels
from halo.models import kernel_warmups
from halo.models.families import inkling2_output_gate as family
from halo.models.families.inkling2 import UPSTREAM_LOOP_GATED_OUTPUT_PROJECTION_FORWARD, apply_inkling2_patches
from tests.common.fake_cuda import CudaLike
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model
from tests.cpu.models.inkling2_excitation import excite_fused_paths
from tests.cpu.models.sigmoid_gate_reference import ClosedSigmoidGate, TorchSigmoidGate
from tests.cpu.models.softcapped_glu_reference import bits_equal, realistic_inputs

KNOB = "HALO_INKLING2_OUTPUT_GATE_KERNELS"
MINI = "inkling2_loop_text"
HEADS, HEAD_DIM, HIDDEN = 2, 4, 6
CUDA0 = torch.device("cuda", 0)
# sha256 of the dedented source of transformers 5.24.1's ``Inkling2LoopGatedOutputProjection.forward``, whose steps
# the patched forward runs in its order on a call the kernel does not take.
UPSTREAM_FORWARD_SHA256 = "973657b0de0f7d84c4916256cefb11402a76756269e4633824bfa4f41cd5f120"


@pytest.fixture(autouse=True)
def _patched(monkeypatch):
    monkeypatch.setattr(kernel_warmups, "_warmups", [])
    monkeypatch.setattr(family, "_warned_fallbacks", set())
    # The kernel serves Hopper alone; the host has no GPU, so each test says which it stands on.
    monkeypatch.setattr(family, "is_hopper_process", lambda: True)
    monkeypatch.setenv(KNOB, "1")
    apply_inkling2_patches()


@pytest.fixture
def kernel_calls(monkeypatch):
    """The kernel replaced by a recorder returning zeros of the attention output's shape and dtype."""
    calls = []

    def record(x, gate):
        calls.append((x, gate))
        return torch.zeros(x.shape, dtype=x.dtype)

    monkeypatch.setattr(family, "sigmoid_gate", record)
    return calls


def _config(cls=Inkling2LoopTextConfig, **overrides):
    return cls(
        hidden_size=HIDDEN, num_attention_heads=HEADS, head_dim=HEAD_DIM, swa_num_attention_heads=HEADS, **overrides
    )


def _module(cls=inkling2_loop_modeling.Inkling2LoopGatedOutputProjection, config_cls=Inkling2LoopTextConfig):
    torch.manual_seed(0)
    return cls(_config(config_cls), HEADS, HEAD_DIM).to(torch.bfloat16)


def _operands(dtype=torch.bfloat16, rows=5, *, cuda=True) -> tuple[torch.Tensor, torch.Tensor]:
    """``attn_output [1, rows, heads * head_dim]`` and the layer input ``hidden [1, rows, hidden]``."""
    attn_output, _, _ = realistic_inputs(rows, HEADS * HEAD_DIM, dtype, seed=rows)
    hidden, _, _ = realistic_inputs(rows, HIDDEN, dtype, seed=rows + 1, gate_scale=0.5)
    pair = (attn_output[None], hidden[None])
    return tuple(t.as_subclass(CudaLike) for t in pair) if cuda else pair


def _plain(t: torch.Tensor) -> torch.Tensor:
    return t.as_subclass(torch.Tensor)


def _upstream_result(module, attn_output, hidden) -> torch.Tensor:
    return UPSTREAM_LOOP_GATED_OUTPUT_PROJECTION_FORWARD(module, _plain(attn_output), _plain(hidden))


def _warnings(caplog) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.name == family.__name__ and r.levelno == logging.WARNING]


def _status_lines(caplog) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.name == family.__name__ and r.levelno == logging.INFO]


def test_a_cuda_bf16_call_runs_the_kernel_between_the_two_projections(kernel_calls):
    """The kernel takes the attention output as handed over and the gate projection's output, and the output
    projection takes the kernel's result. Red without the patch: upstream's forward never calls the kernel."""
    module = _module()
    attn_output, hidden = _operands()
    out = module(attn_output, hidden)
    assert len(kernel_calls) == 1
    called_x, called_gate = kernel_calls[0]
    assert called_x is attn_output
    assert torch.equal(_plain(called_gate), _plain(module.gate_proj(hidden)))
    assert torch.equal(_plain(out), module.linear(torch.zeros_like(_plain(attn_output))))


EXPECTED_FALLBACKS = (
    pytest.param(lambda: _operands(cuda=False), id="cpu"),
    pytest.param(lambda: _operands(rows=0), id="empty"),
    pytest.param(lambda: _operands(torch.float32), id="fp32"),
    pytest.param(lambda: _operands(torch.float16), id="fp16"),
    pytest.param(lambda: (_plain(_operands()[0]), _operands()[1]), id="attention output off cuda"),
)


@pytest.mark.parametrize("build", EXPECTED_FALLBACKS)
def test_expected_fallbacks_run_upstreams_steps_silently(kernel_calls, caplog, build):
    """Red if the predicate let one of these through (a kernel call) or logged it (a warning in every CPU run)."""
    module = _module()
    attn_output, hidden = build()
    module.to(hidden.dtype)
    with caplog.at_level(logging.WARNING, logger=family.__name__):
        out = module(attn_output, hidden)
    assert kernel_calls == []
    assert bits_equal(_plain(out), _upstream_result(module, attn_output, hidden)).all()
    assert _warnings(caplog) == []


def test_a_gpu_other_than_hopper_runs_upstreams_steps_silently(kernel_calls, caplog, monkeypatch):
    """The kernel is verified on Hopper alone: on any other GPU a call it would take runs upstream's steps, an
    expected fallback that logs nothing. Red if the gate were dropped; the Hopper call is the control."""
    module = _module()
    attn_output, hidden = _operands()
    monkeypatch.setattr(family, "is_hopper_process", lambda: False)
    with caplog.at_level(logging.WARNING, logger=family.__name__):
        out = module(attn_output, hidden)
    assert kernel_calls == [] and _warnings(caplog) == []
    assert bits_equal(_plain(out), _upstream_result(module, attn_output, hidden)).all()
    monkeypatch.setattr(family, "is_hopper_process", lambda: True)
    module(attn_output, hidden)
    assert len(kernel_calls) == 1


def _fp32_gate(module):
    module.gate_proj.float()
    attn_output, hidden = _operands()
    return attn_output, hidden.float()


def _broadcast_attention(module):
    attn_output, hidden = _operands()
    return attn_output[..., :1], hidden


UNEXPECTED_FALLBACKS = (
    pytest.param(_fp32_gate, "which differ", id="fp32 gate projection"),
    pytest.param(_broadcast_attention, "which differ", id="broadcast attention output"),
)


@pytest.mark.parametrize(("build", "reason"), UNEXPECTED_FALLBACKS)
def test_unexpected_fallbacks_run_upstreams_steps_and_warn_once(kernel_calls, caplog, build, reason):
    """Red if the kernel took a pair it would get wrong (it takes operands of one shape and dtype), or if the reason
    went unlogged or logged per call."""
    module = _module()
    attn_output, hidden = build(module)
    with caplog.at_level(logging.WARNING, logger=family.__name__):
        out = module(attn_output, hidden)
        module(attn_output, hidden)
    assert kernel_calls == []
    assert bits_equal(_plain(out), _upstream_result(module, attn_output, hidden)).all()
    warnings = _warnings(caplog)
    assert len(warnings) == 1 and reason in warnings[0], warnings


def test_the_knob_off_runs_upstreams_forward_once(kernel_calls, monkeypatch):
    """With the knob off the forward is upstream's own, which projects the gate once. Red if the knob stopped reaching
    the dispatch, or the patched forward projected the gate before handing the call to upstream."""
    monkeypatch.setenv(KNOB, "0")
    module = _module()
    projections = []
    module.gate_proj.register_forward_hook(lambda *_: projections.append(None))
    attn_output, hidden = _operands()
    out = module(attn_output, hidden)
    assert kernel_calls == [] and len(projections) == 1
    assert bits_equal(_plain(out), _upstream_result(module, attn_output, hidden)).all()


def test_the_family_patches_register_the_warmup_once():
    apply_inkling2_patches()
    assert kernel_warmups._warmups.count(family.warm_output_gates) == 1


def _record_warmups(monkeypatch) -> list[tuple]:
    """A CUDA device the host lacks, with the kernel warm-up recording what it would compile."""
    calls = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(family, "warm_sigmoid_gate_kernels", lambda *arguments: calls.append(arguments))
    return calls


def _gate_model() -> torch.nn.Module:
    """Two output gates under a config, as a loaded model holds them."""
    config = _config()
    model = torch.nn.ModuleList(
        [inkling2_loop_modeling.Inkling2LoopGatedOutputProjection(config, HEADS, HEAD_DIM)] * 2
    )
    model.config = config
    return model


def test_the_warmup_compiles_once_on_the_current_device(monkeypatch, caplog):
    """Red if a model holding the gates (twice here) warmed nothing, warmed per module or on another device, or loaded
    without the rank-0 line saying the kernel serves it."""
    warmed = _record_warmups(monkeypatch)
    with caplog.at_level(logging.INFO, logger=family.__name__):
        family.warm_output_gates(_gate_model())
    assert warmed == [(CUDA0, torch.bfloat16, HEADS * HEAD_DIM)]
    lines = _status_lines(caplog)
    assert len(lines) == 1 and "run on Halo's kernel" in lines[0], lines


@pytest.mark.parametrize("case", [f"{KNOB}=0", "no CUDA", "other than Hopper", "no gate", "Inkling-2-Small's gate"])
def test_the_warmup_does_nothing_off_or_without_minis_gate(monkeypatch, caplog, case):
    """Red if a switched-off kernel compiled, or the load said nothing about why it is off; a model without Mini's
    gates (another family's, or Inkling-2-Small's) compiles nothing and stays silent."""
    warmed = _record_warmups(monkeypatch)
    model = _gate_model()
    if case == f"{KNOB}=0":
        monkeypatch.setenv(KNOB, "0")
    elif case == "no CUDA":
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    elif case == "other than Hopper":
        monkeypatch.setattr(family, "is_hopper_process", lambda: False)
    elif case == "no gate":
        model = torch.nn.Linear(2, 2)
    else:
        model = torch.nn.ModuleList([_module(inkling2_modeling.Inkling2GatedOutputProjection, Inkling2TextConfig)])
        model.config = _config(Inkling2TextConfig)
    with caplog.at_level(logging.INFO, logger=family.__name__):
        family.warm_output_gates(model)
    assert warmed == []
    lines = _status_lines(caplog)
    if case in ("no gate", "Inkling-2-Small's gate"):
        assert lines == []
    else:
        assert len(lines) == 1 and "upstream's steps" in lines[0] and case in lines[0], lines


def _taken(module, kernel_calls, contexts) -> list[bool]:
    verdicts = []
    for context in contexts:
        attn_output, hidden = _operands()
        before = len(kernel_calls)
        with context():
            module(attn_output.detach().requires_grad_(), hidden.detach().requires_grad_())
        verdicts.append(len(kernel_calls) > before)
    return verdicts


def test_the_dispatch_is_the_same_with_and_without_grad(kernel_calls, monkeypatch):
    """A reentrant checkpoint runs a layer's first pass under ``no_grad`` and its recompute with grad: both must take
    one path. Red if the dispatch read grad mode, as the control's predicate does."""
    module = _module()
    modes = (torch.no_grad, torch.enable_grad)
    assert _taken(module, kernel_calls, modes) == [True, True]
    original = family._unfusable_reason
    monkeypatch.setattr(
        family,
        "_unfusable_reason",
        lambda *a: original(*a) or (None if torch.is_grad_enabled() else family._EXPECTED_FALLBACK),
    )
    assert _taken(module, kernel_calls, modes) == [False, True]


def test_autocast_leaves_the_dispatch_alone(kernel_calls, caplog):
    """The steps between the projections take no autocast op, so a bf16 autocast changes nothing and the call takes the
    kernel. An fp16 autocast casts the gate projection's output, and the pair that differs runs upstream's steps."""
    module = _module()
    attn_output, hidden = _operands()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        module(attn_output, hidden)
    assert len(kernel_calls) == 1
    with caplog.at_level(logging.WARNING, logger=family.__name__), torch.autocast("cpu", dtype=torch.float16):
        module(attn_output, hidden)
    assert len(kernel_calls) == 1
    assert len(_warnings(caplog)) == 1 and "which differ" in _warnings(caplog)[0]


def test_smalls_gate_runs_upstream_on_a_call_minis_takes_to_the_kernel(kernel_calls, caplog, monkeypatch):
    """Inkling-2-Small's output gate keeps upstream's forward: on a CUDA bf16 call that Mini's gate takes to the
    kernel, Small's consults neither the predicate nor the kernel and logs nothing. Red when the patch reaches Small's
    class; Mini's call is the control."""
    checked = []
    predicate = family.is_output_gate_fusable
    monkeypatch.setattr(family, "is_output_gate_fusable", lambda *a: checked.append(a) or predicate(*a))
    small = _module(inkling2_modeling.Inkling2GatedOutputProjection, Inkling2TextConfig)
    mini = _module()
    attn_output, hidden = _operands()
    with caplog.at_level(logging.WARNING, logger=family.__name__):
        out = small(attn_output, hidden)
        assert len(kernel_calls) == len(checked) == 0
        mini(attn_output, hidden)
        assert len(kernel_calls) == len(checked) == 1
    upstream = inkling2_modeling.Inkling2GatedOutputProjection.forward
    assert not hasattr(upstream, "__wrapped__"), "Small's class carries a patched forward"
    assert bits_equal(_plain(out), upstream(small, _plain(attn_output), _plain(hidden))).all()
    assert _warnings(caplog) == []


def _run(monkeypatch, knob: str, dtype: torch.dtype, *, checkpointing: bool = False):
    """Logits and every gradient of one forward and backward of the tiny Mini model at ``dtype``."""
    monkeypatch.setenv(KNOB, knob)
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_FAMILIES[MINI]).to(dtype)
    excite_fused_paths(model)
    if checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
        model.train()
    input_ids = torch.randint(0, model.config.vocab_size, (3, 11), generator=torch.Generator().manual_seed(1))
    logits = model(input_ids=input_ids).logits
    logits.float().square().mean().backward()
    return logits.detach(), {n: p.grad for n, p in model.named_parameters() if p.grad is not None}


def _assert_same_bits(run, reference) -> None:
    (logits, grads), (want_logits, want_grads) = run, reference
    assert torch.equal(logits, want_logits)
    assert grads and grads.keys() == want_grads.keys()
    differing = [n for n in grads if not torch.equal(grads[n], want_grads[n])]
    assert not differing, differing


def _off_by_one_rounding(ctx, grad_out):
    """The kernel's backward with the sigmoid's two factors taken in the other order, one rounding apart."""
    x, gate = ctx.saved_tensors
    s = torch.sigmoid(gate.float())
    grad = grad_out.float()
    return (grad * s).to(x.dtype), (((grad * x.float()) * s) * (1 - s)).to(gate.dtype)


@pytest.mark.parametrize("checkpointing", [False, True], ids=["plain", "reentrant checkpointing"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
def test_the_model_keeps_its_bits_with_the_kernels_contract_in_place(monkeypatch, dtype, checkpointing):
    """Every gate call admitted and the kernel replaced by its contract in torch ops (the two operands saved,
    autograd's nodes in its backward): the tiny model's logits and every gradient equal the knob-off model's bit for
    bit, so the one node in place of upstream's six changes no saved value, no gradient's sum and no order in which
    autograd adds one. The controls: a contract one rounding off in its backward, and the knob on with the CPU's
    fallback."""
    reference = _run(monkeypatch, "0", dtype, checkpointing=checkpointing)
    _assert_same_bits(_run(monkeypatch, "1", dtype, checkpointing=checkpointing), reference)
    calls = []
    monkeypatch.setattr(family, "_unfusable_reason", lambda *_: None)
    monkeypatch.setattr(family, "sigmoid_gate", lambda x, gate: calls.append(None) or TorchSigmoidGate.apply(x, gate))
    _assert_same_bits(_run(monkeypatch, "1", dtype, checkpointing=checkpointing), reference)
    assert calls, "no gate call reached the contract"
    monkeypatch.setattr(TorchSigmoidGate, "backward", staticmethod(_off_by_one_rounding))
    logits, grads = _run(monkeypatch, "1", dtype, checkpointing=checkpointing)
    assert torch.equal(logits, reference[0])
    assert any(not torch.equal(grads[n], reference[1][n]) for n in grads), "the control moved no gradient"


def test_the_kernel_refuses_operands_that_differ():
    attn_output, _ = _operands(cuda=False)
    with pytest.raises(ValueError, match="one shape, dtype and device"):
        kernels.sigmoid_gate(attn_output, attn_output[..., :1])
    with pytest.raises(ValueError, match="one shape, dtype and device"):
        kernels.sigmoid_gate(attn_output, attn_output.half())


def _fingerprint(source: str) -> str:
    return hashlib.sha256(textwrap.dedent(source).encode()).hexdigest()


def test_upstreams_forward_is_the_one_the_patch_copies():
    """The patched forward runs upstream's steps in its order on a call the kernel does not take, so a transformers
    release that changes upstream's forward must be read again before the patch runs on it. Red on any change to that
    forward's source; the control is the same source with one operation changed."""
    source = inspect.getsource(UPSTREAM_LOOP_GATED_OUTPUT_PROJECTION_FORWARD)
    assert _fingerprint(source) == UPSTREAM_FORWARD_SHA256, "re-derive build_output_gate_forward on this release"
    assert _fingerprint(source.replace("torch.sigmoid", "torch.tanh")) != UPSTREAM_FORWARD_SHA256


@pytest.mark.parametrize(("rows", "width", "scale"), [(7, 5, 3.0), (3, 4, 30.0), (16, 3, 0.3)])
def test_the_fp64_closed_form_passes_gradcheck(rows, width, scale):
    """The oracle the GPU test measures errors against."""
    generator = torch.Generator().manual_seed(rows * width)
    x = torch.randn(rows, width, generator=generator, dtype=torch.float64).requires_grad_()
    gate = (torch.randn(rows, width, generator=generator, dtype=torch.float64) * scale).requires_grad_()
    assert torch.autograd.gradcheck(ClosedSigmoidGate.apply, (x, gate))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
