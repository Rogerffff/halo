#!/usr/bin/env python
"""Inkling-2-Mini's head patch on CPU: which calls take the logit softcap kernel and which run upstream's two steps
(silently when expected, once on rank 0 when not, alike under autocast and either grad mode), the knob, the warm-up and
its status line, Inkling-2-Small's heads left on upstream's forward, the tiny models' bits with the kernel's contract
standing in for it under a loss that overwrites the logits in place, and the upstream forwards the patch copies. The
kernel itself runs in ``tests/gpu/kernels/test_logit_softcap.py``."""

import hashlib
import inspect
import logging
import textwrap
from types import SimpleNamespace

import pytest
import torch
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling

from halo.models import kernel_warmups
from halo.models.families import inkling2_logit_softcap as family
from halo.models.families.inkling2 import UPSTREAM_LOOP_HEAD_FORWARDS, apply_inkling2_patches
from tests.common.fake_cuda import CudaLike
from tests.common.tiny_models import TINY_MOE_FAMILIES, TINY_MOE_VLM_FAMILIES, tiny_family_model
from tests.cpu.models.copied_forwards import decorators, function_node, signature, statements, unparsed
from tests.cpu.models.inkling2_excitation import excite_fused_paths
from tests.cpu.models.logit_softcap_reference import (
    ClosedLogitSoftcap,
    InPlaceGradientLoss,
    TorchLogitSoftcap,
    upstream_steps,
)
from tests.cpu.models.softcapped_glu_reference import bits_equal

KNOB = "HALO_INKLING2_LOGIT_SOFTCAP_KERNELS"
MINI = "inkling2_loop_text"
CAP = 7.5
HIDDEN, VOCAB = 6, 11
CUDA0 = torch.device("cuda", 0)
# sha256 of the dedented source of transformers 5.24.1's forwards the patch copies, by class.
UPSTREAM_FORWARD_SHA256 = {
    "Inkling2LoopForCausalLM": "08d733945440d6b06c591f07336e2b71cbad81e5353e70f727bd4e90d3ea223c",
    "Inkling2LoopForConditionalGeneration": "b69d7bc6b313720c656c70d249080f8b0aaa5d922df9bd2e21e9298d2e2fa0db",
}


# The dispatch as the module defines it, before the fixture stands the CPU models on a Hopper GPU.
USES_HEAD_COPY = family.uses_head_copy


@pytest.fixture(autouse=True)
def _patched(monkeypatch):
    monkeypatch.setattr(kernel_warmups, "_warmups", [])
    monkeypatch.setattr(family, "_warned_fallbacks", set())
    # The kernel serves a head on a Hopper GPU alone; the host has none, so the tests stand the models on one: the
    # dispatch keeps the knob and drops the device, and the warm-up sees Hopper.
    monkeypatch.setattr(family, "uses_head_copy", lambda model: family.uses_logit_softcap_kernel())
    monkeypatch.setattr(family, "is_hopper_process", lambda: True)
    monkeypatch.setenv(KNOB, "1")
    apply_inkling2_patches()


@pytest.fixture
def kernel_calls(monkeypatch):
    """The kernel replaced by a recorder returning zeros of the logits' shape in fp32."""
    calls = []

    def record(logits, cap):
        calls.append((logits, cap))
        return torch.zeros(logits.shape)

    monkeypatch.setattr(family, "logit_softcap", record)
    return calls


class _Head(torch.nn.Module):
    """A head as the causal-LM classes hold it: ``lm_head`` and upstream's ``logit_softcap``."""

    def __init__(self, softcap_cls=inkling2_loop_modeling.Inkling2LoopSoftcap, dtype=torch.bfloat16):
        super().__init__()
        torch.manual_seed(0)
        self.lm_head = torch.nn.Linear(HIDDEN, VOCAB, bias=False).to(dtype)
        self.logit_softcap = softcap_cls(CAP)


def _hidden(dtype=torch.bfloat16, rows=5, *, cuda=True) -> torch.Tensor:
    hidden = (torch.randn(1, rows, HIDDEN, generator=torch.Generator().manual_seed(rows)) * 3).to(dtype)
    return hidden.as_subclass(CudaLike) if cuda else hidden


def _plain(t: torch.Tensor) -> torch.Tensor:
    return t.as_subclass(torch.Tensor)


def _upstream_result(head, hidden) -> torch.Tensor:
    return head.logit_softcap(head.lm_head(_plain(hidden)).float())


def _warnings(caplog) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.name == family.__name__ and r.levelno == logging.WARNING]


def _status_lines(caplog) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.name == family.__name__ and r.levelno == logging.INFO]


def test_a_cuda_bf16_head_runs_the_kernel_on_the_projections_output(kernel_calls):
    """The kernel takes the head projection's bf16 output and the module's bound, and its result is the logits. Red if
    the upcast ran first (the kernel would see fp32) or another bound reached it."""
    head = _Head()
    hidden = _hidden()
    logits = family.softcapped_logits(head, hidden)
    assert len(kernel_calls) == 1
    called_logits, cap = kernel_calls[0]
    assert called_logits.dtype == torch.bfloat16 and cap == CAP
    assert torch.equal(_plain(called_logits), head.lm_head(_plain(hidden)))
    assert torch.equal(_plain(logits), torch.zeros(1, 5, VOCAB))


EXPECTED_FALLBACKS = (
    pytest.param(lambda: (_Head(), _hidden(cuda=False)), id="cpu"),
    pytest.param(lambda: (_Head(), _hidden(rows=0)), id="empty"),
    pytest.param(lambda: (_Head(dtype=torch.float32), _hidden(torch.float32)), id="fp32"),
    pytest.param(lambda: (_Head(dtype=torch.float16), _hidden(torch.float16)), id="fp16"),
)


@pytest.mark.parametrize("build", EXPECTED_FALLBACKS)
def test_expected_fallbacks_run_upstreams_steps_silently(kernel_calls, caplog, build):
    """Red if the predicate let one of these through (a kernel call) or logged it (a warning in every CPU run)."""
    head, hidden = build()
    with caplog.at_level(logging.WARNING, logger=family.__name__):
        logits = family.softcapped_logits(head, hidden)
    assert kernel_calls == []
    assert bits_equal(_plain(logits), _upstream_result(head, hidden)).all()
    assert _warnings(caplog) == []


def _hooked(head):
    head.logit_softcap.register_forward_hook(lambda *_: None)


def _replaced(head):
    head.logit_softcap = inkling2_modeling.Inkling2Softcap(CAP)


def _tensor_bound(head):
    head.logit_softcap.softcap = torch.tensor(CAP)


UNEXPECTED_FALLBACKS = (
    pytest.param(_hooked, "hook on the softcap", id="hooked softcap"),
    pytest.param(_replaced, "not upstream's module", id="another softcap class"),
    pytest.param(_tensor_bound, "not a Python number", id="tensor bound"),
)


@pytest.mark.parametrize(("edit", "reason"), UNEXPECTED_FALLBACKS)
def test_unexpected_fallbacks_run_upstreams_steps_and_warn_once(kernel_calls, caplog, edit, reason):
    """Red if the kernel took a softcap it would get wrong (it skips the module and its hooks and takes a Python
    bound), or if the reason went unlogged or logged per call."""
    head, hidden = _Head(), _hidden()
    edit(head)
    with caplog.at_level(logging.WARNING, logger=family.__name__):
        logits = family.softcapped_logits(head, hidden)
        family.softcapped_logits(head, hidden)
    assert kernel_calls == []
    assert bits_equal(_plain(logits), _upstream_result(head, hidden)).all()
    warnings = _warnings(caplog)
    assert len(warnings) == 1 and reason in warnings[0], warnings


def test_the_dispatch_ignores_grad_mode_and_autocast(kernel_calls, monkeypatch):
    """Either grad mode and a bf16 autocast leave the call on the kernel: upstream's steps after the projection take
    no autocast op. An fp16 autocast makes the projection's output fp16, which runs upstream's steps. Red if the
    dispatch read grad mode, as the control's predicate does, or autocast beyond the projection's dtype."""
    head = _Head()
    taken = []
    for context in (torch.no_grad, torch.enable_grad):
        before = len(kernel_calls)
        with context():
            family.softcapped_logits(head, _hidden())
        taken.append(len(kernel_calls) > before)
    for dtype in (torch.bfloat16, torch.float16):
        before = len(kernel_calls)
        with torch.autocast("cpu", dtype=dtype):
            family.softcapped_logits(head, _hidden())
        taken.append(len(kernel_calls) > before)
    assert taken == [True, True, True, False]
    original = family._unfusable_reason
    monkeypatch.setattr(
        family,
        "_unfusable_reason",
        lambda *a: original(*a) or (None if torch.is_grad_enabled() else family._EXPECTED_FALLBACK),
    )
    with torch.no_grad():
        assert not family.is_logit_softcap_fusable(head.logit_softcap, head.lm_head(_hidden()))


def test_the_family_patches_register_the_warmup_once():
    apply_inkling2_patches()
    assert kernel_warmups._warmups.count(family.warm_logit_softcaps) == 1


def _record_warmups(monkeypatch) -> list[tuple]:
    calls = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(family, "warm_logit_softcap_kernels", lambda *arguments: calls.append(arguments))
    return calls


@pytest.mark.parametrize("case", ["mini", f"{KNOB}=0", "no CUDA", "other than Hopper", "small", "no head"])
def test_the_warmup_compiles_once_for_minis_head_alone(monkeypatch, caplog, case):
    """A model holding Mini's head compiles once on the current device and says so; off, without CUDA it compiles
    nothing and says why; Inkling-2-Small's model and another family's compile nothing and stay silent."""
    warmed = _record_warmups(monkeypatch)
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_FAMILIES["inkling2_text" if case == "small" else MINI])
    if case == f"{KNOB}=0":
        monkeypatch.setenv(KNOB, "0")
    elif case == "no CUDA":
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    elif case == "other than Hopper":
        monkeypatch.setattr(family, "is_hopper_process", lambda: False)
    elif case == "no head":
        model = torch.nn.Linear(2, 2)
    with caplog.at_level(logging.INFO, logger=family.__name__):
        family.warm_logit_softcaps(model)
    lines = _status_lines(caplog)
    if case == "mini":
        assert warmed == [(CUDA0, torch.bfloat16)]
        assert len(lines) == 1 and "on Halo's kernel" in lines[0], lines
    elif case in ("small", "no head"):
        assert warmed == [] and lines == []
    else:
        assert warmed == [] and len(lines) == 1 and case in lines[0], lines


def test_smalls_heads_keep_upstreams_forward_and_minis_take_the_patch():
    """Red when the patch reaches Small's classes, or misses one of Mini's."""
    patched = family.build_causal_lm_forward(None).__code__
    for name in ("ForCausalLM", "ForConditionalGeneration"):
        assert getattr(inkling2_modeling, f"Inkling2{name}").forward.__code__ is not patched, name
        mini = getattr(inkling2_loop_modeling, f"Inkling2Loop{name}").forward
        assert mini.__code__ is patched and mini.__wrapped__ is UPSTREAM_LOOP_HEAD_FORWARDS[f"Inkling2Loop{name}"]


def _model(name: str, dtype: torch.dtype, *, composite: bool = False):
    torch.manual_seed(0)
    model = tiny_family_model((TINY_MOE_VLM_FAMILIES if composite else TINY_MOE_FAMILIES)[name]).to(dtype)
    excite_fused_paths(model)
    return model


def _run(
    monkeypatch, knob: str, dtype: torch.dtype, *, composite=False, checkpointing=False, loss="labels", padded=False
):
    """Loss, logits and every gradient of one step of the tiny Mini model with the knob at ``knob``. ``loss``: the
    model's own (``labels``) or :class:`InPlaceGradientLoss` on its logits, the interface Liger's keeps. ``padded``:
    the second and third rows left-padded, as the reference rows pad a batch, their padding out of the loss."""
    monkeypatch.setenv(KNOB, knob)
    model = _model("inkling2_loop" if composite else MINI, dtype, composite=composite)
    if checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
        model.train()
    vocab = getattr(model.config, "text_config", model.config).vocab_size
    input_ids = torch.randint(0, vocab, (3, 11), generator=torch.Generator().manual_seed(1))
    mask, labels = None, input_ids
    if padded:
        mask = torch.ones_like(input_ids)
        mask[1, :4] = 0
        mask[2, :7] = 0
        labels = input_ids.masked_fill(mask == 0, -100)
    if loss == "labels":
        out = model(input_ids=input_ids, attention_mask=mask, labels=labels, use_cache=False)
        value, logits = out.loss, out.logits.detach().clone()
    else:
        out = model(input_ids=input_ids, attention_mask=mask, use_cache=False)
        logits = out.logits.detach().clone()
        value = InPlaceGradientLoss.apply(out.logits.view(-1, out.logits.shape[-1]), input_ids.view(-1))
    value.backward()
    return value.detach(), logits, {n: p.grad for n, p in model.named_parameters() if p.grad is not None}


def _assert_same_bits(run, reference) -> None:
    (loss, logits, grads), (want_loss, want_logits, want_grads) = run, reference
    assert torch.equal(loss, want_loss) and torch.equal(logits, want_logits)
    assert grads and grads.keys() == want_grads.keys()
    differing = [n for n in grads if not torch.equal(grads[n], want_grads[n])]
    assert not differing, differing


def _off_backward(ctx, grad_out):
    """The contract's backward 1% off."""
    (logits,) = ctx.saved_tensors
    t = torch.tanh(logits.float() / ctx.cap)
    return (torch.ops.aten.tanh_backward(grad_out * ctx.cap, t) / ctx.cap * 1.01).to(logits.dtype), None


SCENARIOS = (
    pytest.param(torch.float32, False, False, "labels", False, id="fp32"),
    pytest.param(torch.bfloat16, False, False, "labels", False, id="bf16"),
    pytest.param(torch.bfloat16, False, True, "labels", False, id="bf16 reentrant checkpointing"),
    pytest.param(torch.float32, False, True, "labels", True, id="fp32 reentrant checkpointing padded rows"),
    pytest.param(torch.bfloat16, False, False, "in place", True, id="bf16 in-place loss padded rows"),
    pytest.param(torch.bfloat16, False, False, "in place", False, id="bf16 in-place loss"),
    pytest.param(torch.bfloat16, True, False, "in place", False, id="bf16 composite in-place loss"),
    pytest.param(torch.bfloat16, True, True, "labels", True, id="bf16 composite reentrant checkpointing padded rows"),
)


@pytest.mark.parametrize(("dtype", "composite", "checkpointing", "loss", "padded"), SCENARIOS)
def test_the_model_keeps_its_bits_with_the_kernels_contract_in_place(
    monkeypatch, dtype, composite, checkpointing, loss, padded
):
    """Every head call admitted and the kernel replaced by its contract in torch ops (only the bf16 logits saved,
    autograd's nodes in its backward): the tiny model's loss, logits and every gradient equal the knob-off model's bit
    for bit, under the model's loss and under a loss that overwrites the fp32 logits with its gradient in place, as
    Liger's does. So the copied forwards are upstream's, and the one node in place of upstream's four changes no
    gradient. The controls: a contract whose backward is 1% off moves a gradient; the knob on with the CPU's fallback
    keeps every bit."""
    options = {"composite": composite, "checkpointing": checkpointing, "loss": loss, "padded": padded}
    reference = _run(monkeypatch, "0", dtype, **options)
    _assert_same_bits(_run(monkeypatch, "1", dtype, **options), reference)
    calls = []
    monkeypatch.setattr(family, "_unfusable_reason", lambda *_: None)
    monkeypatch.setattr(family, "logit_softcap", lambda x, cap: calls.append(None) or TorchLogitSoftcap.apply(x, cap))
    _assert_same_bits(_run(monkeypatch, "1", dtype, **options), reference)
    assert calls, "no head call reached the contract"
    monkeypatch.setattr(TorchLogitSoftcap, "backward", staticmethod(_off_backward))
    _, logits, grads = _run(monkeypatch, "1", dtype, **options)
    assert torch.equal(logits, reference[1])
    assert any(not torch.equal(grads[n], reference[2][n]) for n in grads), "the control moved no gradient"


def _head_on(*, cuda: bool) -> SimpleNamespace:
    return SimpleNamespace(lm_head=SimpleNamespace(weight=SimpleNamespace(is_cuda=cuda)))


def _no_driver():
    raise AssertionError("asked the driver for a head off CUDA")


@pytest.mark.parametrize(
    ("knob", "cuda", "hopper", "copy"),
    [("1", True, True, True), ("1", True, False, False), ("0", True, True, False), ("1", False, _no_driver, False)],
)
def test_the_copy_runs_only_for_a_head_on_a_hopper_gpu_with_the_knob_on(monkeypatch, knob, cuda, hopper, copy):
    """The kernel is verified on Hopper alone, so the copy runs only for a head on a Hopper GPU with the knob on; a
    head off CUDA answers before the hardware is asked. Red if the gate or the knob were dropped, or the hardware were
    asked first."""
    monkeypatch.setenv(KNOB, knob)
    monkeypatch.setattr(family, "is_hopper_process", hopper if callable(hopper) else lambda: hopper)
    assert USES_HEAD_COPY(_head_on(cuda=cuda)) is copy


def test_a_head_off_hopper_runs_upstreams_forward(monkeypatch):
    """With the module's own dispatch, a CPU model runs upstream's forward: neither the copy nor the kernel's check
    runs, the hardware is never asked and the bits are the knob-off model's. The control: the dispatch admitting it,
    the copy consults the check."""
    reference = _run(monkeypatch, "0", torch.float32, composite=True)
    checked = []
    predicate = family.is_logit_softcap_fusable
    monkeypatch.setattr(family, "is_logit_softcap_fusable", lambda *a: checked.append(a) or predicate(*a))
    monkeypatch.setattr(family, "uses_head_copy", USES_HEAD_COPY)
    monkeypatch.setattr(family, "is_hopper_process", _no_driver)
    _assert_same_bits(_run(monkeypatch, "1", torch.float32, composite=True), reference)
    assert checked == []
    monkeypatch.setattr(family, "uses_head_copy", lambda model: True)
    _run(monkeypatch, "1", torch.float32, composite=True)
    assert checked


def test_a_producer_saving_its_output_fails_under_the_in_place_loss():
    """The in-place loss is a live check of that interface: a softcap that saves its fp32 output for the backward, as
    upstream's tanh node saves its own output, raises once the loss has overwritten it."""
    logits = torch.randn(4, VOCAB, dtype=torch.bfloat16, requires_grad=True)
    saved_output = torch.tanh(logits.float())
    loss = InPlaceGradientLoss.apply(saved_output, torch.zeros(4, dtype=torch.long))
    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        loss.backward()


def test_cached_decoding_keeps_its_bits(monkeypatch):
    """A prefill and a decoding step through the copied forwards, the knob on and off, in fp32 on the text and the
    composite model: the logits and the cache's use match. Red if a copy dropped the cache, ``logits_to_keep`` or a
    keyword the model's call takes."""

    def decode(knob: str, composite: bool):
        monkeypatch.setenv(KNOB, knob)
        model = _model("inkling2_loop" if composite else MINI, torch.float32, composite=composite).eval()
        vocab = getattr(model.config, "text_config", model.config).vocab_size
        input_ids = torch.randint(0, vocab, (1, 7), generator=torch.Generator().manual_seed(5))
        with torch.no_grad():
            prefill = model(input_ids=input_ids, use_cache=True, logits_to_keep=1)
            step = model(input_ids=prefill.logits.argmax(-1), cache=prefill.cache, use_cache=True)
        return prefill.logits, step.logits

    for composite in (False, True):
        on, off = decode("1", composite), decode("0", composite)
        assert on[0].shape[1] == 1 and all(torch.equal(a, b) for a, b in zip(on, off, strict=True)), composite


@pytest.mark.parametrize(
    ("name", "copy"),
    [
        ("Inkling2LoopForCausalLM", family._causal_lm_forward),
        ("Inkling2LoopForConditionalGeneration", family._conditional_generation_forward),
    ],
)
def test_each_copy_is_upstreams_forward_but_for_the_head(name, copy):
    """The copy's parameters, decorators (upstream's but its docstring one) and every statement, each call with every
    argument's expression, are upstream's, the head's two lines replaced by one call. Red on any other difference, a
    keyword handed another value included."""
    upstream, copied = function_node(UPSTREAM_LOOP_HEAD_FORWARDS[name]), function_node(copy)
    assert signature(copied) == signature(upstream)
    assert decorators(copied) == [d for d in decorators(upstream) if d != "auto_docstring"]
    lines = unparsed(statements(upstream))
    head = lines.index("logits = self.lm_head(hidden_states).float()")
    assert lines[head + 1] == "logits = self.logit_softcap(logits)"
    assert unparsed(statements(copied)) == [
        *lines[:head],
        "logits = softcapped_logits(self, hidden_states)",
        *lines[head + 2 :],
    ]


def _fingerprint(source: str) -> str:
    return hashlib.sha256(textwrap.dedent(source).encode()).hexdigest()


@pytest.mark.parametrize("name", sorted(UPSTREAM_FORWARD_SHA256))
def test_upstreams_forwards_are_the_ones_the_patch_copies(name):
    """The patched forwards copy upstream's, so a transformers release that changes one must be read again before the
    patch runs on it. Red on any change to its source; the control is the same source with one call changed."""
    source = inspect.getsource(UPSTREAM_LOOP_HEAD_FORWARDS[name])
    assert _fingerprint(source) == UPSTREAM_FORWARD_SHA256[name], f"re-derive the copy of {name}.forward"
    assert _fingerprint(source.replace(".float()", ".double()")) != UPSTREAM_FORWARD_SHA256[name]


@pytest.mark.parametrize(("rows", "scale"), [(7, 3.0), (3, 300.0), (16, 0.3)])
def test_the_fp64_closed_form_passes_gradcheck(rows, scale):
    """The oracle the GPU test measures errors against."""
    logits = torch.randn(rows, 5, generator=torch.Generator().manual_seed(rows), dtype=torch.float64) * scale
    assert torch.autograd.gradcheck(lambda x: ClosedLogitSoftcap.apply(x, 30.0), (logits.requires_grad_(),))


def test_the_contract_is_upstreams_steps():
    """The stand-in's forward is upstream's two steps and its backward autograd's on them, in bf16 and fp32."""
    for dtype in (torch.bfloat16, torch.float32):
        logits = (torch.randn(9, VOCAB, generator=torch.Generator().manual_seed(3)) * 40).to(dtype)
        grad = torch.randn(9, VOCAB, generator=torch.Generator().manual_seed(4))
        a, b = logits.clone().requires_grad_(), logits.clone().requires_grad_()
        upstream, contract = upstream_steps(a, 30.0), TorchLogitSoftcap.apply(b, 30.0)
        upstream.backward(grad)
        contract.backward(grad)
        assert bits_equal(upstream.detach(), contract.detach()).all() and bits_equal(a.grad, b.grad).all()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
