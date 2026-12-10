#!/usr/bin/env python
"""Inkling-2-Mini's decoder-layer residual adds on CPU: which sums take the upcast-add kernel and which run upstream's
ops (silently when expected, once on rank 0 when not, alike in either grad mode), the knob and the Hopper gate, the
warm-up and its status line, Inkling-2-Small's layers left on the baseline's forward, the tiny models' bits with the
kernel's contracts standing in for it, and the upstream forwards the patch copies, by source and by the calls each
makes. The kernel itself runs in ``tests/gpu/kernels/test_upcast_add.py``."""

import ast
import hashlib
import inspect
import logging
import textwrap
from types import SimpleNamespace

import pytest
import torch
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling

from halo.kernels import upcast_add as kernels
from halo.models import kernel_warmups
from halo.models.families import inkling2_residual_add as family
from halo.models.families.inkling2 import UPSTREAM_LOOP_DECODER_LAYER_FORWARDS, apply_inkling2_patches
from tests.common.fake_cuda import CudaLike
from tests.common.tiny_models import TINY_MOE_FAMILIES, TINY_MOE_VLM_FAMILIES, tiny_family_model
from tests.cpu.models.copied_forwards import decorators, function_node, signature, statements, unparsed
from tests.cpu.models.inkling2_excitation import excite_fused_paths
from tests.cpu.models.softcapped_glu_reference import bits_equal
from tests.cpu.models.upcast_add_reference import (
    TorchFp32Sum,
    TorchRoundedSum,
    upstream_residual_output,
    upstream_residual_sum,
)

KNOB = "HALO_INKLING2_RESIDUAL_ADD_KERNELS"
MINI, SMALL = "inkling2_loop_text", "inkling2_text"
BF16, FP32 = torch.bfloat16, torch.float32
CUDA0 = torch.device("cuda", 0)
LAYERS = ("SlidingDecoderLayer", "FullDecoderLayer", "SlidingLoopDecoderLayer", "FullLoopDecoderLayer")
# sha256 of the dedented source of transformers 5.24.1's decoder-layer forwards the patch copies, by class.
UPSTREAM_FORWARD_SHA256 = {
    "Inkling2LoopSlidingDecoderLayer": "2aab668a1f8172c8f6d540228bacf455f7011aad11e48daedaf91ddebf48bd78",
    "Inkling2LoopFullDecoderLayer": "d066989e741654be1872b7ffdafa5295a08684d918ccb989f9d4cf4124e16e90",
    "Inkling2LoopSlidingLoopDecoderLayer": "9bab4c50d50b3b7f6b8a028143d7af1484f00a02995068eff39f8694e938c50b",
    "Inkling2LoopFullLoopDecoderLayer": "c6254efcb55819858fedf6d44458ff55d63dcd1c93afd46bd1356848524b4ad2",
}


# The dispatch as the module defines it, before the fixture stands the CPU models on a Hopper GPU.
USES_LAYER_COPY = family.uses_layer_copy


@pytest.fixture(autouse=True)
def _patched(monkeypatch):
    monkeypatch.setattr(kernel_warmups, "_warmups", [])
    monkeypatch.setattr(family, "_warned_fallbacks", set())
    # The kernel serves a layer on a Hopper GPU alone; the host has none, so the tests stand the models on one: the
    # dispatch keeps the knob and drops the device, and the warm-up sees Hopper.
    monkeypatch.setattr(family, "uses_layer_copy", lambda layer: family.uses_residual_add_kernel())
    monkeypatch.setattr(family, "is_hopper_process", lambda: True)
    monkeypatch.setenv(KNOB, "1")
    apply_inkling2_patches()


@pytest.fixture
def kernel_calls(monkeypatch):
    """Both kernel entries replaced by recorders that run the contracts and keep their operands."""
    calls = []

    def recorder(name, contract):
        def record(a, b):
            calls.append((name, a, b))
            return contract.apply(a.as_subclass(torch.Tensor), b.as_subclass(torch.Tensor))

        return record

    monkeypatch.setattr(family, "fp32_sum", recorder("fp32_sum", TorchFp32Sum))
    monkeypatch.setattr(family, "rounded_sum", recorder("rounded_sum", TorchRoundedSum))
    return calls


def _pair(a_dtype=BF16, b_dtype=BF16, shape=(2, 5, 8), *, cuda=True):
    generator = torch.Generator().manual_seed(sum(shape))
    a = (torch.randn(shape, generator=generator) * 3).to(a_dtype)
    b = (torch.randn(shape, generator=generator) * 3).to(b_dtype)
    return (a.as_subclass(CudaLike), b.as_subclass(CudaLike)) if cuda else (a, b)


def _plain(t: torch.Tensor) -> torch.Tensor:
    return t.as_subclass(torch.Tensor)


def _warnings(caplog) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.name == family.__name__ and r.levelno == logging.WARNING]


def _status_lines(caplog) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.name == family.__name__ and r.levelno == logging.INFO]


def test_contiguous_cuda_bf16_pairs_run_the_kernel(kernel_calls):
    """The block residual and the convolution's output reach ``fp32_sum``; the fp32 residual and the post-MLP
    convolution's output reach ``rounded_sum``, each as handed over. Red if either sum missed the kernel."""
    block_residual, hidden = _pair()
    total = family.residual_sum(block_residual, hidden, BF16)
    residual, mlp = _pair(FP32, BF16)
    out = family.residual_output(residual, mlp, BF16)
    assert [call[0] for call in kernel_calls] == ["fp32_sum", "rounded_sum"]
    assert kernel_calls[0][1] is block_residual and kernel_calls[0][2] is hidden
    assert kernel_calls[1][1] is residual and kernel_calls[1][2] is mlp
    assert bits_equal(total, upstream_residual_sum(_plain(block_residual), _plain(hidden))).all()
    assert bits_equal(out, upstream_residual_output(_plain(residual), _plain(mlp), BF16)).all()


def _transposed():
    a, b = _pair(shape=(2, 8, 5))
    return a.transpose(1, 2), b.transpose(1, 2)


EXPECTED_FALLBACKS = (
    pytest.param(lambda: (*_pair(cuda=False), BF16), id="cpu"),
    pytest.param(lambda: (*_pair(shape=(2, 0, 8)), BF16), id="empty"),
    pytest.param(lambda: (*_pair(FP32, FP32), FP32), id="fp32 layer"),
    pytest.param(lambda: (*_pair(torch.float16, torch.float16), torch.float16), id="fp16 layer"),
    pytest.param(lambda: (*_transposed(), BF16), id="channel-major operands, as a packed row's convolution writes"),
)


@pytest.mark.parametrize("build", EXPECTED_FALLBACKS)
def test_expected_fallbacks_run_upstreams_ops_silently(kernel_calls, caplog, build):
    """Red if the predicate let one of these through (a kernel call) or logged it."""
    a, b, dtype = build()
    with caplog.at_level(logging.WARNING, logger=family.__name__):
        total = family.residual_sum(a, b, dtype)
        out = family.residual_output(_plain(a).float(), b, dtype)
    assert kernel_calls == []
    assert bits_equal(_plain(total), upstream_residual_sum(_plain(a), _plain(b))).all()
    assert total.stride() == upstream_residual_sum(_plain(a), _plain(b)).stride()
    assert bits_equal(_plain(out), upstream_residual_output(_plain(a).float(), _plain(b), dtype)).all()
    assert _warnings(caplog) == []


UNEXPECTED_FALLBACKS = (
    pytest.param(lambda: (_pair()[0], _pair(shape=(2, 1, 8))[1]), "do not pair", id="broadcast operand"),
    pytest.param(lambda: (_pair()[0], _pair(FP32, FP32)[1]), "do not pair", id="fp32 convolution output"),
)


@pytest.mark.parametrize(("build", "reason"), UNEXPECTED_FALLBACKS)
def test_unexpected_fallbacks_run_upstreams_ops_and_warn_once(kernel_calls, caplog, build, reason):
    """Red if the kernel took a pair it would write in another layout or get wrong, or if the reason went unlogged or
    logged per call."""
    a, b = build()
    with caplog.at_level(logging.WARNING, logger=family.__name__):
        total = family.residual_sum(a, b, BF16)
        family.residual_sum(a, b, BF16)
    assert kernel_calls == []
    assert bits_equal(_plain(total), upstream_residual_sum(_plain(a), _plain(b))).all()
    warnings = _warnings(caplog)
    assert len(warnings) == 1 and reason in warnings[0], warnings


def test_the_dispatch_is_the_same_with_and_without_grad(kernel_calls, monkeypatch):
    """A reentrant checkpoint's first pass and its recompute must take one path. Red if the dispatch read grad mode,
    as the control's predicate does."""

    def taken() -> list[bool]:
        verdicts = []
        for mode in (torch.no_grad, torch.enable_grad):
            before = len(kernel_calls)
            a, b = _pair()
            with mode():
                family.residual_sum(a.detach().requires_grad_(), b.detach().requires_grad_(), BF16)
            verdicts.append(len(kernel_calls) > before)
        return verdicts

    assert taken() == [True, True]
    original = family._unfusable_reason
    monkeypatch.setattr(
        family,
        "_unfusable_reason",
        lambda *a: original(*a) or (None if torch.is_grad_enabled() else family._EXPECTED_FALLBACK),
    )
    assert taken() == [False, True]


def test_the_family_patches_register_the_warmup_once():
    apply_inkling2_patches()
    assert kernel_warmups._warmups.count(family.warm_residual_adds) == 1


def _record_warmups(monkeypatch) -> list[tuple]:
    calls = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(family, "warm_upcast_add_kernels", lambda *arguments: calls.append(arguments))
    return calls


@pytest.mark.parametrize("case", ["mini", f"{KNOB}=0", "no CUDA", "other than Hopper", "small", "no layer"])
def test_the_warmup_compiles_once_for_minis_layers_alone(monkeypatch, caplog, case):
    warmed = _record_warmups(monkeypatch)
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_FAMILIES[SMALL if case == "small" else MINI])
    if case == f"{KNOB}=0":
        monkeypatch.setenv(KNOB, "0")
    elif case == "no CUDA":
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    elif case == "other than Hopper":
        monkeypatch.setattr(family, "is_hopper_process", lambda: False)
    elif case == "no layer":
        model = torch.nn.Linear(2, 2)
    with caplog.at_level(logging.INFO, logger=family.__name__):
        family.warm_residual_adds(model)
    lines = _status_lines(caplog)
    if case == "mini":
        assert warmed == [(CUDA0, BF16)] and len(lines) == 1 and "on Halo's kernel" in lines[0], lines
    elif case in ("small", "no layer"):
        assert warmed == [] and lines == []
    else:
        assert warmed == [] and len(lines) == 1 and case in lines[0], lines


def _residual_add_dispatch(forward):
    """The residual-add dispatch on ``forward``'s ``__wrapped__`` chain, or ``None``."""
    dispatch = family.build_residual_add_forward(None, None).__code__
    while forward is not None and forward.__code__ is not dispatch:
        forward = getattr(forward, "__wrapped__", None)
    return forward


def test_smalls_layers_keep_the_baselines_forward_and_minis_take_the_copies():
    """Each of Mini's four decoder-layer classes dispatches to its own copy over upstream's forward; none of Small's
    reaches the dispatch. Red when the patch reaches Small or gives one of Mini's classes another class's copy."""
    for name, _, copy in family.RESIDUAL_ADD_FORWARDS:
        dispatch = _residual_add_dispatch(getattr(inkling2_loop_modeling, f"Inkling2Loop{name}").forward)
        assert dispatch is not None, name
        assert inspect.getclosurevars(dispatch).nonlocals["copy"] is copy, name
        assert dispatch.__wrapped__ is UPSTREAM_LOOP_DECODER_LAYER_FORWARDS[f"Inkling2Loop{name}"], name
    for name in ("SlidingDecoderLayer", "FullDecoderLayer"):
        assert _residual_add_dispatch(getattr(inkling2_modeling, f"Inkling2{name}").forward) is None, name


def _layer_on(*, cuda: bool) -> SimpleNamespace:
    weight = SimpleNamespace(is_cuda=cuda)
    return SimpleNamespace(post_attention_convolution=SimpleNamespace(conv1d=SimpleNamespace(weight=weight)))


def _no_driver():
    raise AssertionError("asked the driver for a layer off CUDA")


@pytest.mark.parametrize(
    ("knob", "cuda", "hopper", "copy"),
    [("1", True, True, True), ("1", True, False, False), ("0", True, True, False), ("1", False, _no_driver, False)],
)
def test_the_copy_runs_only_for_a_layer_on_a_hopper_gpu_with_the_knob_on(monkeypatch, knob, cuda, hopper, copy):
    """The kernel is verified on Hopper alone, so the copy runs only for a layer on a Hopper GPU with the knob on; a
    layer off CUDA answers before the hardware is asked. Red if the gate or the knob were dropped, or the hardware
    were asked first."""
    monkeypatch.setenv(KNOB, knob)
    monkeypatch.setattr(family, "is_hopper_process", hopper if callable(hopper) else lambda: hopper)
    assert USES_LAYER_COPY(_layer_on(cuda=cuda)) is copy


@pytest.mark.parametrize(("dispatch", "runs_the_copies"), [("module's", False), ("admitting", True)])
def test_a_layer_off_hopper_runs_upstreams_forward(monkeypatch, dispatch, runs_the_copies):
    """With the module's own dispatch a CPU model's layers run upstream's forward: no copy reaches the output sum and
    the hardware is never asked. The control: a dispatch admitting every layer, each layer call does."""
    outputs = []
    original = family.residual_output
    monkeypatch.setattr(family, "residual_output", lambda *a: outputs.append(None) or original(*a))
    monkeypatch.setattr(family, "is_hopper_process", _no_driver)
    monkeypatch.setattr(family, "uses_layer_copy", USES_LAYER_COPY if dispatch == "module's" else lambda layer: True)
    _run(monkeypatch, "1", FP32)
    assert bool(outputs) is runs_the_copies


def _run(monkeypatch, knob: str, dtype, *, composite=False, checkpointing=False, layout="plain"):
    """Logits and every gradient of one step of the tiny Mini model with the knob at ``knob``. ``layout``: three rows
    of one document (``plain``), the second and third left-padded, so every convolution and attention takes a mask
    (``padded``), or one row of two documents (``packed``)."""
    monkeypatch.setenv(KNOB, knob)
    torch.manual_seed(0)
    model = tiny_family_model(
        (TINY_MOE_VLM_FAMILIES if composite else TINY_MOE_FAMILIES)["inkling2_loop" if composite else MINI]
    ).to(dtype)
    excite_fused_paths(model)
    if checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
        model.train()
    vocab = getattr(model.config, "text_config", model.config).vocab_size
    rows = (1, 11) if layout == "packed" else (3, 11)
    input_ids = torch.randint(0, vocab, rows, generator=torch.Generator().manual_seed(1))
    extra = {}
    if layout == "packed":
        extra["position_ids"] = torch.cat([torch.arange(4), torch.arange(7)])[None]
    elif layout == "padded":
        extra["attention_mask"] = torch.ones_like(input_ids)
        extra["attention_mask"][1, :4] = 0
        extra["attention_mask"][2, :7] = 0
    logits = model(input_ids=input_ids, use_cache=False, **extra).logits
    logits.float().square().mean().backward()
    return logits.detach(), {n: p.grad for n, p in model.named_parameters() if p.grad is not None}


def _assert_same_bits(run, reference) -> None:
    (logits, grads), (want_logits, want_grads) = run, reference
    assert torch.equal(logits, want_logits)
    assert grads and grads.keys() == want_grads.keys()
    differing = [n for n in grads if not torch.equal(grads[n], want_grads[n])]
    assert not differing, differing


class _OffRoundedSum(TorchRoundedSum):
    """The output contract with its fp32 operand's gradient 1% off: the control."""

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad):
        return grad.float() * 1.01, grad


SCENARIOS = (
    pytest.param(FP32, False, False, "plain", id="fp32"),
    pytest.param(FP32, False, False, "padded", id="fp32 padded rows"),
    pytest.param(BF16, False, False, "plain", id="bf16"),
    pytest.param(BF16, False, True, "plain", id="bf16 reentrant checkpointing"),
    pytest.param(BF16, False, True, "padded", id="bf16 reentrant checkpointing padded rows"),
    pytest.param(BF16, False, True, "packed", id="bf16 reentrant checkpointing packed row"),
    pytest.param(BF16, True, True, "plain", id="bf16 composite reentrant checkpointing"),
    pytest.param(BF16, True, True, "padded", id="bf16 composite reentrant checkpointing padded rows"),
)


@pytest.mark.parametrize(("dtype", "composite", "checkpointing", "layout"), SCENARIOS)
def test_the_model_keeps_its_bits_with_the_kernels_contracts_in_place(
    monkeypatch, dtype, composite, checkpointing, layout
):
    """First the copies with upstream's ops (the knob on, the CPU's fallback), then every sum admitted and the kernel
    replaced by its two contracts in torch ops: the tiny model's logits and every gradient equal the knob-off model's
    bit for bit, looped passes and their messages included. So the copies are upstream's forwards, and the two nodes in
    place of upstream's six change no gradient's value, sum or order of addition. The control: an output contract 1%
    off in its backward moves a gradient."""
    options = {"composite": composite, "checkpointing": checkpointing, "layout": layout}
    reference = _run(monkeypatch, "0", dtype, **options)
    _assert_same_bits(_run(monkeypatch, "1", dtype, **options), reference)
    calls = {"fp32_sum": 0, "rounded_sum": 0}
    monkeypatch.setattr(family, "_unfusable_reason", lambda *_: None)
    for name, contract in (("fp32_sum", TorchFp32Sum), ("rounded_sum", TorchRoundedSum)):
        monkeypatch.setattr(
            family, name, lambda a, b, _n=name, _c=contract: calls.__setitem__(_n, calls[_n] + 1) or _c.apply(a, b)
        )
    _assert_same_bits(_run(monkeypatch, "1", dtype, **options), reference)
    assert all(calls.values()), calls
    monkeypatch.setattr(family, "rounded_sum", _OffRoundedSum.apply)
    logits, grads = _run(monkeypatch, "1", dtype, **options)
    assert torch.equal(logits, reference[0])
    assert any(not torch.equal(grads[n], reference[1][n]) for n in grads), "the control moved no gradient"


def test_cached_decoding_keeps_its_bits(monkeypatch):
    """A prefill and two decoding steps through the copies, the knob on and off, in fp32: the logits match. The cache
    reaches every convolution and attention, and each looped pass its own cache layers through ``cache_offset``. Red if
    a copy dropped the cache or the offset."""

    def decode(knob: str) -> list[torch.Tensor]:
        monkeypatch.setenv(KNOB, knob)
        torch.manual_seed(0)
        model = tiny_family_model(TINY_MOE_FAMILIES[MINI]).eval()
        excite_fused_paths(model)
        input_ids = torch.randint(0, model.config.vocab_size, (1, 7), generator=torch.Generator().manual_seed(5))
        logits = []
        with torch.no_grad():
            out = model(input_ids=input_ids, use_cache=True)
            logits.append(out.logits)
            for _ in range(2):
                out = model(input_ids=out.logits[:, -1:].argmax(-1), cache=out.cache, use_cache=True)
                logits.append(out.logits)
        return logits

    on, off = decode("1"), decode("0")
    assert all(torch.equal(a, b) for a, b in zip(on, off, strict=True))


def test_the_kernel_entries_refuse_operands_that_do_not_pair():
    a, b = _pair(cuda=False)
    with pytest.raises(ValueError, match="do not pair|in torch"):
        kernels.fp32_sum(a, b[:, :1])
    with pytest.raises(ValueError, match="in torch.float32"):
        kernels.rounded_sum(a, b)


def _designed_copy(upstream: ast.FunctionDef) -> list[str]:
    """Upstream's statements with the copy's three designed edits made: the upcast of the post-attention convolution's
    output moved into the block-boundary branch, the other branch's sum in ``residual_sum`` and the returned sum in
    ``residual_output``."""
    body = statements(upstream)
    upcast = next(
        i
        for i, statement in enumerate(body)
        if ast.unparse(statement) == "residual = hidden_states = hidden_states.float()"
    )
    boundary = body[upcast + 1]
    assert isinstance(boundary, ast.If) and ast.unparse(boundary.test) == "self.is_block_boundary"
    boundary.body.insert(0, body.pop(upcast))
    (block_sum,) = boundary.orelse
    assert ast.unparse(block_sum) == "residual = hidden_states = block_residual.float() + hidden_states"
    block_sum.value = ast.parse("residual_sum(block_residual, hidden_states, dtype)", mode="eval").body
    assert ast.unparse(body[-1]) == "return (residual + hidden_states).to(dtype)"
    body[-1].value = ast.parse("residual_output(residual, hidden_states, dtype)", mode="eval").body
    return unparsed(body)


@pytest.mark.parametrize(("name", "copy"), [(name, copy) for name, _, copy in family.RESIDUAL_ADD_FORWARDS])
def test_each_copy_is_upstreams_forward_but_for_the_two_sums(name, copy):
    """The copy's parameters and every statement, each call with every argument's expression, are upstream's but for
    the three designed edits around the two sums. Red on any other difference, a keyword handed another value (such
    as a convolution's mask) included."""
    upstream, copied = function_node(UPSTREAM_LOOP_DECODER_LAYER_FORWARDS[f"Inkling2Loop{name}"]), function_node(copy)
    assert signature(copied) == signature(upstream)
    # Upstream's one decorator; the copies leave its legacy-name handling to ``_decoder_layer_forward``.
    assert decorators(upstream) == ["deprecate_kwarg('past_key_values', '5.40.0', new_name='cache')"]
    assert decorators(copied) == []
    assert unparsed(statements(copied)) == _designed_copy(upstream)


def _fingerprint(source: str) -> str:
    return hashlib.sha256(textwrap.dedent(source).encode()).hexdigest()


@pytest.mark.parametrize("name", sorted(UPSTREAM_FORWARD_SHA256))
def test_upstreams_forwards_are_the_ones_the_patch_copies(name):
    """The patch copies upstream's four decoder-layer forwards, so a transformers release that changes one must be
    read again before the patch runs on it. Red on any change to its source; the control is the same source with one
    call changed."""
    source = inspect.getsource(UPSTREAM_LOOP_DECODER_LAYER_FORWARDS[name])
    assert _fingerprint(source) == UPSTREAM_FORWARD_SHA256[name], f"re-derive the copy of {name}.forward"
    assert _fingerprint(source.replace(".float()", ".double()", 1)) != UPSTREAM_FORWARD_SHA256[name]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
