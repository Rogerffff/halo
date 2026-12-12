#!/usr/bin/env python
"""Inkling 2's short convolution patches on CPU: which of Inkling-2-Mini's static convolution calls take the causal
depthwise convolution kernel and which run upstream's forward (silently when expected, once on rank 0 when not, alike
in either grad mode), Inkling-2-Small's left on upstream's, the knob, the packed-row path either release runs and the
kernel never takes, the warm-up and its status line, and what the kernel refuses.
Upstream's ``causal_conv1d_fn`` captures a stand-in causal-conv1d, as on a host with the package; the kernel itself
runs in ``tests/gpu/kernels/test_causal_depthwise_conv.py``."""

import functools
import logging
import math
import sys
import types
from contextlib import contextmanager

import pytest
import torch
import torch.nn.functional as F
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling
from torch import nn
from transformers.integrations import hub_kernels

from halo.kernels import causal_depthwise_conv as kernels
from halo.kernels import hub_kernel_dispatch
from halo.kernels.rounded_arithmetic import fp32_reciprocal
from halo.models import kernel_warmups
from halo.models.families import inkling2_short_convolution as family
from halo.models.families.inkling2 import (
    UPSTREAM_LOOP_SHORT_CONVOLUTION_FORWARD,
    UPSTREAM_SHORT_CONVOLUTION_FORWARD,
    apply_inkling2_patches,
)
from tests.common.fake_cuda import CudaLike
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

KNOB = "HALO_SHORT_CONVOLUTION_KERNELS"
CHANNELS = 32
BATCH, TOKENS = 2, 7
SMALL = inkling2_modeling.Inkling2ShortConvolution
MINI = inkling2_loop_modeling.Inkling2LoopShortConvolution
# Both releases stop a packed row's taps at its documents; Inkling-2-Mini's alone take the kernel.
FAMILIES = (
    pytest.param(SMALL, UPSTREAM_SHORT_CONVOLUTION_FORWARD, id="small"),
    pytest.param(MINI, UPSTREAM_LOOP_SHORT_CONVOLUTION_FORWARD, id="mini"),
)
KERNEL_FAMILIES = FAMILIES[1:]
CUDA0 = torch.device("cuda", 0)
BF16, FP32 = torch.bfloat16, torch.float32


def _package_kernel(x, weight, bias=None, seq_idx=None, activation=None):
    raise AssertionError("a CPU call reached the stand-in for causal-conv1d's CUDA kernel")


# causal-conv1d as upstream's capture finds it at decoration; the device dispatch keeps CPU calls off its kernel.
CAUSAL_CONV1D = types.ModuleType("causal_conv1d")
CAUSAL_CONV1D.causal_conv1d_fn = _package_kernel


class _ShardedWeight(nn.Parameter):
    """A parameter subclass, as FSDP2's sharded DTensor parameter is between forwards."""


class _WrappedConv(nn.Conv1d):
    """A Conv1d subclass, as a wrapper replacing the module would be."""


class _ForeignConvolution(MINI):
    """Mini's convolution under a modeling module that captured no ``causal_conv1d_fn``, as a remote-code copy's may
    not, so its upstream runs torch's conv1d."""


class _AccelerateHook:
    """What ``force_accelerate_hooks`` calls on a hooked conv1d."""

    def pre_forward(self, module):
        return module

    def post_forward(self, module, output):
        return output


class _PrefillCache:
    """A KV cache on a prefill step: no convolution state yet, the update a pass-through."""

    def get_conv_state(self, layer_idx, state_idx):
        return None

    def update_conv_state(self, hidden_states, layer_idx, state_idx, conv_kernel_size):
        return hidden_states


def _capture(monkeypatch, modeling, package) -> None:
    """Decorate ``modeling``'s ``causal_conv1d_fn`` again through the factory, as its import does, with ``package``
    standing for causal-conv1d (``None``: not installed)."""
    with monkeypatch.context() as during_import:
        during_import.setitem(sys.modules, "causal_conv1d", package)
        capture = hub_kernels.use_kernel_func_from_hub_with_fallback("causal_conv1d_fn", "causal_conv1d")(
            modeling.causal_conv1d_fn.__wrapped__
        )
    monkeypatch.setattr(modeling, "causal_conv1d_fn", capture)


@pytest.fixture(autouse=True)
def _patched(monkeypatch):
    monkeypatch.setattr(kernel_warmups, "_warmups", [])
    monkeypatch.setattr(family, "_warned_fallbacks", set())
    monkeypatch.setattr(hub_kernel_dispatch, "_package_kernel_functions", set())
    monkeypatch.setenv(KNOB, "1")
    # The kernel serves Hopper alone: the calls here report CUDA on a Hopper device unless a test says otherwise.
    monkeypatch.setattr(family, "is_hopper_process", lambda: True)
    apply_inkling2_patches()
    for modeling in (inkling2_modeling, inkling2_loop_modeling):
        _capture(monkeypatch, modeling, CAUSAL_CONV1D)


@pytest.fixture
def kernel_calls(monkeypatch):
    """The kernel replaced by a recorder returning one sentinel tensor, which the patched forward must hand back."""
    calls = []
    sentinel = torch.zeros(())

    def record(x, weight, mask, divisor):
        calls.append((x, weight, mask, divisor))
        return sentinel

    monkeypatch.setattr(family, "causal_depthwise_conv", record)
    return calls, sentinel


def _convolution(cls=MINI, channels=CHANNELS, taps=4, *, seed=0) -> nn.Module:
    """A frozen static convolution, as under LoRA, whose taps are well off upstream's 0.02 init."""
    torch.manual_seed(seed)
    module = cls(channels, taps, layer_idx=0, conv_idx=0)
    nn.init.normal_(module.conv1d.weight, std=0.5)
    return module.requires_grad_(False)


def _hidden(batch=BATCH, tokens=TOKENS, channels=CHANNELS, dtype=BF16, *, cuda=True, seed=1) -> torch.Tensor:
    x = torch.randn(batch, tokens, channels, generator=torch.Generator().manual_seed(seed)).to(dtype)
    return x.as_subclass(CudaLike) if cuda else x


def _padding(batch=BATCH, tokens=TOKENS, dtype=torch.int64) -> torch.Tensor:
    """A right-padded batch's attention mask: the first row ends two tokens early."""
    mask = torch.ones(batch, tokens, dtype=dtype)
    mask[0, tokens - 2 :] = 0
    return mask


def _plain(t: torch.Tensor) -> torch.Tensor:
    return t.as_subclass(torch.Tensor)


def _assert_upstream_result(out, module, upstream, x, **kwargs) -> None:
    want = upstream(module, _plain(x), **kwargs)
    assert out.shape == want.shape and out.dtype == want.dtype
    assert torch.equal(_plain(out).detach(), want.detach()), "the fallback did not return upstream's result"


def _warnings(caplog) -> list[str]:
    return [record.getMessage() for record in caplog.records if record.name == family.__name__]


def _status_lines(caplog) -> list[str]:
    return [
        record.getMessage()
        for record in caplog.records
        if record.name == family.__name__ and record.levelno == logging.INFO
    ]


@pytest.mark.parametrize("weight_dtype", [FP32, BF16], ids=["fp32 weight", "bf16 weight"])
@pytest.mark.parametrize("masked", [False, True], ids=["no mask", "padding mask"])
@pytest.mark.parametrize(("cls", "upstream"), KERNEL_FAMILIES)
def test_a_frozen_cuda_call_runs_the_kernel_on_the_modules_weight_and_divisor(
    kernel_calls, weight_dtype, masked, cls, upstream
):
    """Red without the patch (upstream's forward never calls the kernel), or if the kernel got another weight or mask
    than the module's, or a divisor other than upstream's ``sqrt(K + 1)`` (three taps here, off the release's four)."""
    calls, sentinel = kernel_calls
    module = _convolution(cls, taps=3).to(weight_dtype)
    x = _hidden()
    mask = _padding() if masked else None
    assert module(x, conv_mask=mask) is sentinel
    ((called_x, weight, called_mask, divisor),) = calls
    assert called_x is x and called_mask is mask
    assert weight.shape == (CHANNELS, 3) and weight.data_ptr() == module.conv1d.weight.data_ptr()
    assert divisor == 2.0


def test_smalls_static_convolution_runs_upstream_on_a_call_minis_takes_to_the_kernel(
    kernel_calls, caplog, monkeypatch
):
    """Inkling-2-Small's static convolution of a row holding one document runs upstream's forward: on a frozen CUDA
    bf16 call that Mini's convolution of the same weight takes to the kernel, Small's consults neither the predicate
    nor the kernel and logs nothing. Red when Small's class takes Mini's forward; Mini's call is the control."""
    calls, sentinel = kernel_calls
    checked = []
    predicate = family.is_short_convolution_fusable
    monkeypatch.setattr(family, "is_short_convolution_fusable", lambda *a: checked.append(a) or predicate(*a))
    small, mini = _convolution(SMALL), _convolution(MINI)
    x = _hidden()
    with caplog.at_level(logging.WARNING, logger=family.__name__):
        out = small(x, conv_mask=_padding())
        assert len(calls) == len(checked) == 0
        assert mini(x, conv_mask=_padding()) is sentinel
        assert len(calls) == len(checked) == 1
    _assert_upstream_result(out, small, UPSTREAM_SHORT_CONVOLUTION_FORWARD, x, conv_mask=_padding())
    assert _warnings(caplog) == []


@pytest.mark.parametrize(("cls", "upstream"), KERNEL_FAMILIES)
def test_off_hopper_a_frozen_cuda_call_runs_upstream_silently(kernel_calls, caplog, monkeypatch, cls, upstream):
    """On a GPU other than Hopper the call the kernel takes on Hopper runs upstream's forward and logs nothing. Red
    when the predicate lets it through off Hopper, where the kernel is unverified."""
    monkeypatch.setattr(family, "is_hopper_process", lambda: False)
    calls, _ = kernel_calls
    module = _convolution(cls)
    x = _hidden()
    with caplog.at_level(logging.WARNING, logger=family.__name__):
        out = module(x, conv_mask=_padding())
    assert calls == []
    _assert_upstream_result(out, module, upstream, x, conv_mask=_padding())
    assert _warnings(caplog) == []


EXPECTED_FALLBACKS = (
    pytest.param(lambda: ((_hidden(cuda=False),), {}), id="cpu"),
    pytest.param(lambda: ((_hidden(batch=0),), {}), id="empty"),
    pytest.param(lambda: ((_hidden(),), {"cache": _PrefillCache()}), id="cached"),
)


@pytest.mark.parametrize("build", EXPECTED_FALLBACKS)
@pytest.mark.parametrize(("cls", "upstream"), KERNEL_FAMILIES)
def test_expected_fallbacks_run_upstream_silently(kernel_calls, caplog, build, cls, upstream):
    """Red if the predicate let one of these through (a kernel call) or logged it (a warning in every CPU run and
    every decoding step)."""
    calls, _ = kernel_calls
    module = _convolution(cls)
    args, kwargs = build()
    with caplog.at_level(logging.WARNING, logger=family.__name__):
        out = module(*args, **kwargs)
    assert calls == []
    _assert_upstream_result(out, module, upstream, *args, **kwargs)
    assert _warnings(caplog) == []


def _trained(module):
    module.conv1d.weight.requires_grad_(True)
    return (_hidden(),), {}


def _seq_idx(module):
    return (_hidden(),), {"seq_idx": torch.zeros(BATCH, TOKENS, dtype=torch.int32)}


def _bias(module):
    module.conv1d.bias = nn.Parameter(torch.randn(CHANNELS), requires_grad=False)
    return (_hidden(),), {}


def _accelerate_hook(module):
    module.conv1d._hf_hook = _AccelerateHook()
    return (_hidden(),), {}


def _wrapped_conv(module):
    wrapped = _WrappedConv(CHANNELS, CHANNELS, 4, groups=CHANNELS, padding=3, bias=False)
    wrapped.weight.data.copy_(module.conv1d.weight)
    module.conv1d = wrapped.requires_grad_(False)
    return (_hidden(),), {}


def _sharded_weight(module):
    module.conv1d.weight = _ShardedWeight(module.conv1d.weight.detach().clone(), requires_grad=False)
    return (_hidden(),), {}


def _five_taps(module):
    module.conv1d = nn.Conv1d(CHANNELS, CHANNELS, 5, groups=CHANNELS, padding=4, bias=False).requires_grad_(False)
    return (_hidden(),), {}


def _fp16_input(module):
    return (_hidden(dtype=torch.float16),), {}


def _bool_mask(module):
    return (_hidden(),), {"conv_mask": _padding(dtype=torch.bool)}


def _float_mask(module):
    return (_hidden(),), {"conv_mask": _padding(dtype=FP32)}


def _channel_major(module):
    return (_hidden().transpose(1, 2).contiguous().transpose(1, 2),), {}


def _broadcast_token(module):
    return (_hidden(tokens=1).expand(BATCH, TOKENS, CHANNELS),), {}


def _one_channel_view(module):
    """Channels at unit stride and tokens two apart, which upstream's fp32 copy of one channel puts at unit stride."""
    module.conv1d = nn.Conv1d(1, 1, 4, padding=3, bias=False).requires_grad_(False)
    return (_hidden(channels=2)[..., :1],), {}


UNEXPECTED_FALLBACKS = (
    pytest.param(_trained, "a trained weight", id="trained weight"),
    pytest.param(_seq_idx, "a seq_idx", id="seq_idx"),
    pytest.param(_bias, "a convolution bias", id="bias"),
    pytest.param(_accelerate_hook, "an accelerate hook", id="accelerate hook"),
    pytest.param(_wrapped_conv, "a conv1d of type _WrappedConv", id="wrapped conv1d"),
    pytest.param(_sharded_weight, "not a plain parameter", id="sharded weight"),
    pytest.param(_five_taps, "a weight of shape (32, 1, 5)", id="five taps"),
    pytest.param(_fp16_input, "an input in torch.float16", id="fp16 input"),
    pytest.param(_bool_mask, "a conv_mask of shape (2, 7) in torch.bool", id="bool mask"),
    pytest.param(_float_mask, "a conv_mask of shape (2, 7) in torch.float32", id="float mask"),
    pytest.param(_channel_major, "its channel-first kernel", id="channel-major input"),
    pytest.param(_broadcast_token, "its channel-first kernel", id="one token broadcast"),
    pytest.param(_one_channel_view, "its channel-first kernel", id="one-channel view"),
)


@pytest.mark.parametrize(("build", "reason"), UNEXPECTED_FALLBACKS)
@pytest.mark.parametrize(("cls", "upstream"), KERNEL_FAMILIES)
def test_unexpected_fallbacks_run_upstream_and_warn_once(kernel_calls, caplog, build, reason, cls, upstream):
    """Red if the kernel took a call it would get wrong (it computes no weight gradient, reads no seq_idx, adds no
    bias, fires no hook and takes two to four taps of a plain Conv1d weight, a bf16 or fp32 input on which upstream
    runs causal-conv1d's channel-last kernel and an int64 mask), or if the reason went unlogged or logged per call."""
    calls, _ = kernel_calls
    module = _convolution(cls)
    args, kwargs = build(module)
    with caplog.at_level(logging.WARNING, logger=family.__name__):
        out = module(*args, **kwargs)
        module(*args, **kwargs)
    assert calls == []
    _assert_upstream_result(out, module, upstream, *args, **kwargs)
    warnings = _warnings(caplog)
    assert len(warnings) == 1 and reason in warnings[0], warnings


def _package_missing(monkeypatch, modeling):
    _capture(monkeypatch, modeling, None)


def _wrapped_capture(monkeypatch, modeling):
    capture = modeling.causal_conv1d_fn
    monkeypatch.setattr(modeling, "causal_conv1d_fn", functools.wraps(capture)(lambda *a, **k: capture(*a, **k)))


def _exporting(monkeypatch, modeling):
    monkeypatch.setattr(hub_kernels, "is_torchdynamo_exporting", lambda: True)


UPSTREAM_ON_TORCH = (
    pytest.param(_package_missing, id="causal-conv1d not installed"),
    pytest.param(_wrapped_capture, id="a wrapper the factory did not return"),
    pytest.param(_exporting, id="torch.export trace"),
)


@pytest.mark.parametrize("on_torch", UPSTREAM_ON_TORCH)
@pytest.mark.parametrize(("cls", "upstream"), KERNEL_FAMILIES)
def test_a_call_upstream_runs_on_torchs_conv1d_runs_upstream_and_warns_once(
    kernel_calls, caplog, monkeypatch, on_torch, cls, upstream
):
    """The kernel reproduces causal-conv1d's bits. Red if a call reached it where upstream's ``causal_conv1d_fn`` runs
    torch's conv1d (or the capture behind it cannot be read), or the reason went unlogged or logged per call; the
    premise is that the same call takes the kernel where upstream runs the package."""
    calls, sentinel = kernel_calls
    module = _convolution(cls)
    x = _hidden()
    assert module(x) is sentinel, "premise: the call takes the kernel where upstream runs causal-conv1d"
    with monkeypatch.context() as patch, caplog.at_level(logging.WARNING, logger=family.__name__):
        on_torch(patch, sys.modules[cls.__module__])
        out = module(x)
        module(x)
        _assert_upstream_result(out, module, upstream, x)
    assert len(calls) == 1
    warnings = _warnings(caplog)
    assert len(warnings) == 1 and "causal_conv1d_fn that runs torch's conv1d" in warnings[0], warnings


CHANNEL_LAST_LAYOUTS = (
    pytest.param(lambda: _hidden(channels=2 * CHANNELS)[..., :CHANNELS], id="view with gaps"),
    pytest.param(lambda: _hidden().transpose(0, 1).contiguous().transpose(0, 1), id="interleaved rows"),
    pytest.param(lambda: _hidden(tokens=1), id="one token"),
)


@pytest.mark.parametrize("build", CHANNEL_LAST_LAYOUTS)
@pytest.mark.parametrize(("cls", "upstream"), KERNEL_FAMILIES)
def test_inputs_upstream_runs_on_the_channel_last_kernel_take_the_kernel(kernel_calls, build, cls, upstream):
    """Control for the layout fallbacks: red if the predicate refused an input of more than one channel at unit
    stride with tokens further apart, on which upstream runs causal-conv1d's channel-last kernel."""
    calls, sentinel = kernel_calls
    x = build()
    assert _convolution(cls)(x) is sentinel
    assert calls[0][0] is x


@contextmanager
def _cuda_autocast():
    """CUDA autocast's flag, which ``torch.autocast`` will not set on a host without CUDA."""
    torch.set_autocast_enabled("cuda", True)
    try:
        yield
    finally:
        torch.set_autocast_enabled("cuda", False)


@pytest.mark.parametrize(("cls", "upstream"), KERNEL_FAMILIES)
def test_a_call_under_autocast_runs_upstream_and_warns_once(kernel_calls, caplog, cls, upstream):
    """Where causal-conv1d is absent, upstream's convolution is torch's conv1d, which autocast runs in its dtype. Red
    if the predicate ignored autocast; the premise is that the same call outside it takes the kernel."""
    calls, sentinel = kernel_calls
    module = _convolution(cls)
    x = _hidden()
    with caplog.at_level(logging.WARNING, logger=family.__name__), _cuda_autocast():
        out = module(x)
        module(x)
    assert calls == []
    _assert_upstream_result(out, module, upstream, x)
    warnings = _warnings(caplog)
    assert len(warnings) == 1 and "an active autocast" in warnings[0], warnings
    assert module(x) is sentinel and len(calls) == 1


@pytest.mark.parametrize(("cls", "upstream"), KERNEL_FAMILIES)
def test_hooks_fire_alike_on_either_path(kernel_calls, monkeypatch, cls, upstream):
    """Upstream reads ``conv1d``'s weight without calling the module, so a hook on ``conv1d`` fires on neither path
    and one on the convolution fires on both: the predicate checks accelerate's hook alone, which upstream's forward
    fires itself. Red if upstream's forward called ``conv1d``, whose hooks would then fire where the kernel's do not,
    or if the patched forward skipped the convolution's own hooks."""
    calls, sentinel = kernel_calls
    module = _convolution(cls)
    fired = {"conv1d": 0, "convolution": 0}

    def counter(name):
        def hook(*_):
            fired[name] += 1

        return hook

    module.conv1d.register_forward_pre_hook(counter("conv1d"))
    module.conv1d.register_forward_hook(counter("conv1d"))
    module.register_forward_hook(counter("convolution"))
    x = _hidden()
    assert module(x) is sentinel and len(calls) == 1
    monkeypatch.setenv(KNOB, "0")
    _assert_upstream_result(module(x), module, upstream, x)
    assert fired == {"conv1d": 0, "convolution": 2}


@pytest.mark.parametrize(("cls", "upstream"), KERNEL_FAMILIES)
def test_the_knob_off_runs_upstream(kernel_calls, caplog, monkeypatch, cls, upstream):
    """Red if the knob stopped reaching the dispatch: this call takes the kernel with it on."""
    calls, _ = kernel_calls
    monkeypatch.setenv(KNOB, "0")
    module = _convolution(cls)
    x = _hidden()
    with caplog.at_level(logging.WARNING, logger=family.__name__):
        out = module(x, conv_mask=_padding())
    assert not family.uses_short_convolution_kernels()
    assert calls == []
    _assert_upstream_result(out, module, upstream, x, conv_mask=_padding())
    assert _warnings(caplog) == []


DOCUMENTS = (3, 1, 2, 6)


@pytest.mark.parametrize(("cls", "upstream"), FAMILIES)
def test_a_packed_row_stops_its_taps_at_each_document_on_either_knob(kernel_calls, monkeypatch, cls, upstream):
    """A packed row never takes the kernel: each document's output is upstream's for that document alone (in fp32,
    up to the rounding of the removed terms), the same bits with the knob on and off. Red if the kernel took the row,
    which would read across documents; the premise is that reading the row as one document differs."""
    calls, _ = kernel_calls
    module = _convolution(cls)
    positions = torch.cat([torch.arange(n) for n in DOCUMENTS]).unsqueeze(0)
    x = _hidden(batch=1, tokens=sum(DOCUMENTS), dtype=FP32)
    alone = torch.cat([upstream(module, part) for part in _plain(x).split(DOCUMENTS, dim=1)], dim=1)
    outputs = {}
    for knob in ("1", "0"):
        monkeypatch.setenv(KNOB, knob)
        module.document_positions = positions
        outputs[knob] = _plain(module(x))
    assert calls == []
    assert torch.equal(outputs["1"], outputs["0"])
    torch.testing.assert_close(outputs["1"], alone, rtol=0, atol=1e-5)
    assert (upstream(module, _plain(x)) - alone).abs().max() > 1e-2, "premise: the row read as one document differs"


def test_rows_that_restart_or_share_a_restarting_row_are_refused(kernel_calls):
    """The convolutions stop their taps at document starts on one ``[1, N]`` row only."""
    calls, _ = kernel_calls
    module = _convolution()
    module.document_positions = torch.tensor([[0, 1, 2, 0, 1, 2, 3], list(range(TOKENS))])
    with pytest.raises(ValueError, match=r"position_ids of shape \(2, 7\) restart inside a row"):
        module(_hidden())
    module.document_positions = torch.tensor([[0, 1, 2, 0, 1, 2, 3]])
    with pytest.raises(ValueError, match="A batch of 2 rows shares one position_ids row that restarts"):
        module(_hidden())
    assert calls == []


@pytest.mark.parametrize("knob", ["1", "0"])
def test_a_later_row_that_restarts_is_refused_on_either_knob(kernel_calls, monkeypatch, knob):
    """Every row is read for a restart, not the first alone, which holds one document here: red if the second row's
    documents reached the kernel, which would read across them."""
    calls, _ = kernel_calls
    monkeypatch.setenv(KNOB, knob)
    module = _convolution()
    module.document_positions = torch.tensor([list(range(TOKENS)), [0, 1, 2, 0, 1, 2, 3]])
    with pytest.raises(ValueError, match=r"position_ids of shape \(2, 7\) restart inside a row"):
        module(_hidden())
    assert calls == []


def test_rows_holding_one_document_take_the_kernel_with_their_positions_set(kernel_calls):
    """A full-sequence forward sets every convolution's positions; rows that do not restart run on the kernel."""
    calls, _ = kernel_calls
    module = _convolution()
    for positions in (torch.arange(TOKENS).unsqueeze(0), torch.arange(TOKENS).expand(BATCH, TOKENS)):
        module.document_positions = positions
        module(_hidden())
    assert len(calls) == 2


def test_crossing_taps_name_each_lag_whose_source_is_the_previous_document():
    """``position < lag <= index``, per lag, cached per kernel size on the tensor."""
    positions = torch.tensor([[0, 1, 2, 0, 0, 1, 2, 3]])
    taps = family.crossing_taps(positions, 4)
    assert [(lag, tokens.tolist()) for lag, tokens in taps] == [(1, [3, 4]), (2, [3, 4, 5]), (3, [3, 4, 5, 6])]
    assert family.crossing_taps(positions, 4) is taps
    assert family.crossing_taps(torch.arange(8).unsqueeze(0), 4) == ()


def test_the_family_patches_register_the_warmup_once():
    """Red if ``apply_inkling2_patches`` stopped registering it, or registered it only on a first call."""
    apply_inkling2_patches()
    assert kernel_warmups._warmups.count(family.warm_short_convolutions) == 1


def _record_warmups(monkeypatch) -> list[tuple]:
    """A CUDA device the host lacks, with the kernel warm-up recording what it would compile."""
    calls = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(family, "warm_causal_depthwise_conv_kernels", lambda *arguments: calls.append(arguments))
    return calls


def _convolutions() -> nn.Module:
    """Convolutions as a model holds them: two at the release's fp32 pin sharing one variant set, a bf16 one of three
    taps, one of five taps the kernel does not take, and Inkling-2-Small's of another width, which runs upstream's
    forward and so compiles nothing."""
    return nn.ModuleList(
        [
            _convolution(MINI, channels=64),
            _convolution(MINI, channels=64, seed=1),
            _convolution(MINI, channels=48, taps=3).to(BF16),
            _convolution(MINI, channels=80, taps=5),
            _convolution(SMALL, channels=96),
        ]
    )


@pytest.mark.parametrize("device", ["cpu", "meta"])
def test_the_warmup_compiles_each_variant_the_convolutions_can_meet(monkeypatch, caplog, device):
    """An fp32 weight meets bf16 and fp32 inputs, and under FSDP2's mixed precision a bf16 unsharded weight; a bf16
    weight meets bf16 only. Red if a variant a step can launch went unwarmed, a variant was warmed per module, for taps
    the kernel refuses or for Inkling-2-Small's convolution, the warm-up read weights it cannot on meta, or the load
    said nothing."""
    warmed = _record_warmups(monkeypatch)
    with torch.device(device):
        model = _convolutions()
    with caplog.at_level(logging.INFO, logger=family.__name__):
        family.warm_short_convolutions(model)
    expected = [(CUDA0, x, w, 4, 64) for x in (BF16, FP32) for w in (BF16, FP32)] + [(CUDA0, BF16, BF16, 3, 48)]
    assert sorted(warmed, key=str) == sorted(expected, key=str)
    lines = _status_lines(caplog)
    assert len(lines) == 1 and "causal depthwise convolution kernel" in lines[0] and "5 warm-up calls" in lines[0]


@pytest.mark.parametrize(
    "case",
    [
        "HALO_SHORT_CONVOLUTION_KERNELS=0",
        "no CUDA device",
        "a GPU other than Hopper (SM90)",
        "causal_conv1d_fn runs torch's conv1d",
        "no convolution",
    ],
)
def test_the_warmup_does_nothing_off_or_without_a_convolution(monkeypatch, caplog, case):
    """Red if a kernel no call can take compiled (switched off, no CUDA device, a GPU other than Hopper, or upstream's
    convolution on torch's conv1d), or the load said nothing about why it is off; a model without a static convolution
    is another family's, about which the line stays silent."""
    warmed = _record_warmups(monkeypatch)
    model = _convolutions()
    if case == "HALO_SHORT_CONVOLUTION_KERNELS=0":
        monkeypatch.setenv(KNOB, "0")
    elif case == "no CUDA device":
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    elif case == "a GPU other than Hopper (SM90)":
        monkeypatch.setattr(family, "is_hopper_process", lambda: False)
    elif case == "causal_conv1d_fn runs torch's conv1d":
        for modeling in (inkling2_modeling, inkling2_loop_modeling):
            _capture(monkeypatch, modeling, None)
    else:
        model = nn.Linear(2, 2)
    with caplog.at_level(logging.INFO, logger=family.__name__):
        family.warm_short_convolutions(model)
    assert warmed == []
    lines = _status_lines(caplog)
    if case == "no convolution":
        assert lines == []
    else:
        assert len(lines) == 1 and "upstream's forward" in lines[0] and case in lines[0], lines


def test_the_warmup_skips_the_convolutions_whose_upstream_runs_torchs_conv1d(monkeypatch, caplog):
    """A convolution whose modeling module runs torch's conv1d beside Mini's own: only Mini's are warmed, the
    foreign one's 112-channel variants left out. Red if the warm-up compiled for a convolution whose calls run
    upstream's forward, or skipped every convolution for one such module."""
    warmed = _record_warmups(monkeypatch)
    model = nn.ModuleList([*_convolutions(), _convolution(_ForeignConvolution, channels=112)])
    with caplog.at_level(logging.INFO, logger=family.__name__):
        family.warm_short_convolutions(model)
    expected = [(CUDA0, x, w, 4, 64) for x in (BF16, FP32) for w in (BF16, FP32)] + [(CUDA0, BF16, BF16, 3, 48)]
    assert sorted(warmed, key=str) == sorted(expected, key=str)
    lines = _status_lines(caplog)
    assert len(lines) == 1 and "5 warm-up calls" in lines[0], lines


def test_a_model_holding_smalls_convolutions_alone_warms_and_logs_nothing(monkeypatch, caplog):
    """Inkling-2-Small's static convolutions run upstream's forward, so a model of them compiles nothing and says
    nothing, as another family's. Red if the warm-up read them; Mini's of the same widths are the control that these
    convolutions warm on Mini."""
    warmed = _record_warmups(monkeypatch)
    widths = ((64, 4), (48, 3))
    with caplog.at_level(logging.INFO, logger=family.__name__):
        family.warm_short_convolutions(nn.ModuleList([_convolution(SMALL, c, t) for c, t in widths]))
        assert warmed == [] and _status_lines(caplog) == []
        family.warm_short_convolutions(nn.ModuleList([_convolution(MINI, c, t) for c, t in widths]))
    assert warmed and len(_status_lines(caplog)) == 1


def _grad_dependent_reason(original):
    def reason(*arguments):
        return original(*arguments) or (None if torch.is_grad_enabled() else family._EXPECTED_FALLBACK)

    return reason


@pytest.mark.parametrize(("cls", "upstream"), KERNEL_FAMILIES)
def test_the_dispatch_is_the_same_with_and_without_grad(kernel_calls, monkeypatch, cls, upstream):
    """A reentrant checkpoint runs a layer's first pass under ``no_grad`` and its recompute with grad: both must take
    one path, or the recompute's activations differ from the ones the forward used. Red if the dispatch read grad
    mode, as the control's predicate does."""
    calls, _ = kernel_calls
    module = _convolution(cls)

    def taken(build) -> list[bool]:
        verdicts = []
        for mode in (torch.no_grad, torch.enable_grad):
            before = len(calls)
            with mode():
                module(build().detach().requires_grad_())
            verdicts.append(len(calls) > before)
        return verdicts

    assert taken(_hidden) == [True, True]
    assert taken(lambda: _hidden(cuda=False)) == [False, False]
    monkeypatch.setattr(family, "_unfusable_reason", _grad_dependent_reason(family._unfusable_reason))
    assert taken(_hidden) == [False, True]


def _reversed_taps(x, weight, mask, divisor):
    """A kernel stand-in reading the taps in reverse, the injected error: upstream's form in torch otherwise."""
    h = _plain(x).float()
    context = h if mask is None else h * mask[:, :, None]
    taps = weight.shape[-1]
    padded = F.pad(context.transpose(1, 2), (taps - 1, 0))
    out = F.conv1d(padded, weight.flip(-1).float().unsqueeze(1), groups=h.shape[-1]).transpose(1, 2)
    return ((out + h) / divisor).to(x.dtype)


def test_a_cpu_model_matches_with_the_knob_on_and_off(monkeypatch):
    """Model level: on CPU the patched forward is upstream's, so logits and gradients agree bit for bit. Red if the
    predicate sent a CPU call to the kernel, which cannot launch there; the control routes every call to a stand-in
    reading the taps in reverse and the logits move."""

    def run(knob: str):
        monkeypatch.setenv(KNOB, knob)
        torch.manual_seed(0)
        model = tiny_family_model(TINY_MOE_FAMILIES["inkling2_loop_text"])
        for name, param in model.named_parameters():
            if name.endswith("conv1d.weight"):
                nn.init.normal_(param, std=0.5)
                param.requires_grad_(False)
        input_ids = torch.randint(0, model.config.vocab_size, (2, 9), generator=torch.Generator().manual_seed(1))
        logits = model(input_ids=input_ids).logits
        logits.float().square().mean().backward()
        return logits.detach(), {n: p.grad for n, p in model.named_parameters() if p.grad is not None}

    (on_logits, on_grads), (off_logits, off_grads) = run("1"), run("0")
    assert torch.equal(on_logits, off_logits)
    assert on_grads and on_grads.keys() == off_grads.keys()
    assert all(torch.equal(on_grads[n], off_grads[n]) for n in on_grads)
    monkeypatch.setattr(family, "_unfusable_reason", lambda *_: None)
    monkeypatch.setattr(family, "causal_depthwise_conv", _reversed_taps)
    control_logits, _ = run("1")
    assert not torch.equal(control_logits, off_logits)


def _operands(**changes) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    operands = {"x": _hidden(cuda=False), "weight": torch.randn(CHANNELS, 4), "mask": _padding()} | changes
    return operands["x"], operands["weight"], operands["mask"]


REFUSED = (
    pytest.param({"x": torch.randn(TOKENS, CHANNELS)}, id="2-d input"),
    pytest.param({"weight": torch.randn(CHANNELS, 5)}, id="five taps"),
    pytest.param({"weight": torch.randn(CHANNELS, 1, 4)}, id="3-d weight"),
    pytest.param({"weight": torch.randn(CHANNELS + 1, 4)}, id="other width"),
    pytest.param({"x": _hidden(cuda=False, dtype=torch.float16)}, id="fp16 input"),
    pytest.param({"weight": torch.randn(CHANNELS, 4, dtype=torch.float16)}, id="fp16 weight"),
    pytest.param({"mask": _padding(dtype=torch.bool)}, id="bool mask"),
    pytest.param({"mask": _padding(tokens=TOKENS - 1)}, id="short mask"),
    pytest.param({"mask": _padding(batch=BATCH + 1)}, id="other batch"),
)


@pytest.mark.parametrize("changes", REFUSED)
def test_the_kernel_refuses_operands_outside_what_its_test_proves(changes):
    with pytest.raises(ValueError, match="causal_depthwise_conv takes"):
        kernels.causal_depthwise_conv(*_operands(**changes), 2.0)


def test_the_kernel_refuses_a_weight_taking_a_gradient():
    x, weight, mask = _operands()
    with pytest.raises(ValueError, match="computes no weight gradient"):
        kernels.causal_depthwise_conv(x, weight.requires_grad_(), mask, 2.0)


def test_the_divisor_is_the_fp32_reciprocal_torch_cuda_multiplies_by():
    """A division by a Python scalar on CUDA multiplies by ``1.0f / (float)divisor``, computed on the host: at
    ``sqrt(5)``, the value the GPU probe measured."""
    assert fp32_reciprocal(math.sqrt(5)) == float.fromhex("0x1.c9f25cp-2")
    assert fp32_reciprocal(4) == 0.25
    assert fp32_reciprocal(1e39) == 0.0


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
