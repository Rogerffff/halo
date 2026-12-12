#!/usr/bin/env python
"""Inkling-2-Mini's message gate behind ``HALO_INKLING2_MESSAGE_GATE_KERNELS``, each kernel launch run as its torch
form so the real autograd functions run on CPU: the knob, every call that falls back and why, the kernel path against
the stock forward bit for bit (output and every gradient, under autocast, adapters, checkpointing, in the tiny Mini),
the autograd premises its backward rests on, CPU runs that never reach a kernel, and the load-time warm-up. The
launches themselves run in ``tests/gpu/kernels/test_tanh_gated_mix.py``."""

import pytest
import torch
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling
from peft import LoraConfig, get_peft_model, inject_adapter_in_model

from halo.kernels import tanh_gated_mix as kernels
from halo.kernels.tanh_gated_mix import has_row_stride, tanh_gated_mix, unit_rms_concat
from halo.kernels.unweighted_rms_norm import row_rstd
from halo.model_loading import finalization
from halo.model_loading.finalization import finalize_loaded_model
from halo.models import kernel_warmups
from halo.models.families import inkling2 as inkling2_family
from halo.models.families import inkling2_message_gate as family
from halo.models.families.inkling2 import apply_inkling2_patches
from halo.models.families.inkling2_message_gate import (
    find_message_gate_layout,
    fused_message_gate_forward,
    is_message_gate_fusable,
    uses_message_gate_kernels,
    warm_message_gate,
)
from tests.common.fake_cuda import CudaLike
from tests.common.inkling2 import TINY_INKLING2_LOOP_TEXT, tiny_inkling2_loop_config
from tests.common.rank_log import logged_messages
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model
from tests.cpu.models.inkling2_excitation import excite_fused_paths
from tests.cpu.models.tanh_gated_mix_reference import (
    TORCH_LAUNCH_FORMS,
    autograd_norm_gradients,
    build_message_gate,
    message_gate_inputs,
    stock_message_gate_forward,
    stock_tanh_gated_mix,
)

KNOB = "HALO_INKLING2_MESSAGE_GATE_KERNELS"
SHARED_KNOB = "HALO_INKLING2_MESSAGE_GATE_SHARED_HIDDEN_NORM"
# Not device 0, so a warm-up placed by the gates' device, or by a default, misses it.
CURRENT_DEVICE = 3
HIDDEN, RANK, BATCH, SEQ = 24, 8, 2, 5
EPS = 1e-6
# (down_proj, gate projections): the main row's cast weights, fp32 masters, upstream's own pins.
PROJECTION_DTYPES = {
    "bf16": (torch.bfloat16, torch.bfloat16),
    "fp32": (torch.float32, torch.float32),
    "mixed": (torch.bfloat16, torch.float32),
}
GATE_PROJECTIONS = ("down_proj", "forget_gate_proj", "message_gate_proj")
INPUT_GRADIENTS = ("source", "messages")
LORA_RANK = 4


@pytest.fixture(autouse=True)
def _patched(monkeypatch):
    # The kernels serve Hopper alone: the calls here report CUDA on a Hopper device unless a test says otherwise.
    monkeypatch.setattr(family, "is_hopper_process", lambda: True)
    apply_inkling2_patches()


@pytest.fixture
def gate():
    return build_message_gate(HIDDEN, RANK, torch.float32, torch.float32)


def _leaves(layout: str = "full", dtype=torch.float32, scale=(1.0, 1.0)):
    source, messages, _, _ = message_gate_inputs(BATCH, SEQ, HIDDEN, layout, dtype=dtype, scale=scale)
    return source.requires_grad_(), messages.requires_grad_()


def _views(layout: str, source: torch.Tensor, messages: torch.Tensor):
    """``(h, m)`` as the looped layer of ``layout`` cuts them from its tensors."""
    return (source.unbind(-2)[1] if layout == "full" else source), messages.unbind(-2)[2]


def _run(forward, gate, layout: str, source: torch.Tensor, messages: torch.Tensor):
    """Output and the gradients of the input sources and the gate's trainable weights, for a fixed cotangent."""
    gate.zero_grad(set_to_none=True)
    source, messages = (t.detach().clone().requires_grad_() for t in (source, messages))
    out = forward(gate, *_views(layout, source, messages))
    cotangent = torch.randn(out.shape, generator=torch.Generator().manual_seed(7), dtype=out.dtype)
    out.backward(cotangent)
    grads = {"source": source.grad, "messages": messages.grad}
    grads |= {name: p.grad for name, p in gate.named_parameters() if p.grad is not None}
    return out.detach(), grads


def _assert_same_bits(actual: tuple, expected: tuple, label: str) -> None:
    (out, grads), (expected_out, expected_grads) = actual, expected
    assert grads.keys() == expected_grads.keys(), label
    assert torch.equal(out, expected_out), f"{label}: output"
    for name, grad in expected_grads.items():
        assert torch.equal(grads[name], grad), f"{label}: {name} gradient"


def test_the_knob_is_on_by_default_and_read_per_call(monkeypatch):
    monkeypatch.delenv(KNOB, raising=False)
    assert uses_message_gate_kernels()
    for value, expected in (("1", True), ("0", False), ("true", True), ("off", False)):
        monkeypatch.setenv(KNOB, value)
        assert uses_message_gate_kernels() is expected


def _row_layouts():
    base = torch.zeros(3, 5, 4 * HIDDEN)
    return {
        "contiguous": (torch.zeros(3, 5, HIDDEN), True),
        "row stride 4H": (base.view(3, 5, 4, HIDDEN).unbind(-2)[2], True),
        "row stride 3H": (torch.zeros(3, 5, 3, HIDDEN).unbind(-2)[1], True),
        "one row, any stride": (base[:1, :1, :HIDDEN], True),
        "expanded rows": (torch.zeros(HIDDEN).expand(3, 5, HIDDEN), True),
        "a vector": (torch.zeros(HIDDEN), True),
        "transposed batch and sequence": (torch.zeros(5, 3, HIDDEN).transpose(0, 1), False),
        "column stride 2": (base[..., ::2], False),
        "a scalar": (torch.zeros(()), False),
    }


@pytest.mark.parametrize("name", list(_row_layouts()))
def test_a_row_stride_is_exactly_what_a_copy_free_row_view_needs(name):
    """``has_row_stride`` is the layout the kernels read: where it holds, the rows view without a copy at one stride;
    where it fails on a unit column stride, torch refuses that view. A rule drifting from torch's would hand a kernel
    a copy or a wrong stride."""
    x, expected = _row_layouts()[name]
    assert has_row_stride(x) is expected
    if expected:
        rows = x.view(-1, x.shape[-1])
        assert rows.data_ptr() == x.data_ptr() and rows.stride(1) == 1
    elif x.dim() > 0 and x.stride(-1) == 1:
        with pytest.raises(RuntimeError):
            x.view(-1, x.shape[-1])


class _SubclassedNorm(inkling2_loop_modeling.Inkling2LoopUnweightedRMSNorm):
    pass


class _WrapperTensor(CudaLike):
    """A subclass with a dispatch of its own, as DTensor and FakeTensor are: it holds no storage a kernel reads."""

    @classmethod
    def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
        return func(*args, **(kwargs or {}))


def _cuda_views():
    """``(h, m)`` of the full layer, reporting CUDA, so every check past the device's is reached on CPU."""
    return tuple(t.as_subclass(CudaLike) for t in _views("full", *_leaves()))


def _subclassed_norm(gate, h, m):
    gate.norm.__class__ = _SubclassedNorm
    return h, m


def _norm_hook(register):
    def mutate(gate, h, m):
        register(gate.norm)
        return h, m

    return mutate


def _fp64_down_proj(gate, h, m):
    gate.down_proj.double()
    return h, m


@pytest.mark.parametrize(
    ("mutate", "reason"),
    [
        (_subclassed_norm, "_SubclassedNorm norm"),
        (_norm_hook(lambda norm: norm.register_forward_hook(lambda *_: None)), "hook on the gate's norm"),
        (_norm_hook(lambda norm: norm.register_forward_pre_hook(lambda *_: None)), "hook on the gate's norm"),
        (_norm_hook(lambda norm: norm.register_full_backward_hook(lambda *_: None)), "hook on the gate's norm"),
        (_norm_hook(lambda norm: norm.register_full_backward_pre_hook(lambda *_: None)), "hook on the gate's norm"),
        (lambda gate, h, m: (h, m[:, :-1]), family._EXPECTED_FALLBACK),
        (lambda gate, h, m: (h.as_subclass(_WrapperTensor), m), "tensor subclass with its own dispatch"),
        (lambda gate, h, m: (h.bfloat16(), m), "not upcast to fp32"),
        (lambda gate, h, m: (h.transpose(0, 1), m.transpose(0, 1)), "share no one stride"),
        (_fp64_down_proj, "down_proj weight in torch.float64"),
        (lambda gate, h, m: (h[:, :0], m[:, :0]), family._EXPECTED_FALLBACK),
        (lambda gate, h, m: tuple(t.as_subclass(torch.Tensor) for t in (h, m)), family._EXPECTED_FALLBACK),
        (lambda gate, h, m: (h.as_subclass(torch.Tensor).bfloat16(), m), family._EXPECTED_FALLBACK),
        (_norm_hook(lambda norm: norm.register_forward_hook(lambda *_: None)), None),
    ],
    ids=[
        "subclassed-norm",
        "norm-forward-hook",
        "norm-forward-pre-hook",
        "norm-backward-hook",
        "norm-backward-pre-hook",
        "mismatched-message",
        "tensor-subclass",
        "bf16-input",
        "no-row-stride",
        "fp64-down-proj",
        "empty",
        "cpu",
        "cpu-before-dtype",
        "cpu-before-norm",
    ],
)
def test_every_unservable_call_names_its_reason(gate, mutate, reason):
    """Each branch of the applicability check, on inputs reporting CUDA; the expected cases come first, so a CPU call
    returns the expected reason whatever else it holds (``None`` here: the hooked gate on plain CPU tensors). A branch
    that no longer fires lets that call reach a kernel that cannot serve it."""
    h, m = mutate(gate, *_cuda_views())
    if reason is None:
        h, m = (t.as_subclass(torch.Tensor) for t in (h, m))
        assert family._unfusable_reason(gate, h, m) == family._EXPECTED_FALLBACK
    else:
        assert reason in family._unfusable_reason(gate, h, m)


def test_a_servable_call_has_no_reason(gate):
    assert family._unfusable_reason(gate, *_cuda_views()) is None


def test_off_hopper_a_servable_call_runs_the_eager_forward_silently(gate, monkeypatch):
    """On a GPU other than Hopper a call the kernels serve on Hopper is an expected fallback: the eager forward, no
    log. Red when the check admits it off Hopper, where the kernels are unverified."""
    monkeypatch.setattr(family, "is_hopper_process", lambda: False)
    monkeypatch.setattr(family, "_warned_fallbacks", set())
    monkeypatch.setattr(family, "is_global_main_process", lambda: True)
    h, m = _cuda_views()
    assert family._unfusable_reason(gate, h, m) == family._EXPECTED_FALLBACK
    with logged_messages(family.logger) as messages:
        assert not is_message_gate_fusable(gate, h, m)
    assert messages == []


def _refuse_to_read(name: str):
    def read(*_):
        raise AssertionError(f"the applicability check read {name}")

    return read


@pytest.mark.parametrize(
    "make_input",
    [lambda h: h, lambda h: h.bfloat16(), lambda h: h[:, :0], lambda h: h.as_subclass(torch.Tensor)],
    ids=["servable", "bf16", "empty", "cpu"],
)
def test_the_applicability_check_reads_neither_grad_mode_nor_autocast(gate, monkeypatch, make_input):
    """A reentrant checkpoint runs its first pass under ``no_grad`` and its recompute with grad: the two must take one
    path, or the recompute's bits differ from the pass whose activations it replaces. The verdict is the same in every
    mode, and the check never asks for either state. Reading ``torch.is_grad_enabled`` in it fails here."""
    h, m = (make_input(t) for t in _cuda_views())
    contexts = {
        "grad": torch.enable_grad,
        "no_grad": torch.no_grad,
        "inference": torch.inference_mode,
        "autocast": lambda: torch.autocast("cpu", dtype=torch.bfloat16),
    }
    verdicts = {}
    for name, context in contexts.items():
        with context():
            verdicts[name] = family._unfusable_reason(gate, h, m)
    assert len(set(verdicts.values())) == 1, verdicts
    for name in ("is_grad_enabled", "is_inference_mode_enabled", "is_autocast_enabled", "get_autocast_dtype"):
        monkeypatch.setattr(torch, name, _refuse_to_read(name))
    assert family._unfusable_reason(gate, h, m) == verdicts["grad"]


def test_the_knob_gates_a_servable_call(gate, monkeypatch):
    monkeypatch.setattr(family, "_unfusable_reason", lambda *_: None)
    h, m = _views("full", *_leaves())
    monkeypatch.setenv(KNOB, "0")
    assert not is_message_gate_fusable(gate, h, m)
    monkeypatch.setenv(KNOB, "1")
    assert is_message_gate_fusable(gate, h, m)


def test_an_unexpected_reason_logs_once_and_a_cpu_call_never(gate, monkeypatch):
    monkeypatch.setattr(family, "_warned_fallbacks", set())
    monkeypatch.setattr(family, "is_global_main_process", lambda: True)
    monkeypatch.setenv(KNOB, "1")
    h, m = _cuda_views()
    gate.norm.register_forward_hook(lambda *_: None)
    with logged_messages(family.logger) as messages:
        assert not is_message_gate_fusable(gate, h.as_subclass(torch.Tensor), m.as_subclass(torch.Tensor))
        assert messages == [], "a CPU call logged"
        assert not is_message_gate_fusable(gate, h, m)
        assert not is_message_gate_fusable(gate, h, m)
    assert len(messages) == 1 and "hook on the gate's norm" in messages[0]


@pytest.mark.parametrize(
    ("forget", "gain", "reason"),
    [
        (torch.zeros(BATCH, SEQ, HIDDEN), torch.zeros(BATCH, SEQ, HIDDEN, dtype=torch.bfloat16), "returning"),
        (torch.zeros(BATCH, SEQ, HIDDEN, dtype=torch.float64),) * 2 + ("returning torch.float64",),
        (torch.zeros(BATCH, SEQ, HIDDEN).as_subclass(_WrapperTensor), torch.zeros(BATCH, SEQ, HIDDEN), "subclass"),
        (torch.zeros(BATCH, SEQ, 1), torch.zeros(BATCH, SEQ, 1), "returning (2, 5, 1)"),
        (torch.zeros(SEQ, BATCH, HIDDEN).transpose(0, 1),) * 2 + ("share no one stride",),
        (torch.zeros(BATCH, SEQ, HIDDEN), torch.zeros(BATCH, SEQ, HIDDEN), None),
    ],
    ids=["dtypes-differ", "fp64", "subclass", "shape", "no-row-stride", "servable"],
)
def test_the_mix_takes_only_projection_outputs_it_can_read(forget, gain, reason):
    found = family._mix_unfusable_reason(forget, gain, torch.zeros(BATCH, SEQ, HIDDEN))
    assert found is None if reason is None else reason in found


def _recording(calls: list, name: str, fn):
    def run(*args):
        calls.append(name)
        return fn(*args)

    return run


def _use_torch_launches(monkeypatch) -> None:
    for name, form in TORCH_LAUNCH_FORMS.items():
        monkeypatch.setattr(kernels, name, form)


class _StandIns:
    """The family's two kernel entry points, recorded; ``use`` swaps what they run (the real functions at first)."""

    def __init__(self, monkeypatch):
        self.calls: list[str] = []
        self._monkeypatch = monkeypatch
        self.use(unit_rms_concat, tanh_gated_mix)

    def use(self, concat, mix) -> None:
        self._monkeypatch.setattr(family, "unit_rms_concat", _recording(self.calls, "concat", concat))
        self._monkeypatch.setattr(family, "tanh_gated_mix", _recording(self.calls, "mix", mix))


@pytest.fixture
def stand_ins(monkeypatch):
    """The real functions with every launch as its torch form, the gate deemed servable, the knob on."""
    _use_torch_launches(monkeypatch)
    monkeypatch.setattr(family, "_unfusable_reason", lambda *_: None)
    monkeypatch.setenv(KNOB, "1")
    return _StandIns(monkeypatch)


@pytest.mark.parametrize("layout", ["sliding", "full"])
@pytest.mark.parametrize("dtypes", list(PROJECTION_DTYPES))
def test_the_kernel_path_is_the_stock_forward_bit_for_bit(stand_ins, layout, dtypes):
    """With each launch as its torch form, the kernel path gives the stock forward's bits, the output and every
    gradient, for every projection dtype and layout: the norms hand ``h`` and ``m`` their gradients one at a time in
    eager autograd's order, their row sums are torch's on autograd's shapes, and every op between the launches is the
    eager graph's. A dropped cast, a reshaped projection input, a pre-summed or reordered gradient fails."""
    gate = build_message_gate(HIDDEN, RANK, *PROJECTION_DTYPES[dtypes])
    source, messages = _leaves(layout)
    stock = _run(stock_message_gate_forward, gate, layout, source, messages)
    fused = _run(fused_message_gate_forward, gate, layout, source, messages)
    assert stand_ins.calls == ["concat", "mix"]
    _assert_same_bits(fused, stock, f"{dtypes} {layout}")
    assert set(GATE_PROJECTIONS) <= {name.removesuffix(".weight") for name in stock[1]}, "premise: weights train"


def _summed_norm_gradients(*arguments):
    """The norm's backward with each input's two gradients added before they reach it."""
    x_mul, x_pow, y_mul, y_pow = TORCH_LAUNCH_FORMS["_norm_backward_gradients"](*arguments)
    return x_mul + x_pow, torch.zeros_like(x_pow), y_mul + y_pow, torch.zeros_like(y_pow)


def _fp64_row_sums(products: torch.Tensor, rstd: torch.Tensor) -> torch.Tensor:
    """The square's gradient with each row summed in fp64, rounded once, where torch sums in fp32 in its own order."""
    row_sums = products.double().sum(-1, keepdim=True).float()
    return row_sums.mul(-0.5).mul(rstd.pow(3)).div(products.shape[-1])


@pytest.mark.parametrize(
    ("name", "fault"),
    [("_norm_backward_gradients", _summed_norm_gradients), ("square_gradient", _fp64_row_sums)],
    ids=["pre-summed-pair", "fp64-row-sums"],
)
def test_a_reordered_norm_backward_moves_only_the_input_gradients(stand_ins, monkeypatch, name, fault):
    """The controls of the exact comparison: a norm backward that adds an input's two gradients before handing them
    over, or sums a row in another order, keeps the output and the projections' gradients and moves both inputs'."""
    gate = build_message_gate(HIDDEN, RANK, torch.float32, torch.float32)
    source, messages = _leaves("full")
    stock_out, stock_grads = _run(stock_message_gate_forward, gate, "full", source, messages)
    monkeypatch.setattr(kernels, name, fault)
    out, grads = _run(fused_message_gate_forward, gate, "full", source, messages)
    assert torch.equal(out, stock_out)
    agreeing = {key for key, grad in stock_grads.items() if torch.equal(grads[key], grad)}
    assert agreeing == set(stock_grads) - set(INPUT_GRADIENTS), sorted(agreeing)


def test_a_wrongly_wired_kernel_path_fails_the_comparison(stand_ins):
    stand_ins.use(unit_rms_concat, lambda a, b, h, m: tanh_gated_mix(b, a, h, m))
    gate = build_message_gate(HIDDEN, RANK, torch.float32, torch.float32)
    source, messages = _leaves("full")
    stock_out, _ = _run(stock_message_gate_forward, gate, "full", source, messages)
    out, _ = _run(fused_message_gate_forward, gate, "full", source, messages)
    assert not torch.equal(out, stock_out)


def _sliding_layer(forward, gates, source, messages):
    """A sliding layer's q, k and v gates on one ``h`` beside their own messages, each output's gradient fixed: the
    outputs and the gradients of ``h``, the messages and every gate weight."""
    for gate in gates:
        gate.zero_grad(set_to_none=True)
    source, messages = (t.detach().clone().requires_grad_() for t in (source, messages))
    outputs = [forward(gate, source, m) for gate, m in zip(gates, messages.unbind(-2)[:3], strict=True)]
    generator = torch.Generator().manual_seed(8)
    torch.autograd.backward(outputs, [torch.randn(out.shape, generator=generator) for out in outputs])
    grads = {"source": source.grad, "messages": messages.grad}
    for k, gate in enumerate(gates):
        grads |= {f"{k}.{name}": p.grad for name, p in gate.named_parameters() if p.grad is not None}
    return torch.stack([out.detach() for out in outputs]), grads


@pytest.mark.parametrize("dtypes", ["bf16", "fp32"])
def test_gates_sharing_h_hand_it_every_gradient_in_eager_order(stand_ins, monkeypatch, dtypes):
    """A sliding layer's q, k and v gates read one ``h``, whose gradient adds nine contributions, gate after gate: each
    gate's mix, its norm's product and its square. The kernel path hands them over one at a time in eager order, so
    ``h``'s gradient holds the stock bits; the control pre-sums each norm's pair and moves it."""
    gates = [build_message_gate(HIDDEN, RANK, *PROJECTION_DTYPES[dtypes], seed=k) for k in range(3)]
    source, messages = _leaves("sliding")
    stock = _sliding_layer(stock_message_gate_forward, gates, source, messages)
    fused = _sliding_layer(fused_message_gate_forward, gates, source, messages)
    assert stand_ins.calls == ["concat", "mix"] * 3
    _assert_same_bits(fused, stock, f"{dtypes} shared h")
    monkeypatch.setattr(kernels, "_norm_backward_gradients", _summed_norm_gradients)
    _, summed = _sliding_layer(fused_message_gate_forward, gates, source, messages)
    assert not torch.equal(summed["source"], stock[1]["source"]), "control: pre-summed gradients agreed"


@pytest.mark.parametrize(("knob", "hidden_factors"), [("1", 1), ("0", 3)], ids=["shared", "knob off"])
@pytest.mark.parametrize("dtypes", ["bf16", "fp32"])
def test_gates_on_one_hidden_state_compute_its_row_factor_once_on_hopper(
    stand_ins, monkeypatch, dtypes, knob, hidden_factors
):
    """A sliding loop layer's q, k and v gates on one ``h`` compute its row factor once with the knob on and once each
    with it off, beside each message's own, and give the stock forward's bits either way, the outputs and every
    gradient, each gate's backward its own. Red when the gates stop sharing, share with the knob off, or a shared
    factor moves a bit."""
    monkeypatch.setenv(SHARED_KNOB, knob)
    gates = [build_message_gate(HIDDEN, RANK, *PROJECTION_DTYPES[dtypes], seed=k) for k in range(3)]
    source, messages = _leaves("sliding")
    stock = _sliding_layer(stock_message_gate_forward, gates, source, messages)
    factors, real = [], kernels.row_rstd
    for module in (kernels, family):
        monkeypatch.setattr(module, "row_rstd", lambda x, eps: factors.append(x) or real(x, eps))
    fused = _sliding_layer(fused_message_gate_forward, gates, source, messages)
    _assert_same_bits(fused, stock, f"{dtypes} shared h, knob {knob}")
    assert len(factors) == hidden_factors + 3, f"{len(factors)} row factors for three gates"


@pytest.mark.parametrize(("knob", "hidden_factors"), [("1", 1), ("0", 3)], ids=["shared", "knob off"])
def test_a_no_grad_pass_shares_the_hidden_states_factor_as_the_recorded_one_does(
    stand_ins, monkeypatch, knob, hidden_factors
):
    """A reentrant checkpoint's no-grad first pass, about half a step's gate forwards, computes ``h``'s row factor
    once with the knob on and once per gate with it off, beside each message's own, and gives the stock gates'
    outputs bit for bit. Red when the no-grad branch of ``unit_rms_concat`` recomputes the factor it is handed."""
    monkeypatch.setenv(SHARED_KNOB, knob)
    gates = [build_message_gate(HIDDEN, RANK, *PROJECTION_DTYPES["bf16"], seed=k) for k in range(3)]
    source, messages = _leaves("sliding")
    pairs = list(zip(gates, messages.unbind(-2)[:3], strict=True))
    with torch.no_grad():
        stock = [stock_message_gate_forward(gate, source, message) for gate, message in pairs]
        factors, real = [], kernels.row_rstd
        for module in (kernels, family):
            monkeypatch.setattr(module, "row_rstd", lambda x, eps: factors.append(x) or real(x, eps))
        fused = [fused_message_gate_forward(gate, source, message) for gate, message in pairs]
    assert all(torch.equal(got, want) for got, want in zip(fused, stock, strict=True))
    assert len(factors) == hidden_factors + 3, f"{len(factors)} row factors for three gates"


def test_a_hidden_states_factor_serves_only_its_tensor_version_and_eps():
    """The held factor serves only the tensor it was computed for at the version and eps it saw: another eps or the
    tensor changed in place computes it again, and an inference tensor, which keeps no version, holds none. Red when
    a check is dropped, which hands such a gate a stale factor."""
    hidden = torch.randn(BATCH, SEQ, HIDDEN)
    first = family._hidden_row_factor(hidden, EPS)
    assert family._hidden_row_factor(hidden, EPS) is first and torch.equal(first, row_rstd(hidden, EPS))
    assert torch.equal(family._hidden_row_factor(hidden, 2 * EPS), row_rstd(hidden, 2 * EPS))
    hidden.mul_(2.0)
    assert torch.equal(family._hidden_row_factor(hidden, 2 * EPS), row_rstd(hidden, 2 * EPS))
    with torch.inference_mode():
        assert family._hidden_row_factor(torch.randn(BATCH, SEQ, HIDDEN), EPS) is None


@pytest.mark.parametrize("autocast_dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
@pytest.mark.parametrize("dtypes", list(PROJECTION_DTYPES))
def test_autocast_leaves_the_kernel_path_the_stock_forward_bit_for_bit(stand_ins, dtypes, autocast_dtype):
    """Autocast casts only the three projections, which keep their calls on the kernel path; the norms and the tail
    run explicit fp32 ops in the eager forward, which no autocast list casts, and the kernels read the projections'
    outputs in whatever dtype autocast leaves them. So the kernel path is the stock forward's bits under autocast too,
    and no autocast falls back (control below)."""
    gate = build_message_gate(HIDDEN, RANK, *PROJECTION_DTYPES[dtypes])
    source, messages = _leaves("full")
    with torch.autocast("cpu", dtype=autocast_dtype):
        stock = _run(stock_message_gate_forward, gate, "full", source, messages)
        fused = _run(fused_message_gate_forward, gate, "full", source, messages)
    assert stand_ins.calls == ["concat", "mix"]
    _assert_same_bits(fused, stock, f"{dtypes} under {autocast_dtype} autocast")
    if PROJECTION_DTYPES[dtypes] != (autocast_dtype, autocast_dtype):
        with torch.no_grad():
            plain = stock_message_gate_forward(gate, *_views("full", source, messages))
        assert not torch.equal(stock[0], plain), "premise: autocast changes the projections"


def test_a_mix_reading_the_projections_in_their_weights_dtype_fails_under_autocast(stand_ins):
    """The control: bf16 weights under fp16 autocast return fp16 gates; a mix that reads them back in bf16 differs."""
    stand_ins.use(unit_rms_concat, lambda a, b, h, m: tanh_gated_mix(a.bfloat16(), b.bfloat16(), h, m))
    gate = build_message_gate(HIDDEN, RANK, *PROJECTION_DTYPES["bf16"])
    source, messages = _leaves("full")
    with torch.autocast("cpu", dtype=torch.float16):
        stock = _run(stock_message_gate_forward, gate, "full", source, messages)
        fused = _run(fused_message_gate_forward, gate, "full", source, messages)
    with pytest.raises(AssertionError):
        _assert_same_bits(fused, stock, "recast gates")


def test_a_checkpoints_no_grad_pass_and_its_recompute_give_one_result(stand_ins):
    """The kernel path under ``no_grad`` (no autograd node records the launches) and with grad: the same calls and the
    same bits."""
    gate = build_message_gate(HIDDEN, RANK, torch.bfloat16, torch.bfloat16)
    source, messages = _leaves("full")
    with torch.no_grad():
        first = fused_message_gate_forward(gate, *_views("full", source, messages))
    recompute = fused_message_gate_forward(gate, *_views("full", source, messages))
    assert recompute.requires_grad and not first.requires_grad
    assert stand_ins.calls == ["concat", "mix"] * 2
    assert torch.equal(first, recompute.detach())


def test_projections_the_mix_cannot_read_take_the_eager_tail(stand_ins):
    """A forget projection in fp32 beside a message projection in bf16: the norms still run on their launches, the
    tail as the stock forward's, and the output and every gradient keep the stock bits."""
    gate = build_message_gate(HIDDEN, RANK, torch.float32, torch.float32)
    gate.message_gate_proj.bfloat16()
    source, messages = _leaves("full")
    stock = _run(stock_message_gate_forward, gate, "full", source, messages)
    fused = _run(fused_message_gate_forward, gate, "full", source, messages)
    assert stand_ins.calls == ["concat"]
    _assert_same_bits(fused, stock, "mixed gate projections")


def _adapted_gate(dtypes: str) -> torch.nn.Module:
    """A gate with a LoRA adapter, nonzero both ways, on each of its three projections."""
    gate = build_message_gate(HIDDEN, RANK, *PROJECTION_DTYPES[dtypes])
    config = LoraConfig(r=LORA_RANK, lora_alpha=8, target_modules=list(GATE_PROJECTIONS), init_lora_weights=False)
    return inject_adapter_in_model(config, gate)


def _without_the_round_trip(gate, h, m):
    """The kernel path with the fp32 round trip after ``down_proj`` left out, as an identity where the three
    projections share a dtype: forward the same bits."""
    down = gate.down_proj(family.unit_rms_concat(h, m, gate.norm.eps, gate.down_proj.weight.dtype))
    return family.tanh_gated_mix(gate.forget_gate_proj(down), gate.message_gate_proj(down), h, m)


@pytest.mark.parametrize("dtypes", list(PROJECTION_DTYPES))
def test_adapters_on_every_projection_keep_the_stock_bits(stand_ins, dtypes):
    """A LoRA adapter on each projection: the kernel path gives the stock forward's output and every gradient bit for
    bit, the adapters' included. On bf16 projections the control leaves out the fp32 round trip between them: each
    adapter's gradient then meets the other projection's before its base layer's, and the inputs' gradients move."""
    gate = _adapted_gate(dtypes)
    source, messages = _leaves("full")
    stock = _run(stock_message_gate_forward, gate, "full", source, messages)
    fused = _run(fused_message_gate_forward, gate, "full", source, messages)
    _assert_same_bits(fused, stock, f"{dtypes} adapters")
    assert sum("lora_B" in name for name in stock[1]) == len(GATE_PROJECTIONS), "premise: every adapter trains"
    if dtypes == "bf16":
        out, grads = _run(_without_the_round_trip, gate, "full", source, messages)
        assert torch.equal(out, stock[0]), "premise: the round trip is an identity forward"
        assert not torch.equal(grads["source"], stock[1]["source"]), "control: the dropped round trip agreed"


def _tiny_mini():
    """The tiny Mini with every parameter upstream starts where a wrong gate still gives the right answer excited."""
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_FAMILIES["inkling2_loop_text"])
    excite_fused_paths(model)
    return model


def _gate_calls_per_step(model) -> int:
    gates = sum(isinstance(m, inkling2_loop_modeling.Inkling2LoopMessageGate) for m in model.modules())
    return gates * (TINY_INKLING2_LOOP_TEXT["loop_num_passes"] - 1)


_GATE_ADAPTERS = rf".*_message_gate\.({'|'.join(GATE_PROJECTIONS)})"


def _untrained_gate_adapters(stand_ins) -> list[str]:
    """One LoRA step of the tiny Mini, adapters on the three projections of every gate: the adapters left without a
    gradient, after checking every gate call of the step took the kernel path."""
    model = get_peft_model(_tiny_mini().train(), LoraConfig(r=LORA_RANK, lora_alpha=8, target_modules=_GATE_ADAPTERS))
    input_ids = torch.randint(0, TINY_INKLING2_LOOP_TEXT["vocab_size"], (1, 24), generator=torch.Generator())
    model(input_ids=input_ids, labels=input_ids).loss.backward()
    expected = _gate_calls_per_step(model)
    assert stand_ins.calls.count("concat") == stand_ins.calls.count("mix") == expected
    adapters = {name: p.grad for name, p in model.named_parameters() if "lora_B" in name}
    assert {name.split("_message_gate.")[1].split(".")[0] for name in adapters} == set(GATE_PROJECTIONS)
    return sorted(name for name, grad in adapters.items() if grad is None or not grad.abs().sum() > 0)


def test_an_adapter_on_every_gate_projection_trains_on_the_kernel_path(stand_ins):
    """The kernel path keeps the three projections' module calls, which PEFT wraps, so every adapter on them takes a
    gradient, at every message gate call of the step. The family test of the same name runs the CPU path, which never
    reaches the kernels (``test_a_cpu_gate_never_reaches_a_kernel``)."""
    untrained = _untrained_gate_adapters(stand_ins)
    assert not untrained, untrained


def test_a_mix_that_drops_the_forget_gradient_leaves_its_adapters_untrained(stand_ins):
    """The control: a mix whose backward loses the forget gate's gradient leaves that projection's adapters bare."""
    stand_ins.use(unit_rms_concat, lambda a, b, h, m: tanh_gated_mix(a.detach(), b, h, m))
    untrained = _untrained_gate_adapters(stand_ins)
    assert untrained and all("forget_gate_proj" in name for name in untrained), untrained


def _refuse(*_):
    raise AssertionError("a CPU call reached a kernel entry point")


@pytest.mark.parametrize("knob_value", ["0", "1"])
@pytest.mark.parametrize("layout", ["sliding", "full"])
@pytest.mark.parametrize("dtypes", list(PROJECTION_DTYPES))
def test_a_cpu_gate_never_reaches_a_kernel(monkeypatch, knob_value, layout, dtypes):
    """On CPU the patched gate is the stock forward bit for bit, the knob on or off, and never calls a kernel."""
    monkeypatch.setenv(KNOB, knob_value)
    monkeypatch.setattr(family, "unit_rms_concat", _refuse)
    monkeypatch.setattr(family, "tanh_gated_mix", _refuse)
    gate = build_message_gate(HIDDEN, RANK, *PROJECTION_DTYPES[dtypes])
    source, messages = _leaves(layout)
    patched = _run(lambda g, h, m: g(h, m), gate, layout, source, messages)
    _assert_same_bits(patched, _run(stock_message_gate_forward, gate, layout, source, messages), "cpu")


# The tiny Mini rows: (dtype, LoRA on every gate projection, gradient checkpointing).
MINI_ROWS = {
    "fp32": (torch.float32, False, None),
    "fp32-reentrant": (torch.float32, False, "reentrant"),
    "fp32-non-reentrant": (torch.float32, False, "non-reentrant"),
    "bf16-adapters": (torch.bfloat16, True, None),
}


def _tiny_mini_step(monkeypatch, knob_value: str, row: str = "fp32"):
    """One training step of the tiny Mini of ``row`` under the knob: the loss and every parameter's gradient."""
    dtype, adapters, checkpointing = MINI_ROWS[row]
    monkeypatch.setenv(KNOB, knob_value)
    model = _tiny_mini().to(dtype).train()
    if adapters:
        config = LoraConfig(r=LORA_RANK, lora_alpha=8, target_modules=_GATE_ADAPTERS, init_lora_weights=False)
        model = get_peft_model(model, config)
    if checkpointing is not None:
        model.gradient_checkpointing_enable({"use_reentrant": checkpointing == "reentrant"})
    input_ids = torch.randint(0, TINY_INKLING2_LOOP_TEXT["vocab_size"], (2, 24), generator=torch.Generator())
    loss = model(input_ids=input_ids, labels=input_ids).loss
    loss.backward()
    return loss.detach(), {name: p.grad for name, p in model.named_parameters() if p.grad is not None}


def _same_step(actual, expected) -> bool:
    (loss, grads), (expected_loss, expected_grads) = actual, expected
    return (
        torch.equal(loss, expected_loss)
        and grads.keys() == expected_grads.keys()
        and all(torch.equal(grads[name], grad) for name, grad in expected_grads.items())
    )


def test_the_tiny_mini_on_cpu_is_the_same_with_the_knob_on_or_off(monkeypatch):
    assert _same_step(_tiny_mini_step(monkeypatch, "1"), _tiny_mini_step(monkeypatch, "0"))


def _moved_mix(a, b, h, m):
    """The forward error of the controls: the mix moved by 2^-6 of the message, a direction the RMSNorm after every
    gate keeps (a uniform scale it would cancel up to rounding)."""
    return tanh_gated_mix(a, b, h, m) + 2**-6 * m


def _skewed_forget_gradient_mix(a, b, h, m):
    """The backward error of the controls: the forget gradient off by 2^-6 and the forward untouched, as
    ``a + 2^-6 * (a - a)`` holds ``a``'s bits."""
    return tanh_gated_mix(a + (a - a.detach()) * 2**-6, b, h, m)


def _kernel_path_step(
    monkeypatch, row: str = "fp32", *, forward=fused_message_gate_forward, mix=tanh_gated_mix, faults=None
):
    """``_tiny_mini_step`` with the knob on, every launch as its torch form (``faults`` overriding some), ``forward``
    for the kernel path and ``mix`` for its mix, after checking every gate call of the step (and of a checkpoint's
    recompute) took the kernel path."""
    _use_torch_launches(monkeypatch)
    for name, fault in (faults or {}).items():
        monkeypatch.setattr(kernels, name, fault)
    stand_ins = _StandIns(monkeypatch)
    stand_ins.use(unit_rms_concat, mix)
    monkeypatch.setattr(family, "_unfusable_reason", lambda *_: None)
    monkeypatch.setattr(inkling2_family, "fused_message_gate_forward", forward)
    step = _tiny_mini_step(monkeypatch, "1", row)
    passes = 1 if MINI_ROWS[row][2] is None else 2
    expected = _gate_calls_per_step(_tiny_mini()) * passes
    assert stand_ins.calls.count("concat") == stand_ins.calls.count("mix") == expected, stand_ins.calls.count("mix")
    return step


@pytest.mark.parametrize("row", list(MINI_ROWS))
def test_the_tiny_mini_on_the_kernel_path_is_the_knob_off_step_bit_for_bit(monkeypatch, row):
    """Every gate call of a training step on the kernel path: the loss and every parameter's gradient are the knob-off
    step's bits, in fp32 plain and under both checkpointing modes, and in bf16 with adapters on every gate
    projection. Controls on the plain row: a moved mix changes the loss; a skewed forget gradient, a pre-summed norm
    pair and fp64 row sums keep it and change the gradients. On the adapter row, whose bf16 casts round a 1-ulp fp32
    change of the inputs' gradients away, leaving out the fp32 round trip between the projections changes them."""
    reference = _tiny_mini_step(monkeypatch, "0", row)
    assert _same_step(_kernel_path_step(monkeypatch, row), reference)
    if row == "fp32":
        moved_loss, _ = _kernel_path_step(monkeypatch, row, mix=_moved_mix)
        assert not torch.equal(moved_loss, reference[0]), "control: a moved mix left the loss"
        for label, faulty in (
            ("a skewed forget gradient", {"mix": _skewed_forget_gradient_mix}),
            ("a pre-summed norm pair", {"faults": {"_norm_backward_gradients": _summed_norm_gradients}}),
            ("fp64 row sums", {"faults": {"square_gradient": _fp64_row_sums}}),
        ):
            wrong = _kernel_path_step(monkeypatch, row, **faulty)
            assert torch.equal(wrong[0], reference[0]), f"control: {label} moved the forward"
            assert not _same_step(wrong, reference), f"control: {label} agreed"
    if row == "bf16-adapters":
        dropped = _kernel_path_step(monkeypatch, row, forward=_without_the_round_trip)
        assert torch.equal(dropped[0], reference[0]), "premise: the round trip is an identity forward"
        assert not _same_step(dropped, reference), "control: the dropped round trip agreed"


def test_the_mix_function_is_the_stock_tail_bit_for_bit(monkeypatch):
    """The mix with its launches as torch forms against the eager tail: the output and all four gradients."""
    _use_torch_launches(monkeypatch)
    generator = torch.Generator().manual_seed(4)
    a, b = ((torch.randn(7, 40, HIDDEN, generator=generator) * 1.5).bfloat16() for _ in range(2))
    h, m, cotangent = (torch.randn(7, 40, HIDDEN, generator=generator) for _ in range(3))
    results = []
    for mix in (stock_tanh_gated_mix, tanh_gated_mix):
        leaves = [t.detach().clone().requires_grad_() for t in (a, b, h, m)]
        out = mix(*leaves)
        results.append((out, *torch.autograd.grad(out, leaves, cotangent)))
    for name, stock, fused in zip(("out", "da", "db", "dh", "dm"), *results, strict=True):
        assert torch.equal(stock, fused), name


@pytest.mark.parametrize("layout", ["sliding", "full"])
def test_the_row_factor_is_upstreams_norm_bit_for_bit_on_cpu(layout):
    """The norm's row factor: the rows times it are upstream's unweighted RMS norm, bits included, for a contiguous
    input and one at row stride 3H. The GPU test pins the same on CUDA's reductions."""
    x = message_gate_inputs(3, 13, HIDDEN, layout)[2]
    norm = inkling2_loop_modeling.Inkling2LoopUnweightedRMSNorm(EPS)
    assert torch.equal(x * kernels.row_rstd(x, EPS), norm(x))


def _spread(*shape: int, seed: int) -> torch.Tensor:
    """fp32 values of both signs over 60 binades, a sixteenth of them zero."""
    generator = torch.Generator().manual_seed(seed)
    values = torch.randn(*shape, generator=generator) * torch.exp2(torch.randint(-30, 30, shape, generator=generator))
    return torch.where(torch.randint(0, 16, shape, generator=generator) == 0, 0.0, values)


def _per_node_norm_gradients(grad: torch.Tensor, x: torch.Tensor):
    """What eager autograd hands ``x`` through upstream's norm from each of its two nodes, read off a copy of ``x`` per
    node: the product with the row factor, then the square."""
    x_product, x_square = (x.detach().clone().requires_grad_() for _ in range(2))
    normed = x_product * torch.rsqrt(x_square.square().mean(-1, keepdim=True) + EPS)
    return torch.autograd.grad(normed, (x_product, x_square), grad)


def test_the_premises_of_the_norms_backward_hold_on_cpu():
    """What the norm's backward copies from autograd, each checked against autograd itself: the two gradients its
    nodes hand ``x`` (``autograd_norm_gradients``), the square's gradient as one value per row
    (``square_gradient``) and the gradient ``x`` accumulates, ``(mix + product) + square`` in that grouping. The
    controls: a reciprocal for the mean's division, and the other grouping, each differ. The GPU test checks the same
    on CUDA."""
    x, grad, tail = (_spread(3, 17, 96, seed=seed) for seed in (1, 2, 3))
    product, square = autograd_norm_gradients(grad, x, EPS)
    per_node = _per_node_norm_gradients(grad, x)
    assert torch.equal(product, per_node[0]) and torch.equal(square, per_node[1])
    rstd = kernels.row_rstd(x, EPS)
    assert torch.equal(kernels.square_gradient(grad * x, rstd) * (x * 2.0), square)
    reciprocal = (grad * x).sum(-1, keepdim=True).mul(-0.5).mul(rstd.pow(3)).mul(1 / x.shape[-1])
    assert not torch.equal(reciprocal * (x * 2.0), square), "control: a reciprocal agreed"
    leaf = x.detach().clone().requires_grad_()
    norm = inkling2_loop_modeling.Inkling2LoopUnweightedRMSNorm(EPS)
    normed = norm(leaf)
    (gradient,) = torch.autograd.grad((normed, leaf * 1.0), (leaf,), (grad, tail))
    assert torch.equal(gradient, (tail + product) + square)
    assert not torch.equal(gradient, tail + (product + square)), "control: the other grouping agreed"


def _rows(*shape: int, dtype=torch.float32) -> torch.Tensor:
    return torch.zeros(*shape, HIDDEN, dtype=dtype)


@pytest.mark.parametrize(
    ("call", "match"),
    [
        (lambda: unit_rms_concat(_rows(4, dtype=torch.bfloat16), _rows(4), EPS, torch.float32), "fp32 x and y"),
        (lambda: unit_rms_concat(_rows(4), _rows(4), EPS, torch.float64), "writes"),
        (lambda: unit_rms_concat(_rows(4), _rows(5), EPS, torch.float32), "one shape"),
        (lambda: unit_rms_concat(*(_rows(5, 3).transpose(0, 1),) * 2, EPS, torch.float32), "one stride"),
        (lambda: tanh_gated_mix(*(torch.zeros(4, 2 * HIDDEN)[:, ::2],) * 4), "one stride"),
        (lambda: tanh_gated_mix(*(_rows(4, dtype=torch.float64),) * 2, _rows(4), _rows(4)), "bf16, fp16 or fp32"),
        (lambda: tanh_gated_mix(_rows(4, dtype=torch.bfloat16), _rows(4), _rows(4), _rows(4)), "one dtype"),
        (lambda: tanh_gated_mix(_rows(4), _rows(4), _rows(4), _rows(4, dtype=torch.bfloat16)), "fp32 h and m"),
    ],
    ids=[
        "bf16-x",
        "fp64-out",
        "shapes-differ",
        "no-row-stride",
        "column-stride",
        "fp64-gates",
        "gate-dtypes",
        "bf16-m",
    ],
)
def test_the_kernel_functions_refuse_what_they_cannot_read(call, match):
    """Checked before any launch, so this runs on CPU."""
    with pytest.raises(ValueError, match=match):
        call()


def test_the_family_patches_register_the_warm_up_once(monkeypatch):
    monkeypatch.setattr(kernel_warmups, "_warmups", [])
    apply_inkling2_patches()
    apply_inkling2_patches()
    assert kernel_warmups._warmups.count(warm_message_gate) == 1


def test_the_layout_is_read_off_the_text_config_wherever_the_gates_sit():
    """The hidden size and eps come from the config, the text config of a composite: a gate on CPU or meta (before
    FSDP2 materializes it) warms all the same; a model without a gate has no layout."""
    model = _tiny_mini()
    expected = (TINY_INKLING2_LOOP_TEXT["hidden_size"], model.config.rms_norm_eps)
    assert find_message_gate_layout(model) == expected
    assert find_message_gate_layout(model.to("meta")) == expected
    composite = torch.nn.ModuleList([build_message_gate(HIDDEN, RANK, torch.float32, torch.float32)])
    composite.config = tiny_inkling2_loop_config()
    assert find_message_gate_layout(composite) == expected
    assert find_message_gate_layout(torch.nn.Linear(2, 2)) is None


@pytest.fixture
def warmed(monkeypatch):
    """A CUDA host whose current device is ``CURRENT_DEVICE``, a Hopper GPU unless a test says otherwise; the warm-up
    records instead of compiling, and the status lines are collected."""
    calls = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: CURRENT_DEVICE)
    monkeypatch.setattr(finalization, "apply_fla_launch_options", lambda: None)
    monkeypatch.setattr(family, "warm_tanh_gated_mix_kernels", lambda *arguments: calls.append(arguments))
    monkeypatch.setattr(family, "is_global_main_process", lambda: True)
    monkeypatch.setenv(KNOB, "1")
    with logged_messages(family.logger) as lines:
        yield calls, lines


def test_finalizing_warms_the_current_device_for_a_model_on_cpu(warmed, monkeypatch):
    """Gates still on CPU (a model finalized before it moves, or materialized later by FSDP2) warm the current
    device: one call compiles every dtype the kernels take, for the fp32 inputs the gate upcasts. Building the model
    registers the family's other warm-ups, which their own tests cover, so only this one stays."""
    calls, lines = warmed
    model = _tiny_mini()
    assert warm_message_gate in kernel_warmups._warmups, "the family patches registered no message gate warm-up"
    monkeypatch.setattr(kernel_warmups, "_warmups", [warm_message_gate])
    finalize_loaded_model(model)
    hidden, eps = TINY_INKLING2_LOOP_TEXT["hidden_size"], model.config.rms_norm_eps
    assert calls == [(torch.device("cuda", CURRENT_DEVICE), hidden, eps)]
    assert len(lines) == 1 and "run on the tanh-gated mix kernels" in lines[0], lines


@pytest.mark.parametrize(
    ("knob", "status"),
    [("1", "share its row factor"), ("0", f"each compute its row factor ({SHARED_KNOB}=0)")],
    ids=["shared", "knob off"],
)
def test_the_warm_up_says_whether_gates_share_a_hidden_states_row_factor(warmed, monkeypatch, knob, status):
    """Red when the status line no longer says whether the gates on one hidden state share its row factor, or why
    not."""
    _, lines = warmed
    monkeypatch.setenv(SHARED_KNOB, knob)
    warm_message_gate(_tiny_mini())
    assert len(lines) == 1 and status in lines[0], lines


@pytest.mark.parametrize(
    ("setting", "status"),
    [
        ("knob-off", "HALO_INKLING2_MESSAGE_GATE_KERNELS=0"),
        ("no-cuda", "no CUDA device"),
        ("another-gpu", "a GPU other than Hopper (SM90), on which the kernels are not verified"),
    ],
)
def test_a_warm_up_that_cannot_run_says_why_on_rank_0(warmed, monkeypatch, setting, status):
    """Red when a run off the kernels, a GPU other than Hopper's among them, compiles them at load or says nothing."""
    calls, lines = warmed
    if setting == "knob-off":
        monkeypatch.setenv(KNOB, "0")
    elif setting == "no-cuda":
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    else:
        monkeypatch.setattr(family, "is_hopper_process", lambda: False)
    warm_message_gate(_tiny_mini())
    assert calls == []
    assert len(lines) == 1 and "run their eager forward" in lines[0] and status in lines[0], lines


def test_a_model_without_gates_warms_and_logs_nothing_and_other_ranks_stay_quiet(warmed, monkeypatch):
    calls, lines = warmed
    warm_message_gate(torch.nn.Linear(2, 2))
    assert calls == [] and lines == []
    monkeypatch.setattr(family, "is_global_main_process", lambda: False)
    warm_message_gate(_tiny_mini())
    assert len(calls) == 1 and lines == [], "every rank warms; only rank 0 logs"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
