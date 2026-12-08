"""Dispatch of Inkling-2-Mini's attention residuals onto the block attention residual kernel's backward: the knob,
each reason a call keeps plain autograd and which reasons log, the patched forwards bitwise unchanged on CPU, the
kernel path's forward and its hand-off to the kernel, Inkling-2-Small's residual left on the matmul form, the warm-up's
registration and the layouts and dtypes it warms, and the fp64 closed form the kernel implements against autograd. The
kernel itself runs in ``tests/gpu/kernels/test_block_attention_residual_kernels.py``."""

from types import SimpleNamespace
from unittest import mock

import pytest
import torch
from torch import nn
from transformers.models.inkling2.modeling_inkling2 import Inkling2BlockAttentionResidual
from transformers.models.inkling2_loop.modeling_inkling2_loop import (
    Inkling2LoopBlockAttentionResidual,
    Inkling2LoopMessageAttentionResidual,
    Inkling2LoopUnweightedRMSNorm,
)

from halo.kernels.block_attention_residual import MAX_QUERIES, MAX_SOURCES
from halo.model_loading import finalization
from halo.model_loading.finalization import finalize_loaded_model
from halo.models import kernel_warmups
from halo.models.families import inkling2
from halo.models.families import inkling2_block_residual as family
from halo.models.families.inkling2 import (
    _block_attention_residual_forward,
    _block_attention_residual_kernel_forward,
    _message_attention_residual_forward,
    apply_inkling2_patches,
)
from tests.common.fake_cuda import CudaLike
from tests.common.inkling2 import TINY_INKLING2_LOOP_TEXT, TINY_INKLING2_TEXT
from tests.common.rank_log import logged_messages
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model
from tests.cpu.models.block_attention_residual_reference import (
    closed_form_attention_residual,
    eager_attention_residual,
)

KNOB = "HALO_ATTENTION_RESIDUAL_KERNELS"
HIDDEN = 64
CUDA = torch.device("cuda", 0)
LOOP_LAYERS = (2, 6)


class _ShardedQuery(nn.Parameter):
    """A parameter subclass, as FSDP2's sharded DTensor parameter is between forwards."""


@pytest.fixture(autouse=True)
def _fresh_fallback_log(monkeypatch):
    monkeypatch.setattr(family, "_warned_fallbacks", set())
    monkeypatch.setenv(KNOB, "1")


def _block_residual(queries: int, cls: type = Inkling2LoopBlockAttentionResidual) -> nn.Module:
    """A frozen decoder residual of ``cls``, Inkling-2-Mini's unless named; one seed per query count, so Small's and
    Mini's of one count hold the same queries."""
    torch.manual_seed(queries)
    module = cls(SimpleNamespace(hidden_size=HIDDEN, _attn_implementation="eager"), queries)
    nn.init.normal_(module.query)
    return module.requires_grad_(False)


def _message_residual() -> nn.Module:
    torch.manual_seed(4)
    start, end = LOOP_LAYERS
    config = SimpleNamespace(
        hidden_size=HIDDEN, loop_layer_index_start=start, loop_layer_index_end=end, _attn_implementation="eager"
    )
    module = Inkling2LoopMessageAttentionResidual(config)
    nn.init.normal_(module.query)
    return module.requires_grad_(False)


def _call(sources: int, queries: int, dtype=torch.float32, *, cuda: bool = True):
    """Blocks, partial block and query of a call on 2 x 7 tokens, reporting CUDA unless ``cuda`` is off."""
    generator = torch.Generator().manual_seed(sources * 10 + queries)
    tensors = (
        torch.randn(2, 7, sources - 1, HIDDEN, generator=generator, dtype=dtype),
        torch.randn(2, 7, HIDDEN, generator=generator, dtype=dtype),
        torch.randn(queries, HIDDEN, generator=generator, dtype=dtype),
    )
    return tuple(t.as_subclass(CudaLike) for t in tensors) if cuda else tensors


def test_the_knob_is_read_per_call_and_defaults_off(monkeypatch):
    monkeypatch.delenv(KNOB)
    assert not family.uses_attention_residual_kernels()
    monkeypatch.setenv(KNOB, "1")
    assert family.uses_attention_residual_kernels()
    monkeypatch.setenv(KNOB, "0")
    assert not family.uses_attention_residual_kernels()


@pytest.mark.parametrize(("module", "sources", "queries"), [(1, 2, 1), (3, 5, 3), ("message", 2, 4)])
def test_a_frozen_cuda_residual_runs_on_the_kernels(module, sources, queries):
    """Red when a check refuses a call the kernels serve: the decoder residuals and the message read stay off them."""
    module = _message_residual() if module == "message" else _block_residual(module)
    assert family._unfusable_reason(module, *_call(sources, queries)) is None
    assert family.is_attention_residual_fusable(module, *_call(sources, queries))


def _drop_storage(query: torch.Tensor) -> torch.Tensor:
    empty = query.as_subclass(torch.Tensor).clone()
    empty.untyped_storage().resize_(0)
    return empty.as_subclass(CudaLike)


def _shard_query(module):
    module.query = _ShardedQuery(module.query.detach().clone(), requires_grad=False)


# (label, change to the module, change to the call's (blocks, partial, query), the reason's text). Each structural
# change is one a full fine-tune, FSDP2 or a hook makes; each call change one the kernels cannot take.
_UNFUSABLE = (
    ("norm", lambda m: setattr(m, "norm", nn.Identity()), None, "a norm of type Identity"),
    ("hooked norm", lambda m: m.norm.register_forward_hook(lambda *_: None), None, "hook on the residual's norm"),
    ("sharded query", _shard_query, None, "not a plain parameter"),
    ("trained query", lambda m: m.query.requires_grad_(True), None, "a trained query"),
    ("resharded query", None, lambda b, p, q: (b, p, _drop_storage(q)), "holding no local data"),
    ("fp64", None, lambda b, p, q: (b.double(), p, q), "inputs in torch.float64"),
    ("sources", None, lambda b, p, q: (_call(MAX_SOURCES + 1, 1)[0], p, q), f"{MAX_SOURCES + 1} sources"),
    ("queries", None, lambda b, p, q: (b, p, _call(2, MAX_QUERIES + 1)[2]), f"{MAX_QUERIES + 1} queries"),
)


@pytest.mark.parametrize(
    ("label", "change_module", "change_call", "reason"), _UNFUSABLE, ids=[change[0] for change in _UNFUSABLE]
)
def test_each_unfusable_call_names_its_reason_and_logs_it_once(label, change_module, change_call, reason):
    """Red when a branch is dropped: that call would reach the kernels. Without the trained-query branch a full
    fine-tune would lose the query's gradient silently."""
    module = _block_residual(3)
    call = _call(4, 3)
    if change_module is not None:
        change_module(module)
    if change_call is not None:
        call = change_call(*call)
    assert reason in family._unfusable_reason(module, *call)
    with logged_messages(family.logger) as messages:
        assert not family.is_attention_residual_fusable(module, *call)
        assert not family.is_attention_residual_fusable(module, *call)
    assert len(messages) == 1 and reason in messages[0], messages


def test_autocast_keeps_the_matmul_form_and_logs_it(monkeypatch):
    """Under autocast the matmul form multiplies in the autocast dtype and the kernel sums in fp32: the call keeps the
    matmul form, and rank 0 says so once, as for any refusal the run did not ask for."""
    module, call = _block_residual(1), _call(3, 1)
    monkeypatch.setattr(torch, "is_autocast_enabled", lambda device_type: device_type == "cuda")
    assert "an active autocast" in family._unfusable_reason(module, *call)
    with logged_messages(family.logger) as messages:
        assert not family.is_attention_residual_fusable(module, *call)
    assert len(messages) == 1 and "autocast" in messages[0], messages


@pytest.mark.parametrize("trained", [False, True])
def test_the_dispatch_ignores_the_grad_mode(trained):
    """A reentrant checkpoint runs a layer's first pass under no-grad and its recompute with grad on; both must take
    one path, or the recompute's saved tensors would not match the pass they replace. Red when the dispatch reads
    ``torch.is_grad_enabled()``."""
    module = _block_residual(3).requires_grad_(trained)
    call = _call(4, 3)
    verdicts = []
    for mode in (torch.no_grad, torch.enable_grad, torch.inference_mode):
        with mode():
            verdicts.append(family.is_attention_residual_fusable(module, *call))
    assert verdicts == [not trained] * 3, verdicts


def _mismatched(blocks, partial, query):
    return blocks[:, :3], partial, query


@pytest.mark.parametrize(
    "change_call",
    [
        lambda b, p, q: tuple(t.as_subclass(torch.Tensor) for t in (b, p, q)),
        lambda b, p, q: (b[:, :0], p[:, :0], q),
        _mismatched,
        lambda b, p, q: (b, p, q[:, :-1]),
    ],
    ids=["cpu", "empty", "rows", "width"],
)
@pytest.mark.parametrize("trained", [False, True])
def test_expected_fallbacks_log_nothing(change_call, trained):
    """Off CUDA, empty or misshapen: the matmul form serves or raises, nothing is logged even for a trained query.
    Red when one of these logs, which every CPU run would print."""
    module = _block_residual(1).requires_grad_(trained)
    call = change_call(*_call(3, 1))
    assert family._unfusable_reason(module, *call) == family._EXPECTED_FALLBACK
    with logged_messages(family.logger) as messages:
        assert not family.is_attention_residual_fusable(module, *call)
    assert messages == []


def test_the_knob_off_never_reaches_the_checks(monkeypatch):
    monkeypatch.setenv(KNOB, "0")
    with mock.patch.object(family, "_unfusable_reason", side_effect=AssertionError("checked with the knob off")):
        assert not family.is_attention_residual_fusable(_block_residual(1), *_call(3, 1))


def _scored(forward, module, blocks, partial, *extra):
    """Outputs and input gradients of ``forward`` on fresh leaves for a fixed probe."""
    blocks, partial = (t.detach().clone().requires_grad_() for t in (blocks, partial))
    outputs = forward(module, blocks, partial, *extra)
    outputs = torch.stack(outputs, dim=-2) if isinstance(outputs, tuple) else outputs
    (outputs * torch.linspace(-1.0, 1.0, HIDDEN)).sum().backward()
    return outputs.detach(), blocks.grad, partial.grad


# Inkling-2-Small's residual runs the baseline's matmul form, Inkling-2-Mini's the kernel path where a call allows.
_FORWARDS = (
    pytest.param(Inkling2BlockAttentionResidual, _block_attention_residual_forward, id="small"),
    pytest.param(Inkling2LoopBlockAttentionResidual, _block_attention_residual_kernel_forward, id="mini"),
)


@pytest.mark.parametrize(("cls", "forward"), _FORWARDS)
@pytest.mark.parametrize("trained", [False, True])
@pytest.mark.parametrize(("queries", "sources"), [(1, 1), (1, 2), (3, 9)])
def test_on_cpu_the_block_residual_is_the_matmul_form_bitwise(monkeypatch, trained, queries, sources, cls, forward):
    """C1. Knob on or off, a CPU call runs the matmul form bit for bit and never the kernel path, logging nothing. Red
    when the dispatch raises, logs or changes a value on CPU."""
    module = _block_residual(queries, cls).requires_grad_(trained)
    blocks, partial, _ = _call(sources, queries, cuda=False)
    results = {}
    with (
        mock.patch.object(inkling2, "attend_with_kernel_backward", side_effect=AssertionError("ran on CPU")),
        logged_messages(family.logger) as messages,
    ):
        for value in ("1", "0"):
            monkeypatch.setenv(KNOB, value)
            results[value] = _scored(forward, module, blocks, partial)
    expected = eager_attention_residual(blocks, partial, module.query.detach().view(-1, HIDDEN), module.norm.eps)
    assert torch.equal(results["1"][0], expected)
    assert all(torch.equal(on, off) for on, off in zip(results["1"], results["0"], strict=True))
    assert messages == []


def test_on_cpu_the_message_read_is_the_matmul_form_bitwise(monkeypatch):
    module = _message_residual()
    blocks, partial, _ = _call(2, 4, cuda=False)
    results = {}
    with mock.patch.object(inkling2, "attend_with_kernel_backward", side_effect=AssertionError("ran on CPU")):
        for value in ("1", "0"):
            monkeypatch.setenv(KNOB, value)
            results[value] = _scored(_message_attention_residual_forward, module, blocks, partial, 1)
    expected = eager_attention_residual(blocks, partial, module.query[1].detach(), module.norm.eps)
    assert torch.equal(results["1"][0], expected)
    assert all(torch.equal(on, off) for on, off in zip(results["1"], results["0"], strict=True))


def test_smalls_residual_keeps_the_matmul_form_on_a_call_minis_takes_to_the_kernel():
    """Inkling-2-Small's decoder residual runs the baseline's matmul form: on a call that Inkling-2-Mini's residual of
    the same queries hands the kernel path (every check passing), Small's consults neither the predicate nor the
    kernel path and returns the matmul form's values. Red when Small's class takes Mini's forward; Mini's call is the
    control that the call is one the kernel path takes."""
    apply_inkling2_patches()
    small, mini = _block_residual(3, Inkling2BlockAttentionResidual), _block_residual(3)
    blocks, partial, _ = _call(4, 3, cuda=False)
    with (
        mock.patch.object(family, "_unfusable_reason", return_value=None),
        mock.patch.object(
            inkling2, "is_attention_residual_fusable", wraps=family.is_attention_residual_fusable
        ) as fusable,
        mock.patch.object(
            inkling2, "attend_with_kernel_backward", wraps=family.attention_residual_matmul_form
        ) as kernel_path,
    ):
        small_out = torch.stack(small(blocks, partial), dim=-2)
        assert (fusable.call_count, kernel_path.call_count) == (0, 0)
        mini_out = torch.stack(mini(blocks, partial), dim=-2)
        assert (fusable.call_count, kernel_path.call_count) == (1, 1)
    expected = family.attention_residual_matmul_form(small, blocks, partial)
    assert torch.equal(small_out, expected) and torch.equal(mini_out, expected)


def _module_and_queries(module):
    """A frozen residual, the loop layer its message read takes (``None`` for a decoder residual) and its ``[q, H]``
    queries."""
    if module == "message":
        module = _message_residual()
        return module, 1, module.query[1]
    module = _block_residual(module)
    return module, None, module.query.view(-1, HIDDEN)


def _saved_by(form, *arguments) -> list[torch.Tensor]:
    """The tensors ``form``'s graph saves for its backward."""
    saved = []

    def pack(tensor):
        saved.append(tensor)
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
        form(*arguments)
    return saved


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize(("module", "sources"), [(1, 2), (3, 9), ("message", 2)])
def test_the_kernel_path_runs_the_matmul_form_and_saves_only_its_inputs(module, sources, dtype):
    """C2. The kernel path's forward is the matmul form's values bit for bit, records no graph and saves only its
    inputs. Red when its forward is written apart from the matmul form or keeps an intermediate; the matmul form under
    autograd is the control that the count sees one."""
    module, loop_layer, queries = _module_and_queries(module)
    blocks, partial, _ = _call(sources, 1, dtype, cuda=False)
    blocks, partial = blocks.requires_grad_(), partial.requires_grad_()
    fused = family.attend_with_kernel_backward(module, blocks, partial, loop_layer)
    assert torch.equal(fused, family.attention_residual_matmul_form(module, blocks, partial, loop_layer))
    saved = _saved_by(family.attend_with_kernel_backward, module, blocks, partial, loop_layer)
    assert [t.data_ptr() for t in saved] == [t.data_ptr() for t in (blocks, partial, queries)]
    assert len(_saved_by(family.attention_residual_matmul_form, module, blocks, partial, loop_layer)) > 3


def _closed_form_backward(grad_out, blocks, partial, query, eps):
    """The kernel's contract, computed by the fp64 closed form: the kernel's stand-in on CPU."""
    leaves = [t.detach().requires_grad_() for t in (blocks, partial)]
    with torch.enable_grad():
        out = closed_form_attention_residual(*leaves, query.detach(), eps)
        return torch.autograd.grad(out, leaves, grad_out.double())


# C3's bound on a gradient's relative error, ||kernel path - plain path|| / ||plain path||: the closed form's fp64
# gradient rounded once and fp32 autograd's lie 1e-7 to 2e-7 apart, a gradient one part in 10,000 off 1e-4 away.
_C3_RELATIVE_ERROR = 1e-5


def _relative_error(got: torch.Tensor, want: torch.Tensor) -> float:
    return ((got.double() - want.double()).norm() / want.double().norm()).item()


def _plain_and_fused(module: nn.Module, sources: int, backward) -> tuple[tuple, tuple]:
    """The plain path's and the kernel path's outputs and input gradients for one call, ``backward`` standing in for
    the kernel, on blocks sliced from a wider stack as the message read hands them."""
    message = isinstance(module, Inkling2LoopMessageAttentionResidual)
    forward = _message_attention_residual_forward if message else _block_attention_residual_kernel_forward
    extra = (1,) if message else ()
    stack, partial, _ = _call(sources + 1, 1, cuda=False)

    def scored():
        leaves = [t.detach().clone().requires_grad_() for t in (stack, partial)]
        outputs = forward(module, leaves[0][..., 1:, :], leaves[1], *extra)
        outputs = torch.stack(outputs, dim=-2) if isinstance(outputs, tuple) else outputs
        (outputs * torch.linspace(-1.0, 1.0, HIDDEN)).sum().backward()
        return outputs.detach(), leaves[0].grad, leaves[1].grad

    plain = scored()
    with (
        mock.patch.object(family, "block_attention_residual_backward", backward),
        mock.patch.object(inkling2, "is_attention_residual_fusable", return_value=True),
    ):
        return plain, scored()


@pytest.mark.parametrize("eps", [None, 1e-3], ids=["default eps", "eps 1e-3"])
@pytest.mark.parametrize(("module", "sources"), [(1, 2), (3, 9), ("message", 2)])
def test_the_patched_forwards_hand_the_kernel_their_inputs(module, sources, eps):
    """C3. A call admitted to the kernel path, with the closed form standing in for the kernel, gives the plain path's
    outputs bit for bit and its input gradients to ``_C3_RELATIVE_ERROR``, on blocks sliced from a wider stack as the
    message read hands them, at the norm's default eps and at another. Red when the call sites or the Function save,
    pass or return the wrong tensors (a swapped gradient, a lost view offset, a lone query's squeeze, an eps not the
    norm's); the control below is the bound's."""
    module, _, _ = _module_and_queries(module)
    if eps is not None:
        module.norm.eps = eps
    plain, fused = _plain_and_fused(module, sources, _closed_form_backward)
    assert torch.equal(fused[0], plain[0])
    for name, got, want in zip(("blocks", "partial"), fused[1:], plain[1:], strict=True):
        error = _relative_error(got, want)
        assert error < _C3_RELATIVE_ERROR, f"the {name} gradient is {error:.2e} off the plain path's"
    assert not fused[1][..., 0, :].any(), "the gradient reached the block the slice leaves out"


def _scaled_gradient(index: int):
    """The closed form with gradient ``index`` (0 the blocks', 1 the partial block's) one part in 10,000 too large."""

    def backward(*arguments):
        gradients = list(_closed_form_backward(*arguments))
        gradients[index] = gradients[index] * 1.0001
        return tuple(gradients)

    return backward


def _default_eps_backward(grad_out, blocks, partial, query, eps):
    """The closed form at the norm's default eps, whatever eps the call hands it."""
    return _closed_form_backward(grad_out, blocks, partial, query, Inkling2LoopUnweightedRMSNorm().eps)


@pytest.mark.parametrize(
    ("backward", "eps"),
    [(_scaled_gradient(0), None), (_scaled_gradient(1), None), (_default_eps_backward, 1e-3)],
    ids=["blocks' gradient x 1.0001", "partial block's gradient x 1.0001", "default eps for eps 1e-3"],
)
def test_c3_catches_a_gradient_slightly_off(backward, eps):
    """Control for C3's bound: a gradient one part in 10,000 off, or the kernel handed the default eps where the norm
    takes another, lands past ``_C3_RELATIVE_ERROR``."""
    module, _, _ = _module_and_queries(3)
    if eps is not None:
        module.norm.eps = eps
    plain, fused = _plain_and_fused(module, 9, backward)
    errors = [_relative_error(got, want) for got, want in zip(fused[1:], plain[1:], strict=True)]
    # C3's check negated, where the builtin max would drop a NaN past the first error.
    assert not all(error < _C3_RELATIVE_ERROR for error in errors), f"relative errors {errors} within C3's bound"


def test_the_kernel_path_refuses_queries_that_take_a_gradient():
    """Red when a trained query reaches the kernel path, whose backward would drop its gradient silently; under
    no-grad it needs none and runs."""
    module = _block_residual(3).requires_grad_(True)
    blocks, partial, _ = _call(4, 3, cuda=False)
    with pytest.raises(ValueError, match="no gradient for a residual's queries"):
        family.attend_with_kernel_backward(module, blocks, partial)
    with torch.no_grad():
        family.attend_with_kernel_backward(module, blocks, partial)


@pytest.mark.parametrize("module", [1, 3, "message"])
def test_a_trained_query_takes_its_gradient_before_the_norm_backward(module):
    """The matmul form reads its queries after the norm. Autograd runs the latest-recorded ready node first, so a
    trained query's gradient then lands before the norm's backward, the widest step, rather than living through it. Red
    when the queries are read ahead of the norm: Small's residual then peaks one query gradient above upstream's."""
    module, loop_layer, _ = _module_and_queries(module)
    module.requires_grad_(True)
    events = []
    module.query.register_post_accumulate_grad_hook(lambda _: events.append("query"))
    module.norm.register_full_backward_hook(lambda *_: events.append("norm"))
    blocks, partial, _ = _call(3, 1, cuda=False)
    blocks, partial = blocks.requires_grad_(), partial.requires_grad_()
    family.attention_residual_matmul_form(module, blocks, partial, loop_layer).sum().backward()
    assert events == ["query", "norm"]


@pytest.fixture
def registry(monkeypatch):
    monkeypatch.setattr(kernel_warmups, "_warmups", [])


def test_the_family_patches_register_the_warm_up_once(registry):
    """C4. Red when ``apply_inkling2_patches`` stops registering the warm-up: the first steps would compile."""
    apply_inkling2_patches()
    apply_inkling2_patches()
    assert kernel_warmups._warmups.count(family.warm_attention_residuals) == 1


def _tiny(name: str, dtype: torch.dtype = torch.float32) -> nn.Module:
    torch.manual_seed(0)
    return tiny_family_model(TINY_MOE_FAMILIES[name]).to(dtype)


def _most_sources(text: dict) -> int:
    return -(-text["num_hidden_layers"] // text["n_layers_per_attn_res_block"]) + 1


@pytest.mark.parametrize(
    ("name", "text", "queries"),
    [("inkling2_text", TINY_INKLING2_TEXT, set()), ("inkling2_loop_text", TINY_INKLING2_LOOP_TEXT, {1, 3, 4})],
)
def test_the_layouts_are_read_off_the_config_and_queries(name, text, queries):
    """One layout per query count of Inkling-2-Mini's residuals at the config's width and the final residual's sources,
    in the query's dtype and, where the config names one, the config's; a model on the meta device reads the same.
    Inkling-2-Small's residuals run the matmul form, so its model has none: red when the warm-up reads them."""
    eps = Inkling2LoopUnweightedRMSNorm().eps
    model = _tiny(name)
    expected = {(torch.float32, text["hidden_size"], q, eps, _most_sources(text)) for q in queries}
    assert family.attention_residual_layouts(model) == expected
    assert family.attention_residual_layouts(model.to("meta")) == expected
    model.config.dtype = torch.bfloat16
    expected |= {(torch.bfloat16, *layout[1:]) for layout in expected}
    assert family.attention_residual_layouts(model) == expected


@pytest.fixture
def warmed(monkeypatch):
    """The kernel warm-ups' calls, on a CUDA device the host does not have."""
    calls = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(finalization, "apply_fla_launch_options", lambda: None)
    monkeypatch.setattr(family, "warm_block_attention_residual_kernels", lambda *arguments: calls.append(arguments))
    return calls


_BF16_CALLS = {(torch.bfloat16, torch.bfloat16, torch.bfloat16), (torch.bfloat16, torch.float32, torch.bfloat16)}
# fp32 query masters: fp32 activations, or bf16 ones beside an fp32 or a bf16 (FSDP2 mixed precision) query.
_FP32_CALLS = {
    (torch.float32, torch.float32, torch.float32),
    (torch.float32, torch.float32, torch.bfloat16),
    *(
        (torch.bfloat16, partial, query)
        for partial in (torch.bfloat16, torch.float32)
        for query in (torch.float32, torch.bfloat16)
    ),
}


@pytest.mark.parametrize(
    ("dtype", "device", "dtype_calls"),
    [(torch.float32, "cpu", _FP32_CALLS), (torch.bfloat16, "cpu", _BF16_CALLS), (torch.bfloat16, "meta", _BF16_CALLS)],
)
def test_finalizing_warms_every_layout_in_every_dtype_it_can_meet(
    registry, warmed, monkeypatch, dtype, device, dtype_calls
):
    """Each variant once, on the current CUDA device, wherever the residuals sit. Red when a layout or a dtype
    combination a run meets is left out, warmed twice, or skipped for a model not yet on its GPU."""
    apply_inkling2_patches()
    model = _tiny("inkling2_loop_text", dtype).to(device)
    # This module's warm-up alone: another one the patches register would build its kernels on the faked device.
    ours = [warmup for warmup in kernel_warmups._warmups if warmup is family.warm_attention_residuals]
    monkeypatch.setattr(kernel_warmups, "_warmups", ours)
    with logged_messages(family.logger) as messages:
        finalize_loaded_model(model)
    width, sources = TINY_INKLING2_LOOP_TEXT["hidden_size"], _most_sources(TINY_INKLING2_LOOP_TEXT)
    eps = Inkling2LoopUnweightedRMSNorm().eps
    expected = [(CUDA, *dtypes, width, q, eps, sources) for q in (1, 3, 4) for dtypes in dtype_calls]
    assert sorted(warmed, key=str) == sorted(expected, key=str)
    assert any(f"{len(expected)} warm-up calls" in message for message in messages), messages


def test_the_warm_up_ignores_whether_the_queries_train(warmed):
    """A model is warmed as its load finishes, before PEFT freezes its base, so every query still trains then and a
    query's ``requires_grad`` says nothing of the run's. The warm-up compiles the same variants for trained and frozen
    queries. Red when it skips trained ones: a LoRA run would compile its residual kernels mid-step."""
    variants = {}
    for trained in (True, False):
        warmed.clear()
        family.warm_attention_residuals(_tiny("inkling2_loop_text").requires_grad_(trained))
        variants[trained] = sorted(warmed, key=str)
    assert variants[True] and variants[True] == variants[False], variants


@pytest.mark.parametrize(
    ("knob", "cuda", "status"),
    [(None, True, f"{KNOB} is off"), ("0", True, f"{KNOB} is off"), ("1", False, "no CUDA device")],
    ids=["unset", "0", "no CUDA"],
)
def test_a_run_off_the_kernels_warms_nothing_and_says_why(warmed, monkeypatch, knob, cuda, status):
    """Red when a run that leaves the knob unset, the default, compiles the kernel at load."""
    if knob is None:
        monkeypatch.delenv(KNOB)
    else:
        monkeypatch.setenv(KNOB, knob)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
    with logged_messages(family.logger) as messages:
        family.warm_attention_residuals(_tiny("inkling2_loop_text"))
    assert warmed == []
    assert len(messages) == 1 and status in messages[0], messages


def _doubled_matmul_form(module, blocks, partial, loop_layer_idx=None):
    """The kernel path's stand-in, off the matmul form's values so that a call it takes moves the step."""
    return 2 * family.attention_residual_matmul_form(module, blocks, partial, loop_layer_idx)


def _mini_step(model: nn.Module, input_ids: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    model.zero_grad(set_to_none=True)
    logits = model(input_ids=input_ids).logits
    logits.float().square().mean().backward()
    return logits.detach(), {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}


def test_by_default_minis_residuals_run_the_plain_forward_and_backward(monkeypatch):
    """The knob unset and every other check of the predicate passing, a step of the tiny Inkling-2-Mini with its
    queries frozen, as under LoRA, hands no residual to the kernel path and matches the knob-off step bit for bit; the
    knob at 1 hands every call to a stand-in that moves the logits, the control. Red when the default sends Mini's
    residuals to the kernel again, whose backward is not plain autograd's bits."""
    apply_inkling2_patches()
    model = _tiny("inkling2_loop_text")
    for name, param in model.named_parameters():
        param.requires_grad_(not name.endswith(".query"))
    input_ids = torch.randint(0, model.config.vocab_size, (2, 9), generator=torch.Generator().manual_seed(1))
    monkeypatch.setattr(family, "_unfusable_reason", lambda *_: None)
    runs = {}
    for knob in ("0", None, "1"):
        if knob is None:
            monkeypatch.delenv(KNOB)
        else:
            monkeypatch.setenv(KNOB, knob)
        with mock.patch.object(inkling2, "attend_with_kernel_backward", side_effect=_doubled_matmul_form) as entries:
            runs[knob] = (*_mini_step(model, input_ids), entries.call_count)
    (logits, grads, entries), (off_logits, off_grads, off_entries) = runs[None], runs["0"]
    assert entries == off_entries == 0, f"{entries} residual calls took the kernel path with the knob unset"
    assert torch.equal(logits, off_logits)
    assert grads and grads.keys() == off_grads.keys()
    differ = [name for name, grad in off_grads.items() if not torch.equal(grads[name], grad)]
    assert not differ, f"{len(differ)} gradients moved with the knob unset, first {differ[:3]}"
    on_logits, _, on_entries = runs["1"]
    assert on_entries > 0 and not torch.equal(on_logits, off_logits), f"control: {on_entries} calls at knob 1"


@pytest.mark.parametrize("name", ["another family", "inkling2_text"])
def test_a_model_without_minis_residuals_warms_and_logs_nothing(warmed, name):
    """Another family's model, and Inkling-2-Small's, whose residuals run the matmul form: no compile and no status
    line. Red for Small when the warm-up reads its residuals, as it does Mini's above."""
    model = nn.Linear(2, 2) if name == "another family" else _tiny(name)
    with logged_messages(family.logger) as messages:
        family.warm_attention_residuals(model)
    assert warmed == [] and messages == []


def _leaves(blocks: int, queries: int, *, zero: bool = False):
    generator = torch.Generator().manual_seed(blocks * 10 + queries)
    shapes = ((2, 3, blocks, 16), (2, 3, 16), (queries, 16))
    tensors = [torch.randn(*shape, generator=generator, dtype=torch.float64) for shape in shapes]
    if zero:
        tensors[0].zero_()
        tensors[1].zero_()
    return [t.requires_grad_() for t in tensors]


@pytest.mark.parametrize(("blocks", "queries"), [(0, 1), (1, 3), (4, 4), (8, 3)])
def test_the_closed_form_backward_passes_gradcheck(blocks, queries):
    """The derivation the kernels implement, gradient for gradient, with no Triton in the loop."""
    assert torch.autograd.gradcheck(closed_form_attention_residual, (*_leaves(blocks, queries), 1e-6))


def test_the_closed_form_passes_gradcheck_on_zero_states():
    # A zero source's norm is 1/sqrt(eps): finite differences truncate at about rstd**3 / H times the step squared, so
    # the step shrinks and the tolerance widens.
    leaves = _leaves(2, 3, zero=True)
    assert torch.autograd.gradcheck(closed_form_attention_residual, (*leaves, 1e-6), eps=1e-8, atol=1e-6)


@pytest.mark.parametrize(("blocks", "queries"), [(0, 1), (2, 3), (8, 4)])
def test_the_closed_form_is_autograd_of_the_eager_form(blocks, queries):
    leaves = _leaves(blocks, queries)
    probe = torch.randn(2, 3, queries, 16, dtype=torch.float64)
    results = []
    for form in (closed_form_attention_residual, lambda *a: eager_attention_residual(*a, dtype=torch.float64)):
        out = form(*leaves, 1e-6)
        results.append((out, *torch.autograd.grad(out, leaves, probe)))
    for closed, eager in zip(*results, strict=True):
        torch.testing.assert_close(closed, eager, rtol=1e-12, atol=1e-12)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
