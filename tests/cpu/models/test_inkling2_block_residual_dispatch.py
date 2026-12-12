"""Dispatch of Inkling-2-Mini's attention residuals onto the block attention residual kernels' backward: the knob,
each reason a call keeps plain autograd and which reasons log, the patched forwards bitwise unchanged on CPU, the
kernel path's forward and what it saves, its gradients against plain autograd bit for bit with the kernels' torch
forms in their place, Inkling-2-Small's residual left on the matmul form, and the warm-up's registration and the
variants it warms. The kernels themselves run in ``tests/gpu/kernels/test_block_attention_residual_kernels.py``."""

import gc
import inspect
import weakref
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

from halo.kernels import block_attention_residual as kernels
from halo.kernels.block_attention_residual import OuterProductFactors, SplitSources
from halo.kernels.unweighted_rms_norm import row_rstd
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
    TORCH_LAUNCH_FORMS,
    eager_attention_residual,
    expected_backwards,
    torch_ordered_matmul,
)
from tests.cpu.models.inkling2_excitation import excite_fused_paths

KNOB = "HALO_ATTENTION_RESIDUAL_KERNELS"
SHARED_KNOB = "HALO_ATTENTION_RESIDUAL_SHARED_MESSAGE_NORM"
FACTOR_KNOB = "HALO_ATTENTION_RESIDUAL_SAVED_NORM_FACTOR"
IN_PLACE_KNOB = "HALO_ATTENTION_RESIDUAL_IN_PLACE_SOURCES"
SMALL_MATMUL_KNOB = "HALO_ATTENTION_RESIDUAL_SMALL_MATMULS"
HIDDEN = 64
CUDA = torch.device("cuda", 0)
LOOP_LAYERS = (2, 6)


class _ShardedQuery(nn.Parameter):
    """A parameter subclass, as FSDP2's sharded DTensor parameter is between forwards."""


@pytest.fixture(autouse=True)
def _fresh_fallback_log(monkeypatch):
    monkeypatch.setattr(family, "_warned_fallbacks", set())
    monkeypatch.setenv(KNOB, "1")
    # The kernels serve Hopper alone: the calls here report CUDA on a Hopper device unless a test says otherwise.
    monkeypatch.setattr(family, "is_hopper_process", lambda: True)
    # The kernel path holds plain autograd's bits with the small matmuls on cuBLAS, which their fixed order on Hopper
    # leaves; the small matmuls' own tests set the switch, or unset it for its default.
    monkeypatch.setenv(SMALL_MATMUL_KNOB, "0")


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


def _call(sources: int, queries: int, dtype=torch.float32, *, cuda: bool = True, lead: tuple[int, ...] = (2, 7)):
    """Blocks, partial block and query of a call on ``lead`` tokens, reporting CUDA unless ``cuda`` is off."""
    generator = torch.Generator().manual_seed(sources * 10 + queries)
    tensors = (
        torch.randn(*lead, sources - 1, HIDDEN, generator=generator, dtype=dtype),
        torch.randn(*lead, HIDDEN, generator=generator, dtype=dtype),
        torch.randn(queries, HIDDEN, generator=generator, dtype=dtype),
    )
    return tuple(t.as_subclass(CudaLike) for t in tensors) if cuda else tensors


def test_the_knob_is_read_per_call_and_defaults_on(monkeypatch):
    monkeypatch.delenv(KNOB)
    assert family.uses_attention_residual_kernels()
    monkeypatch.setenv(KNOB, "0")
    assert not family.uses_attention_residual_kernels()
    monkeypatch.setenv(KNOB, "1")
    assert family.uses_attention_residual_kernels()


@pytest.mark.parametrize(("module", "sources", "queries"), [(1, 2, 1), (3, 5, 3), (3, 17, 3), ("message", 2, 4)])
def test_a_frozen_cuda_residual_runs_on_the_kernels(module, sources, queries):
    """Red when a check refuses a call the kernels serve: the decoder residuals, at any source count, and the message
    read stay off them."""
    module = _message_residual() if module == "message" else _block_residual(module)
    assert family._unfusable_reason(module, *_call(sources, queries)) is None
    assert family.is_attention_residual_fusable(module, *_call(sources, queries))


@pytest.mark.parametrize(("module", "sources", "queries"), [(1, 2, 1), (3, 5, 3), ("message", 2, 4)])
def test_off_hopper_a_call_the_kernels_serve_keeps_plain_autograd_silently(monkeypatch, module, sources, queries):
    """On a GPU other than Hopper, a call the kernels take on Hopper keeps plain autograd as an expected fallback and
    logs nothing. Red when the predicate admits it off Hopper, where the kernels are unverified."""
    monkeypatch.setattr(family, "is_hopper_process", lambda: False)
    module = _message_residual() if module == "message" else _block_residual(module)
    assert family._unfusable_reason(module, *_call(sources, queries)) == family._EXPECTED_FALLBACK
    with logged_messages(family.logger) as messages:
        assert not family.is_attention_residual_fusable(module, *_call(sources, queries))
    assert messages == []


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
    """Under autocast the matmul form multiplies in the autocast dtype, which the backward's fp32 ops would not match:
    the call keeps the matmul form, and rank 0 says so once, as for any refusal the run did not ask for."""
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


def _saved_bytes(tensors, *excluded: torch.Tensor) -> int:
    """Bytes of the storages ``tensors`` hold, a view's base among them, other than ``excluded``'s storages."""
    skipped = {t.untyped_storage().data_ptr() for t in excluded}
    storages = {t.untyped_storage().data_ptr(): t.untyped_storage().nbytes() for t in tensors}
    return sum(nbytes for pointer, nbytes in storages.items() if pointer not in skipped)


@pytest.mark.parametrize("hopper", [False, True], ids=["other GPU", "Hopper"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize(("module", "sources"), [(1, 2), (3, 9), ("message", 2)])
def test_the_kernel_path_runs_the_matmul_form_and_saves_what_its_graph_saves(
    monkeypatch, module, sources, dtype, hopper
):
    """C2. The kernel path's forward is the matmul form's values bit for bit, records no graph, and saves the fp32
    sources, their norm and the softmax weights, as the forward computed them, the queries as the view of the
    parameter they are and, on Hopper, the norm factor autograd's graph keeps for the norm's product, in no more memory
    than the matmul form's graph keeps. Red when its forward is written apart from the matmul form, saves another
    tensor, keeps more, or hands the backward a norm factor off autograd's or none on Hopper."""
    monkeypatch.setattr(family, "is_hopper_process", lambda: hopper)
    module, loop_layer, queries = _module_and_queries(module)
    blocks, partial, _ = _call(sources, 1, dtype, cuda=False)
    blocks, partial = blocks.requires_grad_(), partial.requires_grad_()
    fused = family.attend_with_kernel_backward(module, blocks, partial, loop_layer)
    assert fused.grad_fn is not None and type(fused.grad_fn).__name__ == "_KernelBackwardResidualBackward"
    assert torch.equal(fused, family.attention_residual_matmul_form(module, blocks, partial, loop_layer))
    saved = _saved_by(family.attend_with_kernel_backward, module, blocks, partial, loop_layer)
    stacked, normed, *rstd, weights, saved_queries = saved
    expected_stacked = torch.cat([blocks, partial.unsqueeze(-2)], dim=-2).float()
    assert torch.equal(stacked, expected_stacked)
    graph_normed = module.norm(expected_stacked.detach().requires_grad_())
    assert torch.equal(normed, graph_normed)
    if hopper:
        assert len(rstd) == 1 and torch.equal(rstd[0], graph_normed.grad_fn._saved_other)
    else:
        assert rstd == []
    scale = HIDDEN**-0.5
    assert torch.equal(weights, (normed @ queries.float().T * scale).softmax(dim=-2))
    assert saved_queries.data_ptr() == queries.data_ptr() and saved_queries.shape == queries.shape
    plain = _saved_by(family.attention_residual_matmul_form, module, blocks, partial, loop_layer)
    kept = _saved_bytes((stacked, normed, *rstd, weights), blocks, partial, module.query)
    assert 0 < kept <= _saved_bytes(plain, blocks, partial, module.query)


@pytest.mark.parametrize(("knob", "hopper"), [("1", True), ("1", False), ("0", True), ("0", False)])
def test_only_hopper_hands_the_norm_factor_to_the_backward(monkeypatch, torch_launches, knob, hopper):
    """A. On Hopper, with ``HALO_ATTENTION_RESIDUAL_SAVED_NORM_FACTOR`` on, the forward writes the norm out and hands
    its factor over, and the backward computes none; anywhere else, or with the knob at 0, the forward calls the norm
    and the backward recomputes the factor once. Either way outputs and gradients are plain autograd's bit for bit.
    Red when a GPU other than Hopper, where the written-out norm is unmeasured, takes it, when the knob stops turning
    it off, or when the backward recomputes a factor it was handed."""
    monkeypatch.setenv(FACTOR_KNOB, knob)
    monkeypatch.setattr(family, "is_hopper_process", lambda: hopper)
    saves = knob == "1" and hopper
    assert family._saves_norm_factor() is saves
    module, _, _ = _module_and_queries(1)
    plain, fused = _plain_and_fused(module, 5, (torch.bfloat16, torch.float32))
    _assert_bitwise(fused, plain)
    blocks, partial, _ = _call(5, 1, cuda=False)
    blocks, partial = blocks.requires_grad_(), partial.requires_grad_()
    with (
        mock.patch.object(family, "row_rstd", wraps=family.row_rstd) as factors,
        mock.patch.object(module.norm, "forward", wraps=module.norm.forward) as norm_calls,
    ):
        (output,) = family.attend_with_kernel_backward(module, blocks, partial).unbind(-2)
        in_forward = (factors.call_count, norm_calls.call_count)
        output.sum().backward()
    assert in_forward == ((1, 0) if saves else (0, 1)), f"norm factors and norm calls in the forward: {in_forward}"
    assert factors.call_count - in_forward[0] == int(not saves), "norm factors the backward computed"


@pytest.mark.parametrize("mode", [torch.no_grad, torch.inference_mode], ids=["no_grad", "inference_mode"])
@pytest.mark.parametrize(("module", "sources"), [(1, 2), (3, 9), ("message", 2)])
def test_under_no_grad_the_kernel_path_skips_the_function(module, sources, mode):
    """A reentrant checkpoint's first pass and decoding run the kernel path under no-grad, where the Function would
    save nothing: the call returns the matmul form's values bit for bit without entering it, and with grad on enters
    it once. Red when the no-grad pass goes through the Function, whose host cost every checkpointed residual then
    pays, or when its values move off the matmul form's."""
    module, loop_layer, _ = _module_and_queries(module)
    blocks, partial, _ = _call(sources, 1, cuda=False)
    blocks, partial = blocks.requires_grad_(), partial.requires_grad_()
    expected = family.attention_residual_matmul_form(module, blocks, partial, loop_layer).detach()
    function = family._KernelBackwardResidual
    with mock.patch.object(function, "apply", wraps=function.apply) as applied:
        with mode():
            got = family.attend_with_kernel_backward(module, blocks, partial, loop_layer)
        assert applied.call_count == 0 and got.grad_fn is None
        assert torch.equal(got, expected)
        family.attend_with_kernel_backward(module, blocks, partial, loop_layer)
        assert applied.call_count == 1


def _gradients(outputs, offset: bool) -> list[torch.Tensor]:
    """A gradient per output, each fresh or, with ``offset``, a view 4 bytes into a buffer."""
    generator = torch.Generator().manual_seed(len(outputs))
    grads = []
    for output in outputs:
        buffer = torch.randn(output.numel() + int(offset), generator=generator)
        grads.append(buffer[int(offset) :].view(output.shape))
    return grads


def _layout(grad: torch.Tensor) -> tuple:
    return grad.dtype, tuple(grad.shape), grad.stride(), grad.storage_offset()


def _plain_and_fused(
    module: nn.Module,
    sources: int,
    dtypes,
    *,
    offset: bool = False,
    lead: tuple[int, ...] = (2, 7),
    cuda: bool = False,
) -> tuple[tuple, tuple]:
    """The plain path's and the kernel path's outputs, input gradients and the layouts the call hands its inputs'
    gradients on in (dtype, shape, strides, offset, and whether the two share a buffer), for one call on ``lead``
    tokens of blocks sliced from a wider stack as the message read hands them, reporting CUDA where ``cuda`` says,
    and on fresh gradients or, with ``offset``, gradients 4 bytes into a buffer."""
    message = isinstance(module, Inkling2LoopMessageAttentionResidual)
    forward = _message_attention_residual_forward if message else _block_attention_residual_kernel_forward
    extra = (1,) if message else ()
    block_dtype, partial_dtype = dtypes
    stack, partial, _ = _call(sources + 1, 1, cuda=cuda, lead=lead)
    stack, partial = stack.to(block_dtype), partial.to(partial_dtype)

    def scored():
        leaves = [t.detach().clone().requires_grad_() for t in (stack, partial)]
        blocks, handed = leaves[0][..., 1:, :], {}
        blocks.register_hook(lambda grad: handed.__setitem__("blocks", grad))
        leaves[1].register_hook(lambda grad: handed.__setitem__("partial", grad))
        outputs = forward(module, blocks, leaves[1], *extra)
        outputs = outputs if isinstance(outputs, tuple) else (outputs,)
        torch.autograd.backward(outputs, _gradients(outputs, offset))
        shared = handed["blocks"].untyped_storage().data_ptr() == handed["partial"].untyped_storage().data_ptr()
        layouts = (_layout(handed["blocks"]), _layout(handed["partial"]), shared)
        return torch.stack([o.detach() for o in outputs]), leaves[0].grad, leaves[1].grad, layouts

    plain = scored()
    with mock.patch.object(inkling2, "is_attention_residual_fusable", return_value=True):
        return plain, scored()


def _use_torch_launches(monkeypatch) -> list[bool]:
    """The kernels' torch forms in their place, on a GPU other than Hopper with fp32 matmuls at full precision unless
    a test says otherwise; returns whether each products launch took a lone query's outer products."""
    formed = []
    products = TORCH_LAUNCH_FORMS["norm_gradient_products"]

    def recorded(stacked, normed_grad, *logits_term):
        formed.append(isinstance(normed_grad, OuterProductFactors))
        return products(stacked, normed_grad, *logits_term)

    monkeypatch.setattr(family, "norm_gradient_products", recorded)
    monkeypatch.setattr(family, "ordered_matmul", TORCH_LAUNCH_FORMS["ordered_matmul"])
    monkeypatch.setattr(family, "source_gradients", TORCH_LAUNCH_FORMS["source_gradients"])
    monkeypatch.setattr(family, "source_products", TORCH_LAUNCH_FORMS["source_products"])
    monkeypatch.setattr(family, "is_hopper_process", lambda: False)
    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", False)
    return formed


@pytest.fixture
def torch_launches(monkeypatch):
    """The kernels' torch forms in their place, the backward's calls counted and each products launch's form."""
    launches = SimpleNamespace(backwards=[], formed=_use_torch_launches(monkeypatch))
    backward = family.attention_residual_backward

    def counted(*args, **kwargs):
        launches.backwards.append(args)
        return backward(*args, **kwargs)

    monkeypatch.setattr(family, "attention_residual_backward", counted)
    return launches


def _assert_bitwise(fused: tuple, plain: tuple) -> None:
    names = ("outputs", "blocks' gradient", "partial's gradient")
    for name, got, want in zip(names, fused[:3], plain[:3], strict=True):
        assert got.dtype == want.dtype and torch.equal(got, want), f"the kernel path moved the {name}"
    assert fused[3] == plain[3], f"handed-back layouts {fused[3]} where autograd hands {plain[3]}"


@pytest.mark.parametrize("outer", [False, True], ids=["materialized", "outer products"])
@pytest.mark.parametrize(
    "dtypes",
    [
        (torch.float32, torch.float32),
        (torch.bfloat16, torch.float32),
        (torch.bfloat16, torch.bfloat16),
        (torch.float32, torch.bfloat16),
        (torch.bfloat16, torch.float16),
    ],
    ids=["fp32", "bf16 blocks, fp32 partial", "bf16", "fp32 blocks, bf16 partial", "bf16 blocks, fp16 partial"],
)
@pytest.mark.parametrize("eps", [None, 1e-3], ids=["default eps", "eps 1e-3"])
@pytest.mark.parametrize(
    ("module", "sources"), [(1, 1), (1, 2), (1, 5), (3, 5), (3, 9), ("message", 2), ("message", 3)]
)
def test_the_kernel_path_is_plain_autograd_bit_for_bit(
    torch_launches, monkeypatch, module, sources, eps, dtypes, outer
):
    """C3. A call admitted to the kernel path, the kernels' torch forms in their place, gives the plain path's outputs
    and input gradients bit for bit, at the norm's default eps and at another, with a lone query's outer products in
    the kernels (over two sources or more) or in torch's matmuls, on blocks sliced from a wider stack. Red when the call sites, the Function or
    the backward save, pass, order or return the wrong tensors (a swapped gradient, a lost view offset, a lone query's
    squeeze, an eps not the norm's, a cast or a view autograd does not make); the controls below are its own."""
    monkeypatch.setattr(family, "is_hopper_process", lambda: outer)
    module, _, queries = _module_and_queries(module)
    if eps is not None:
        module.norm.eps = eps
    plain, fused = _plain_and_fused(module, sources, dtypes)
    assert len(torch_launches.backwards) == 1
    assert torch_launches.formed == [outer and queries.shape[0] == 1 and sources > 1]
    _assert_bitwise(fused, plain)
    assert not fused[1][..., 0, :].any(), "the gradient reached the block the slice leaves out"


@pytest.mark.parametrize("outer", [False, True], ids=["materialized", "outer products"])
def test_a_lone_querys_offset_gradient_is_plain_autograd_bit_for_bit(torch_launches, monkeypatch, outer):
    """C3 with the lone query's gradient a view 4 bytes into a buffer, which the backward copies to the layout
    unbind's backward would stack."""
    monkeypatch.setattr(family, "is_hopper_process", lambda: outer)
    module, _, _ = _module_and_queries(1)
    plain, fused = _plain_and_fused(module, 5, (torch.bfloat16, torch.float32), offset=True)
    assert torch_launches.formed == [outer]
    _assert_bitwise(fused, plain)


@pytest.mark.parametrize("outer", [False, True], ids=["materialized", "outer products"])
@pytest.mark.parametrize(
    "dtypes",
    [(torch.bfloat16, torch.float32), (torch.float32, torch.bfloat16), (torch.bfloat16, torch.float16)],
    ids=["bf16 blocks, fp32 partial", "fp32 blocks, bf16 partial", "bf16 blocks, fp16 partial"],
)
@pytest.mark.parametrize(("module", "sources"), [(1, 3), ("message", 3)])
def test_a_one_token_call_is_plain_autograd_bit_for_bit(torch_launches, monkeypatch, module, sources, dtypes, outer):
    """C3 on one token, where autograd's cast copy of a source of another dtype (``.to``) keeps the stack's strides
    on its size-1 dimensions; the GPU test holds the kernels to these layouts."""
    monkeypatch.setattr(family, "is_hopper_process", lambda: outer)
    module, _, queries = _module_and_queries(module)
    plain, fused = _plain_and_fused(module, sources, dtypes, lead=(1, 1))
    assert torch_launches.formed == [outer and queries.shape[0] == 1]
    _assert_bitwise(fused, plain)


def test_c3_catches_a_one_token_cast_copy_in_contiguous_strides(torch_launches, monkeypatch):
    """Control for the one-token C3: cast copies re-laid in contiguous strides keep every value and change the
    layouts autograd hands on."""
    launch = TORCH_LAUNCH_FORMS["source_gradients"]

    def restrided(*args, **kwargs):
        return tuple(
            None if t is None else torch.empty(t.shape, dtype=t.dtype).copy_(t) for t in launch(*args, **kwargs)
        )

    monkeypatch.setattr(family, "source_gradients", restrided)
    module, _, _ = _module_and_queries(1)
    plain, fused = _plain_and_fused(module, 3, (torch.bfloat16, torch.float16), lead=(1, 1))
    with pytest.raises(AssertionError, match="handed-back layouts"):
        _assert_bitwise(fused, plain)


def _summed_in_fp64(stacked, normed_grad, rstd, square_grads, **kwargs):
    """``source_gradients``'s torch form with its two terms summed in fp64 and rounded once."""
    exact = normed_grad.double().view(stacked.shape) * rstd.double() + square_grads.double() * stacked.double() * 2
    return TORCH_LAUNCH_FORMS["source_gradients"](
        stacked, exact.float(), torch.ones_like(rstd), torch.zeros_like(square_grads), **kwargs
    )


def test_c3_catches_terms_summed_before_one_rounding(monkeypatch):
    """Control for C3: a gradient whose two terms are summed in fp64 and rounded once keeps the outputs and moves the
    gradients."""
    _use_torch_launches(monkeypatch)
    monkeypatch.setattr(family, "source_gradients", _summed_in_fp64)
    plain, fused = _plain_and_fused(_module_and_queries(3)[0], 9, (torch.float32, torch.float32))
    assert torch.equal(fused[0], plain[0])
    assert not (torch.equal(fused[1], plain[1]) and torch.equal(fused[2], plain[2])), "control: the gradients agreed"


def test_c3_catches_a_backward_at_another_eps(monkeypatch):
    """Control for C3: the backward handed the norm factor at the norm's default eps, where the norm takes 1e-3, moves
    the gradients."""
    _use_torch_launches(monkeypatch)
    backward = family.attention_residual_backward

    def at_the_default_eps(grad_out, stacked, normed, weights, queries, rstd, **kwargs):
        rstd = row_rstd(stacked, Inkling2LoopUnweightedRMSNorm().eps)
        return backward(grad_out, stacked, normed, weights, queries, rstd, **kwargs)

    monkeypatch.setattr(family, "attention_residual_backward", at_the_default_eps)
    module = _module_and_queries(3)[0]
    module.norm.eps = 1e-3
    plain, fused = _plain_and_fused(module, 9, (torch.float32, torch.float32))
    assert torch.equal(fused[0], plain[0])
    assert not (torch.equal(fused[1], plain[1]) and torch.equal(fused[2], plain[2])), "control: the gradients agreed"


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
def in_place(torch_launches, monkeypatch) -> list[tuple[str, bool]]:
    """The forward's in-place reads on CPU: the kernels' torch forms in their place and the norm factor handed over, as
    on Hopper, with the outer products left to torch; returns each forward launch's sources and whether it scaled
    them by a factor."""
    monkeypatch.setattr(family, "_saves_norm_factor", lambda: True)
    launches, form = [], TORCH_LAUNCH_FORMS["source_products"]

    def recorded(sources, rstd=None):
        launches.append((type(sources).__name__, rstd is not None))
        return form(sources, rstd)

    monkeypatch.setattr(family, "source_products", recorded)
    return launches


def test_the_in_place_knob_is_read_per_call_and_defaults_on(monkeypatch):
    monkeypatch.delenv(IN_PLACE_KNOB, raising=False)
    assert family.uses_in_place_sources()
    monkeypatch.setenv(IN_PLACE_KNOB, "0")
    assert not family.uses_in_place_sources()


@pytest.mark.parametrize(
    ("knob", "hopper", "factor_knob", "cuda", "reads"),
    [
        ("1", True, "1", True, True),
        ("0", True, "1", True, False),
        ("1", False, "1", True, False),
        ("1", True, "0", True, False),
        ("1", True, "1", False, False),
    ],
    ids=["on", "knob off", "another GPU", "factor recomputed", "CPU"],
)
def test_only_a_cuda_call_on_hopper_with_its_factor_handed_over_reads_in_place(
    monkeypatch, knob, hopper, factor_knob, cuda, reads
):
    """The forward reads its sources in place only where its norm factor is handed over (on Hopper, the knob of the
    saved factor on) and its own knob is on, for CUDA tensors. Red when another GPU, a recomputed factor (which the
    in-place squares would not give the backward) or the knob at 0 reads in place."""
    monkeypatch.setenv(IN_PLACE_KNOB, knob)
    monkeypatch.setenv(FACTOR_KNOB, factor_knob)
    monkeypatch.setattr(family, "is_hopper_process", lambda: hopper)
    blocks, partial, _ = _call(3, 1, cuda=cuda)
    found = family._find_split_sources(blocks, partial)
    assert (found is not None) is reads
    if reads:
        assert found.blocks is blocks and found.partial is partial


@pytest.mark.parametrize(
    "dtypes",
    [(torch.bfloat16, torch.float32), (torch.bfloat16, torch.bfloat16), (torch.float32, torch.float32)],
    ids=["bf16 blocks, fp32 partial", "bf16", "fp32"],
)
@pytest.mark.parametrize(("module", "sources"), [(1, 1), (1, 5), (3, 5), ("message", 3)])
def test_sources_read_in_place_are_plain_autograd_bit_for_bit(in_place, torch_launches, module, sources, dtypes):
    """A CUDA call whose forward reads its sources in place, the kernels' torch forms in their place, gives the plain
    path's outputs, input gradients and their layouts bit for bit, its forward launching the squares and then the
    normalized sources, its backward reading the split sources again. Red when the forward or the Function's saves
    hand the backward other sources, or the forward skips the in-place reads."""
    module, _, _ = _module_and_queries(module)
    plain, fused = _plain_and_fused(module, sources, dtypes, cuda=True)
    _assert_bitwise(fused, plain)
    assert fused[3] == plain[3], "the in-place path handed its gradients back in other layouts"
    assert in_place == [("SplitSources", False), ("SplitSources", True)]
    assert type(torch_launches.backwards[0][1]).__name__ == "SplitSources"


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize(("module", "sources"), [(1, 2), (3, 9), ("message", 2)])
def test_sources_read_in_place_save_the_inputs_not_a_stack(in_place, monkeypatch, module, sources, dtype):
    """Read in place, the Function saves the call's inputs, the norm, its factor and the weights: the stacked path's
    saves less its fp32 stack, with the norm and the factor of the same values. Red when a stack is still built and
    saved, or the inputs saved are not the call's."""
    module, loop_layer, _ = _module_and_queries(module)
    blocks, partial, _ = _call(sources, 1, dtype)
    blocks, partial = blocks.requires_grad_(), partial.requires_grad_()
    saved = _saved_by(family.attend_with_kernel_backward, module, blocks, partial, loop_layer)
    saved_blocks, saved_partial, normed, rstd, weights, _ = saved
    assert (saved_blocks.data_ptr(), saved_partial.data_ptr()) == (blocks.data_ptr(), partial.data_ptr())
    monkeypatch.setenv(IN_PLACE_KNOB, "0")
    # A message read's held norm would serve the second read as it came: the stacked path normalizes afresh.
    setattr(module, family._SHARED_MESSAGE_SOURCES_ATTR, None)
    stacked_saves = _saved_by(family.attend_with_kernel_backward, module, blocks, partial, loop_layer)
    stacked, *rest = stacked_saves
    assert all(torch.equal(got, want) for got, want in zip((normed, rstd, weights), rest, strict=False))
    in_place_bytes = _saved_bytes(saved, blocks, partial, module.query)
    assert in_place_bytes == _saved_bytes(stacked_saves, blocks, partial, module.query) - stacked.nbytes


_UNREAD_LAYOUTS = {
    "strided rows": (lambda b, p: (torch.stack([b, b], -1).flatten(-2)[..., ::2], p), "rows are not contiguous"),
    "padded rows": (lambda b, p: (torch.cat([b, b[..., :16]], -1)[..., :HIDDEN], p), "rows are not contiguous"),
    "odd token stride": (lambda b, p: (b, torch.cat([p, p[..., :1]], -1)[..., :HIDDEN]), "no one multiple of 16"),
    "tokens of two strides": (lambda b, p: (b, p.transpose(0, 1).contiguous().transpose(0, 1)), "no one multiple"),
    "misaligned": (lambda b, p: (b, torch.empty(p.numel() + 1)[1:].view(p.shape).copy_(p)), "off 16 bytes"),
    "token stride a multiple of 8 alone": (
        lambda b, p: (b, torch.cat([p, p[..., :8]], -1)[..., :HIDDEN]),
        "no one multiple of 16",
    ),
}


@pytest.mark.parametrize("layout", list(_UNREAD_LAYOUTS))
def test_a_layout_the_kernels_do_not_read_stacks_its_sources_and_says_so_once(in_place, layout):
    """Sources whose rows, token strides or address the kernels do not read in place stack in fp32 as before, the
    call's values unchanged, and rank 0 names the reason once. Red when such a call is read in place, which would read
    the wrong cells or compile a binary the warm-up did not."""
    change, reason = _UNREAD_LAYOUTS[layout]
    module = _block_residual(1)
    blocks, partial, _ = _call(4, 1, cuda=False)
    blocks, partial = (t.as_subclass(CudaLike) for t in change(blocks, partial))
    assert reason in family.split_sources_refusal(SplitSources(blocks, partial))
    with logged_messages(family.logger) as messages:
        got = [family.attend_with_kernel_backward(module, blocks, partial) for _ in range(2)]
    assert in_place == []
    assert all(torch.equal(g, family.attention_residual_matmul_form(module, blocks, partial)) for g in got)
    assert len(messages) == 1 and reason in messages[0] and "stacks its sources" in messages[0], messages


@pytest.fixture
def norms(monkeypatch) -> list[nn.Module]:
    """The module of each normalization the kernel path computes."""
    computed = []
    normalize = family._normalized_sources

    def counted(module, blocks, partial):
        computed.append(module)
        return normalize(module, blocks, partial)

    monkeypatch.setattr(family, "_normalized_sources", counted)
    return computed


def _message_pass(module: nn.Module, blocks: torch.Tensor, partial: torch.Tensor) -> torch.Tensor:
    """Every looped layer's messages of one later pass, read off one block stack and partial block in upstream's
    order, stacked."""
    reads = [_message_attention_residual_forward(module, blocks, partial, layer) for layer in range(len(module.query))]
    return torch.stack(reads)


@pytest.mark.parametrize("shared", ["1", "0"], ids=["shared", "per read"])
@pytest.mark.parametrize(
    "dtypes",
    [(torch.bfloat16, torch.bfloat16), (torch.bfloat16, torch.float32), (torch.float32, torch.float32)],
    ids=["bf16", "bf16 blocks, fp32 partial", "fp32"],
)
def test_a_passs_message_reads_normalize_once_and_keep_autograds_bits(
    torch_launches, norms, monkeypatch, dtypes, shared
):
    """D1. A later pass's message reads, every looped layer's off one block stack and partial block in upstream's
    order, normalize once with sharing on (once per read off), every read's backward reading that one stack and norm,
    one backward per read, and the module holds nothing once the last looped layer has read; outputs and input
    gradients are plain autograd's bit for bit either way. Red when the reads stop sharing (count, saved bytes), when
    the held norm outlives the pass, or when a shared read moves a bit."""
    monkeypatch.setenv(SHARED_KNOB, shared)
    module = _message_residual()
    stack, partial, _ = _call(3, 1, cuda=False)
    stack, partial = stack.to(dtypes[0]), partial.to(dtypes[1])

    def scored(fused: bool):
        leaves = [t.detach().clone().requires_grad_() for t in (stack, partial)]
        saved = []
        with (
            mock.patch.object(inkling2, "is_attention_residual_fusable", return_value=fused),
            torch.autograd.graph.saved_tensors_hooks(lambda t: saved.append(t) or t, lambda t: t),
        ):
            outputs = _message_pass(module, leaves[0][..., 1:, :], leaves[1])
        (outputs * torch.linspace(-1.0, 1.0, HIDDEN)).sum().backward()
        return (outputs.detach(), leaves[0].grad, leaves[1].grad), saved, leaves

    plain, _, _ = scored(False)
    fused, saved, leaves = scored(True)
    reads = module.query.shape[0]
    assert len(norms) == (1 if shared == "1" else reads), f"{len(norms)} normalizations over {reads} reads"
    assert len(torch_launches.backwards) == reads
    assert getattr(module, family._SHARED_MESSAGE_SOURCES_ATTR, None) is None, "the shared norm outlived its pass"
    for name, got, want in zip(("messages", "blocks' gradient", "partial's gradient"), fused, plain, strict=True):
        assert got.dtype == want.dtype and torch.equal(got, want), f"sharing moved the {name}"
    lead = stack.shape[:-2]
    stack_bytes = 2 * lead.numel() * 2 * HIDDEN * 4  # the fp32 sources and their norm, two rows a token
    weights_bytes = lead.numel() * 2 * 4 * 4
    expected = (1 if shared == "1" else reads) * stack_bytes + reads * weights_bytes
    assert _saved_bytes(saved, *leaves, module.query) == expected


def test_a_read_off_other_tensors_or_changed_values_normalizes_again(norms):
    """D2. A held norm serves only reads of the tensors it came from at the versions it saw: a read off another partial
    block, one after the stack changed in place and one after the partial block did normalize again and return the
    matmul form's values on what they read. Red when the identity check or either input's version check is dropped,
    which hands such a read the stale norm's messages."""
    module = _message_residual()
    stack, partial, _ = _call(3, 1, cuda=False)
    blocks, other = stack[..., 1:, :], partial.clone()
    family.attend_with_kernel_backward(module, blocks, partial, 0)
    family.attend_with_kernel_backward(module, blocks, partial, 1)
    assert len(norms) == 1
    family.attend_with_kernel_backward(module, blocks, other, 2)
    assert len(norms) == 2
    stack.mul_(2.0)
    got = family.attend_with_kernel_backward(module, blocks, other, 2)
    assert len(norms) == 3
    assert torch.equal(got, family.attention_residual_matmul_form(module, blocks, other, 2))
    other.mul_(2.0)
    got = family.attend_with_kernel_backward(module, blocks, other, 2)
    assert len(norms) == 4
    assert torch.equal(got, family.attention_residual_matmul_form(module, blocks, other, 2))


def test_a_pass_cut_short_holds_its_norm_no_longer_than_its_inputs():
    """Between reads the module holds the shared norm by weak references to the inputs it came from, and either input's
    death empties it: a pass cut short after its first read, its inputs and output then dropped, leaves neither the
    partial block (and its graph) nor the stack and norm alive through the module. Red when the module holds the
    inputs themselves or keeps the norm past them."""
    module = _message_residual()
    stack, partial, _ = _call(3, 1, cuda=False)
    blocks, hidden = stack[..., 1:, :], partial.requires_grad_() * 2
    output = family.attend_with_kernel_backward(module, blocks, hidden, 0)
    held = getattr(module, family._SHARED_MESSAGE_SOURCES_ATTR)
    reachable = {"partial block": weakref.ref(hidden), "stack": weakref.ref(held.sources[0].stacked)}
    del blocks, hidden, output, held
    gc.collect()
    alive = [name for name, ref in reachable.items() if ref() is not None]
    assert not alive, f"the module keeps the {alive} of a pass cut short alive"
    assert getattr(module, family._SHARED_MESSAGE_SOURCES_ATTR).sources == []


@pytest.mark.parametrize(("module", "sources"), [(1, 3), ("message", 2)])
def test_the_no_grad_first_pass_reads_its_sources_in_place(in_place, module, sources):
    """A reentrant checkpoint's no-grad first pass, about half of a step's residual forwards, reads its sources in
    place too and returns the matmul form's values. Red when only the recorded call reads in place."""
    module, loop_layer, _ = _module_and_queries(module)
    blocks, partial, _ = _call(sources, 1)
    with torch.no_grad():
        got = family.attend_with_kernel_backward(module, blocks, partial, loop_layer)
    assert in_place == [("SplitSources", False), ("SplitSources", True)], in_place
    assert torch.equal(got, family.attention_residual_matmul_form(module, blocks, partial, loop_layer))


def test_a_pass_cut_short_holds_no_source_read_in_place(in_place):
    """Read in place, the held norm keeps no stack and no reference to the inputs it was read from: a pass cut short
    after its first read, its inputs and output then dropped, leaves neither the partial block nor the norm alive
    through the module. Red when the held sources keep the inputs, as a held ``SplitSources`` would."""
    module = _message_residual()
    stack, partial, _ = _call(3, 1)
    blocks, hidden = stack[..., 1:, :], partial.requires_grad_() * 2
    output = family.attend_with_kernel_backward(module, blocks, hidden, 0)
    held = getattr(module, family._SHARED_MESSAGE_SOURCES_ATTR)
    assert in_place and held.sources[0].stacked is None
    reachable = {"partial block": weakref.ref(hidden), "norm": weakref.ref(held.sources[0].normed)}
    del blocks, hidden, output, held
    gc.collect()
    alive = [name for name, ref in reachable.items() if ref() is not None]
    assert not alive, f"the module keeps the {alive} of a pass cut short alive"


def test_a_replaced_norm_is_freed_without_a_collection():
    """A read off other tensors replaces the held norm, and the old stack and norm go at once, with the cyclic garbage
    collector off: nothing in the held entry refers back to it. Red when the entry sits in a reference cycle, which
    would keep the old norm until a collection."""
    module = _message_residual()
    stack, partial, _ = _call(3, 1, cuda=False)
    blocks = stack[..., 1:, :]
    family.attend_with_kernel_backward(module, blocks, partial, 0)
    old = weakref.ref(getattr(module, family._SHARED_MESSAGE_SOURCES_ATTR).sources[0].normed)
    gc.disable()
    try:
        family.attend_with_kernel_backward(module, blocks, partial.clone(), 0)
        assert old() is None, "the replaced norm outlived its entry"
    finally:
        gc.enable()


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


@pytest.mark.parametrize(
    ("name", "text", "queries"),
    [("inkling2_text", TINY_INKLING2_TEXT, set()), ("inkling2_loop_text", TINY_INKLING2_LOOP_TEXT, {1, 3, 4})],
)
def test_the_layouts_are_read_off_the_config_and_queries(name, text, queries):
    """One layout per query count of Inkling-2-Mini's residuals at the config's width, in the query's dtype and,
    where the config names one, the config's; a model on the meta device reads the same. Inkling-2-Small's residuals
    run the matmul form, so its model has none: red when the warm-up reads them."""
    model = _tiny(name)
    expected = {(torch.float32, text["hidden_size"], q) for q in queries}
    assert family.attention_residual_layouts(model) == expected
    assert family.attention_residual_layouts(model.to("meta")) == expected
    model.config.dtype = torch.bfloat16
    expected |= {(torch.bfloat16, *layout[1:]) for layout in expected}
    assert family.attention_residual_layouts(model) == expected


@pytest.fixture
def warmed(monkeypatch):
    """The kernel warm-ups' calls, on a CUDA device the host does not have, Hopper unless a test says otherwise."""
    calls = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", False)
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
def test_finalizing_warms_every_variant_a_run_can_meet(registry, warmed, monkeypatch, dtype, device, dtype_calls):
    """Each kernel variant once, on the current Hopper device, wherever the residuals sit: the width, the sources'
    dtypes, the sources read in place or stacked, and the lone query's outer products in the kernels or not. The
    queries reach the kernels in fp32, so their dtype picks no variant. Red when a variant a run meets is left out,
    warmed twice, or skipped for a model not yet on its GPU."""
    apply_inkling2_patches()
    model = _tiny("inkling2_loop_text", dtype).to(device)
    # This module's warm-up alone: another one the patches register would build its kernels on the faked device.
    ours = [warmup for warmup in kernel_warmups._warmups if warmup is family.warm_attention_residuals]
    monkeypatch.setattr(kernel_warmups, "_warmups", ours)
    with logged_messages(family.logger) as messages:
        finalize_loaded_model(model)
    width = TINY_INKLING2_LOOP_TEXT["hidden_size"]
    expected = {
        (CUDA, width, q == 1 and sources > 1, block, partial, split)
        for q in (1, 3, 4)
        for sources in (1, 2)
        for block, partial, _ in dtype_calls
        for split in (False, True)
    }
    assert sorted(warmed, key=str) == sorted(expected, key=str)
    assert any(
        "the forward's sources read in place on the kernels" in message
        and f"outer products formed in the kernels over two sources or more; {len(expected)} warm-up calls" in message
        for message in messages
    ), messages


@pytest.mark.parametrize(
    ("queries", "sources", "hopper", "tf32", "outer"),
    [
        (1, 2, True, False, True),
        (1, 5, True, False, True),
        (1, 1, True, False, False),
        (3, 5, True, False, False),
        (4, 2, True, False, False),
        (1, 2, False, False, False),
        (1, 2, True, True, False),
    ],
)
def test_only_a_lone_query_over_several_sources_on_hopper_at_full_precision_forms_its_outer_products_in_the_kernels(
    monkeypatch, queries, sources, hopper, tf32, outer
):
    """The rule the backward and the warm-up share. Red when another GPU, whose cuBLAS no test has checked, a call of
    several queries, whose matmuls sum, a call of one source, whose batched matmul cuBLAS rounds keeping a zero
    product's sign, or a TF32 run, whose matmuls round the factors first, takes the kernels' outer products."""
    monkeypatch.setattr(family, "is_hopper_process", lambda: hopper)
    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", tf32)
    assert family._forms_outer_products(queries, sources) is outer


@pytest.mark.parametrize("hopper", [True, False])
def test_both_hopper_gates_take_the_process_answer(monkeypatch, hopper):
    """Both Hopper gates, the saved norm factor's and a lone query's outer products', take ``is_hopper_process``'s
    answer, which reads each CUDA device once per process. Red when a gate reads the hardware another way."""
    monkeypatch.setenv(FACTOR_KNOB, "1")
    monkeypatch.setattr(family, "is_hopper_process", lambda: hopper)
    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", False)
    assert family._saves_norm_factor() is hopper and family._forms_outer_products(1, 2) is hopper


def test_a_lone_querys_residual_warms_its_one_source_variant_too(warmed, monkeypatch):
    """On Hopper a lone query's residual meets both variants: the outer products in the kernels over two sources or
    more, in cuBLAS over one. Red when the warm-up keys a residual's variants by its query count alone, so a
    one-source call compiles its variant mid-step."""
    monkeypatch.setattr(family, "is_hopper_process", lambda: True)
    monkeypatch.setattr(family, "attention_residual_layouts", lambda model: {(torch.bfloat16, HIDDEN, 1)})
    family.warm_attention_residuals(nn.Module())
    assert {(width, outer) for _, width, outer, *_ in warmed} == {(HIDDEN, False), (HIDDEN, True)}, warmed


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
    ("knob", "cuda", "hopper", "status"),
    [
        ("0", True, True, f"{KNOB} is off"),
        (None, False, True, "no CUDA device"),
        (None, True, False, "a GPU other than Hopper (SM90), on which the kernels are not verified"),
    ],
    ids=["0", "no CUDA", "another GPU"],
)
def test_a_run_off_the_kernels_warms_nothing_and_says_why(warmed, monkeypatch, knob, cuda, hopper, status):
    """Red when a run with the knob at 0, without CUDA or on a GPU other than Hopper under the default compiles the
    kernels at load."""
    if knob is None:
        monkeypatch.delenv(KNOB)
    else:
        monkeypatch.setenv(KNOB, knob)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
    monkeypatch.setattr(family, "is_hopper_process", lambda: hopper)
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


def test_by_default_minis_residuals_take_the_kernel_path(monkeypatch):
    """The knob unset and every other check of the predicate passing, a step of the tiny Inkling-2-Mini with its
    queries frozen, as under LoRA, hands every residual call to the kernel path's stand-in, as the knob at 1 does, and
    moves the logits off the knob-off step, which hands it none. Red when the default keeps Mini's residuals off the
    kernel path."""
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
    (logits, grads, entries), (on_logits, on_grads, on_entries) = runs[None], runs["1"]
    assert entries == on_entries > 0, f"{entries} residual calls took the kernel path with the knob unset"
    assert torch.equal(logits, on_logits)
    assert grads and grads.keys() == on_grads.keys()
    differ = [name for name, grad in on_grads.items() if not torch.equal(grads[name], grad)]
    assert not differ, f"{len(differ)} gradients differ from the knob-on step with the knob unset, first {differ[:3]}"
    off_logits, _, off_entries = runs["0"]
    assert off_entries == 0 and not torch.equal(off_logits, on_logits), f"control: {off_entries} calls at knob 0"


@pytest.mark.parametrize("reentrant", [False, True], ids=["no checkpointing", "reentrant checkpointing"])
@pytest.mark.parametrize("hopper", [False, True], ids=["other GPU", "Hopper"])
def test_a_minis_step_on_the_kernel_path_is_the_knob_off_step(monkeypatch, torch_launches, norms, hopper, reentrant):
    """End to end on the tiny Inkling-2-Mini with its queries frozen, every residual call admitted and the kernels'
    torch forms in their place, with and without reentrant checkpointing: each later pass normalizes its message
    sources once, as upstream's loop hands a pass's reads one block stack and partial block, and the logits and every
    gradient are the knob-off step's bit for bit, as they are with the reads normalizing apart. Red when upstream's
    loop stops handing a pass's reads the same tensors (they stop sharing) or when the kernel path moves a bit in a
    whole step: its no-grad pass, recompute or backward."""
    monkeypatch.setattr(family, "is_hopper_process", lambda: hopper)
    monkeypatch.setattr(family, "_unfusable_reason", lambda *_: None)
    apply_inkling2_patches()
    model = _tiny("inkling2_loop_text")
    excite_fused_paths(model)
    for name, param in model.named_parameters():
        param.requires_grad_(not name.endswith(".query"))
    if reentrant:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
        model.train()
    input_ids = torch.randint(0, model.config.vocab_size, (3, 11), generator=torch.Generator().manual_seed(3))
    runs = {}
    for knob, shared in (("0", "1"), ("1", "1"), ("1", "0")):
        monkeypatch.setenv(KNOB, knob)
        monkeypatch.setenv(SHARED_KNOB, shared)
        norms.clear()
        logits, grads = _mini_step(model, input_ids)
        message_norms = sum(isinstance(module, Inkling2LoopMessageAttentionResidual) for module in norms)
        runs[knob, shared] = logits, grads, message_norms
    later_passes = model.config.loop_num_passes - 1
    looped = model.config.loop_layer_index_end - model.config.loop_layer_index_start
    assert [run[2] for run in runs.values()] == [0, later_passes, later_passes * looped]
    assert len(torch_launches.backwards) == 2 * expected_backwards(model.config)
    logits, grads, _ = runs["0", "1"]
    for key, (got_logits, got_grads, _) in list(runs.items())[1:]:
        assert torch.equal(got_logits, logits), f"{key}: the logits moved off the knob-off step"
        differ = [name for name, grad in grads.items() if not torch.equal(got_grads[name], grad)]
        assert not differ, f"{key}: {len(differ)} gradients moved off the knob-off step, first {differ[:3]}"


@pytest.mark.parametrize("name", ["another family", "inkling2_text"])
def test_a_model_without_minis_residuals_warms_and_logs_nothing(warmed, name):
    """Another family's model, and Inkling-2-Small's, whose residuals run the matmul form: no compile and no status
    line. Red for Small when the warm-up reads its residuals, as it does Mini's above."""
    model = nn.Linear(2, 2) if name == "another family" else _tiny(name)
    with logged_messages(family.logger) as messages:
        family.warm_attention_residuals(model)
    assert warmed == [] and messages == []


def _set_small_matmul_switch(monkeypatch, switch: str | None) -> None:
    """The small-matmul switch at ``switch``, or unset, at its default, for ``None``."""
    if switch is None:
        monkeypatch.delenv(SMALL_MATMUL_KNOB, raising=False)
    else:
        monkeypatch.setenv(SMALL_MATMUL_KNOB, switch)


def test_the_small_matmul_switch_is_read_per_call_and_defaults_on(monkeypatch):
    monkeypatch.delenv(SMALL_MATMUL_KNOB, raising=False)
    assert family.uses_small_matmul_kernel()
    monkeypatch.setenv(SMALL_MATMUL_KNOB, "0")
    assert not family.uses_small_matmul_kernel()
    monkeypatch.setenv(SMALL_MATMUL_KNOB, "1")
    assert family.uses_small_matmul_kernel()


@pytest.mark.parametrize("hopper", [True, False], ids=["Hopper", "other GPU"])
@pytest.mark.parametrize("switch", [None, "1", "0"], ids=["default", "1", "0"])
def test_only_hopper_with_the_switch_on_orders_the_small_matmuls(monkeypatch, switch, hopper):
    """On Hopper by default or at 1. Red when another GPU, on which the kernel has not run, or a run with the switch
    at 0 takes it, or the default leaves it."""
    _set_small_matmul_switch(monkeypatch, switch)
    monkeypatch.setattr(family, "is_hopper_process", lambda: hopper)
    assert family._orders_small_matmuls() is (switch != "0" and hopper)


def _ordered_calls(monkeypatch) -> list[tuple]:
    """The shapes of each ``ordered_matmul`` call the family makes, its torch form run in its place."""
    calls = []

    def recorded(a, b, *, on_copy=None):
        calls.append((tuple(a.shape), tuple(b.shape)))
        return torch_ordered_matmul(a, b)

    monkeypatch.setattr(family, "ordered_matmul", recorded)
    return calls


@pytest.mark.parametrize("switch", [None, "0"], ids=["default", "0"])
@pytest.mark.parametrize(("module", "sources"), [(1, 1), (1, 2), (3, 5), ("message", 2)])
def test_the_small_matmuls_take_the_forwards_sum_and_a_backwards_products_over_its_queries(
    torch_launches, monkeypatch, switch, module, sources
):
    """By default, on Hopper, a kernel-path call sums its forward's weights over the sources on ``ordered_matmul``,
    and its backward's two products over the queries too unless a lone query forms its outer products in the kernels
    (over two sources or more); the matmul form, the plain path, takes it nowhere, and with the switch at 0 no call
    does. Red when a site is missed or added, an operand is swapped or reshaped otherwise, a lone query's outer
    products leave the kernels, or the default keeps cuBLAS."""
    monkeypatch.setattr(family, "is_hopper_process", lambda: True)
    _set_small_matmul_switch(monkeypatch, switch)
    calls = _ordered_calls(monkeypatch)
    module, _, queries = _module_and_queries(module)
    lead, n_queries = (2, 7), queries.shape[0]
    _plain_and_fused(module, sources, (torch.float32, torch.float32), lead=lead)
    tokens = lead[0] * lead[1]
    expected = [((*lead, n_queries, sources), (*lead, sources, HIDDEN))]
    if not (n_queries == 1 and sources > 1):
        expected += [
            ((tokens, sources, n_queries), (tokens, n_queries, HIDDEN)),
            ((tokens * sources, n_queries), (n_queries, HIDDEN)),
        ]
    assert calls == (expected if switch is None else []), calls
    assert torch_launches.formed == [n_queries == 1 and sources > 1]


def test_the_no_grad_first_pass_sums_its_forward_on_the_ordered_matmul(monkeypatch, torch_launches):
    monkeypatch.setattr(family, "is_hopper_process", lambda: True)
    monkeypatch.delenv(SMALL_MATMUL_KNOB)
    calls = _ordered_calls(monkeypatch)
    module = _block_residual(3)
    blocks, partial, _ = _call(4, 3, cuda=False)
    with torch.no_grad():
        family.attend_with_kernel_backward(module, blocks, partial)
    assert calls == [((2, 7, 3, 4), (2, 7, 4, HIDDEN))], calls


class _OrderedKernelStandIn:
    """``_ordered_matmul_kernel`` on CPU: it checks what the kernel assumes of its operands (fp32 at 16-byte-aligned
    addresses, ``b`` as rows of the width, a fresh contiguous output) and of its grid (one program row per output
    row), writes the torch form of the operands read by the counts and strides it is handed, and notes each launch's
    binary key."""

    def __init__(self, monkeypatch):
        self.keys: list[tuple] = []
        monkeypatch.setattr(kernels, "_ordered_matmul_kernel", self)

    def __getitem__(self, grid):
        return lambda *args, **options: self._launch(grid, *args, **options)

    def _launch(self, grid, a, b, out, n_batch, m_rows, a_batch, a_row, a_inner, b_batch_rows, **options):
        a, b, out = (t.as_subclass(torch.Tensor) for t in (a, b, out))
        inner, width = options["INNER"], options["WIDTH"]
        assert all(t.dtype == torch.float32 and not t.data_ptr() % 16 for t in (a, b, out)), "an operand off 16 bytes"
        assert b.is_contiguous() and b.shape[-1] == width and out.is_contiguous(), (b.stride(), out.stride())
        assert len(grid) == 3 and grid[2] == m_rows, (grid, m_rows)
        self.keys.append(tuple(sorted(options.items())))
        a_view = a.as_strided((n_batch, m_rows, inner), (a_batch, a_row, a_inner))
        b_view = b.as_strided((n_batch, inner, width), (b_batch_rows * width, width, 1))
        out.view(n_batch, m_rows, width).copy_(torch_ordered_matmul(a_view, b_view))


def _bits(t: torch.Tensor) -> torch.Tensor:
    """``t``'s bit patterns, under which a -0 and a +0 differ."""
    return t.contiguous().view({2: torch.int16, 4: torch.int32}[t.element_size()])


def _ordered_operands(case: str) -> tuple[torch.Tensor, torch.Tensor]:
    """The operands of one of the family's call sites, or of a layout the host copies first."""
    generator = torch.Generator().manual_seed(len(case))

    def randn(*shape):
        return torch.randn(*shape, generator=generator)

    if case == "forward sum, one query":
        return randn(14, 3, 1).transpose(-1, -2), randn(14, 3, HIDDEN)
    if case == "forward sum, batch of two dimensions":
        return randn(2, 7, 5, 3).transpose(-1, -2), randn(2, 7, 5, HIDDEN)
    if case == "backward product of the output":
        return randn(14, 3, 5).transpose(1, 2), randn(14, 3, HIDDEN)
    if case == "backward product of the logits":
        return randn(14, 5, 3).reshape(70, 3), randn(3, HIDDEN)
    if case == "b rows strided":
        return randn(14, 4, 3).transpose(-1, -2), randn(14, 4, HIDDEN + 16)[..., :HIDDEN]
    if case == "a off 16 bytes":
        return randn(14 * 2 * 4 + 1)[1:].view(14, 2, 4), randn(14, 4, HIDDEN)
    if case == "one inner":
        return randn(14, 2, 1), randn(14, 1, HIDDEN)
    if case == "a batch not flattening":
        return randn(7, 2, 3, 4).transpose(0, 1), randn(2, 7, 4, HIDDEN)
    return randn(0, 3, 2), randn(0, 2, HIDDEN)


@pytest.mark.parametrize(
    "case",
    [
        "forward sum, one query",
        "forward sum, batch of two dimensions",
        "backward product of the output",
        "backward product of the logits",
        "b rows strided",
        "a off 16 bytes",
        "a batch not flattening",
        "one inner",
        "no tokens",
    ],
)
def test_ordered_matmul_hands_its_kernel_the_operands_of_its_torch_form(monkeypatch, case):
    """The host side of ``ordered_matmul`` on CPU, its kernel stood in for by one reading the operands by the counts
    and strides it is handed: the output is the torch form's in every bit, shape and stride, for the family's call
    sites (a transposed or reshaped view of the weights, a batch of two dimensions, a ``b`` every batch shares) and for
    the layouts it copies first, each copy's reason handed on and none for a call site's layout. Red when a count, a
    stride or the shared ``b``'s batch stride is handed wrong, an operand reaches the kernel off its assumptions, or
    a copy goes unreported."""
    stand_in = _OrderedKernelStandIn(monkeypatch)
    a, b = _ordered_operands(case)
    copies = []
    got = kernels.ordered_matmul(a.as_subclass(CudaLike), b.as_subclass(CudaLike), on_copy=copies.append)
    want = torch_ordered_matmul(a, b).contiguous()
    got = got.as_subclass(torch.Tensor)
    assert got.shape == want.shape and got.stride() == want.stride(), (got.shape, got.stride(), want.stride())
    assert torch.equal(_bits(got), _bits(want))
    assert len(stand_in.keys) == (0 if case in ("no tokens", "one inner") else 1)
    expected = {
        "b rows strided": ["its right operand, whose rows are not contiguous or which lies off 16 bytes"],
        "a off 16 bytes": ["its left operand, off 16 bytes"],
        "a batch not flattening": ["its left operand, whose batch dimensions do not flatten onto one stride"],
    }
    assert copies == expected.get(case, []), copies


@pytest.mark.parametrize(
    ("a", "b", "message"),
    [
        (torch.zeros(2, 3, 4), torch.zeros(2, 4, 8, dtype=torch.float16), "fp32 operands"),
        (torch.zeros(2, 3, 0), torch.zeros(2, 0, 8), "K >= 1"),
        (torch.zeros(2, 3, 4), torch.zeros(2, 5, 8), "K >= 1"),
        (torch.zeros(2, 3, 4), torch.zeros(3, 4, 8), "broadcasts only a"),
    ],
    ids=["fp16 b", "no inner", "inner mismatch", "batch mismatch"],
)
def test_ordered_matmul_refuses_operands_it_does_not_take(a, b, message):
    with pytest.raises(ValueError, match=message):
        kernels.ordered_matmul(a.as_subclass(CudaLike), b.as_subclass(CudaLike))
    with pytest.raises(ValueError, match="CUDA"):
        kernels.ordered_matmul(torch.zeros(2, 3, 4), torch.zeros(2, 4, 8))


def test_the_ordered_matmul_kernel_keys_no_count_or_stride():
    """Every integer the kernel takes is a runtime argument, so its key holds the width, the tile and the operands'
    dtype and alignment alone, which the warm-up fixes. Red when one is specialized: a step's new count or stride
    would compile a binary mid-run."""
    jit = kernels._ordered_matmul_kernel
    parameters = inspect.signature(jit.fn).parameters
    integers = {
        name for name, p in parameters.items() if not name.endswith("_ptr") and "constexpr" not in str(p.annotation)
    }
    assert integers == set(jit.do_not_specialize), (integers, jit.do_not_specialize)


def _cuda_checks_pass_on_cpu(monkeypatch) -> None:
    """``ordered_matmul``'s operand checks, run on the operands as CUDA-like: the CPU stands in for the device."""
    validate = kernels._validate_ordered_operands
    monkeypatch.setattr(
        kernels, "_validate_ordered_operands", lambda a, b: validate(a.as_subclass(CudaLike), b.as_subclass(CudaLike))
    )


def _admitted_mini(monkeypatch, *, reentrant: bool) -> tuple[nn.Module, torch.Tensor]:
    """The tiny Inkling-2-Mini with its queries frozen and every residual call admitted to the kernel path, on Hopper
    with the switch at its default, and a step's input."""
    monkeypatch.setattr(family, "is_hopper_process", lambda: True)
    monkeypatch.setattr(family, "_unfusable_reason", lambda *_: None)
    monkeypatch.delenv(SMALL_MATMUL_KNOB)
    apply_inkling2_patches()
    model = _tiny("inkling2_loop_text")
    excite_fused_paths(model)
    for name, param in model.named_parameters():
        param.requires_grad_(not name.endswith(".query"))
    if reentrant:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
        model.train()
    return model, torch.randint(0, model.config.vocab_size, (3, 11), generator=torch.Generator().manual_seed(3))


@pytest.mark.parametrize("reentrant", [False, True], ids=["no checkpointing", "reentrant checkpointing"])
def test_the_warm_up_takes_the_binaries_a_minis_step_takes(monkeypatch, torch_launches, warmed, reentrant):
    """By default, on Hopper, the family's warm-up of the tiny Inkling-2-Mini launches the kernel with exactly
    the keys a step's launches take (a width and an inner dimension each), its no-grad pass, recompute and backward
    included; the step, the kernel stood in for on CPU, holds the bits of the step with the torch form in its place
    and copies no operand. Red when the warm-up misses or adds an inner dimension, a call hands the kernel a count or
    stride it reads wrong, a call site's operand is copied, or the step takes no launch."""
    model, input_ids = _admitted_mini(monkeypatch, reentrant=reentrant)
    want = _mini_step(model, input_ids)
    monkeypatch.setattr(family, "ordered_matmul", kernels.ordered_matmul)
    _cuda_checks_pass_on_cpu(monkeypatch)
    stand_in = _OrderedKernelStandIn(monkeypatch)
    monkeypatch.setattr(
        family, "warm_ordered_matmul", lambda device, *shape: kernels.warm_ordered_matmul(torch.device("cpu"), *shape)
    )
    family.warm_attention_residuals(model)
    warmed_keys = set(stand_in.keys)
    stand_in.keys.clear()
    copies = []
    monkeypatch.setattr(family, "_warn_ordered_copy", copies.append)
    got = _mini_step(model, input_ids)
    assert stand_in.keys and set(stand_in.keys) == warmed_keys, (len(stand_in.keys), set(stand_in.keys), warmed_keys)
    assert {dict(key)["INNER"] for key in warmed_keys} == {2, 3, 4, 5}, warmed_keys
    assert not copies, f"a call site's operand was copied: {copies}"
    assert torch.equal(_bits(got[0]), _bits(want[0])), "the logits moved off the torch form's step"
    differ = [name for name, grad in want[1].items() if not torch.equal(_bits(got[1][name]), _bits(grad))]
    assert not differ, f"{len(differ)} gradients moved off the torch form's step, first {differ[:3]}"


# Reordering a sum of at most five fp32 products moves it by a few units of 2^-24 of its terms' magnitudes; carried
# through the tiny model a step's logits and gradients move by at most 6.6e-6 of their norm (measured on CPU, a norm
# scale's gradient the largest), where a call site handing the kernel its weights reshaped, untransposed or transposed
# moves some output by 1.3 to 3.5 of its norm. The bound sits 150 times over the one and 1,000 times under the other.
REORDERED_STEP_TOLERANCE = 1e-3


def _relative_moves(got, want) -> dict[str, float]:
    """Each output's norm-relative distance: the logits' and every gradient's."""
    pairs = {"logits": (got[0], want[0]), **{name: (got[1][name], grad) for name, grad in want[1].items()}}
    return {
        name: float((g.double() - w.double()).norm() / w.double().norm().clamp_min(1e-30))
        for name, (g, w) in pairs.items()
    }


@pytest.mark.parametrize("reentrant", [False, True], ids=["no checkpointing", "reentrant checkpointing"])
def test_the_switch_moves_a_minis_step_by_rounding_alone(monkeypatch, torch_launches, reentrant):
    """By default, the torch form in the kernel's place, a step of the tiny Inkling-2-Mini differs from the step with
    the switch at 0 only as reordered fp32 sums do: every output within ``REORDERED_STEP_TOLERANCE`` of its norm. A
    call site handing the kernel its weights untransposed, reshaped or otherwise in the wrong order moves the step by
    a share of its norm. Red when a site's operands are not the ones cuBLAS's call takes."""
    model, input_ids = _admitted_mini(monkeypatch, reentrant=reentrant)
    on = _mini_step(model, input_ids)
    monkeypatch.setenv(SMALL_MATMUL_KNOB, "0")
    off = _mini_step(model, input_ids)
    moves = _relative_moves(on, off)
    worst = max(moves, key=moves.get)
    assert moves[worst] <= REORDERED_STEP_TOLERANCE, f"{worst} moved {moves[worst]:.2e} of its norm by default"
    assert any(moves.values()), "control: the default moved nothing off the switch at 0, so the comparison is blind"


def test_the_source_counts_run_from_two_to_one_past_the_block_boundaries():
    """The tiny Inkling-2-Mini's eight layers, a block every two, meet two to five sources, on any device. Red when the
    count drifts from upstream's loop: the warm-up would miss an inner dimension or compile one no call meets."""
    model = _tiny("inkling2_loop_text")
    assert family.attention_residual_source_counts(model) == range(2, 6)
    assert family.attention_residual_source_counts(model.to("meta")) == range(2, 6)


@pytest.mark.parametrize("tf32", [False, True], ids=["full fp32", "TF32"])
def test_the_kernel_takes_the_source_counts_and_the_backwards_query_counts_from_two_up(monkeypatch, tf32):
    """The inner dimensions the warm-up keys: each source count, and each query count whose backward does not form
    its outer products in the kernels, never 1, whose single product torch multiplies, so the set is the same
    whatever TF32 is when the warm-up runs (under TF32 a lone query's backward leaves the kernels with its inner 1).
    Red when the backward's query counts drop out or a 1 reaches the set."""
    monkeypatch.setattr(family, "is_hopper_process", lambda: True)
    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", tf32)
    monkeypatch.setattr(family, "attention_residual_source_counts", lambda model: range(2, 3))
    layouts = {(torch.bfloat16, HIDDEN, queries) for queries in (1, 3, 4)}
    assert family._ordered_inner_dims(nn.Module(), layouts) == {2, 3, 4}


def test_one_inner_element_multiplies_on_torch_keeping_a_zeros_sign(monkeypatch):
    """A call of one inner element is its one product: torch's multiply into the contiguous output, no kernel launch,
    no copy, and the bits of the torch form, a -0 product's sign among them. Red when the single product takes a +0,
    reaches the kernel or lands in another layout."""
    stand_in = _OrderedKernelStandIn(monkeypatch)
    a = torch.tensor([[1.0, -0.0, -2.0], [0.0, 3.0, -1.0]]).view(2, 3, 1)
    b = torch.tensor([[2.0, 0.0, -0.0, 5e-45], [-1.0, 4.0, 0.5, 1e-38]]).view(2, 1, 4)
    copies = []
    got = kernels.ordered_matmul(a.as_subclass(CudaLike), b.as_subclass(CudaLike), on_copy=copies.append)
    got = got.as_subclass(torch.Tensor)
    want = torch_ordered_matmul(a, b).contiguous()
    assert got.is_contiguous() and got.shape == (2, 3, 4)
    assert torch.equal(_bits(got), _bits(want)), (got, want)
    assert (_bits(got) == _bits(torch.tensor(-0.0))).any(), "control: no -0 product, so the sign goes unchecked"
    assert not stand_in.keys and not copies


@pytest.mark.parametrize(
    ("switch", "hopper", "ending"),
    [
        (None, True, "the matmuls over the sources or queries run in a fixed order on Halo's kernel."),
        (None, False, "keep plain autograd: a GPU other than Hopper (SM90), on which the kernels are not verified."),
        (
            "0",
            True,
            "the matmuls over the sources or queries run on cuBLAS (HALO_ATTENTION_RESIDUAL_SMALL_MATMULS=0).",
        ),
    ],
    ids=["default on Hopper", "default on another GPU", "0 on Hopper"],
)
def test_the_warm_up_compiles_the_ordered_matmul_only_where_it_runs(warmed, monkeypatch, switch, hopper, ending):
    """One ``warm_ordered_matmul`` per width by default on Hopper, none otherwise, and the rank-0 line says where the
    small matmuls run, naming the switch where it is set off, or that the residuals keep plain autograd off Hopper.
    Red when a run off the kernel compiles it at load, as the switch at 0 and another GPU must not, or a run on it
    leaves it to its first step."""
    _set_small_matmul_switch(monkeypatch, switch)
    monkeypatch.setattr(family, "is_hopper_process", lambda: hopper)
    ordered = []
    monkeypatch.setattr(family, "warm_ordered_matmul", lambda *arguments: ordered.append(arguments))
    with logged_messages(family.logger) as messages:
        family.warm_attention_residuals(_tiny("inkling2_loop_text"))
    width = TINY_INKLING2_LOOP_TEXT["hidden_size"]
    assert ordered == ([(CUDA, width, inner) for inner in (2, 3, 4, 5)] if switch is None and hopper else []), ordered
    assert len(messages) == 1 and messages[0].endswith(ending), messages


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
