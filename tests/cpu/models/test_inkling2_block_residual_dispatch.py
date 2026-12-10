"""Dispatch of Inkling-2-Mini's attention residuals onto the block attention residual kernels' backward: the knob,
each reason a call keeps plain autograd and which reasons log, the patched forwards bitwise unchanged on CPU, the
kernel path's forward and what it saves, its gradients against plain autograd bit for bit with the kernels' torch
forms in their place, Inkling-2-Small's residual left on the matmul form, and the warm-up's registration and the
variants it warms. The kernels themselves run in ``tests/gpu/kernels/test_block_attention_residual_kernels.py``."""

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

from halo.kernels.block_attention_residual import OuterProductFactors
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
from tests.cpu.models.block_attention_residual_reference import TORCH_LAUNCH_FORMS, eager_attention_residual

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


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize(("module", "sources"), [(1, 2), (3, 9), ("message", 2)])
def test_the_kernel_path_runs_the_matmul_form_and_saves_what_its_graph_saves(module, sources, dtype):
    """C2. The kernel path's forward is the matmul form's values bit for bit, records no graph, and saves the fp32
    sources, their norm and the softmax weights, as the forward computed them, and the queries as the view of the
    parameter they are, in no more memory than the matmul form's graph keeps. Red when its forward is written apart
    from the matmul form, saves another tensor or keeps more."""
    module, loop_layer, queries = _module_and_queries(module)
    blocks, partial, _ = _call(sources, 1, dtype, cuda=False)
    blocks, partial = blocks.requires_grad_(), partial.requires_grad_()
    fused = family.attend_with_kernel_backward(module, blocks, partial, loop_layer)
    assert fused.grad_fn is not None and type(fused.grad_fn).__name__ == "_KernelBackwardResidualBackward"
    assert torch.equal(fused, family.attention_residual_matmul_form(module, blocks, partial, loop_layer))
    stacked, normed, weights, saved_queries = _saved_by(
        family.attend_with_kernel_backward, module, blocks, partial, loop_layer
    )
    expected_stacked = torch.cat([blocks, partial.unsqueeze(-2)], dim=-2).float()
    assert torch.equal(stacked, expected_stacked)
    assert torch.equal(normed, module.norm(expected_stacked))
    scale = HIDDEN**-0.5
    assert torch.equal(weights, (normed @ queries.float().T * scale).softmax(dim=-2))
    assert saved_queries.data_ptr() == queries.data_ptr() and saved_queries.shape == queries.shape
    plain = _saved_by(family.attention_residual_matmul_form, module, blocks, partial, loop_layer)
    kept = _saved_bytes((stacked, normed, weights), blocks, partial, module.query)
    assert 0 < kept <= _saved_bytes(plain, blocks, partial, module.query)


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
    module: nn.Module, sources: int, dtypes, *, offset: bool = False, lead: tuple[int, ...] = (2, 7)
) -> tuple[tuple, tuple]:
    """The plain path's and the kernel path's outputs, input gradients and the layouts the call hands its inputs'
    gradients on in (dtype, shape, strides, offset, and whether the two share a buffer), for one call on ``lead``
    tokens of blocks sliced from a wider stack as the message read hands them, and on fresh gradients or, with
    ``offset``, gradients 4 bytes into a buffer."""
    message = isinstance(module, Inkling2LoopMessageAttentionResidual)
    forward = _message_attention_residual_forward if message else _block_attention_residual_kernel_forward
    extra = (1,) if message else ()
    block_dtype, partial_dtype = dtypes
    stack, partial, _ = _call(sources + 1, 1, cuda=False, lead=lead)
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
    monkeypatch.setattr(family, "source_gradients", TORCH_LAUNCH_FORMS["source_gradients"])
    monkeypatch.setattr(family, "is_hopper_gpu", lambda: False)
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
    monkeypatch.setattr(family, "is_hopper_gpu", lambda: outer)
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
    monkeypatch.setattr(family, "is_hopper_gpu", lambda: outer)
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
    monkeypatch.setattr(family, "is_hopper_gpu", lambda: outer)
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
    """The kernel warm-ups' calls, on a CUDA device the host does not have, a GPU other than Hopper."""
    calls = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(family, "is_hopper_gpu", lambda: False)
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


@pytest.mark.parametrize("hopper", [False, True], ids=["other GPU", "Hopper"])
@pytest.mark.parametrize(
    ("dtype", "device", "dtype_calls"),
    [(torch.float32, "cpu", _FP32_CALLS), (torch.bfloat16, "cpu", _BF16_CALLS), (torch.bfloat16, "meta", _BF16_CALLS)],
)
def test_finalizing_warms_every_variant_a_run_can_meet(
    registry, warmed, monkeypatch, dtype, device, dtype_calls, hopper
):
    """Each kernel variant once, on the current CUDA device, wherever the residuals sit: the width, the sources' dtypes
    and, on Hopper, the lone query's outer products in the kernels. The queries reach the kernels in fp32, so their
    dtype picks no variant. Red when a variant a run meets is left out, warmed twice, or skipped for a model not yet on
    its GPU."""
    monkeypatch.setattr(family, "is_hopper_gpu", lambda: hopper)
    apply_inkling2_patches()
    model = _tiny("inkling2_loop_text", dtype).to(device)
    # This module's warm-up alone: another one the patches register would build its kernels on the faked device.
    ours = [warmup for warmup in kernel_warmups._warmups if warmup is family.warm_attention_residuals]
    monkeypatch.setattr(kernel_warmups, "_warmups", ours)
    with logged_messages(family.logger) as messages:
        finalize_loaded_model(model)
    width = TINY_INKLING2_LOOP_TEXT["hidden_size"]
    expected = {
        (CUDA, width, hopper and q == 1 and sources > 1, block, partial)
        for q in (1, 3, 4)
        for sources in (1, 2)
        for block, partial, _ in dtype_calls
    }
    assert sorted(warmed, key=str) == sorted(expected, key=str)
    outer = "in the kernels over two sources or more" if hopper else "by cuBLAS"
    assert any(f"outer products formed {outer}; {len(expected)} warm-up calls" in message for message in messages), (
        messages
    )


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
    monkeypatch.setattr(family, "is_hopper_gpu", lambda: hopper)
    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", tf32)
    assert family._forms_outer_products(queries, sources) is outer


def test_a_lone_querys_residual_warms_its_one_source_variant_too(warmed, monkeypatch):
    """On Hopper a lone query's residual meets both variants: the outer products in the kernels over two sources or
    more, in cuBLAS over one. Red when the warm-up keys a residual's variants by its query count alone, so a
    one-source call compiles its variant mid-step."""
    monkeypatch.setattr(family, "is_hopper_gpu", lambda: True)
    monkeypatch.setattr(family, "attention_residual_layouts", lambda model: {(torch.bfloat16, HIDDEN, 1)})
    family.warm_attention_residuals(nn.Module())
    assert {(width, outer) for _, width, outer, _, _ in warmed} == {(HIDDEN, False), (HIDDEN, True)}, warmed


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
    ("knob", "cuda", "status"), [("0", True, f"{KNOB} is off"), (None, False, "no CUDA device")], ids=["0", "no CUDA"]
)
def test_a_run_off_the_kernels_warms_nothing_and_says_why(warmed, monkeypatch, knob, cuda, status):
    """Red when a run with the knob at 0, or without CUDA under the default, compiles the kernels at load."""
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


@pytest.mark.parametrize("name", ["another family", "inkling2_text"])
def test_a_model_without_minis_residuals_warms_and_logs_nothing(warmed, name):
    """Another family's model, and Inkling-2-Small's, whose residuals run the matmul form: no compile and no status
    line. Red for Small when the warm-up reads its residuals, as it does Mini's above."""
    model = nn.Linear(2, 2) if name == "another family" else _tiny(name)
    with logged_messages(family.logger) as messages:
        family.warm_attention_residuals(model)
    assert warmed == [] and messages == []


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
