"""``inkling2_relative_flex`` off CUDA: its block masks against the dense mask they stand for, its logits against the
eager path on padded and packed rows, one call over the batch against per-row calls and split rows against sliced rows,
the rows a call takes under the 32-bit index range, KV-cache decoding, the warm-up's coverage of the first training and
scoring rows, the family's short convolutions on packed rows, and the resolver's choice."""

from __future__ import annotations

import contextlib
from collections import Counter
from typing import NamedTuple
from unittest import mock

import pytest
import torch
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
from torch._dynamo.utils import counters as dynamo_counters
from torch.nn.attention import flex_attention as flex_attention_module
from torch.nn.attention.flex_attention import create_block_mask, create_mask, flex_attention

from halo.model_loading.parallel import whole_model
from halo.models.attention import inkling2_relative_flex as kernel
from halo.models.attention import selection
from halo.models.attention.gpt_oss_sinks import SinksPolicy
from halo.models.attention.inkling2_relative_flex import (
    INKLING2_RELATIVE_FLEX,
    register_inkling2_relative_flex,
    warm_inkling2_relative_flex_kernels,
)
from halo.models.attention.selection import _TOOLKIT_ATTENTION_REGISTRARS, resolve_attn_implementation
from halo.models.families.inkling2 import UPSTREAM_GET_RELATIVE_DISTANCE, apply_inkling2_patches
from halo.models.introspection.loops import layer_passes
from halo.models.moe.family_specs import MOE_FAMILY_SPECS, find_moe_family_spec
from tests.common.composite_rows import composite_model_and_rows
from tests.common.flex_sliding import no_device_check
from tests.common.inkling2 import excite_messages
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

# Past the tiny config's 16-token window and relative extent.
LENGTH = 48
DOCUMENTS = (20, 33, 11)
TOLERANCE = 2e-4
ROW_SPLIT = "HALO_INKLING2_FLEX_ROW_SPLIT"
ONE_CALL = "HALO_INKLING2_FLEX_BATCH"
# One attention call's query and key-value heads, head width and relative extent.
HEADS, KV_HEADS, HEAD_DIM, EXTENT = 4, 2, 16, 16


@pytest.fixture(autouse=True)
def patched_family():
    apply_inkling2_patches()
    register_inkling2_relative_flex()


@pytest.fixture
def fresh_dynamo():
    torch._dynamo.reset()
    yield
    torch._dynamo.reset()


# Inkling 2, and Inkling-2-Mini, whose looped layers call the kernel once per pass.
FAMILIES = ("inkling2_text", "inkling2_loop_text")


def _model(dtype: torch.dtype = torch.float32, family: str = "inkling2_text"):
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_FAMILIES[family])
    excite_messages(model)
    return model.to(dtype)


def _layer_calls(model) -> int:
    return sum(layer_passes(model.config))


def _ids(model, *shape, seed: int = 1) -> torch.Tensor:
    return torch.randint(3, model.config.vocab_size, shape, generator=torch.Generator().manual_seed(seed))


def _packed_positions(documents=DOCUMENTS) -> torch.Tensor:
    return torch.cat([torch.arange(n) for n in documents]).unsqueeze(0)


@contextlib.contextmanager
def kernel_on_cpu(calls: list | None = None, backend: str = "aot_eager", options: list | None = None):
    """The kernel on a Dynamo ``backend`` a CPU runs, with FlexAttention's refusal of a CPU backward lifted. ``calls``
    receives the ``(rows, queries, keys)`` of each compiled call, ``options`` its ``kernel_options``."""
    compiled = torch.compile(flex_attention, dynamic=True, backend=backend)

    def traced(query, key, value, **kwargs):
        if calls is not None:
            calls.append((query.shape[0], query.shape[2], key.shape[2]))
        if options is not None:
            options.append(kwargs["kernel_options"])
        return compiled(query, key, value, **kwargs)

    with (
        mock.patch.object(flex_attention_module, "_validate_device", no_device_check),
        mock.patch.object(kernel, "_compiled_flex", traced),
    ):
        yield


def _logits(model, attn_implementation: str, input_ids, **kwargs) -> torch.Tensor:
    model.config._attn_implementation = attn_implementation
    with torch.no_grad():
        return model(input_ids=input_ids, use_cache=False, **kwargs).logits


def _gap(a: torch.Tensor, b: torch.Tensor) -> float:
    return ((a - b).abs().max() / b.abs().max()).item()


def _dense_reference(position_ids, padding_mask, window, batch, length) -> torch.Tensor:
    """``[batch, q_len, kv_len]``, written over the document index of each token as the eager mask reads it."""
    documents = (position_ids.expand(batch, -1) == 0).cumsum(dim=-1)
    index = torch.arange(length)
    keep = (index[:, None] >= index[None, :]) & (documents[:, :, None] == documents[:, None, :])
    if window is not None:
        keep = keep & (index[:, None] - index[None, :] < window)
    if padding_mask is not None:
        keep = keep & padding_mask.bool()[:, None, :]
    return keep


def _left_padded(batch: int, length: int) -> torch.Tensor:
    mask = torch.ones(batch, length, dtype=torch.long)
    mask[-1, :37] = 0
    return mask


def _right_padded(batch: int, length: int) -> torch.Tensor:
    mask = torch.ones(batch, length, dtype=torch.long)
    mask[0, -150:] = 0
    return mask


# Past FlexAttention's 128-token tile, so the block layout has full, partial and empty blocks.
_MASK_LENGTH = 520
_MASK_CASES = {
    "one document": (torch.arange(_MASK_LENGTH).unsqueeze(0), None, None, 1),
    "window": (torch.arange(_MASK_LENGTH).unsqueeze(0), None, 300, 1),
    "packed row": (_packed_positions((260, 219, 41)), None, None, 1),
    "packed row, window": (_packed_positions((260, 219, 41)), None, 300, 1),
    "left padding": (torch.arange(_MASK_LENGTH).unsqueeze(0), _left_padded(2, _MASK_LENGTH), None, 2),
    "right padding, window": (torch.arange(_MASK_LENGTH).unsqueeze(0), _right_padded(2, _MASK_LENGTH), 300, 2),
    "three rows, padding": (
        torch.arange(_MASK_LENGTH).unsqueeze(0),
        _left_padded(3, _MASK_LENGTH) * _right_padded(3, _MASK_LENGTH),
        None,
        3,
    ),
}


@pytest.mark.parametrize("rows_per_call", [3, 2, 1], ids=["one call", "two rows a call", "per row"])
@pytest.mark.parametrize("case", list(_MASK_CASES))
def test_the_block_mask_is_the_dense_mask_of_the_documents_window_and_padding(case, rows_per_call):
    """A call's mask holds each of its batch rows' own documents and padding at the row's index in the call."""
    position_ids, padding_mask, window, batch = _MASK_CASES[case]
    reference = _dense_reference(position_ids, padding_mask, window, batch, _MASK_LENGTH)

    def reference_mod(b, h, q_idx, kv_idx):
        return reference[b, q_idx, kv_idx]

    expected = create_block_mask(reference_mod, B=batch, H=None, Q_LEN=_MASK_LENGTH, KV_LEN=_MASK_LENGTH, device="cpu")
    block_masks = kernel._block_masks(position_ids, padding_mask, window, batch, _MASK_LENGTH, rows_per_call)
    groups = [list(range(start, min(start + rows_per_call, batch))) for start in range(0, batch, rows_per_call)]
    assert len(block_masks) == len(groups)
    for rows, block_mask in zip(groups, block_masks, strict=True):
        per_score = create_mask(block_mask.mask_mod, len(rows), 1, _MASK_LENGTH, _MASK_LENGTH, device="cpu")
        assert torch.equal(per_score[:, 0], reference[rows])
        assert torch.equal(block_mask.to_dense(), expected.to_dense()[rows])
        assert torch.equal(block_mask.kv_num_blocks, expected.kv_num_blocks[rows])
        assert torch.equal(block_mask.full_kv_num_blocks, expected.full_kv_num_blocks[rows])
    assert expected.full_kv_num_blocks.sum() > 0, "premise: the case has full blocks"
    if batch > 1 and padding_mask is not None:
        assert not torch.equal(reference[0], reference[-1]), "premise: the rows' masks differ"


def test_rows_shorter_than_two_tiles_pad_with_tokens_that_reach_themselves_alone():
    """Two rows in one call, padded alike, each its own documents and window."""
    length, padded = 40, kernel._MIN_ROW_LENGTH
    position_ids = torch.stack([_packed_positions((25, 15))[0], torch.arange(length)])
    (block_mask,) = kernel._block_masks(position_ids, None, 10, 2, length, 2)
    per_score = create_mask(block_mask.mask_mod, 2, 1, padded, padded, device="cpu")[:, 0]
    reference = _dense_reference(position_ids, None, 10, 2, length)
    assert not torch.equal(reference[0], reference[1]), "premise: the rows' documents differ"
    for row in range(2):
        assert torch.equal(per_score[row, :length, :length], reference[row])
        assert not per_score[row, :length, length:].any() and not per_score[row, length:, :length].any()
        assert torch.equal(per_score[row, length:, length:], torch.eye(padded - length, dtype=torch.bool))


def test_one_forward_builds_each_block_mask_once():
    position_ids = _packed_positions()
    first = kernel._block_masks(position_ids, None, 16, 1, sum(DOCUMENTS), 1)
    assert kernel._block_masks(position_ids, None, 16, 1, sum(DOCUMENTS), 1) is first
    assert kernel._block_masks(position_ids, None, None, 1, sum(DOCUMENTS), 1) is not first
    assert kernel._block_masks(position_ids, None, 16, 1, sum(DOCUMENTS), 2) is not first


@pytest.mark.parametrize("one_call", ["1", "0"], ids=["one call", "per row"])
def test_a_padded_batch_matches_eager(monkeypatch, one_call):
    monkeypatch.setenv(ONE_CALL, one_call)
    model = _model()
    input_ids = _ids(model, 2, LENGTH)
    attention_mask = torch.ones_like(input_ids)
    attention_mask[1, :7] = 0
    eager = _logits(model, "eager", input_ids, attention_mask=attention_mask)
    calls: list = []
    with kernel_on_cpu(calls):
        flex = _logits(model, INKLING2_RELATIVE_FLEX, input_ids, attention_mask=attention_mask)
    padded = kernel._MIN_ROW_LENGTH
    per_layer = [(2, padded, padded)] if one_call == "1" else [(1, padded, padded)] * 2
    assert calls == per_layer * model.config.num_hidden_layers
    real = attention_mask.bool()
    assert _gap(flex[real], eager[real]) < TOLERANCE


class _Call(NamedTuple):
    """One attention call: ``padding`` is ``left``, ``right`` or ``row`` (a whole row of padding), ``documents`` packs
    one row, ``frozen`` names the inputs among ``qkvb`` that need no gradient."""

    batch: int
    length: int
    dtype: torch.dtype = torch.float32
    window: int | None = None
    padding: str | None = None
    documents: tuple[int, ...] | None = None
    frozen: str = ""
    zeros: bool = False
    contiguous: bool = False


def _label(call: _Call) -> str:
    extras = [f"{name}={value}" for name, value in call._asdict().items() if name not in ("batch", "length") and value]
    return " ".join([f"{call.batch}x{call.length}", *extras])


def _run_call(call: _Call) -> dict[str, torch.Tensor]:
    """The output and every input gradient of one call, its inputs laid out as the attention layers hand them over."""
    generator = torch.Generator().manual_seed(call.batch * 10_000 + call.length)

    def leaf(*shape: int) -> torch.Tensor:
        values = torch.zeros(shape) if call.zeros else torch.randn(*shape, generator=generator)
        return values.to(call.dtype).requires_grad_(True)

    batch, length = call.batch, call.length
    leaves = {
        "query": leaf(batch, length, HEADS, HEAD_DIM),
        "key": leaf(batch, length, KV_HEADS, HEAD_DIM),
        "value": leaf(batch, length, KV_HEADS, HEAD_DIM),
        "relative": leaf(batch, length, HEADS, EXTENT),
        "sinks": leaf(batch, length, HEADS),
    }
    for letter, name in zip("qkvb", ("query", "key", "value", "relative"), strict=True):
        if letter in call.frozen:
            leaves[name].requires_grad_(False)
    query, key, value, relative = (
        (leaves[name] * 1).transpose(1, 2) for name in ("query", "key", "value", "relative")
    )
    if call.contiguous:
        query, key, value = query.contiguous(), key.contiguous(), value.contiguous()
    attention_mask = None
    if call.padding is not None:
        attention_mask = torch.ones(batch, length, dtype=torch.long)
        cut = max(1, length // 3)
        if call.padding == "left":
            attention_mask[-1, :cut] = 0
        elif call.padding == "right":
            attention_mask[0, -cut:] = 0
        else:
            attention_mask[-1] = 0
    position_ids = None
    if call.documents is not None:
        position_ids = _packed_positions(call.documents)
    out, _ = kernel.inkling2_relative_flex_attention(
        None,
        query,
        key,
        value,
        attention_mask,
        HEAD_DIM**-0.5,
        sliding_window=call.window,
        position_bias=relative,
        sinks=(leaves["sinks"] * 1).transpose(1, 2).unsqueeze(-1),
        position_ids=position_ids,
    )
    weights = torch.randn(out.shape, generator=generator)
    (out.float() * weights).sum().backward()
    missing = [name for name, t in leaves.items() if t.requires_grad and t.grad is None]
    assert not missing, f"{_label(call)}: no gradient reached {missing}"
    return {"output": out.detach(), **{name: t.grad for name, t in leaves.items() if t.requires_grad}}


def _value_difference(a: torch.Tensor, b: torch.Tensor) -> tuple[str | None, int]:
    """None when ``a`` and ``b`` hold equal values, else how many differ and where; and how many elements differ only
    in the sign of zero, which equal values allow: a kernel may flush a negative subnormal to -0."""
    if a.shape != b.shape or a.dtype != b.dtype:
        return f"{tuple(a.shape)} {a.dtype} against {tuple(b.shape)} {b.dtype}", 0
    bits = {2: torch.int16, 4: torch.int32, 8: torch.int64}[a.element_size()]
    zero_signs = int(((a.contiguous().view(bits) != b.contiguous().view(bits)) & (a == 0) & (b == 0)).sum())
    if torch.equal(a, b):
        return None, zero_signs
    differ = a != b
    first = [tuple(index) for index in differ.nonzero()[:3].tolist()]
    return (
        f"{int(differ.sum())} of {differ.numel()} values, first at {first}: "
        f"{[a[i].item() for i in first]} against {[b[i].item() for i in first]}"
    ), zero_signs


def _autograd_nodes(root) -> Counter:
    seen, stack, names = set(), [root], Counter()
    while stack:
        node = stack.pop()
        if node is None or node in seen:
            continue
        seen.add(node)
        names[node.name()] += 1
        stack.extend(function for function, _ in node.next_functions)
    return names


def _call_nodes(batch: int) -> Counter:
    """The autograd nodes behind one call's output, the kernel's on aot_eager named ``CompiledFunctionBackward``."""
    query, key, value, relative = (
        torch.randn(batch, heads, 150, width, requires_grad=True)
        for heads, width in ((HEADS, HEAD_DIM), (KV_HEADS, HEAD_DIM), (KV_HEADS, HEAD_DIM), (HEADS, EXTENT))
    )
    out, _ = kernel.inkling2_relative_flex_attention(
        None, query, key, value, None, 0.25, position_bias=relative, sinks=torch.zeros(batch, HEADS, 150, 1)
    )
    return _autograd_nodes(out.grad_fn)


def test_each_input_reaches_the_rows_through_one_split(monkeypatch):
    """Sliced rows give each input one ``SliceBackward0`` per row, whose backward zero-fills a whole-batch gradient."""
    monkeypatch.setenv(ONE_CALL, "0")
    batch = 3
    nodes = {}
    with kernel_on_cpu():
        for flag in ("1", "0"):
            monkeypatch.setenv(ROW_SPLIT, flag)
            nodes[flag] = _call_nodes(batch)
    assert nodes["1"]["SplitBackward0"] == 4, nodes["1"]
    assert nodes["0"]["SplitBackward0"] == 0, nodes["0"]
    assert nodes["0"]["SliceBackward0"] - nodes["1"]["SliceBackward0"] == 4 * batch, (nodes["0"], nodes["1"])


def test_one_call_runs_one_kernel_backward_and_neither_splits_nor_concatenates(monkeypatch):
    """Per-row calls run a kernel backward per row, split each input and concatenate the output and the normalizer;
    one call does neither. Reverted to per-row calls, the one-call side counts the batch size in kernel backwards."""
    batch = 3
    nodes = {}
    with kernel_on_cpu():
        for flag in ("1", "0"):
            monkeypatch.setenv(ONE_CALL, flag)
            nodes[flag] = _call_nodes(batch)
    assert nodes["0"]["CompiledFunctionBackward"] == batch, nodes["0"]
    assert (nodes["0"]["SplitBackward0"], nodes["0"]["CatBackward0"]) == (4, 2), "premise: the per-row graph"
    assert nodes["1"]["CompiledFunctionBackward"] == 1, nodes["1"]
    assert nodes["1"]["SplitBackward0"] == nodes["1"]["CatBackward0"] == nodes["1"]["SliceBackward0"] == 0, nodes["1"]


# Short of a tile, of the window and of the relative extent, off and on the tile edge, past two tiles; batches from one
# row to sixteen; padded, packed, partly frozen and all-zero calls.
_CALLS = (
    *(
        _Call(batch, length)
        for batch, length in zip(
            (1, 2, 3, 5, 7, 16, 1, 2, 3, 5, 7),
            (1, 2, 3, 7, 31, 37, 127, 128, 129, 1000, 1025),
            strict=True,
        )
    ),
    _Call(16, 129),
    _Call(3, 200, window=16, padding="left"),
    _Call(5, 77, window=16, padding="right"),
    _Call(2, 150, padding="row"),
    _Call(1, 301, window=16, documents=(150, 1, 150)),
    _Call(1, 60, documents=(60,)),
    _Call(3, 150, frozen="qb"),
    _Call(3, 150, frozen="b"),
    _Call(2, 130, frozen="qkv"),
    _Call(3, 140, zeros=True),
    _Call(2, 129, contiguous=True),
)


@pytest.mark.usefixtures("fresh_dynamo")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
def test_split_rows_give_the_sliced_rows_output_and_gradients(monkeypatch, record_property, dtype):
    """Equal values; the elements that differ only in the sign of zero are counted, not failed."""
    monkeypatch.setenv(ONE_CALL, "0")
    differences, zero_signs = {}, Counter()
    # On aot_eager, FlexAttention's CPU backward sees a captured view as not requiring grad and returns none for each
    # row's relative logits.
    with kernel_on_cpu(backend="eager"):
        for call in _CALLS:
            call = call._replace(dtype=dtype)
            monkeypatch.setenv(ROW_SPLIT, "0")
            sliced = _run_call(call)
            monkeypatch.setenv(ROW_SPLIT, "1")
            split = _run_call(call)
            assert split.keys() == sliced.keys(), _label(call)
            for name in sliced:
                difference, count = _value_difference(split[name], sliced[name])
                zero_signs[name] += count
                if difference is not None:
                    differences[f"{_label(call)}: {name}"] = difference
    record_property("zero_sign_only_elements", dict(zero_signs))
    assert not differences, differences


@pytest.mark.usefixtures("fresh_dynamo")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
def test_one_call_gives_the_per_row_output_and_gradients(monkeypatch, record_property, dtype):
    """Equal values from one kernel call per forward; the elements that differ only in the sign of zero are counted,
    not failed. Reverted to per-row calls, the one-call side makes a call per row."""
    monkeypatch.setenv(ROW_SPLIT, "1")
    differences, zero_signs, calls = {}, Counter(), []
    with kernel_on_cpu(calls, backend="eager"):
        for call in _CALLS:
            call = call._replace(dtype=dtype)
            monkeypatch.setenv(ONE_CALL, "0")
            per_row = _run_call(call)
            calls.clear()
            monkeypatch.setenv(ONE_CALL, "1")
            one_call = _run_call(call)
            assert [call_rows for call_rows, _, _ in calls] == [call.batch], f"{_label(call)}: calls {calls}"
            assert one_call.keys() == per_row.keys(), _label(call)
            for name in per_row:
                difference, count = _value_difference(one_call[name], per_row[name])
                zero_signs[name] += count
                if difference is not None:
                    differences[f"{_label(call)}: {name}"] = difference
    record_property("zero_sign_only_elements", dict(zero_signs))
    assert not differences, differences


# Inkling-2-Mini's and Inkling-2-Small's query heads, head width and relative extent.
_MINI_CALL, _SMALL_CALL = (24, 128, 1024), (48, 128, 1024)


def test_a_call_takes_the_most_rows_whose_tensors_and_mask_reduction_fit_32bit_offsets():
    """Per row, the widest tensor holds length x heads x the wider of the relative extent and the head, and the
    block-mask reduction runs over the tile-rounded length squared; a call takes the most rows both fit in, at least
    one. The relative-gradient budget is lifted here."""
    with mock.patch.object(kernel, "_RELATIVE_GRADIENT_BUDGET", 2**62):
        # Inkling-2-Mini's tensors bind below a 24,576-token row, the mask reduction past it, so two 32,768-token rows
        # run apart.
        assert kernel._rows_per_call(1024, *_MINI_CALL) == 85
        assert kernel._rows_per_call(16384, *_MINI_CALL) == 5
        assert kernel._rows_per_call(32768, *_MINI_CALL) == 1
        assert kernel._rows_per_call(65536, *_MINI_CALL) == 1
        assert kernel._rows_per_call(1024, *_SMALL_CALL) == 42
        # A head wider than the relative extent binds the tensors; a narrow call binds the mask reduction.
        tensor_row, mask_row = 129 * 8 * 128, 256 * 256
        for call, row in (((8, 128, 16), tensor_row), ((1, 16, 16), mask_row)):
            with mock.patch.object(kernel, "_INDEXABLE_ELEMENTS", 3 * row):
                assert kernel._rows_per_call(129, *call) == 3
            with mock.patch.object(kernel, "_INDEXABLE_ELEMENTS", 3 * row - 1):
                assert kernel._rows_per_call(129, *call) == 2
            with mock.patch.object(kernel, "_INDEXABLE_ELEMENTS", row - 1):
                assert kernel._rows_per_call(129, *call) == 1
        with mock.patch.object(kernel, "_INDEXABLE_ELEMENTS", 2 * mask_row):
            assert kernel._rows_per_call(256, 1, 16, 16) == 2
            assert kernel._rows_per_call(257, 1, 16, 16) == 1, "a row one past the tile reduces over the next tile"


def test_a_call_keeps_its_fp32_relative_gradient_within_the_budget():
    """Per row, the fp32 relative-logit gradient takes length x heads x relative extent x 4 bytes; a call takes the
    fewer of the rows within the budget and within the 32-bit index range, and one row whatever the budget."""
    # At 512 MiB, 96 MiB a row of 1,024 tokens on Inkling-2-Mini; a row short of a tile counts its padding.
    assert kernel._rows_per_call(1024, *_MINI_CALL) == 5
    assert kernel._rows_per_call(2048, *_MINI_CALL) == 2
    assert kernel._rows_per_call(4096, *_MINI_CALL) == 1
    assert kernel._rows_per_call(16384, *_MINI_CALL) == 1
    assert kernel._rows_per_call(kernel._MIN_ROW_LENGTH, *_MINI_CALL) == 42
    assert kernel._rows_per_call(1024, *_SMALL_CALL) == 2
    call, gradient_row, index_row = (8, 16, 128), 129 * 8 * 128 * 4, 129 * 8 * 128
    with mock.patch.object(kernel, "_RELATIVE_GRADIENT_BUDGET", 2 * gradient_row):
        assert kernel._rows_per_call(129, *call) == 2
        with mock.patch.object(kernel, "_INDEXABLE_ELEMENTS", 3 * index_row):
            assert kernel._rows_per_call(129, *call) == 2, "the budget binds below the index range"
    with mock.patch.object(kernel, "_RELATIVE_GRADIENT_BUDGET", 2 * gradient_row - 1):
        assert kernel._rows_per_call(129, *call) == 1
    with mock.patch.object(kernel, "_RELATIVE_GRADIENT_BUDGET", gradient_row - 1):
        assert kernel._rows_per_call(129, *call) == 1, "a row past the budget still runs"
    with mock.patch.object(kernel, "_RELATIVE_GRADIENT_BUDGET", 4 * gradient_row):
        with mock.patch.object(kernel, "_INDEXABLE_ELEMENTS", 3 * index_row):
            assert kernel._rows_per_call(129, *call) == 3, "the index range binds below the budget"


# Batches that split into two-row calls and a last call of one row or two: short of a tile, past two tiles, padded,
# packed and partly frozen.
_CAPPED_CALLS = (
    _Call(5, 150),
    _Call(4, 1000),
    _Call(3, 40),
    _Call(3, 200, window=16, padding="left"),
    _Call(5, 77, window=16, padding="right"),
    _Call(3, 150, padding="row"),
    _Call(3, 301, window=16, documents=(150, 1, 150)),
    _Call(3, 150, frozen="qb"),
)


def _index_range_of_two_rows(length: int) -> int:
    """The index range at which a call over rows of ``length`` takes two: past both a row's widest tensor and its mask
    reduction twice over."""
    padded = max(length, kernel._MIN_ROW_LENGTH)
    tiled = -(-padded // kernel._TILE) * kernel._TILE
    return 2 * max(padded * HEADS * max(EXTENT, HEAD_DIM), tiled * tiled)


@pytest.mark.usefixtures("fresh_dynamo")
@pytest.mark.parametrize("row_split", ["1", "0"], ids=["split rows", "sliced rows"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
def test_capped_calls_give_the_whole_batch_and_per_row_values_on_the_warmed_graphs(
    monkeypatch, record_property, dtype, row_split
):
    """With the index range cut to two rows a call, the batch runs as two-row calls and a last call of one row or two,
    on the one-row and two-row graphs a warm-up compiles, to the values of one call over the batch and of per-row calls;
    the elements that differ only in the sign of zero are counted, not failed. Uncapped, the capped side makes one call;
    with frozen relative logits joining as a leaf of another layout than the warm-up's, it compiles."""
    monkeypatch.setenv(ROW_SPLIT, row_split)
    monkeypatch.setenv(ONE_CALL, "1")
    differences, zero_signs, calls = {}, Counter(), []
    with kernel_on_cpu(calls, backend="eager"):
        for batch in (1, 2):
            _run_call(_Call(batch, 150, dtype=dtype))
        with mock.patch.object(torch._dynamo.config, "error_on_recompile", True):
            for call in _CAPPED_CALLS:
                call = call._replace(dtype=dtype)
                monkeypatch.setenv(ONE_CALL, "0")
                per_row = _run_call(call)
                monkeypatch.setenv(ONE_CALL, "1")
                whole = _run_call(call)
                calls.clear()
                with mock.patch.object(kernel, "_INDEXABLE_ELEMENTS", _index_range_of_two_rows(call.length)):
                    capped = _run_call(call)
                groups = [2] * (call.batch // 2) + [1] * (call.batch % 2)
                assert [call_rows for call_rows, _, _ in calls] == groups, f"{_label(call)}: calls {calls}"
                for reference_name, reference in (("whole batch", whole), ("per row", per_row)):
                    assert capped.keys() == reference.keys(), _label(call)
                    for name in reference:
                        difference, count = _value_difference(capped[name], reference[name])
                        zero_signs[name] += count
                        if difference is not None:
                            differences[f"{_label(call)}: {name} against {reference_name}"] = difference
    record_property("zero_sign_only_elements", dict(zero_signs))
    assert not differences, differences


def test_the_comparison_fails_one_ulp_and_counts_one_flipped_sign_of_zero():
    grad = torch.tensor([[0.0, 1.5], [-2.0, 0.0]], dtype=torch.bfloat16)
    flipped = grad.clone()
    flipped[1, 1] = -0.0
    one_ulp = grad.clone()
    one_ulp.view(torch.int16)[0, 1] += 1
    assert _value_difference(grad, grad.clone()) == (None, 0)
    assert _value_difference(flipped, grad) == (None, 1)
    difference, zero_signs = _value_difference(one_ulp, grad)
    assert difference.startswith("1 of 4 values, first at [(0, 1)]") and zero_signs == 0, difference


def test_an_uncached_forward_builds_no_dense_relative_distance():
    """transformers 5.24 builds two int64 ``[q_len, kv_len]`` distance matrices per forward, of which the kernel reads
    the shape alone: every layer gets a zero-stride view."""
    bias_cls = inkling2_modeling.Inkling2RelativePositionBias
    patched, seen = bias_cls.forward, []

    def recording(self, hidden_states, relative_distance, position_ids):
        seen.append(relative_distance)
        return patched(self, hidden_states, relative_distance, position_ids)

    model = _model()
    with mock.patch.object(bias_cls, "forward", recording), kernel_on_cpu():
        _logits(model, INKLING2_RELATIVE_FLEX, _ids(model, 1, LENGTH))
    assert len(seen) == model.config.num_hidden_layers
    assert all(d.shape == (LENGTH, LENGTH) and d.untyped_storage().nbytes() == d.element_size() for d in seen)


def test_the_eager_bias_rebuilds_the_distances_upstream_builds():
    model = _model()
    input_ids = _ids(model, 2, LENGTH)
    patched = _logits(model, "eager", input_ids)
    with mock.patch.object(inkling2_modeling, "get_relative_distance", UPSTREAM_GET_RELATIVE_DISTANCE):
        upstream = _logits(model, "eager", input_ids)
    torch.testing.assert_close(patched, upstream, rtol=0, atol=0)


def test_an_image_row_runs_its_vision_tower_on_the_eager_attention():
    """The composite's vision config takes the kernel's name with the text config, and its attention passes no
    relative bias or sinks."""
    torch.manual_seed(0)
    model, image_row, _ = composite_model_and_rows("inkling2")
    model.eval()
    row = {key: value for key, value in image_row.items() if key != "labels"}
    input_ids = row.pop("input_ids")
    eager = _logits(model, "eager", input_ids, **row)
    assert model.config.vision_config._attn_implementation == "eager"
    calls: list = []
    with kernel_on_cpu(calls):
        flex = _logits(model, INKLING2_RELATIVE_FLEX, input_ids, **row)
    assert model.config.vision_config._attn_implementation == INKLING2_RELATIVE_FLEX
    assert len(calls) == model.config.text_config.num_hidden_layers, "the text layers alone reach the kernel"
    assert _gap(flex, eager) < TOLERANCE


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("attn_implementation", ["eager", INKLING2_RELATIVE_FLEX])
def test_a_packed_row_scores_each_document_as_that_document_alone(attn_implementation, family):
    """On eager the attention reads the documents off its own mask, so the row isolates through the convolution
    patches alone."""
    model = _model(family=family)
    input_ids = _ids(model, 1, sum(DOCUMENTS), seed=2)
    with kernel_on_cpu():
        packed = _logits(model, attn_implementation, input_ids, position_ids=_packed_positions())
        alone = torch.cat(
            [_logits(model, attn_implementation, document) for document in input_ids.split(DOCUMENTS, dim=1)], dim=1
        )
        crossed = _logits(model, attn_implementation, input_ids)
    assert _gap(packed, alone) < TOLERANCE
    assert _gap(crossed, alone) > 100 * TOLERANCE, "premise: the row read as one document differs"


@pytest.mark.parametrize("family", FAMILIES)
def test_packed_gradients_are_the_documents_alone_on_eager(family):
    """The convolution patches carry the gradient of each document to its own tokens only."""
    model = _model(family=family)
    model.config._attn_implementation = "eager"
    input_ids = _ids(model, 1, sum(DOCUMENTS), seed=2)

    def gradients(ids, **kwargs) -> dict[str, torch.Tensor]:
        model.zero_grad(set_to_none=True)
        model(input_ids=ids, use_cache=False, **kwargs).logits.float().square().mean(-1).sum().backward()
        return {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}

    packed = gradients(input_ids, position_ids=_packed_positions())
    alone: dict[str, torch.Tensor] = {}
    for document in input_ids.split(DOCUMENTS, dim=1):
        for name, grad in gradients(document).items():
            alone[name] = alone.get(name, 0) + grad
    assert packed.keys() == alone.keys()
    for name, grad in alone.items():
        gap = ((packed[name] - grad).abs().max() / grad.abs().max().clamp(min=1e-6)).item()
        assert gap < TOLERANCE, f"{name}: {gap:.2e}"


@pytest.mark.parametrize("attn_implementation", ["eager", INKLING2_RELATIVE_FLEX])
def test_a_batch_whose_rows_restart_is_refused(attn_implementation):
    """The kernel isolates each row's documents, the short convolutions those of one ``[1, N]`` row only."""
    model = _model()
    input_ids = _ids(model, 2, sum(DOCUMENTS))
    with kernel_on_cpu(), pytest.raises(ValueError, match=r"position_ids of shape \(2, 64\) restart inside a row"):
        _logits(model, attn_implementation, input_ids, position_ids=_packed_positions().expand(2, -1).contiguous())


def test_a_batch_with_one_document_per_row_runs_with_per_row_positions():
    model = _model()
    input_ids = _ids(model, 2, LENGTH)
    position_ids = torch.arange(LENGTH).unsqueeze(0).expand(2, -1).contiguous()
    with kernel_on_cpu():
        with_positions = _logits(model, INKLING2_RELATIVE_FLEX, input_ids, position_ids=position_ids)
        without = _logits(model, INKLING2_RELATIVE_FLEX, input_ids)
    assert torch.equal(with_positions, without)


def test_generation_decodes_on_the_eager_attention():
    """The prefill is a full-sequence forward on the kernel; each decode step has one query over the cached keys."""
    model = _model().eval()
    input_ids = _ids(model, 2, 30)
    attention_mask = torch.ones_like(input_ids)
    attention_mask[1, :5] = 0
    new_tokens = 8

    def generate(attn_implementation: str) -> torch.Tensor:
        model.config._attn_implementation = attn_implementation
        return model.generate(
            input_ids,
            attention_mask=attention_mask,
            max_new_tokens=new_tokens,
            min_new_tokens=new_tokens,
            do_sample=False,
            pad_token_id=0,
        )

    eager = generate("eager")
    calls: list = []
    with kernel_on_cpu(calls):
        flex = generate(INKLING2_RELATIVE_FLEX)
    assert flex.shape == (2, 30 + new_tokens)
    assert torch.equal(flex, eager)
    prefill = [(2, kernel._MIN_ROW_LENGTH, kernel._MIN_ROW_LENGTH)] * model.config.num_hidden_layers
    assert calls == prefill, "the prefill alone runs the compiled kernel, one call over both rows padded past one tile"


# The weights a partly frozen model trains. Training the output projections alone, the first layer's attention inputs
# require no gradient while grad mode is on; training the query projections alone, its relative logits require none
# while its query does, as under adapters on the attention projections.
_TRAINED = {
    "full": None,
    "output projections only": "o_proj.linear.weight",
    "query projections only": "q_proj.linear.weight",
}


# The kernel flags of each way a forward's rows reach the kernel: (one call, row split).
_MODES = {"one call": ("1", "1"), "split rows": ("0", "1"), "sliced rows": ("0", "0")}


def _graphs_compiled() -> int:
    return dynamo_counters["stats"]["unique_graphs"]


@pytest.mark.usefixtures("fresh_dynamo")
@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("trained", list(_TRAINED))
@pytest.mark.parametrize("mode", list(_MODES))
def test_a_warmed_model_compiles_nothing_on_its_first_rows(monkeypatch, mode, trained, family):
    """Training and scoring, on a packed ``[1, N]`` row, a padded ``[B, L]`` batch and a batch of rows shorter than a
    tile. Each warmed call shape compiles a block-mask, a training and a forward-only graph: one call warms a one-row
    and a two-row call, per-row calls one row. Reverted to per-row calls, one call makes a call per row; with frozen
    relative logits joining as a leaf of another layout than the warm-up's, training the query projections alone
    compiles at the first layer."""
    one_call, row_split = _MODES[mode]
    monkeypatch.setenv(ONE_CALL, one_call)
    monkeypatch.setenv(ROW_SPLIT, row_split)
    model = _model(torch.bfloat16, family).train()
    model.config._attn_implementation = INKLING2_RELATIVE_FLEX
    if _TRAINED[trained] is not None:
        for name, parameter in model.named_parameters():
            parameter.requires_grad_(name.endswith(_TRAINED[trained]))
    padded_ids = _ids(model, 3, 200)
    attention_mask = torch.ones_like(padded_ids)
    attention_mask[1, :9] = 0
    rows = (
        {"input_ids": _ids(model, 1, 301, seed=2), "position_ids": _packed_positions((150, 111, 40))},
        {"input_ids": padded_ids, "attention_mask": attention_mask},
        {"input_ids": _ids(model, 5, 40, seed=4)},
        {"input_ids": _ids(model, 1, 77, seed=3)},
    )
    calls: list = []
    with kernel_on_cpu(calls):
        before = _graphs_compiled()
        warm_inkling2_relative_flex_kernels(model, dtype=torch.bfloat16, device=torch.device("cpu"))
        # Sliding and full layers share the tiny config's heads and relative extent: one signature.
        warmed_rows = [1, 2] if one_call == "1" else [1]
        assert sorted(call_rows for call_rows, _, _ in calls) == sorted(warmed_rows * 2), calls
        assert _graphs_compiled() - before == 3 * len(warmed_rows)
        with mock.patch.object(torch._dynamo.config, "error_on_recompile", True):
            for row in rows:
                for train in (True, False):
                    calls.clear()
                    with torch.set_grad_enabled(train):
                        logits = model(**row, use_cache=False).logits
                    if train:
                        logits.float().square().mean().backward()
                    batch = row["input_ids"].shape[0]
                    per_layer = [batch] if one_call == "1" else [1] * batch
                    assert [call_rows for call_rows, _, _ in calls] == per_layer * _layer_calls(model)


@pytest.mark.usefixtures("fresh_dynamo")
def test_the_warmup_compiles_a_several_row_call_where_the_budget_takes_its_rows_one_at_a_time(monkeypatch):
    """With the budget at two rows a call short of a tile and one at the warm-up's length, as Inkling-2-Small's at
    1,024 and 2,051 tokens, short rows train and score in two-row calls on the warmed graphs. Warmed through the
    budget, the warm-up runs its two rows apart and the first two-row call compiles."""
    model = _model(torch.bfloat16).train()
    model.config._attn_implementation = INKLING2_RELATIVE_FLEX
    (call,) = kernel._warmup_calls(model)
    monkeypatch.setattr(kernel, "_RELATIVE_GRADIENT_BUDGET", 2 * kernel._MIN_ROW_LENGTH * call.heads * call.extent * 4)
    warmup_length = 2 * max(call.extent, kernel._TILE) + 3
    assert kernel._rows_per_call(warmup_length, call.heads, call.head_dim, call.extent) == 1, "premise"
    calls: list = []
    with kernel_on_cpu(calls):
        warm_inkling2_relative_flex_kernels(model, dtype=torch.bfloat16, device=torch.device("cpu"))
        assert sorted(call_rows for call_rows, _, _ in calls) == [1, 1, 2, 2], calls
        with mock.patch.object(torch._dynamo.config, "error_on_recompile", True):
            for batch in (2, 3):
                for train in (True, False):
                    calls.clear()
                    with torch.set_grad_enabled(train):
                        logits = model(input_ids=_ids(model, batch, 100), use_cache=False).logits
                    if train:
                        logits.float().square().mean().backward()
                    per_layer = [2] * (batch // 2) + [1] * (batch % 2)
                    assert [call_rows for call_rows, _, _ in calls] == per_layer * _layer_calls(model)


@pytest.mark.usefixtures("fresh_dynamo")
def test_a_one_row_warmup_leaves_one_call_over_several_rows_to_compile(monkeypatch):
    """The control of the warm-up check: warmed for per-row calls alone, one call over three rows compiles at first
    use, and ``error_on_recompile`` raises there."""
    model = _model(torch.bfloat16).train()
    model.config._attn_implementation = INKLING2_RELATIVE_FLEX
    with kernel_on_cpu():
        monkeypatch.setenv(ONE_CALL, "0")
        warm_inkling2_relative_flex_kernels(model, dtype=torch.bfloat16, device=torch.device("cpu"))
        monkeypatch.setenv(ONE_CALL, "1")
        with (
            mock.patch.object(torch._dynamo.config, "error_on_recompile", True),
            pytest.raises(torch._dynamo.exc.RecompileError),
        ):
            model(input_ids=_ids(model, 3, 200), use_cache=False)


@pytest.mark.parametrize(
    ("capability", "hopper"),
    [((9, 0), True), ((10, 0), False), ((10, 3), False), ((8, 0), False), ((12, 0), False), (None, False)],
    ids=["sm90", "sm100", "sm103", "sm80", "sm120", "no-cuda"],
)
def test_the_backward_tiles_follow_the_architecture(monkeypatch, capability, hopper):
    """Hopper takes its wider tiles; SM100, SM103, an architecture with no tiles of its own and a host without CUDA
    keep the narrower ones; fp32 keeps FlexAttention's defaults everywhere."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: capability is not None)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: capability)
    assert kernel._HOPPER_KERNEL_OPTIONS != kernel._KERNEL_OPTIONS, "premise: two sets of tiles"
    expected = kernel._HOPPER_KERNEL_OPTIONS if hopper else kernel._KERNEL_OPTIONS
    assert kernel._resolve_kernel_options(torch.bfloat16) is expected
    assert kernel._resolve_kernel_options(torch.float16) is expected
    assert kernel._resolve_kernel_options(torch.float32) is None


@pytest.mark.usefixtures("fresh_dynamo")
@pytest.mark.parametrize("hopper", [True, False], ids=["sm90", "other"])
def test_the_warmup_compiles_the_tiles_its_gpu_runs(monkeypatch, hopper):
    """The warm-up and a training and a scoring step pass every call this GPU's tiles. On CUDA a step on other tiles
    than the warm-up's compiles anew, the GPU test's control; the eager backend of a CPU run leaves them unguarded."""
    monkeypatch.setattr(kernel, "is_hopper_gpu", lambda: hopper)
    expected = kernel._HOPPER_KERNEL_OPTIONS if hopper else kernel._KERNEL_OPTIONS
    model = _model(torch.bfloat16).train()
    model.config._attn_implementation = INKLING2_RELATIVE_FLEX
    options: list = []
    with kernel_on_cpu(options=options):
        warm_inkling2_relative_flex_kernels(model, dtype=torch.bfloat16, device=torch.device("cpu"))
        warmed = len(options)
        for train in (True, False):
            with torch.set_grad_enabled(train):
                logits = model(input_ids=_ids(model, 3, 200), use_cache=False).logits
            if train:
                logits.float().square().mean().backward()
    assert warmed == 4 and len(options) == warmed + 2 * _layer_calls(model), options
    assert all(option is expected for option in options), options


def test_the_warmup_skips_a_model_on_another_attention():
    model = _model()
    model.config._attn_implementation = "eager"
    with mock.patch.object(kernel, "_attention_in_calls", side_effect=AssertionError("warmed")):
        warm_inkling2_relative_flex_kernels(model, dtype=torch.float32, device=torch.device("cpu"))
        model.config._attn_implementation = INKLING2_RELATIVE_FLEX
        with pytest.raises(AssertionError, match="warmed"):
            warm_inkling2_relative_flex_kernels(model, dtype=torch.float32, device=torch.device("cpu"))


def test_every_load_warms_the_kernel_behind_the_fence(monkeypatch):
    warmed = []
    monkeypatch.setattr(whole_model, "get_global_world_size", lambda: 2)
    monkeypatch.setattr(whole_model, "barrier_on_exit", lambda _: contextlib.nullcontext())
    for other in (
        "warm_fa4_kernels",
        "warm_flex_sliding_kernels",
        "warm_masked_matmul_kernels",
        "_warm_frozen_bank_kernels",
    ):
        monkeypatch.setattr(whole_model, other, lambda *args, **kwargs: None)
    monkeypatch.setattr(
        whole_model, "warm_inkling2_relative_flex_kernels", lambda model, *, dtype: warmed.append((model, dtype))
    )
    whole_model.warm_attention_kernels("model", dtype=torch.bfloat16)
    assert warmed == [("model", torch.bfloat16)]


def test_every_spec_kernel_has_its_registrar():
    named = {spec.toolkit_attention for spec in MOE_FAMILY_SPECS if spec.toolkit_attention}
    assert named == set(_TOOLKIT_ATTENTION_REGISTRARS)
    assert find_moe_family_spec("inkling2_text").toolkit_attention == INKLING2_RELATIVE_FLEX
    for name, register in _TOOLKIT_ATTENTION_REGISTRARS.items():
        assert register() == name


def _resolve(monkeypatch, pinned: str | None, *, cuda: bool) -> str:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
    monkeypatch.setattr(selection, "_detect_attention_impl", lambda: "flash_attention_2")
    config = _model().config
    return resolve_attn_implementation(config, pinned, torch.bfloat16, sinks_policy=SinksPolicy.LIVE)


@pytest.mark.parametrize(
    ("pinned", "cuda", "expected"),
    [
        (None, True, INKLING2_RELATIVE_FLEX),
        (INKLING2_RELATIVE_FLEX, True, INKLING2_RELATIVE_FLEX),
        ("sdpa", True, INKLING2_RELATIVE_FLEX),
        ("eager", True, "eager"),
        (None, False, "eager"),
        ("sdpa", False, "eager"),
        (INKLING2_RELATIVE_FLEX, False, "eager"),
    ],
)
def test_the_family_resolves_to_its_kernel_on_cuda_unless_eager_is_pinned(monkeypatch, pinned, cuda, expected):
    assert _resolve(monkeypatch, pinned, cuda=cuda) == expected


def test_a_pin_the_kernel_replaces_is_named_in_a_warning(monkeypatch, caplog):
    with caplog.at_level("WARNING", logger=selection.logger.name):
        _resolve(monkeypatch, "sdpa", cuda=True)
        assert "ignoring attn_implementation='sdpa'" in caplog.text
        caplog.clear()
        _resolve(monkeypatch, None, cuda=True)
        _resolve(monkeypatch, "eager", cuda=True)
        assert "ignoring attn_implementation" not in caplog.text


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
