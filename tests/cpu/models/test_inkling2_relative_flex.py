"""``inkling2_relative_flex`` off CUDA: its block masks against the dense mask they stand for, its logits against the
eager path on padded and packed rows, one sliced row per FlexAttention call on Inkling 2's and Inkling-2-Mini's layers
whatever the one-call flag, KV-cache decoding, the warm-up's coverage of the first training and scoring rows, the
family's short convolutions on packed rows, and the resolver's choice."""

from __future__ import annotations

import contextlib
import functools
from collections import Counter, defaultdict
from typing import NamedTuple
from unittest import mock

import pytest
import torch
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
from torch._dynamo.utils import counters as dynamo_counters
from torch.nn.attention import flex_attention as flex_attention_module
from torch.nn.attention.flex_attention import create_block_mask, create_mask, flex_attention

from halo.model_loading.parallel import whole_model
from halo.models import kernel_warmups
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
ONE_CALL = "HALO_INKLING2_FLEX_BATCH"
# One attention call's query and key-value heads, head width and relative extent.
HEADS, KV_HEADS, HEAD_DIM, EXTENT = 4, 2, 16, 16
# A values check passes an element within this many epsilons of its dtype, times the reference tensor's largest
# magnitude, of the reference's element: a CPU's BLAS promises the same bits neither to rows run in another
# arrangement nor to a rerun.
_EPSILONS = {torch.float32: 8, torch.bfloat16: 1}
# What the kernel calls take, compared bit for bit per batch row: the padded query, key and value, the relative logits
# the score_mod reads, the block mask per score and per block (documents, window and padding), and the sinks that
# scale the output.
_TAKEN = ("query", "key", "value", "relative", "mask", "blocks", "sinks")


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
INKLING2, MINI = FAMILIES
# Each setting of the one-call flag, which the relative-attention kernel's calls alone read.
_ONE_CALL_SETTINGS = ("1", "0")


def _model(dtype: torch.dtype = torch.float32, family: str = "inkling2_text"):
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_FAMILIES[family])
    excite_messages(model)
    return model.to(dtype)


@functools.cache
def _attention_layer(family: str) -> torch.nn.Module:
    """An attention layer of ``family``'s tiny model, the ``module`` a layer hands the kernel, whose class picks the
    calls."""
    with torch.random.fork_rng():
        model = tiny_family_model(TINY_MOE_FAMILIES[family])
    return next(module for module in model.modules() if isinstance(module, kernel._ATTENTION_CLASSES))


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


# Each builder of a forward's masks, by the masks of its calls in order: FlexAttention's, one row's mask each; the
# relative-attention kernel's, one call over the batch and one per row.
_MASK_BUILDS = {
    "a row's own mask": kernel._block_masks,
    "kernel, one call": lambda *bounds: [call.block_mask for call in kernel._kernel_masks(*bounds, True)],
    "kernel, per row": lambda *bounds: [call.block_mask for call in kernel._kernel_masks(*bounds, False)],
}


@pytest.mark.parametrize("build", list(_MASK_BUILDS))
@pytest.mark.parametrize("case", list(_MASK_CASES))
def test_the_block_mask_is_the_dense_mask_of_the_documents_window_and_padding(case, build):
    """A call's mask holds each of its batch rows' own documents and padding at the row's index in the call; a
    FlexAttention call takes one row's mask, with no batch axis."""
    position_ids, padding_mask, window, batch = _MASK_CASES[case]
    reference = _dense_reference(position_ids, padding_mask, window, batch, _MASK_LENGTH)

    def reference_mod(b, h, q_idx, kv_idx):
        return reference[b, q_idx, kv_idx]

    expected = create_block_mask(reference_mod, B=batch, H=None, Q_LEN=_MASK_LENGTH, KV_LEN=_MASK_LENGTH, device="cpu")
    block_masks = _MASK_BUILDS[build](position_ids, padding_mask, window, batch, _MASK_LENGTH)
    groups = [list(range(batch))] if build == "kernel, one call" else [[row] for row in range(batch)]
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
    """Two rows in one relative-attention kernel call, padded alike, each its own documents and window."""
    length, padded = 40, kernel._MIN_ROW_LENGTH
    position_ids = torch.stack([_packed_positions((25, 15))[0], torch.arange(length)])
    (call,) = kernel._kernel_masks(position_ids, None, 10, 2, length, True)
    per_score = create_mask(call.block_mask.mask_mod, 2, 1, padded, padded, device="cpu")[:, 0]
    reference = _dense_reference(position_ids, None, 10, 2, length)
    assert not torch.equal(reference[0], reference[1]), "premise: the rows' documents differ"
    for row in range(2):
        assert torch.equal(per_score[row, :length, :length], reference[row])
        assert not per_score[row, :length, length:].any() and not per_score[row, length:, :length].any()
        assert torch.equal(per_score[row, length:, length:], torch.eye(padded - length, dtype=torch.bool))


# Each form a forward's calls read their masks in, by the function that builds and reads them and its split:
# FlexAttention's calls per row; the relative-attention kernel's one call and its calls per row.
_ENTRY_KINDS = {
    "flex, per row": (kernel._block_masks, ()),
    "kernel, one call": (kernel._kernel_masks, (True,)),
    "kernel, per row": (kernel._kernel_masks, (False,)),
}
_STAGED_WINDOW, _STAGED_ROWS = 300, 3


def _entry_of(kind: str, position_ids, padding_mask, length: int = _MASK_LENGTH):
    """The masks of ``kind`` a forward over ``position_ids`` reads, built where it has none: its cache's key and
    entry."""
    build, split = _ENTRY_KINDS[kind]
    build(position_ids, padding_mask, _STAGED_WINDOW, _STAGED_ROWS, length, *split)
    ((key, entry),) = kernel.block_mask_cache(position_ids).items()
    return key, entry


def _tensors_of(entry) -> list:
    return [tensor for call in entry[2] for tensor in kernel._call_tensors(call)]


def _same_masks(got, want) -> None:
    for value, expected in zip(_tensors_of(got), _tensors_of(want), strict=True):
        assert (value is None and expected is None) or torch.equal(value, expected)
    for mine, reference in zip(got[2], want[2], strict=True):
        rows = 1 if mine.first.dim() == 1 else mine.first.shape[0]
        assert torch.equal(
            create_mask(mine.block_mask.mask_mod, rows, 1, _MASK_LENGTH, _MASK_LENGTH, device="cpu"),
            create_mask(reference.block_mask.mask_mod, rows, 1, _MASK_LENGTH, _MASK_LENGTH, device="cpu"),
        )


@pytest.mark.parametrize("kind", list(_ENTRY_KINDS))
def test_staged_masks_take_a_later_forwards_masks_in_place_and_build_none(monkeypatch, kind):
    """Masks staged from one forward onto another position-ids tensor, then refilled from a forward with other
    documents and padding: every bound and table the staged masks hold equals the later forward's, their mask function
    reads the refilled bounds, reading them through the target builds no mask, and the earlier forward's masks stay as
    they were. A refill noted for the same entry copies nothing until the notes go; a forward of another length
    refills nothing. Red if a refill leaves a bound or a table behind, a staged copy shares the earlier forward's
    tensors, or the target builds its own."""
    build, split = _ENTRY_KINDS[kind]
    earlier = _packed_positions((260, 219, 41))
    later = torch.arange(_MASK_LENGTH).unsqueeze(0)
    padding = _left_padded(_STAGED_ROWS, _MASK_LENGTH)
    key, source = _entry_of(kind, earlier, None)
    kept = [None if tensor is None else tensor.clone() for tensor in _tensors_of(source)]
    target, staged = earlier.clone(), {}
    assert kernel.stage_block_masks(earlier, target, padding, staged) == [key]
    _, want = _entry_of(kind, later, padding)
    copied = {}
    assert kernel.refill_block_masks(later, staged, [key], copied) and copied[key] is want
    builds = []
    compiled = kernel._compiled_block_mask
    monkeypatch.setattr(
        kernel, "_compiled_block_mask", lambda *args, **kwargs: builds.append(1) or compiled(*args, **kwargs)
    )
    got = build(target, padding, _STAGED_WINDOW, _STAGED_ROWS, _MASK_LENGTH, *split)
    entry = kernel.block_mask_cache(target)[key]
    assert not builds and got is entry[2 if build is kernel._kernel_masks else 1] and entry[2] is staged[key]
    _same_masks(entry, want)
    for value, before in zip(_tensors_of(source), kept, strict=True):
        assert (value is None and before is None) or torch.equal(value, before)
    staged[key][0].first.zero_()
    assert kernel.refill_block_masks(later, staged, [key], copied) and not staged[key][0].first.any()
    copied.clear()
    assert kernel.refill_block_masks(later, staged, [key], copied)
    _same_masks(entry, want)
    shorter = torch.arange(_MASK_LENGTH - 130).unsqueeze(0)
    _entry_of(kind, shorter, None, _MASK_LENGTH - 130)
    assert not kernel.refill_block_masks(shorter, staged, [key], {})


def test_masks_shaped_otherwise_or_of_another_form_are_never_staged_or_refilled():
    """An entry of another form beside the masks (a two-element entry, a call that is no ``CallMasks``) is left out of
    the staging, and nothing raises; a later entry under the staged key whose bounds are shaped otherwise refills
    nothing and leaves the staged copies as they were. Red if the staging takes an entry it cannot refill, or a refill
    copies into tensors of another shape."""
    earlier = torch.arange(_MASK_LENGTH).unsqueeze(0)
    key, _ = _entry_of("kernel, one call", earlier, None)
    cache = kernel.block_mask_cache(earlier)
    cache[("another", 1)] = (None, ["masks"])
    cache[("another", 2)] = (None, [], ["masks"])
    staged = {}
    assert kernel.stage_block_masks(earlier, earlier.clone(), None, staged) == [key] and list(staged) == [key]
    later = torch.arange(_MASK_LENGTH).unsqueeze(0)
    _, entry = _entry_of("kernel, one call", later, _left_padded(_STAGED_ROWS, _MASK_LENGTH))
    call = entry[2][0]
    longer = call._replace(first=torch.zeros(_STAGED_ROWS, _MASK_LENGTH + 1, dtype=torch.int32))
    kernel.block_mask_cache(later)[key] = (entry[0], entry[1], [longer])
    kept = [None if tensor is None else tensor.clone() for tensor in kernel._call_tensors(staged[key][0])]
    assert not kernel.refill_block_masks(later, staged, [key], {})
    for value, before in zip(kernel._call_tensors(staged[key][0]), kept, strict=True):
        assert (value is None and before is None) or torch.equal(value, before)


def test_one_forward_builds_each_block_mask_once():
    position_ids = _packed_positions()
    first = kernel._block_masks(position_ids, None, 16, 1, sum(DOCUMENTS))
    assert kernel._block_masks(position_ids, None, 16, 1, sum(DOCUMENTS)) is first
    assert kernel._block_masks(position_ids, None, None, 1, sum(DOCUMENTS)) is not first
    calls = kernel._kernel_masks(position_ids, None, 16, 1, sum(DOCUMENTS), True)
    assert kernel._kernel_masks(position_ids, None, 16, 1, sum(DOCUMENTS), True) is calls
    assert kernel._block_masks(position_ids, None, 16, 1, sum(DOCUMENTS)) is first


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("one_call", _ONE_CALL_SETTINGS, ids=["one call", "per row"])
def test_a_padded_batch_matches_eager(monkeypatch, one_call, family):
    """Inkling 2 and Inkling-2-Mini run a FlexAttention call per row whatever the one-call flag."""
    monkeypatch.setenv(ONE_CALL, one_call)
    model = _model(family=family)
    input_ids = _ids(model, 2, LENGTH)
    attention_mask = torch.ones_like(input_ids)
    attention_mask[1, :7] = 0
    eager = _logits(model, "eager", input_ids, attention_mask=attention_mask)
    calls: list = []
    with kernel_on_cpu(calls):
        flex = _logits(model, INKLING2_RELATIVE_FLEX, input_ids, attention_mask=attention_mask)
    padded = kernel._MIN_ROW_LENGTH
    assert calls == [(1, padded, padded)] * 2 * _layer_calls(model)
    real = attention_mask.bool()
    assert _gap(flex[real], eager[real]) < TOLERANCE


class _Call(NamedTuple):
    """One attention call of a ``family`` layer: ``padding`` is ``left``, ``right`` or ``row`` (a whole row of
    padding), ``documents`` packs one row, ``frozen`` names the inputs among ``qkvb`` that need no gradient."""

    batch: int
    length: int
    dtype: torch.dtype = torch.float32
    window: int | None = None
    padding: str | None = None
    documents: tuple[int, ...] | None = None
    frozen: str = ""
    zeros: bool = False
    contiguous: bool = False
    family: str = MINI


def _label(call: _Call) -> str:
    extras = [f"{name}={value}" for name, value in call._asdict().items() if name not in ("batch", "length") and value]
    return " ".join([f"{call.batch}x{call.length}", *extras])


def _call_leaves(call: _Call) -> tuple[dict[str, torch.Tensor], torch.Tensor | None, torch.Generator]:
    """The call's input leaves ``[batch, length, heads, width]``, its padding mask and the generator that drew them."""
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
    return leaves, attention_mask, generator


def _attend(call: _Call, leaves: dict[str, torch.Tensor], attention_mask: torch.Tensor | None) -> torch.Tensor:
    """The kernel's output over ``leaves``, laid out as the attention layers hand them over."""
    query, key, value, relative = (
        (leaves[name] * 1).transpose(1, 2) for name in ("query", "key", "value", "relative")
    )
    if call.contiguous:
        query, key, value = query.contiguous(), key.contiguous(), value.contiguous()
    out, _ = kernel.inkling2_relative_flex_attention(
        _attention_layer(call.family),
        query,
        key,
        value,
        attention_mask,
        HEAD_DIM**-0.5,
        sliding_window=call.window,
        position_bias=relative,
        sinks=(leaves["sinks"] * 1).transpose(1, 2).unsqueeze(-1),
        position_ids=None if call.documents is None else _packed_positions(call.documents),
    )
    return out


def _gradients(call: _Call, leaves: dict[str, torch.Tensor], out: torch.Tensor) -> dict[str, torch.Tensor]:
    missing = [name for name, t in leaves.items() if t.requires_grad and t.grad is None]
    assert not missing, f"{_label(call)}: no gradient reached {missing}"
    return {"output": out.detach(), **{name: t.grad for name, t in leaves.items() if t.requires_grad}}


def _run_call(call: _Call) -> dict[str, torch.Tensor]:
    """The output and every input gradient of one call."""
    leaves, attention_mask, generator = _call_leaves(call)
    out = _attend(call, leaves, attention_mask)
    weights = torch.randn(out.shape, generator=generator)
    (out.float() * weights).sum().backward()
    return _gradients(call, leaves, out)


def _run_rows_alone(call: _Call) -> dict[str, torch.Tensor]:
    """``_run_call``'s output and gradients from a call per batch row, each over that row alone, joined over the
    batch."""
    leaves, attention_mask, generator = _call_leaves(call)
    weights = torch.randn(call.batch, call.length, HEADS, HEAD_DIM, generator=generator)
    rows = []
    for row in range(call.batch):
        alone = {name: t[row : row + 1].detach().requires_grad_(t.requires_grad) for name, t in leaves.items()}
        mask = None if attention_mask is None else attention_mask[row : row + 1]
        out = _attend(call, alone, mask)
        (out.float() * weights[row : row + 1]).sum().backward()
        rows.append(_gradients(call, alone, out))
    return {name: torch.cat([row[name] for row in rows]) for name in rows[0]}


def _bits(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous().view({2: torch.int16, 4: torch.int32, 8: torch.int64}[t.element_size()])


def _value_difference(a: torch.Tensor, b: torch.Tensor) -> tuple[str | None, int]:
    """None when every element of ``a`` lies within ``_EPSILONS`` epsilons of its dtype, times the largest magnitude
    of ``b``, of its element of ``b``; else how many lie past and where. And how many elements differ only in the sign
    of zero, which equal values allow: a kernel may flush a negative subnormal to -0."""
    if a.shape != b.shape or a.dtype != b.dtype:
        return f"{tuple(a.shape)} {a.dtype} against {tuple(b.shape)} {b.dtype}", 0
    zero_signs = int(((_bits(a) != _bits(b)) & (a == 0) & (b == 0)).sum())
    tolerance = _EPSILONS[a.dtype] * torch.finfo(a.dtype).eps * b.abs().max().double()
    # Negated, so that a NaN lies past the tolerance.
    past = ~((a.double() - b.double()).abs() <= tolerance)
    if not past.any():
        return None, zero_signs
    first = [tuple(index) for index in past.nonzero()[:3].tolist()]
    return (
        f"{int(past.sum())} of {past.numel()} values past {tolerance.item():.3g}, first at {first}: "
        f"{[a[i].item() for i in first]} against {[b[i].item() for i in first]}"
    ), zero_signs


class _Outcome(NamedTuple):
    """A run's output and input gradients, and per input in ``_TAKEN`` the batch rows its kernel calls took, in call
    order."""

    values: dict[str, torch.Tensor]
    taken: dict[str, list[torch.Tensor]]


def _outcome(run, call: _Call) -> _Outcome:
    """``run(call)``'s output and gradients, with what its kernel calls took."""
    taken: dict[str, list[torch.Tensor]] = defaultdict(list)
    compiled, relative_score_mod, sink_scaled = kernel._compiled_flex, kernel._relative_score_mod, kernel._sink_scaled
    biases = {}

    def score_mod_reading(position_bias, **kwargs):
        score_mod = relative_score_mod(position_bias, **kwargs)
        biases[score_mod] = position_bias
        return score_mod

    def flex(query, key, value, **kwargs):
        mask = kwargs["block_mask"]
        rows, _, queries, keys = mask.shape
        per_score = create_mask(mask.mask_mod, rows, 1, queries, keys, device="cpu")
        inputs = {
            "query": query,
            "key": key,
            "value": value,
            "relative": biases.pop(kwargs["score_mod"]),
            "mask": per_score,
            "blocks": mask.to_dense(),
        }
        for name, tensor in inputs.items():
            taken[name] += tensor.detach().clone().unbind()
        return compiled(query, key, value, **kwargs)

    def scaled(out, lse, sinks, length):
        taken["sinks"] += sinks.detach().clone().unbind()
        return sink_scaled(out, lse, sinks, length)

    with mock.patch.multiple(kernel, _compiled_flex=flex, _relative_score_mod=score_mod_reading, _sink_scaled=scaled):
        values = run(call)
    return _Outcome(values, dict(taken))


def _same_bits(a: torch.Tensor, b: torch.Tensor) -> bool:
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    return torch.equal(_bits(a), _bits(b)) if a.is_floating_point() else torch.equal(a, b)


def _differences(label: str, outcome: _Outcome, reference: _Outcome, zero_signs: Counter) -> dict[str, str]:
    """Where ``outcome`` departs from ``reference``: per input in ``_TAKEN``, the batch rows its kernel calls took in
    other bits; per value, the elements past the tolerance. Adds each value's elements that differ only in the sign of
    zero to ``zero_signs``."""
    rows = reference.values["output"].shape[0]
    assert all(len(reference.taken.get(name, ())) == rows for name in _TAKEN), f"{label}: premise, a row of each input"
    assert outcome.values.keys() == reference.values.keys(), label
    differences = {}
    for name in _TAKEN:
        mine, theirs = outcome.taken.get(name, []), reference.taken[name]
        if len(mine) != rows:
            differences[f"{label}: {name} taken"] = f"{len(mine)} rows taken for {rows}"
            continue
        other = [row for row, (a, b) in enumerate(zip(mine, theirs, strict=True)) if not _same_bits(a, b)]
        if other:
            differences[f"{label}: {name} taken"] = f"rows {other} of {rows} in other bits"
    for name, value in reference.values.items():
        difference, count = _value_difference(outcome.values[name], value)
        zero_signs[name] += count
        if difference is not None:
            differences[f"{label}: {name}"] = difference
    return differences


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


def _probe_calls(monkeypatch, family: str, one_call: str, batch: int = 3) -> dict:
    """What a bf16 training forward of a ``family`` layer over ``batch`` rows hands FlexAttention under the one-call
    flag ``one_call`` on a GPU taken for Hopper: each call's rows, its query's autograd node and its tiles, the masks
    built for one row and for a call's rows, and the kernel backwards and splits behind the output."""
    monkeypatch.setenv(ONE_CALL, one_call)
    monkeypatch.setattr(kernel, "is_hopper_process", lambda: True)
    seen = {"rows": [], "query nodes": [], "tiles": [], "row masks": 0, "call masks": 0}
    compiled, row_mask, call_mask = kernel._compiled_flex, kernel._row_block_mask, kernel._block_mask

    def flex(query, key, value, **kwargs):
        seen["rows"].append(query.shape[0])
        seen["query nodes"].append("leaf" if query.grad_fn is None else query.grad_fn.name())
        options = kwargs["kernel_options"]
        seen["tiles"].append("narrower" if options is kernel._KERNEL_OPTIONS else options)
        return compiled(query, key, value, **kwargs)

    def counted(build, name: str):
        def counting(first, valid):
            seen[name] += 1
            return build(first, valid)

        return counting

    query, key, value, relative = (
        torch.randn(batch, heads, 150, width).to(torch.bfloat16).requires_grad_()
        for heads, width in ((HEADS, HEAD_DIM), (KV_HEADS, HEAD_DIM), (KV_HEADS, HEAD_DIM), (HEADS, EXTENT))
    )
    with mock.patch.multiple(
        kernel,
        _compiled_flex=flex,
        _row_block_mask=counted(row_mask, "row masks"),
        _block_mask=counted(call_mask, "call masks"),
    ):
        out, _ = kernel.inkling2_relative_flex_attention(
            _attention_layer(family),
            query,
            key,
            value,
            None,
            0.25,
            position_bias=relative,
            sinks=torch.zeros(batch, HEADS, 150, 1, dtype=torch.bfloat16),
        )
    nodes = _autograd_nodes(out.grad_fn)
    seen["kernel backwards"], seen["splits"] = nodes["CompiledFunctionBackward"], nodes["SplitBackward0"]
    return seen


@pytest.mark.usefixtures("fresh_dynamo")
@pytest.mark.parametrize("one_call", _ONE_CALL_SETTINGS, ids=["one call", "per row"])
@pytest.mark.parametrize("family", FAMILIES)
def test_flex_calls_run_one_sliced_row_each_on_the_narrower_tiles_whatever_the_flag(monkeypatch, family, one_call):
    """An Inkling 2 or Inkling-2-Mini layer on FlexAttention makes a call per batch row, each on a slice of every input
    under a mask built for that row alone and on the narrower tiles, on a GPU taken for Hopper too, whatever the
    one-call flag: the calls of the baseline. Red when Mini's layers group rows into a call, split the inputs or take
    other tiles."""
    batch = 3
    expected = {
        "rows": [1] * batch,
        "query nodes": ["SliceBackward0"] * batch,
        "tiles": ["narrower"] * batch,
        "row masks": batch,
        "call masks": 0,
        "kernel backwards": batch,
        "splits": 0,
    }
    with kernel_on_cpu():
        seen = _probe_calls(monkeypatch, family, one_call, batch)
    assert seen == expected, seen


# Short of a tile, off and on its edge, and past the window and the relative extent; padded, packed, partly frozen and
# all-zero calls.
_ROW_CALLS = (
    _Call(3, 7),
    _Call(2, 129),
    _Call(3, 300),
    _Call(16, 37, window=16),
    _Call(3, 200, window=16, padding="left"),
    _Call(5, 77, window=16, padding="right"),
    _Call(2, 150, padding="row"),
    _Call(1, 301, window=16, documents=(150, 1, 150)),
    _Call(3, 150, frozen="qb"),
    _Call(3, 150, frozen="b"),
    _Call(2, 130, frozen="qkv"),
    _Call(3, 140, zeros=True),
    _Call(2, 129, contiguous=True),
)


@pytest.mark.usefixtures("fresh_dynamo")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
@pytest.mark.parametrize("family", FAMILIES)
def test_flex_calls_give_each_row_alones_values_whatever_the_flag(monkeypatch, record_property, family, dtype):
    """Under either setting of the one-call flag, an Inkling 2 or Inkling-2-Mini layer's FlexAttention calls over a
    batch take each row's inputs in the bits of a call over that row alone, and give its output and input gradients
    within the comparison's tolerance; the elements that differ only in the sign of zero are counted, not failed. The
    control: the batch's rows rolled by one lie past the tolerance."""
    # A CPU's BLAS promises the same bits neither to rows in another arrangement nor to a rerun; the GPU test's
    # check_flex_runs_one_sliced_row_per_call holds these rows to equal values on the kernel.
    differences, zero_signs = {}, Counter()
    rolled = None
    with kernel_on_cpu(backend="eager"):
        for call in _ROW_CALLS:
            call = call._replace(dtype=dtype, family=family)
            alone = _outcome(_run_rows_alone, call)
            for one_call in _ONE_CALL_SETTINGS:
                monkeypatch.setenv(ONE_CALL, one_call)
                batch = _outcome(_run_call, call)
                differences.update(_differences(f"{_label(call)}, one call {one_call}", batch, alone, zero_signs))
                if rolled is None and call.batch > 1 and not call.zeros:
                    rolled, _ = _value_difference(batch.values["output"].roll(1, 0), alone.values["output"])
    record_property("zero_sign_only_elements", dict(zero_signs))
    assert rolled is not None, "control: the rolled batch holds the rows alone's values"
    assert not differences, differences


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
def test_the_comparison_passes_its_tolerance_fails_one_ulp_past_and_counts_a_flipped_sign_of_zero(dtype):
    """The tolerance is ``_EPSILONS`` epsilons of the dtype times the reference's largest magnitude, here 2."""
    grad = torch.tensor([[0.0, 1.5], [-2.0, 0.0]], dtype=dtype)
    flipped = grad.clone()
    flipped[1, 1] = -0.0
    at_tolerance = grad.clone()
    at_tolerance[0, 1] += _EPSILONS[dtype] * torch.finfo(dtype).eps * 2
    past = at_tolerance.clone()
    _bits(past)[0, 1] += 1
    assert _value_difference(grad, grad.clone()) == (None, 0)
    assert _value_difference(flipped, grad) == (None, 1)
    assert _value_difference(at_tolerance, grad) == (None, 0)
    difference, zero_signs = _value_difference(past, grad)
    assert difference.startswith("1 of 4 values past") and "first at [(0, 1)]" in difference, difference
    assert zero_signs == 0


def test_the_input_check_names_the_rows_a_call_took_in_other_bits():
    """One bit off in row 1 of the query a run's calls took, and a run whose calls took no sinks."""
    values = {"output": torch.zeros(2, 3)}
    taken = {name: [torch.full((2,), float(row)) for row in range(2)] for name in _TAKEN}
    reference = _Outcome(values, taken)
    flipped = {**taken, "query": [taken["query"][0], taken["query"][1].clone()]}
    _bits(flipped["query"][1])[0] += 1
    assert _differences("case", reference, reference, Counter()) == {}
    assert _differences("case", _Outcome(values, flipped), reference, Counter()) == {
        "case: query taken": "rows [1] of 2 in other bits"
    }
    no_sinks = {name: rows for name, rows in taken.items() if name != "sinks"}
    assert _differences("case", _Outcome(values, no_sinks), reference, Counter()) == {
        "case: sinks taken": "0 rows taken for 2"
    }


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
    prefill = [(1, kernel._MIN_ROW_LENGTH, kernel._MIN_ROW_LENGTH)] * (2 * model.config.num_hidden_layers)
    assert calls == prefill, "the prefill alone runs the compiled kernel, one call per row padded past one tile"


# The weights a partly frozen model trains. Training the output projections alone, the first layer's attention inputs
# require no gradient while grad mode is on; training the query projections alone, its relative logits require none
# while its query does, as under adapters on the attention projections.
_TRAINED = {
    "full": None,
    "output projections only": "o_proj.linear.weight",
    "query projections only": "q_proj.linear.weight",
}


# The one-call flag, which leaves FlexAttention's calls one row each.
_MODES = {"one call": "1", "per row": "0"}


def _graphs_compiled() -> int:
    return dynamo_counters["stats"]["unique_graphs"]


# Trained on its query projections alone, a model compiles at the first layer, the next test.
_WARMED = [(family, trained) for family in FAMILIES for trained in _TRAINED if trained != "query projections only"]


@pytest.mark.usefixtures("fresh_dynamo")
@pytest.mark.parametrize(("family", "trained"), _WARMED, ids=[f"{family}, {trained}" for family, trained in _WARMED])
@pytest.mark.parametrize("mode", list(_MODES))
def test_a_warmed_model_compiles_nothing_on_its_first_rows(monkeypatch, mode, trained, family):
    """Training and scoring, on a packed ``[1, N]`` row, a padded ``[B, L]`` batch and a batch of rows shorter than a
    tile. Each warmed call shape compiles a block-mask, a training and a forward-only graph: one row per call on
    FlexAttention, Inkling 2's layers and Inkling-2-Mini's alike, whatever the one-call flag."""
    monkeypatch.setenv(ONE_CALL, _MODES[mode])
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
        assert [call_rows for call_rows, _, _ in calls] == [1, 1], calls
        assert _graphs_compiled() - before == 3
        with mock.patch.object(torch._dynamo.config, "error_on_recompile", True):
            for row in rows:
                for train in (True, False):
                    calls.clear()
                    with torch.set_grad_enabled(train):
                        logits = model(**row, use_cache=False).logits
                    if train:
                        logits.float().square().mean().backward()
                    batch = row["input_ids"].shape[0]
                    assert [call_rows for call_rows, _, _ in calls] == [1] * batch * _layer_calls(model)


@pytest.mark.usefixtures("fresh_dynamo")
@pytest.mark.parametrize("family", FAMILIES)
def test_frozen_relative_logits_join_as_a_detached_leaf_of_another_layout_than_the_warm_ups(family):
    """Training the query projections alone, the first layer's relative logits require no gradient while its query
    does. The per-row calls of Inkling 2's and Inkling-2-Mini's layers on FlexAttention detach them as they arrive, a
    leaf of another layout than the warm-up's, so the first training step compiles, as on the base."""
    model = _model(torch.bfloat16, family).train()
    model.config._attn_implementation = INKLING2_RELATIVE_FLEX
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(name.endswith(_TRAINED["query projections only"]))
    input_ids = _ids(model, 3, 200)
    with kernel_on_cpu():
        warm_inkling2_relative_flex_kernels(model, dtype=torch.bfloat16, device=torch.device("cpu"))
        with (
            mock.patch.object(torch._dynamo.config, "error_on_recompile", True),
            pytest.raises(torch._dynamo.exc.RecompileError),
        ):
            model(input_ids=input_ids, use_cache=False).logits.float().square().mean().backward()


@pytest.mark.usefixtures("fresh_dynamo")
@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("hopper", [True, False], ids=["sm90", "other"])
def test_the_warmup_compiles_the_tiles_the_steps_run(monkeypatch, hopper, family):
    """The warm-up and a training and a scoring step pass every FlexAttention call the narrower tiles, on an
    Inkling 2 and an Inkling-2-Mini layer, on Hopper and elsewhere. Red when a step runs other tiles than the
    warm-up's, which on CUDA compiles anew."""
    monkeypatch.setattr(kernel, "is_hopper_process", lambda: hopper)
    model = _model(torch.bfloat16, family).train()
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
    # One row a call: the warm-up's training and forward-only calls, then each step's three rows per layer call.
    assert warmed == 2 and len(options) == warmed + 2 * 3 * _layer_calls(model), options
    assert all(option is kernel._KERNEL_OPTIONS for option in options), options


@pytest.mark.parametrize("family", FAMILIES)
def test_the_warmup_skips_a_model_on_another_attention(family):
    model = _model(family=family)
    model.config._attn_implementation = "eager"
    warmed = AssertionError("warmed")
    with mock.patch.multiple(
        kernel, _attention_on_kernel=mock.Mock(side_effect=warmed), _attention_by_row=mock.Mock(side_effect=warmed)
    ):
        warm_inkling2_relative_flex_kernels(model, dtype=torch.float32, device=torch.device("cpu"))
        model.config._attn_implementation = INKLING2_RELATIVE_FLEX
        with pytest.raises(AssertionError, match="warmed"):
            warm_inkling2_relative_flex_kernels(model, dtype=torch.float32, device=torch.device("cpu"))


# The inputs the relative-attention kernel's entry refuses and FlexAttention takes.
_REFUSED_INPUTS = {
    "relative logits in fp32": lambda q, k, v, bias: (q, k, v, bias.float()),
    "key and value in fp32": lambda q, k, v, bias: (q, k.float(), v.float(), bias),
    "a value twice the key's width": lambda q, k, v, bias: (q, k, torch.cat([v, v], dim=-1), bias),
    "relative logits strided in their last dimension": lambda q, k, v, bias: (
        q,
        k,
        v,
        torch.stack([bias, bias], dim=-1).flatten(-2)[..., ::2],
    ),
}


@pytest.mark.usefixtures("fresh_dynamo")
@pytest.mark.parametrize("refused", list(_REFUSED_INPUTS))
def test_a_refused_call_is_the_kernel_off_call_bit_for_bit(monkeypatch, refused):
    """On CPU, FlexAttention on Dynamo's eager backend: a Mini call whose inputs the relative-attention kernel refuses
    runs, on a stubbed Hopper, and gives the output a run with ``HALO_INKLING2_ATTENTION_KERNEL=0`` gives, bit for bit,
    in the same calls. Red where a refused call raises or takes another path."""
    monkeypatch.setattr(kernel, "is_hopper_process", lambda: True)
    monkeypatch.setattr(kernel, "relative_attention_unsupported", lambda *args: None)
    monkeypatch.setattr(kernel, "_warned_refusals", set())
    module = kernel._MINI_ATTENTION_CLASSES[0].__new__(kernel._MINI_ATTENTION_CLASSES[0])
    generator = torch.Generator().manual_seed(5)
    rows, length = 2, 200
    inputs = (
        torch.randn(rows, HEADS, length, HEAD_DIM, generator=generator).to(torch.bfloat16),
        torch.randn(rows, KV_HEADS, length, HEAD_DIM, generator=generator).to(torch.bfloat16),
        torch.randn(rows, KV_HEADS, length, HEAD_DIM, generator=generator).to(torch.bfloat16),
        torch.randn(rows, length, HEADS, EXTENT, generator=generator).to(torch.bfloat16).transpose(1, 2),
    )
    query, key, value, bias = _REFUSED_INPUTS[refused](*inputs)
    sinks = torch.randn(rows, HEADS, length, 1, generator=generator).to(torch.bfloat16)
    outputs, made = {}, {}
    for switch in ("1", "0"):
        monkeypatch.setenv("HALO_INKLING2_ATTENTION_KERNEL", switch)
        made[switch] = []
        with kernel_on_cpu(made[switch], backend="eager"), torch.no_grad():
            outputs[switch], _ = kernel.inkling2_relative_flex_attention(
                module, query, key, value, None, HEAD_DIM**-0.5, position_bias=bias, sinks=sinks
            )
    assert made["1"] == made["0"] and made["1"], made
    assert outputs["1"].dtype == outputs["0"].dtype and torch.equal(outputs["1"], outputs["0"])


# (processes, CUDA, Hopper, the kernel's switch, the attention's dtype, family, warm-ups).
_LOADS = {
    "several behind the fence": (2, True, True, "1", torch.bfloat16, MINI, 1),
    "one process on the kernel": (1, True, True, "1", torch.bfloat16, MINI, 1),
    "one fp32 process": (1, True, True, "1", torch.float32, MINI, 0),
    "one process with the kernel off": (1, True, True, "0", torch.bfloat16, MINI, 0),
    "one process off Hopper": (1, True, False, "1", torch.bfloat16, MINI, 0),
    "one process of Inkling 2": (1, True, True, "1", torch.bfloat16, INKLING2, 0),
    "one process without CUDA": (1, False, True, "1", torch.bfloat16, MINI, 0),
}


@pytest.mark.parametrize("load", list(_LOADS))
def test_every_load_warms_the_kernel_once(monkeypatch, load):
    """A load's registered warm-ups and its fenced attention warm-up warm between them, at the dtype of the
    attention's parameters: every call once behind the fence where several processes load; in a single process,
    where the fence warms nothing, the calls that run the relative-attention kernel alone (Mini's, on Hopper with the
    kernel on, in a dtype it takes), every other call compiling at its first call as on the base. Red where a single
    process reaches its first step with a kernel call unwarmed or warms a FlexAttention call, or several processes
    warm twice."""
    world, cuda, hopper, switch, dtype, family, warms = _LOADS[load]
    apply_inkling2_patches()
    model = _model(dtype, family)
    model.config._attn_implementation = INKLING2_RELATIVE_FLEX
    warmed = []

    def warm(model, *, dtype, device=None, calls=None):
        warmed.append((model, dtype, calls))

    monkeypatch.setenv("HALO_INKLING2_ATTENTION_KERNEL", switch)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(kernel, "is_hopper_process", lambda: hopper)
    # The tiny model's layout and the host stand in as the kernel takes them; its dtype check stays.
    monkeypatch.setattr(
        kernel, "relative_attention_unsupported", lambda dtype, *_: None if dtype.itemsize == 2 else "fp32"
    )
    for module in (whole_model, kernel):
        monkeypatch.setattr(module, "get_global_world_size", lambda: world)
        monkeypatch.setattr(module, "warm_inkling2_relative_flex_kernels", warm)
    monkeypatch.setattr(whole_model, "barrier_on_exit", lambda _: contextlib.nullcontext())
    for other in (
        "warm_fa4_kernels",
        "warm_flex_sliding_kernels",
        "warm_masked_matmul_kernels",
        "_warm_frozen_bank_kernels",
    ):
        monkeypatch.setattr(whole_model, other, lambda *args, **kwargs: None)
    # The attention's registered warm-ups alone: the family's others compile on a CUDA device the host lacks.
    ours = [warmup for warmup in kernel_warmups._warmups if warmup.__module__ == kernel.__name__]
    monkeypatch.setattr(kernel_warmups, "_warmups", ours)
    kernel_warmups.warm_registered_kernels(model)
    whole_model.warm_attention_kernels(model, dtype=dtype)
    # The fence warms every call; a single process the kernel's, here every call of Mini's model.
    assert warmed == [(model, dtype, None if world > 1 else kernel._warmup_calls(model))] * warms, warmed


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
