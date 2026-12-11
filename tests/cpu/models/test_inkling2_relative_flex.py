"""``inkling2_relative_flex`` off CUDA: its block masks against the dense mask they stand for, its logits against the
eager path on padded and packed rows, Inkling 2's one sliced row per call whatever the flags, Inkling-2-Mini's one call
over the batch against per-row calls and split rows against sliced rows, the rows a call takes under the 32-bit index
range, KV-cache decoding, the warm-up's coverage of the first training and scoring rows, the family's short
convolutions on packed rows, and the resolver's choice."""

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

from halo import hardware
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
ROW_SPLIT = "HALO_INKLING2_FLEX_ROW_SPLIT"
ONE_CALL = "HALO_INKLING2_FLEX_BATCH"
FORWARD_TILES = "HALO_INKLING2_FLEX_FORWARD_TILES"
BIAS_LAYOUT = "HALO_INKLING2_FLEX_BIAS_LAYOUT"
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


@pytest.fixture(params=["fresh process", "Hopper host"])
def host(request, monkeypatch):
    """A process before CUDA initializes, as on a host without CUDA, and one on a Hopper host whose CUDA has
    initialized and whose ``is_hopper_process`` already keeps "Hopper" for the device, as the CPU tests meet it in the
    H200 image once an earlier test touched CUDA."""
    if request.param == "Hopper host":
        monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
        monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
        monkeypatch.setattr(hardware, "_hopper_devices", {0: True})
    return request.param


# Inkling 2, and Inkling-2-Mini, whose looped layers call the kernel once per pass.
FAMILIES = ("inkling2_text", "inkling2_loop_text")
INKLING2, MINI = FAMILIES
# Each flag setting, (one call, row split).
_FLAGS = (("1", "1"), ("1", "0"), ("0", "1"), ("0", "0"))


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


@pytest.mark.parametrize(
    "rows_per_call", [3, 2, 1, None], ids=["one call", "two rows a call", "per row", "a row's own mask"]
)
@pytest.mark.parametrize("case", list(_MASK_CASES))
def test_the_block_mask_is_the_dense_mask_of_the_documents_window_and_padding(case, rows_per_call):
    """A call's mask holds each of its batch rows' own documents and padding at the row's index in the call; Inkling
    2's per-row calls take one row's mask, with no batch axis."""
    position_ids, padding_mask, window, batch = _MASK_CASES[case]
    reference = _dense_reference(position_ids, padding_mask, window, batch, _MASK_LENGTH)

    def reference_mod(b, h, q_idx, kv_idx):
        return reference[b, q_idx, kv_idx]

    expected = create_block_mask(reference_mod, B=batch, H=None, Q_LEN=_MASK_LENGTH, KV_LEN=_MASK_LENGTH, device="cpu")
    block_masks = kernel._block_masks(position_ids, padding_mask, window, batch, _MASK_LENGTH, rows_per_call)
    step = rows_per_call or 1
    groups = [list(range(start, min(start + step, batch))) for start in range(0, batch, step)]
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


# Each form a forward's calls read their masks in, by the function that builds and reads them and its split:
# FlexAttention's calls of three rows, of one, and a row's own mask; the relative-attention kernel's one call and its
# calls per row.
_ENTRY_KINDS = {
    "flex, one call": (kernel._block_masks, 3),
    "flex, per row": (kernel._block_masks, 1),
    "flex, a row's own mask": (kernel._block_masks, None),
    "kernel, one call": (kernel._kernel_masks, True),
    "kernel, per row": (kernel._kernel_masks, False),
}
_STAGED_WINDOW, _STAGED_ROWS = 300, 3


def _entry_of(kind: str, position_ids, padding_mask, length: int = _MASK_LENGTH):
    """The masks of ``kind`` a forward over ``position_ids`` reads, built where it has none: its cache's key and
    entry."""
    build, split = _ENTRY_KINDS[kind]
    build(position_ids, padding_mask, _STAGED_WINDOW, _STAGED_ROWS, length, split)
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
    got = build(target, padding, _STAGED_WINDOW, _STAGED_ROWS, _MASK_LENGTH, split)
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
    first = kernel._block_masks(position_ids, None, 16, 1, sum(DOCUMENTS), 1)
    assert kernel._block_masks(position_ids, None, 16, 1, sum(DOCUMENTS), 1) is first
    assert kernel._block_masks(position_ids, None, None, 1, sum(DOCUMENTS), 1) is not first
    assert kernel._block_masks(position_ids, None, 16, 1, sum(DOCUMENTS), 2) is not first
    row_masks = kernel._block_masks(position_ids, None, 16, 1, sum(DOCUMENTS), None)
    assert row_masks is not first
    assert kernel._block_masks(position_ids, None, 16, 1, sum(DOCUMENTS), None) is row_masks


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("one_call", ["1", "0"], ids=["one call", "per row"])
def test_a_padded_batch_matches_eager(monkeypatch, one_call, family):
    """Inkling-2-Mini runs both rows in one call when the flag is on; Inkling 2 runs a call per row either way."""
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
    per_layer = [(2, padded, padded)] if family == MINI and one_call == "1" else [(1, padded, padded)] * 2
    assert calls == per_layer * _layer_calls(model)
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


def _call_nodes(batch: int, family: str = MINI) -> Counter:
    """The autograd nodes behind one call's output, the kernel's on aot_eager named ``CompiledFunctionBackward``."""
    query, key, value, relative = (
        torch.randn(batch, heads, 150, width, requires_grad=True)
        for heads, width in ((HEADS, HEAD_DIM), (KV_HEADS, HEAD_DIM), (KV_HEADS, HEAD_DIM), (HEADS, EXTENT))
    )
    out, _ = kernel.inkling2_relative_flex_attention(
        _attention_layer(family),
        query,
        key,
        value,
        None,
        0.25,
        position_bias=relative,
        sinks=torch.zeros(batch, HEADS, 150, 1),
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


# A fresh Dynamo: past its recompile limit on FlexAttention, which a long run of tests reaches, a call runs eager and
# names no kernel backward.
@pytest.mark.usefixtures("fresh_dynamo")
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


def _probe_calls(monkeypatch, family: str, flags: tuple[str, str], batch: int = 3) -> dict:
    """What a bf16 training forward of a ``family`` layer over ``batch`` rows hands the kernel under ``flags`` (one
    call, row split) on a GPU taken for Hopper: each call's rows, its query's autograd node and its tiles, the masks
    built for one row and for a call's rows, and the kernel backwards and splits behind the output."""
    for name, value in zip((ONE_CALL, ROW_SPLIT), flags, strict=True):
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(kernel, "is_hopper_process", lambda: True)
    tiles = {id(kernel._KERNEL_OPTIONS): "narrower", id(kernel._HOPPER_KERNEL_OPTIONS): "Hopper's"}
    seen = {"rows": [], "query nodes": [], "tiles": [], "row masks": 0, "call masks": 0}
    compiled, row_mask, call_mask = kernel._compiled_flex, kernel._row_block_mask, kernel._block_mask

    def flex(query, key, value, **kwargs):
        seen["rows"].append(query.shape[0])
        seen["query nodes"].append("leaf" if query.grad_fn is None else query.grad_fn.name())
        seen["tiles"].append(tiles.get(id(kwargs["kernel_options"]), kwargs["kernel_options"]))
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
@pytest.mark.parametrize("flags", _FLAGS, ids=[f"one call {a}, row split {b}" for a, b in _FLAGS])
def test_inkling2_layers_run_one_sliced_row_per_call_on_the_narrower_tiles_whatever_the_flags(monkeypatch, flags):
    """An Inkling 2 layer makes a kernel call per batch row, each on a slice of every input under a mask built for that
    row alone and on the narrower tiles, on a GPU taken for Hopper too. The control, an Inkling-2-Mini layer under the
    same flags, fails the check: on the tiles and the masks under every flag, on the rows a call takes with one call
    on, on the query's node with split rows."""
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
        inkling2 = _probe_calls(monkeypatch, INKLING2, flags, batch)
        mini = _probe_calls(monkeypatch, MINI, flags, batch)
    assert inkling2 == expected, inkling2
    failed = {name for name in expected if mini[name] != expected[name]}
    one_call, row_split = flags
    assert {"tiles", "row masks", "call masks"} <= failed, mini
    assert ("rows" in failed) == (one_call == "1"), mini
    assert ("query nodes" in failed) == (one_call == "1" or row_split == "1"), mini


# Short of a tile, off and on its edge, and past the window and the relative extent; padded, packed, partly frozen and
# all-zero calls.
_INKLING2_CALLS = (
    _Call(3, 7, family=INKLING2),
    _Call(2, 129, family=INKLING2),
    _Call(3, 300, family=INKLING2),
    _Call(16, 37, window=16, family=INKLING2),
    _Call(3, 200, window=16, padding="left", family=INKLING2),
    _Call(5, 77, window=16, padding="right", family=INKLING2),
    _Call(2, 150, padding="row", family=INKLING2),
    _Call(1, 301, window=16, documents=(150, 1, 150), family=INKLING2),
    _Call(3, 150, frozen="qb", family=INKLING2),
    _Call(3, 150, frozen="b", family=INKLING2),
    _Call(2, 130, frozen="qkv", family=INKLING2),
    _Call(3, 140, zeros=True, family=INKLING2),
    _Call(2, 129, contiguous=True, family=INKLING2),
)


@pytest.mark.usefixtures("fresh_dynamo")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
def test_inkling2_layers_give_each_row_alones_values_whatever_the_flags(monkeypatch, record_property, dtype):
    """Under every flag setting, an Inkling 2 layer's kernel calls over a batch take each row's inputs in the bits of a
    call over that row alone, and give its output and input gradients within the comparison's tolerance; the elements
    that differ only in the sign of zero are counted, not failed. The control: the batch's rows rolled by one lie past
    the tolerance."""
    # A CPU's BLAS promises the same bits neither to rows in another arrangement nor to a rerun; the GPU test's
    # check_inkling2_runs_one_sliced_row_per_call holds these rows to equal values on the kernel.
    differences, zero_signs = {}, Counter()
    rolled = None
    with kernel_on_cpu(backend="eager"):
        for call in _INKLING2_CALLS:
            call = call._replace(dtype=dtype)
            alone = _outcome(_run_rows_alone, call)
            for one_call, row_split in _FLAGS:
                monkeypatch.setenv(ONE_CALL, one_call)
                monkeypatch.setenv(ROW_SPLIT, row_split)
                batch = _outcome(_run_call, call)
                label = f"{_label(call)}, flags {one_call}{row_split}"
                differences.update(_differences(label, batch, alone, zero_signs))
                if rolled is None and call.batch > 1 and not call.zeros:
                    rolled, _ = _value_difference(batch.values["output"].roll(1, 0), alone.values["output"])
    record_property("zero_sign_only_elements", dict(zero_signs))
    assert rolled is not None, "control: the rolled batch holds the rows alone's values"
    assert not differences, differences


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
    """Split rows' kernel calls take each batch row's inputs in the bits sliced rows' calls take, and give their output
    and input gradients within the comparison's tolerance; the elements that differ only in the sign of zero are
    counted, not failed."""
    # A CPU's BLAS promises the same bits neither to rows in another arrangement nor to a rerun; the GPU test's
    # check_split_rows_match_sliced_rows holds the two to equal values on the kernel.
    monkeypatch.setenv(ONE_CALL, "0")
    differences, zero_signs = {}, Counter()
    # On aot_eager, FlexAttention's CPU backward sees a captured view as not requiring grad and returns none for each
    # row's relative logits.
    with kernel_on_cpu(backend="eager"):
        for call in _CALLS:
            call = call._replace(dtype=dtype)
            monkeypatch.setenv(ROW_SPLIT, "0")
            sliced = _outcome(_run_call, call)
            monkeypatch.setenv(ROW_SPLIT, "1")
            split = _outcome(_run_call, call)
            differences.update(_differences(_label(call), split, sliced, zero_signs))
    record_property("zero_sign_only_elements", dict(zero_signs))
    assert not differences, differences


@pytest.mark.usefixtures("fresh_dynamo")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
def test_one_call_gives_the_per_row_output_and_gradients(monkeypatch, record_property, dtype):
    """One kernel call per forward takes each batch row's inputs in the bits per-row calls take, and gives their output
    and input gradients within the comparison's tolerance; the elements that differ only in the sign of zero are
    counted, not failed. Reverted to per-row calls, the one-call side makes a call per row."""
    # A CPU's BLAS promises the same bits neither to rows in another arrangement nor to a rerun; the GPU test's
    # check_one_call_matches_per_row_calls holds the two to equal values on the kernel.
    monkeypatch.setenv(ROW_SPLIT, "1")
    differences, zero_signs, calls = {}, Counter(), []
    with kernel_on_cpu(calls, backend="eager"):
        for call in _CALLS:
            call = call._replace(dtype=dtype)
            monkeypatch.setenv(ONE_CALL, "0")
            per_row = _outcome(_run_call, call)
            calls.clear()
            monkeypatch.setenv(ONE_CALL, "1")
            one_call = _outcome(_run_call, call)
            assert [call_rows for call_rows, _, _ in calls] == [call.batch], f"{_label(call)}: calls {calls}"
            differences.update(_differences(_label(call), one_call, per_row, zero_signs))
    record_property("zero_sign_only_elements", dict(zero_signs))
    assert not differences, differences


# Inkling-2-Mini's query heads, head width and relative extent.
_MINI_CALL = (24, 128, 1024)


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
        assert kernel._rows_per_call(2048, *_MINI_CALL) == 42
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
    on the one-row and two-row graphs a warm-up compiles. Its calls take each row's inputs in the bits of one call over
    the batch and of per-row calls, and give their output and gradients within the comparison's tolerance; the
    elements that differ only in the sign of zero are counted, not failed. Uncapped, the capped side makes one call;
    with frozen relative logits joining as a leaf of another layout than the warm-up's, it compiles."""
    # A CPU's BLAS promises the same bits neither to rows in another arrangement nor to a rerun; the GPU test's
    # check_capped_calls_stay_on_the_warmed_graphs holds the three to equal values on the kernel.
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
                per_row = _outcome(_run_call, call)
                monkeypatch.setenv(ONE_CALL, "1")
                whole = _outcome(_run_call, call)
                calls.clear()
                with mock.patch.object(kernel, "_INDEXABLE_ELEMENTS", _index_range_of_two_rows(call.length)):
                    capped = _outcome(_run_call, call)
                groups = [2] * (call.batch // 2) + [1] * (call.batch % 2)
                assert [call_rows for call_rows, _, _ in calls] == groups, f"{_label(call)}: calls {calls}"
                for reference_name, reference in (("whole batch", whole), ("per row", per_row)):
                    label = f"{_label(call)} against {reference_name}"
                    differences.update(_differences(label, capped, reference, zero_signs))
    record_property("zero_sign_only_elements", dict(zero_signs))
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


# The kernel flags of each way a forward's rows reach the kernel: (one call, row split).
_MODES = {"one call": ("1", "1"), "split rows": ("0", "1"), "sliced rows": ("0", "0")}


def _graphs_compiled() -> int:
    return dynamo_counters["stats"]["unique_graphs"]


# Inkling 2 trained on its query projections alone compiles at the first layer, the next test.
_WARMED = [
    (family, trained)
    for family in FAMILIES
    for trained in _TRAINED
    if (family, trained) != (INKLING2, "query projections only")
]


@pytest.mark.usefixtures("fresh_dynamo")
@pytest.mark.parametrize(("family", "trained"), _WARMED, ids=[f"{family}, {trained}" for family, trained in _WARMED])
@pytest.mark.parametrize("mode", list(_MODES))
def test_a_warmed_model_compiles_nothing_on_its_first_rows(monkeypatch, mode, trained, family):
    """Training and scoring, on a packed ``[1, N]`` row, a padded ``[B, L]`` batch and a batch of rows shorter than a
    tile. Each warmed call shape compiles a block-mask, a training and a forward-only graph: on Inkling-2-Mini one call
    warms a one-row and a two-row call and per-row calls one row; Inkling 2 warms one row whatever the flags. Reverted
    to per-row calls, Mini's one call makes a call per row; with frozen relative logits joining as a leaf of another
    layout than the warm-up's, Mini training its query projections alone compiles at the first layer."""
    one_call, row_split = _MODES[mode]
    several = family == MINI and one_call == "1"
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
        warmed_rows = [1, 2] if several else [1]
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
                    per_layer = [batch] if several else [1] * batch
                    assert [call_rows for call_rows, _, _ in calls] == per_layer * _layer_calls(model)


@pytest.mark.usefixtures("fresh_dynamo")
@pytest.mark.parametrize("family", FAMILIES)
def test_frozen_relative_logits_join_inkling2_as_a_detached_leaf_and_mini_in_the_warmed_layout(family):
    """Training the query projections alone, the first layer's relative logits require no gradient while its query
    does. Inkling 2's per-row calls detach them as they arrive, a leaf of another layout than the warm-up's, so its
    first training step compiles; Inkling-2-Mini's keep the transposed layout the warm-up compiled and compile
    nothing."""
    model = _model(torch.bfloat16, family).train()
    model.config._attn_implementation = INKLING2_RELATIVE_FLEX
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(name.endswith(_TRAINED["query projections only"]))
    input_ids = _ids(model, 3, 200)
    with kernel_on_cpu():
        warm_inkling2_relative_flex_kernels(model, dtype=torch.bfloat16, device=torch.device("cpu"))
        with mock.patch.object(torch._dynamo.config, "error_on_recompile", True):
            with contextlib.nullcontext() if family == MINI else pytest.raises(torch._dynamo.exc.RecompileError):
                model(input_ids=input_ids, use_cache=False).logits.float().square().mean().backward()


@pytest.mark.usefixtures("fresh_dynamo")
def test_the_warmup_compiles_a_several_row_call_where_the_budget_takes_its_rows_one_at_a_time(monkeypatch):
    """With the budget at two rows a call short of a tile and one at the warm-up's length, Inkling-2-Mini's short rows
    train and score in two-row calls on the warmed graphs. Warmed through the budget, the warm-up runs its two rows
    apart and the first two-row call compiles."""
    model = _model(torch.bfloat16, MINI).train()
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
    """The control of the warm-up check: warmed for per-row calls alone, Inkling-2-Mini's one call over three rows
    compiles at first use, and ``error_on_recompile`` raises there."""
    model = _model(torch.bfloat16, MINI).train()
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


def _hopper_tiles(forward: str):
    """The options an Inkling-2-Mini layer takes on Hopper under ``HALO_INKLING2_FLEX_FORWARD_TILES=forward``."""
    return kernel._HOPPER_KERNEL_OPTIONS if forward == "1" else kernel._HOPPER_BACKWARD_KERNEL_OPTIONS


@pytest.mark.parametrize("forward", ["1", "0"], ids=["forward tiles", "forward tiles off"])
@pytest.mark.parametrize(
    ("capability", "hopper"),
    [((9, 0), True), ((10, 0), False), ((10, 3), False), ((8, 0), False), ((12, 0), False), (None, False)],
    ids=["sm90", "sm100", "sm103", "sm80", "sm120", "no-cuda"],
)
def test_the_tiles_follow_the_architecture(monkeypatch, host, capability, hopper, forward):
    """Inkling-2-Mini's layers take Hopper's wider backward tiles on Hopper, with its forward tiles unless
    ``HALO_INKLING2_FLEX_FORWARD_TILES`` is off; SM100, SM103, an architecture with no tiles of its own and a host
    without CUDA keep the narrower backward tiles and FlexAttention's default forward whatever the flag, and so does
    every other layer everywhere; fp32 keeps FlexAttention's defaults everywhere. In a fresh process and on a Hopper
    host whose process already keeps its answer alike."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: capability is not None)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: capability)
    # The architecture posed here replaces the answer a process keeps per device once CUDA has initialized.
    monkeypatch.setattr(hardware, "_hopper_devices", {})
    monkeypatch.setenv(FORWARD_TILES, forward)
    assert kernel._HOPPER_BACKWARD_KERNEL_OPTIONS != kernel._KERNEL_OPTIONS, "premise: two sets of tiles"
    expected = _hopper_tiles(forward) if hopper else kernel._KERNEL_OPTIONS
    for dtype in (torch.bfloat16, torch.float16):
        assert kernel._resolve_kernel_options(dtype, mini=True) is expected
        assert kernel._resolve_kernel_options(dtype, mini=False) is kernel._KERNEL_OPTIONS
    assert kernel._resolve_kernel_options(torch.float32, mini=True) is None
    assert kernel._resolve_kernel_options(torch.float32, mini=False) is None


def test_hoppers_forward_tiles_keep_each_querys_key_blocks():
    """Hopper's options are its backward tiles plus forward-only options (``fwd_``, which FlexAttention's backward
    lowering drops) that leave the forward's key block, ``BLOCK_N``, at the default: each query's online softmax and
    its probability-value products then run over the same key blocks in the same order, the values' premise. Red if
    the forward options touch a backward tile or the key block."""
    backward = kernel._HOPPER_BACKWARD_KERNEL_OPTIONS
    forward = {key: value for key, value in kernel._HOPPER_KERNEL_OPTIONS.items() if key not in backward}
    assert {key: kernel._HOPPER_KERNEL_OPTIONS[key] for key in backward} == backward
    assert forward and all(key.startswith("fwd_") for key in forward), forward
    assert not {"fwd_BLOCK_N", "BLOCK_N"} & set(kernel._HOPPER_KERNEL_OPTIONS), kernel._HOPPER_KERNEL_OPTIONS


@pytest.mark.usefixtures("fresh_dynamo")
@pytest.mark.parametrize("forward", ["1", "0"], ids=["forward tiles", "forward tiles off"])
@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("hopper", [True, False], ids=["sm90", "other"])
def test_the_warmup_compiles_the_tiles_its_gpu_runs(monkeypatch, hopper, family, forward):
    """The warm-up and a training and a scoring step pass every call the layer's tiles on this GPU: Hopper's, with its
    forward tiles as ``HALO_INKLING2_FLEX_FORWARD_TILES`` says, on an Inkling-2-Mini layer on Hopper, the narrower ones
    otherwise. On CUDA a step on other tiles than the warm-up's compiles anew, the GPU test's control; the eager
    backend of a CPU run leaves them unguarded."""
    monkeypatch.setattr(kernel, "is_hopper_process", lambda: hopper)
    monkeypatch.setenv(FORWARD_TILES, forward)
    mini = family == MINI
    expected = _hopper_tiles(forward) if hopper and mini else kernel._KERNEL_OPTIONS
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
    # Mini warms a one-row and a two-row call and runs the batch in one call; Inkling 2 warms and runs one row a call.
    warm_calls, step_calls = (4, 2 * _layer_calls(model)) if mini else (2, 2 * 3 * _layer_calls(model))
    assert warmed == warm_calls and len(options) == warmed + step_calls, options
    assert all(option is expected for option in options), options


@pytest.mark.parametrize("setting", ["1", "0"], ids=["bias layout", "bias layout off"])
@pytest.mark.parametrize("hopper", [True, False], ids=["sm90", "other"])
def test_the_bias_layout_follows_the_architecture_and_the_dtype(monkeypatch, hopper, setting):
    """Inkling-2-Mini's 16-bit calls read the relative logits in the patch's own layout on Hopper unless
    ``HALO_INKLING2_FLEX_BIAS_LAYOUT`` is off; other GPUs and fp32 read the transposed view whatever the flag."""
    monkeypatch.setattr(kernel, "is_hopper_process", lambda: hopper)
    monkeypatch.setenv(BIAS_LAYOUT, setting)
    for dtype in (torch.bfloat16, torch.float16):
        assert kernel._uses_natural_bias_layout(dtype) is (hopper and setting == "1"), dtype
    assert kernel._uses_natural_bias_layout(torch.float32) is False


def _bias_reads(monkeypatch) -> list[tuple[bool, tuple[int, ...]]]:
    """Per score_mod the kernel builds from here on, whether it reads the relative logits in the patch's own layout and
    the shape it reads them in."""
    reads: list[tuple[bool, tuple[int, ...]]] = []
    relative_score_mod = kernel._relative_score_mod

    def recorded(position_bias, *, natural=False):
        reads.append((natural, tuple(position_bias.shape)))
        return relative_score_mod(position_bias, natural=natural)

    monkeypatch.setattr(kernel, "_relative_score_mod", recorded)
    return reads


# Inkling-2-Mini calls over one row and several, split, short of a tile, padded, packed and with frozen inputs, and two
# of Inkling 2's, whose layers keep the transposed read.
_BIAS_LAYOUT_CALLS = (
    _Call(1, 1, dtype=torch.bfloat16),
    _Call(3, 37, dtype=torch.bfloat16),
    _Call(16, 129, dtype=torch.bfloat16),
    _Call(5, 1000, dtype=torch.bfloat16),
    _Call(3, 200, dtype=torch.bfloat16, window=16, padding="left"),
    _Call(1, 301, dtype=torch.bfloat16, window=16, documents=(150, 1, 150)),
    _Call(3, 150, dtype=torch.bfloat16, frozen="b"),
    _Call(2, 130, dtype=torch.float16, frozen="qkv"),
    _Call(3, 150, dtype=torch.bfloat16, family=INKLING2),
    _Call(2, 1, dtype=torch.bfloat16, family=INKLING2),
)


@pytest.mark.usefixtures("fresh_dynamo")
def test_mini_reads_the_relative_logits_in_the_patchs_layout_in_the_same_bits(monkeypatch):
    """On Hopper, every 16-bit Inkling-2-Mini call reads the relative logits ``[rows, q_len, heads, rel_extent]``,
    split along the batch, and with ``HALO_INKLING2_FLEX_BIAS_LAYOUT=0`` through the transposed view; Inkling 2's
    calls read the transposed view either way. Each call's output and input gradients hold the same bits on both, as
    each score reads the same element and each gradient entry sums the same contributions. Red if the patch's layout
    is read at another element."""
    monkeypatch.setattr(kernel, "is_hopper_process", lambda: True)
    monkeypatch.setenv(ONE_CALL, "1")
    monkeypatch.setenv(ROW_SPLIT, "1")
    # Calls of two rows at the shortest padded length, of one past it: whole batches and split ones.
    monkeypatch.setattr(kernel, "_RELATIVE_GRADIENT_BUDGET", 2 * kernel._MIN_ROW_LENGTH * HEADS * EXTENT * 4)
    reads = _bias_reads(monkeypatch)
    differences = {}
    with kernel_on_cpu(backend="eager"):
        for call in _BIAS_LAYOUT_CALLS:
            outcomes = {}
            for setting in ("1", "0"):
                monkeypatch.setenv(BIAS_LAYOUT, setting)
                reads.clear()
                outcomes[setting] = _run_call(call)
                natural = setting == "1" and call.family == MINI
                padded = max(call.length, kernel._MIN_ROW_LENGTH)
                shapes = {shape[1:] for _, shape in reads}
                expected = (padded, HEADS, EXTENT) if natural else (HEADS, padded, EXTENT)
                assert {read for read, _ in reads} == {natural} and shapes == {expected}, (_label(call), reads)
            for name, value in outcomes["0"].items():
                if not _same_bits(outcomes["1"][name], value):
                    differences[f"{_label(call)}: {name}"] = _value_difference(outcomes["1"][name], value)[0]
    assert not differences, differences


@pytest.mark.usefixtures("fresh_dynamo")
@pytest.mark.parametrize("setting", ["1", "0"], ids=["bias layout", "bias layout off"])
def test_the_warmup_reads_the_relative_logits_as_the_steps_do(monkeypatch, setting):
    """On Hopper, the warm-up of a bf16 Inkling-2-Mini model and its training and scoring steps read the relative
    logits in one layout, the patch's own unless ``HALO_INKLING2_FLEX_BIAS_LAYOUT`` is off, so the steps run on the
    warmed graphs."""
    monkeypatch.setattr(kernel, "is_hopper_process", lambda: True)
    monkeypatch.setenv(BIAS_LAYOUT, setting)
    reads = _bias_reads(monkeypatch)
    model = _model(torch.bfloat16, MINI).train()
    model.config._attn_implementation = INKLING2_RELATIVE_FLEX
    with kernel_on_cpu():
        warm_inkling2_relative_flex_kernels(model, dtype=torch.bfloat16, device=torch.device("cpu"))
        warmed = len(reads)
        for train in (True, False):
            with torch.set_grad_enabled(train):
                logits = model(input_ids=_ids(model, 3, 200), use_cache=False).logits
            if train:
                logits.float().square().mean().backward()
    assert warmed and len(reads) > warmed, reads
    assert {natural for natural, _ in reads} == {setting == "1"}, reads


@pytest.mark.parametrize("family", FAMILIES)
def test_the_warmup_skips_a_model_on_another_attention(family):
    model = _model(family=family)
    model.config._attn_implementation = "eager"
    warmed = AssertionError("warmed")
    with mock.patch.multiple(
        kernel, _attention_in_calls=mock.Mock(side_effect=warmed), _attention_by_row=mock.Mock(side_effect=warmed)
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
