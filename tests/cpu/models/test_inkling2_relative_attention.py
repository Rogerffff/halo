"""Halo's relative-attention kernel off CUDA: the torch sources it was derived from still hash as pinned;
Inkling-2-Mini's calls reach it on Hopper for inputs it takes unless ``HALO_INKLING2_ATTENTION_KERNEL`` is off, and
FlexAttention otherwise, Inkling 2's never, and inputs its entry refuses with one warning; its calls take the whole
batch up to the block masks' 32-bit build, the tensors on its binaries' alignment, the wide forward tiles unless
``HALO_INKLING2_ATTENTION_WIDE_KEY_BLOCKS`` is off, and its forward the far-block loop as its switch says; the warm-up
runs it and registers its signature, the tiles and the loop among it, where Mini's calls will run it, says why where
they do not, and launches exactly the binaries a training step of the tiny Mini model launches, its recompute's among
them."""

from __future__ import annotations

import collections
import hashlib
import inspect
import itertools
import logging
import re
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest
import torch
import torch._inductor as inductor
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling
from peft import LoraConfig, get_peft_model
from torch.nn.attention import flex_attention as flex_attention_module

from halo.kernels import inkling2_relative_attention as relative_kernel
from halo.models.attention import inkling2_relative_flex as attention
from halo.models.attention.inkling2_relative_flex import (
    INKLING2_RELATIVE_FLEX,
    inkling2_relative_flex_attention,
    register_inkling2_relative_flex,
)
from halo.models.families.inkling2 import apply_inkling2_patches
from halo.models.gradient_checkpointing import enable_scoped_gradient_checkpointing
from tests.common.inkling2 import excite_messages
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

KERNEL = "HALO_INKLING2_ATTENTION_KERNEL"
ONE_CALL = "HALO_INKLING2_FLEX_BATCH"
SINK = "HALO_INKLING2_SINK_SCALE_KERNEL"
WIDE_KEY_BLOCKS = "HALO_INKLING2_ATTENTION_WIDE_KEY_BLOCKS"
FAR_BLOCKS = "HALO_INKLING2_ATTENTION_FAR_BLOCKS"
# Inkling-2-Mini's query and key-value heads, head width and relative extent, and the sliding window; its sliding and
# global layers share that signature, whose layers' windows are the sliding window and None.
HEADS, KV_HEADS, HEAD_DIM, EXTENT = 24, 8, 128, 1024
WINDOW = 1024
MINI_WINDOWS = frozenset({WINDOW, None})
# The 1-GPU LoRA recipe's targets, on the tiny Mini model's text tower.
LORA_TARGETS = r".*layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|relative_position_bias|o_proj)\.linear"
# The kernels whose binaries the load-time warm-up compiles.
WARMED_KERNELS = (
    "_forward_kernel",
    "_delta_kernel",
    "_backward_kernel",
    "_sink_scale_kernel",
    "_sink_scale_backward_kernel",
)


def _module(cls):
    return cls.__new__(cls)


MINI_MODULE = _module(inkling2_loop_modeling.Inkling2LoopSlidingAttention)
INKLING2_MODULE = _module(inkling2_modeling.Inkling2SlidingAttention)


class _Calls:
    """Fakes for both kernels and the block-mask build, each call's batch rows recorded."""

    def __init__(self):
        self.kernel_rows: list[int] = []
        self.flex_rows: list[int] = []
        self.mask_rows: list[int] = []
        self.forward_configs: list = []

    def relative_attention(self, query, key, value, bias, masks, scale, *, forward_config, far_loop):
        self.kernel_rows.append(query.shape[0])
        self.forward_configs.append(forward_config)
        assert tuple(bias.shape) == (query.shape[0], query.shape[2], query.shape[1], EXTENT), bias.shape
        assert masks.first.shape == masks.valid.shape == (query.shape[0], query.shape[2])
        return torch.zeros_like(query), torch.zeros(query.shape[:3])

    def flex(self, query, key, value, **kwargs):
        self.flex_rows.append(query.shape[0])
        return torch.zeros_like(query), SimpleNamespace(lse=torch.zeros(query.shape[:3]))

    def block_mask(self, first, valid):
        self.mask_rows.append(first.shape[0])
        return SimpleNamespace(rows=first.shape[0])


@pytest.fixture
def calls(monkeypatch):
    fakes = _Calls()
    monkeypatch.setattr(attention, "relative_attention", fakes.relative_attention)
    monkeypatch.setattr(attention, "_compiled_flex", fakes.flex)
    monkeypatch.setattr(attention, "_block_mask", fakes.block_mask)
    monkeypatch.setattr(attention, "_row_block_mask", lambda first, valid: fakes.block_mask(first[None], valid[None]))
    return fakes


def _call(
    module, batch: int = 3, length: int = 300, dtype: torch.dtype = torch.bfloat16, window: int | None = WINDOW
) -> torch.Tensor:
    query = torch.randn(batch, HEADS, length, HEAD_DIM, dtype=dtype)
    key = torch.randn(batch, KV_HEADS, length, HEAD_DIM, dtype=dtype)
    value = torch.randn(batch, KV_HEADS, length, HEAD_DIM, dtype=dtype)
    bias = torch.randn(batch, length, HEADS, EXTENT, dtype=dtype).transpose(1, 2)
    sinks = torch.randn(batch, HEADS, length, 1, dtype=dtype)
    out, _ = inkling2_relative_flex_attention(
        module, query, key, value, None, HEAD_DIM**-0.5, sliding_window=window, position_bias=bias, sinks=sinks
    )
    return out


def _on_hopper(monkeypatch, supported: bool = True) -> None:
    """A Hopper process whose device the kernel takes: the CPU stands in for its CUDA device."""
    monkeypatch.setattr(attention, "is_hopper_process", lambda: True)
    if supported:
        monkeypatch.setattr(attention, "relative_attention_unsupported", lambda *args: None)


def test_the_torch_sources_hash_as_the_copy_was_derived_from():
    root = Path(inductor.__file__).parent
    pinned = relative_kernel.TORCH_SOURCE_SHA256
    hashes = {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in pinned}
    changed = [
        f"{root / name}: pinned {pinned[name]}, found {hashes[name]}"
        for name in pinned
        if hashes[name] != pinned[name]
    ]
    assert not changed, (
        f"torch {torch.__version__}'s Inductor sources changed: review inkling2_relative_attention against them, then "
        f"pin the new hashes; {'; '.join(changed)}"
    )
    assert tuple(int(part) for part in torch.__version__.split(".")[:2]) == relative_kernel.TORCH_RELEASE


def test_every_launch_runs_its_pinned_configuration():
    """The measured tiles, warps and stages; a change here is a numerics change, measured before it lands. Both
    forward tiles divide the block mask's, whose blocks the forward walks a tile at a time."""
    assert relative_kernel.FORWARD_CONFIG == (64, 64, 4, 2)
    assert relative_kernel.WIDE_FORWARD_CONFIG == (128, 128, 8, 2)
    assert relative_kernel.BACKWARD_CONFIG == (32, 128, 128, 32, 8, 3, 8, 4)
    for config in (relative_kernel.FORWARD_CONFIG, relative_kernel.WIDE_FORWARD_CONFIG):
        assert relative_kernel.SPARSE_BLOCK % config.block_m == relative_kernel.SPARSE_BLOCK % config.block_n == 0


@pytest.mark.parametrize("setting", [None, "1", "0"], ids=["unset", "on", "off"])
def test_mini_calls_take_the_kernel_on_hopper_unless_the_flag_is_off(monkeypatch, calls, setting):
    _on_hopper(monkeypatch)
    if setting is None:
        monkeypatch.delenv(KERNEL, raising=False)
    else:
        monkeypatch.setenv(KERNEL, setting)
    out = _call(MINI_MODULE, batch=3)
    assert out.shape == (3, 300, HEADS, HEAD_DIM)
    if setting == "0":
        assert calls.kernel_rows == [] and calls.flex_rows, (calls.kernel_rows, calls.flex_rows)
    else:
        assert calls.kernel_rows == [3] and calls.flex_rows == [], (calls.kernel_rows, calls.flex_rows)


@pytest.mark.parametrize(
    ("hopper", "supported", "dtype"),
    [(False, True, torch.bfloat16), (True, False, torch.bfloat16), (True, True, torch.float32)],
    ids=["another GPU", "a device the kernel refuses", "fp32"],
)
def test_mini_calls_keep_flex_where_the_kernel_does_not_run(monkeypatch, calls, hopper, supported, dtype):
    monkeypatch.delenv(KERNEL, raising=False)
    monkeypatch.setattr(attention, "is_hopper_process", lambda: hopper)
    if not supported:
        # The real check refuses a CPU device.
        assert attention.relative_attention_unsupported(dtype, torch.device("cpu"), HEADS, KV_HEADS, HEAD_DIM, EXTENT)
    _call(MINI_MODULE, dtype=dtype)
    assert calls.kernel_rows == [] and calls.flex_rows, (calls.kernel_rows, calls.flex_rows)


def test_inkling2_layers_never_take_the_kernel(monkeypatch, calls):
    _on_hopper(monkeypatch)
    monkeypatch.delenv(KERNEL, raising=False)
    _call(INKLING2_MODULE, batch=3)
    assert calls.kernel_rows == [] and calls.flex_rows == [1, 1, 1], (calls.kernel_rows, calls.flex_rows)


@pytest.mark.parametrize(("rows_per_mask", "expected"), [(64, [16]), (5, [5, 5, 5, 1])], ids=["one call", "capped"])
def test_the_kernel_takes_the_batch_in_as_few_calls_as_the_mask_build_allows(
    monkeypatch, calls, rows_per_mask, expected
):
    _on_hopper(monkeypatch)
    monkeypatch.delenv(KERNEL, raising=False)
    monkeypatch.setattr(attention, "_rows_per_mask", lambda length: rows_per_mask)
    _call(MINI_MODULE, batch=16, length=1024)
    assert calls.kernel_rows == expected and calls.mask_rows == expected, (calls.kernel_rows, calls.mask_rows)


def test_the_kernel_masks_carry_the_bounds_the_flex_masks_are_built_from(monkeypatch, calls):
    position_ids = torch.cat([torch.arange(500), torch.arange(1000)]).unsqueeze(0)
    padding = torch.ones(3, 1500, dtype=torch.long)
    padding[-1, :200] = 0
    (masks,) = attention._kernel_masks(position_ids, padding, WINDOW, 3, 1500, True)
    first, valid = attention._call_bounds(position_ids, padding, WINDOW, 3, 1500)
    assert torch.equal(masks.first, first) and torch.equal(masks.valid, valid)
    assert masks.block_mask.rows == 3
    assert attention._kernel_masks(position_ids, padding, WINDOW, 3, 1500, True)[0] is masks, (
        "a forward builds them once"
    )


@pytest.mark.parametrize(
    ("setting", "expected"), [(None, [3]), ("1", [3]), ("0", [1, 1, 1])], ids=["unset", "on", "off"]
)
def test_the_batch_flag_runs_the_kernel_over_the_batch_or_per_row(monkeypatch, calls, setting, expected):
    _on_hopper(monkeypatch)
    monkeypatch.delenv(KERNEL, raising=False)
    if setting is None:
        monkeypatch.delenv(ONE_CALL, raising=False)
    else:
        monkeypatch.setenv(ONE_CALL, setting)
    _call(MINI_MODULE, batch=3)
    assert calls.kernel_rows == expected and calls.mask_rows == expected, (calls.kernel_rows, calls.mask_rows)


def test_the_kernel_masks_and_the_flex_masks_of_one_forward_keep_apart(calls):
    """One forward's cache holds both paths' masks under keys of their own, so neither path reads the other's."""
    position_ids = torch.arange(1500).unsqueeze(0)
    flex_masks = attention._block_masks(position_ids, None, WINDOW, 1, 1500)
    kernel_masks = attention._kernel_masks(position_ids, None, WINDOW, 1, 1500, True)
    assert kernel_masks is not flex_masks and all(isinstance(m, relative_kernel.CallMasks) for m in kernel_masks)
    assert attention._block_masks(position_ids, None, WINDOW, 1, 1500) is flex_masks


@pytest.mark.parametrize(("one_call", "count"), [("1", 1), ("0", 2)], ids=["one call", "a call per row"])
@pytest.mark.parametrize(("setting", "wide"), [(None, True), ("1", True), ("0", False)], ids=["unset", "on", "off"])
def test_the_wide_key_blocks_switch_sets_every_kernel_calls_forward_tiles(
    monkeypatch, calls, setting, wide, one_call, count
):
    """Every kernel call of a Mini forward, in one call or a call per row, runs the wide forward tiles unless
    ``HALO_INKLING2_ATTENTION_WIDE_KEY_BLOCKS`` is off, the 64 tiles with it off. Red when the default flips, one
    branch of the calls drops the tiles or the switch is not read."""
    _on_hopper(monkeypatch)
    monkeypatch.delenv(KERNEL, raising=False)
    monkeypatch.setenv(ONE_CALL, one_call)
    if setting is None:
        monkeypatch.delenv(WIDE_KEY_BLOCKS, raising=False)
    else:
        monkeypatch.setenv(WIDE_KEY_BLOCKS, setting)
    _call(MINI_MODULE, batch=2)
    expected = relative_kernel.WIDE_FORWARD_CONFIG if wide else relative_kernel.FORWARD_CONFIG
    assert calls.forward_configs == [expected] * count, calls.forward_configs


@pytest.mark.parametrize("far_loop", [True, False], ids=["far loop", "far loop off"])
def test_a_call_on_tiles_the_warmup_did_not_register_warns(monkeypatch, caplog, far_loop):
    """The forward's tiles select its binary, so they belong to the signature the warm-up registers: after the wide
    tiles' signature is registered, a call on them warns of nothing, and a call on the 64 tiles, another binary, warns
    that it compiles, under either setting of the far-block loop. Red when the signature leaves the tiles out."""
    rows, length = 1, 300
    monkeypatch.setattr(relative_kernel, "relative_attention_unsupported", lambda *args: None)
    monkeypatch.setattr(relative_kernel, "_compiled_variants", set())
    monkeypatch.setattr(relative_kernel._RelativeAttention, "apply", lambda *args: args[:2])
    query = torch.zeros(rows, HEADS, length, HEAD_DIM, dtype=torch.bfloat16)
    key = torch.zeros(rows, KV_HEADS, length, HEAD_DIM, dtype=torch.bfloat16)
    bias = torch.zeros(rows, length, HEADS, EXTENT, dtype=torch.bfloat16)
    mask = flex_attention_module.create_block_mask(
        lambda b, h, q, k: k <= q, B=rows, H=None, Q_LEN=length, KV_LEN=length, device="cpu", _compile=False
    )
    masks = relative_kernel.CallMasks(
        mask, torch.zeros(rows, length, dtype=torch.int32), torch.ones(rows, length, dtype=torch.int32)
    )
    signature = (torch.bfloat16, query.device, HEADS, KV_HEADS, HEAD_DIM, EXTENT, 0.1)
    relative_kernel.register_warmed_variant(
        relative_kernel.variant_key(*signature, relative_kernel.WIDE_FORWARD_CONFIG, far_loop)
    )
    warned = {}
    for name, config in (("wide", relative_kernel.WIDE_FORWARD_CONFIG), ("narrow", relative_kernel.FORWARD_CONFIG)):
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger=relative_kernel.__name__):
            relative_kernel.relative_attention(
                query, key, key, bias, masks, 0.1, forward_config=config, far_loop=far_loop
            )
        warned[name] = [message for message in caplog.messages if "load-time warm-up did not cover" in message]
    assert warned["wide"] == [] and len(warned["narrow"]) == 1, warned


def test_the_mask_build_caps_rows_at_the_32bit_index_range():
    assert attention._rows_per_mask(1024) == torch.iinfo(torch.int32).max // 1024**2
    assert attention._rows_per_mask(32768) == 1
    # A short row is padded to two tiles, whose square bounds it.
    assert attention._rows_per_mask(129) == torch.iinfo(torch.int32).max // 256**2


def _misaligned(rows: int, heads: int, length: int, width: int, dtype=torch.bfloat16) -> torch.Tensor:
    """A ``[rows, heads, length, width]`` view whose head stride is 8 elements past a multiple of 16."""
    base = torch.randn(rows, heads, length * width + 8).to(dtype)
    return base.as_strided((rows, heads, length, width), (heads * (length * width + 8), length * width + 8, width, 1))


def test_the_kernel_copies_what_its_binaries_do_not_assume():
    """Strides and pointers are specialized on 16-multiples; a tensor off them is copied, in the same values, onto
    them, so no second binary compiles and no input FlexAttention takes is refused."""
    aligned = torch.zeros(2, HEADS, 300, HEAD_DIM, dtype=torch.bfloat16)
    assert relative_kernel._kernel_layout(aligned) is aligned
    transposed = aligned.transpose(1, 2).contiguous().transpose(1, 2)
    assert relative_kernel._kernel_layout(transposed) is transposed
    for odd in (_misaligned(2, HEADS, 300, HEAD_DIM), aligned.view(-1)[1:].view(-1)[: aligned.numel() - 8]):
        copied = relative_kernel._kernel_layout(odd)
        assert copied is not odd and torch.equal(copied, odd)
        assert all(stride % 16 == 0 for stride in copied.stride()[:-1]) and copied.data_ptr() % 16 == 0


def test_relative_attention_hands_the_kernels_aligned_tensors(monkeypatch):
    """A call with a query off the binaries' alignment reaches the kernels' launch copied onto it, in its values."""
    rows, length = 2, 300
    monkeypatch.setattr(relative_kernel, "relative_attention_unsupported", lambda *args: None)
    handed = []
    monkeypatch.setattr(relative_kernel._RelativeAttention, "apply", lambda *args: handed.append(args) or args[:2])
    query = _misaligned(rows, HEADS, length, HEAD_DIM)
    key = torch.randn(rows, KV_HEADS, length, HEAD_DIM).to(torch.bfloat16)
    bias = torch.randn(rows, length, HEADS, EXTENT).to(torch.bfloat16)
    first = torch.zeros(rows, length, dtype=torch.int32)
    valid = torch.ones(rows, length, dtype=torch.int32)
    mask = flex_attention_module.create_block_mask(
        lambda b, h, q, k: k <= q, B=rows, H=None, Q_LEN=length, KV_LEN=length, device="cpu", _compile=False
    )
    relative_kernel.relative_attention(query, key, key, bias, relative_kernel.CallMasks(mask, first, valid), 0.1)
    (args,) = handed
    assert torch.equal(args[0], query)
    assert all(stride % 16 == 0 for t in args[:3] for stride in t.stride()[:-1]), [t.stride() for t in args[:3]]


def test_relative_attention_refuses_inputs_of_mixed_dtypes(monkeypatch):
    monkeypatch.setattr(relative_kernel, "relative_attention_unsupported", lambda *args: None)
    query = torch.zeros(1, HEADS, 300, HEAD_DIM, dtype=torch.bfloat16)
    key = torch.zeros(1, KV_HEADS, 300, HEAD_DIM, dtype=torch.bfloat16)
    bias = torch.zeros(1, 300, HEADS, EXTENT, dtype=torch.float32)
    with pytest.raises(ValueError, match="one dtype"):
        relative_kernel.relative_attention(query, key, key, bias, None, 0.1)


# Inputs the kernel's entry refuses and FlexAttention takes, as the base tree's attention ran every Mini call on it.
_REFUSED = {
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


@pytest.mark.parametrize("refused", list(_REFUSED))
def test_mini_calls_the_kernel_refuses_run_on_flex_with_one_warning(monkeypatch, calls, caplog, refused):
    """On Hopper, a Mini call whose inputs the kernel's entry would refuse runs on FlexAttention in the calls and rows
    a run with the kernel off takes, and two such calls of different lengths warn once with the entry's reason and the
    compile no warm-up covered. Red where such a call reaches the kernel, whose entry raises, takes another path of
    FlexAttention, or each call warns. The values of that path on real FlexAttention are the next test's."""
    _on_hopper(monkeypatch)
    monkeypatch.setattr(attention, "_warned_refusals", set())
    batch, reasons, rows = 2, set(), {}
    generator = torch.Generator().manual_seed(3)
    with caplog.at_level(logging.WARNING, logger=attention.__name__):
        for switch in ("1", "0"):
            monkeypatch.setenv(KERNEL, switch)
            calls.flex_rows.clear()
            for length in (300, 280):
                inputs = (
                    torch.randn(batch, HEADS, length, HEAD_DIM, generator=generator, dtype=torch.bfloat16),
                    torch.randn(batch, KV_HEADS, length, HEAD_DIM, generator=generator, dtype=torch.bfloat16),
                    torch.randn(batch, KV_HEADS, length, HEAD_DIM, generator=generator, dtype=torch.bfloat16),
                    torch.randn(batch, length, HEADS, EXTENT, generator=generator, dtype=torch.bfloat16).transpose(
                        1, 2
                    ),
                )
                query, key, value, bias = _REFUSED[refused](*inputs)
                sinks = torch.randn(batch, HEADS, length, 1, dtype=torch.bfloat16)
                inkling2_relative_flex_attention(
                    MINI_MODULE, query, key, value, None, HEAD_DIM**-0.5, sliding_window=WINDOW, position_bias=bias,
                    sinks=sinks,
                )  # fmt: skip
                reasons.add(relative_kernel.relative_attention_refusal(query, key, value, bias.transpose(1, 2)))
            rows[switch] = list(calls.flex_rows)
    assert calls.kernel_rows == [] and rows["1"] == rows["0"] and rows["1"], (calls.kernel_rows, rows)
    (reason,) = reasons
    warned = [message for message in caplog.messages if "runs a call on FlexAttention" in message]
    assert len(warned) == 1 and warned[0].endswith(f": {reason}."), warned
    assert "no load-time warm-up compiled" in warned[0], warned


def test_the_refusal_names_each_input_the_kernel_cannot_take(monkeypatch):
    """Each check of ``relative_attention_refusal`` alone, and the kernel's entry raising its reason with the call's
    shapes: inputs in more than one dtype, key and value of different shapes, relative logits off ``[rows, length,
    heads, rel_extent]`` and relative logits strided in their last dimension. Red when a check is dropped."""
    monkeypatch.setattr(relative_kernel, "relative_attention_unsupported", lambda *args: None)
    query = torch.zeros(2, HEADS, 300, HEAD_DIM, dtype=torch.bfloat16)
    key = torch.zeros(2, KV_HEADS, 300, HEAD_DIM, dtype=torch.bfloat16)
    bias = torch.zeros(2, 300, HEADS, EXTENT, dtype=torch.bfloat16)
    assert relative_kernel.relative_attention_refusal(query, key, key, bias) is None
    cases = {
        "in one dtype": (query, key, key, bias.float()),
        "key and value of one shape": (query, key, torch.cat([key, key], dim=-1), bias),
        "[rows, length, heads, rel_extent]": (query, key, key, bias[:, :-1]),
        "contiguous in their last dimension": (query, key, key, torch.stack([bias, bias], -1).flatten(-2)[..., ::2]),
    }
    for reason, inputs in cases.items():
        assert reason in relative_kernel.relative_attention_refusal(*inputs), reason
        with pytest.raises(ValueError, match=re.escape(reason)):
            relative_kernel.relative_attention(*inputs, None, 0.1)


def test_misshapen_relative_logits_stop_at_the_dispatch(monkeypatch, calls):
    """The dispatch raises its own error on relative logits off ``[batch, heads, q_len, rel_extent]`` before it asks
    the kernel's refusal, whose shape check so serves the kernel's direct callers alone. Red when the dispatch's
    check goes: such a call would reach the refusal, warn and run on FlexAttention."""
    _on_hopper(monkeypatch)
    query = torch.zeros(2, HEADS, 300, HEAD_DIM, dtype=torch.bfloat16)
    key = torch.zeros(2, KV_HEADS, 300, HEAD_DIM, dtype=torch.bfloat16)
    bias = torch.zeros(2, 299, HEADS, EXTENT, dtype=torch.bfloat16).transpose(1, 2)
    with (
        mock.patch.object(attention, "relative_attention_refusal", side_effect=AssertionError("refusal asked")),
        pytest.raises(ValueError, match="compact"),
    ):
        inkling2_relative_flex_attention(
            MINI_MODULE, query, key, key, None, 0.1, sliding_window=WINDOW, position_bias=bias,
            sinks=torch.zeros(2, HEADS, 300, 1, dtype=torch.bfloat16),
        )  # fmt: skip
    assert calls.flex_rows == [] and calls.kernel_rows == []


def test_a_cpu_call_never_asks_whether_the_gpu_is_hopper(monkeypatch):
    """``is_hopper_process`` is asked only for a call the kernel otherwise takes, so a CPU call never reaches the
    driver; on CUDA it decides. Red when the Hopper check comes ahead of the device's."""
    monkeypatch.delenv(KERNEL, raising=False)
    monkeypatch.setattr(attention, "is_hopper_process", mock.Mock(side_effect=AssertionError("asked the GPU")))
    cpu = torch.device("cpu")
    assert "CUDA device" in attention._kernel_inactive_reason(torch.bfloat16, cpu, HEADS, KV_HEADS, HEAD_DIM, EXTENT)
    monkeypatch.setattr(attention, "is_hopper_process", lambda: False)
    cuda = torch.device("cuda")
    assert "not Hopper" in attention._kernel_inactive_reason(torch.bfloat16, cuda, HEADS, KV_HEADS, HEAD_DIM, EXTENT)


@pytest.mark.parametrize("main", [True, False], ids=["rank 0", "another rank"])
def test_the_registration_line_prints_on_rank_0_alone(monkeypatch, caplog, main):
    """The module's logger holds INFO, so the registration's line would print on every rank; it prints on global rank
    0 alone. Red when another rank logs it."""
    monkeypatch.setattr(attention, "is_global_main_process", lambda: main)
    registered = {}
    # Empty registries stand in for transformers', which the process registered into on import.
    for name in ("ALL_ATTENTION_FUNCTIONS", "ALL_MASK_ATTENTION_FUNCTIONS"):
        monkeypatch.setattr(attention, name, type("Registry", (dict,), {"register": dict.__setitem__})())
        registered[name] = getattr(attention, name)
    with caplog.at_level(logging.INFO, logger=attention.__name__):
        attention.register_inkling2_relative_flex()
    assert all(attention.INKLING2_RELATIVE_FLEX in registry for registry in registered.values())
    assert len([m for m in caplog.messages if "Registered attention" in m]) == int(main), caplog.messages


@pytest.mark.parametrize("switch", ["1", "0"], ids=["kernel on", "kernel off"])
def test_a_single_process_warms_the_kernels_calls_alone_and_says_why_the_rest_stay(monkeypatch, caplog, switch):
    """In a single process the warm-up compiles the kernel's calls alone, and rank 0 says once why Mini's other calls
    stay on FlexAttention, here with the kernel switched off, where it compiles nothing. Red when the single process
    warms a FlexAttention call or keeps quiet about why."""
    warmed = []
    monkeypatch.setenv(KERNEL, switch)
    monkeypatch.setattr(attention, "get_global_world_size", lambda: 1)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(attention, "is_hopper_process", lambda: True)
    monkeypatch.setattr(attention, "relative_attention_unsupported", lambda *args: None)
    signature = attention._WarmupCall(HEADS, KV_HEADS, HEAD_DIM, EXTENT, HEAD_DIM**-0.5, True, MINI_WINDOWS)
    monkeypatch.setattr(attention, "_warmup_calls", lambda model: {signature})
    monkeypatch.setattr(
        attention, "warm_inkling2_relative_flex_kernels", lambda model, **kwargs: warmed.append(kwargs)
    )
    # A bf16 layer stands for the attention, whose parameters give the warm-up its dtype.
    monkeypatch.setattr(attention, "_ATTENTION_CLASSES", (torch.nn.Linear,))
    model = torch.nn.Sequential(torch.nn.Linear(2, 2, dtype=torch.bfloat16))
    with caplog.at_level(logging.INFO, logger=attention.__name__):
        attention.warm_single_process_relative_flex(model)
    lines = [message for message in caplog.messages if "run on FlexAttention" in message]
    if switch == "1":
        assert [kwargs["calls"] for kwargs in warmed] == [{signature}] and lines == [], (warmed, lines)
    else:
        assert warmed == [] and len(lines) == 1 and f"{KERNEL}=0" in lines[0], (warmed, lines)


def test_a_variant_the_warmup_missed_warns_without_claiming_peers(monkeypatch, caplog):
    """The warning for a variant the warm-up did not register holds in one process and in several: other processes
    wait for the compile only where a run has them, and a second call of the variant warns no more."""
    monkeypatch.setattr(relative_kernel, "_compiled_variants", set())
    with caplog.at_level(logging.WARNING, logger=relative_kernel.__name__):
        relative_kernel._note_variant(("variant",))
        relative_kernel._note_variant(("variant",))
    (message,) = caplog.messages
    assert "in a run of several processes, the others wait" in message, message
    assert "stalls its peers" not in message, message


@pytest.mark.parametrize(
    ("hopper", "flag", "dtype", "reason"),
    [
        (False, "1", torch.bfloat16, "not Hopper"),
        (True, "0", torch.bfloat16, f"{KERNEL}=0"),
        (True, "1", torch.float32, "bf16 or fp16"),
        (True, "1", torch.bfloat16, None),
    ],
    ids=["another GPU", "the flag off", "fp32", "on the kernel"],
)
@pytest.mark.parametrize("main", [True, False], ids=["rank 0", "another rank"])
def test_the_warmup_says_once_why_mini_stays_on_flex(monkeypatch, caplog, hopper, flag, dtype, reason, main):
    """The warm-up logs one INFO line on global rank 0 naming why Mini's layers stay on FlexAttention, for two
    signatures alike, and none where they take the kernel; another rank logs no status line. Red where the line is
    missing, repeated, wrong or printed by every rank."""
    status = _warmup_status(monkeypatch, caplog, hopper=hopper, flag=flag, dtype=dtype, main=main)
    lines = [line for line in status if "run on FlexAttention" in line]
    if not main:
        assert status == [], status
    elif reason is None:
        assert status and lines == [], status
    else:
        assert len(lines) == 1 and reason in lines[0], lines


@pytest.mark.parametrize(
    ("sink", "says"),
    [(None, "one launch each way"), ("1", "one launch each way"), ("0", f"torch's ops ({SINK}=0)")],
    ids=["unset", "on", "off"],
)
def test_the_warmup_says_how_the_kernels_calls_scale_by_the_sinks(monkeypatch, caplog, sink, says):
    """Rank 0's line for the calls on the kernel names how their output is scaled by the sinks' share, the launches
    by default. Red when the line stays silent on it, names the other way or takes another default."""
    if sink is None:
        monkeypatch.delenv(SINK, raising=False)
    else:
        monkeypatch.setenv(SINK, sink)
    status = _warmup_status(monkeypatch, caplog, hopper=True, flag="1", dtype=torch.bfloat16, main=True)
    (line,) = [line for line in status if "run the relative-attention kernel" in line]
    assert line.endswith(f"by the sinks' share on {says}"), line


@pytest.mark.parametrize(("setting", "wide"), [(None, True), ("1", True), ("0", False)], ids=["unset", "on", "off"])
def test_the_warmup_names_the_forward_tiles_the_calls_run(monkeypatch, caplog, setting, wide):
    """Rank 0's line for the calls on the kernel names the forward tiles they run, the wide ones by default. Red when
    the line names fixed tiles or the switch's other side."""
    if setting is None:
        monkeypatch.delenv(WIDE_KEY_BLOCKS, raising=False)
    else:
        monkeypatch.setenv(WIDE_KEY_BLOCKS, setting)
    status = _warmup_status(monkeypatch, caplog, hopper=True, flag="1", dtype=torch.bfloat16, main=True)
    (line,) = [line for line in status if "run the relative-attention kernel" in line]
    tiles = relative_kernel.WIDE_FORWARD_CONFIG if wide else relative_kernel.FORWARD_CONFIG
    assert f"kernel, on {tiles} and " in line, line


def _warmup_status(monkeypatch, caplog, *, hopper: bool, flag: str, dtype: torch.dtype, main: bool) -> list[str]:
    """The warm-up's log lines over two Mini signatures, every call stubbed."""
    signatures = {
        attention._WarmupCall(HEADS, KV_HEADS, HEAD_DIM, EXTENT, HEAD_DIM**-0.5, True, MINI_WINDOWS),
        attention._WarmupCall(HEADS, KV_HEADS, HEAD_DIM, EXTENT, 0.5, True, MINI_WINDOWS),
    }
    monkeypatch.setenv(KERNEL, flag)
    monkeypatch.setattr(attention, "is_hopper_process", lambda: hopper)
    # The CPU stands in for the CUDA device the kernel needs.
    cuda = torch.device("cuda")
    unsupported = relative_kernel.relative_attention_unsupported
    monkeypatch.setattr(
        attention, "relative_attention_unsupported", lambda dtype, _, *rest: unsupported(dtype, cuda, *rest)
    )
    monkeypatch.setattr(attention, "_warmup_calls", lambda model: signatures)
    monkeypatch.setattr(attention, "_attention_on_kernel", lambda query, *args: query.transpose(1, 2).float() * 0)
    monkeypatch.setattr(attention, "_attention_by_row", lambda query, *args: query.transpose(1, 2) * 0)
    monkeypatch.setattr(attention, "register_warmed_variant", lambda variant: None)
    monkeypatch.setattr(attention, "is_global_main_process", lambda: main)
    with caplog.at_level(logging.INFO, logger=attention.__name__):
        attention.warm_inkling2_relative_flex_kernels(None, dtype=dtype, device=torch.device("cpu"))
    return [record.getMessage() for record in caplog.records if record.name == attention.__name__]


# (rows, heads, padded length, length, the gradient's layout): a long call, a call padded past one tile, one token,
# the warm-up's summed output, and a gradient strided in its last dimension, which the reference takes.
_SINK_CASES = {
    "long": (2, 4, 300, 300, "contiguous"),
    "padded": (2, 4, 129, 37, "contiguous"),
    "one token": (1, 4, 129, 1, "contiguous"),
    "summed": (2, 4, 300, 300, "expanded"),
    "strided gradient": (2, 4, 300, 300, "strided"),
}


def _bits(t: torch.Tensor) -> torch.Tensor:
    """``t``'s bit patterns, under which -0 and +0 differ."""
    return t.view({2: torch.int16, 4: torch.int32}[t.element_size()])


def _sink_gradient(shape, layout: str, dtype: torch.dtype) -> torch.Tensor:
    if layout == "expanded":
        return torch.ones((), dtype=dtype).expand(shape)
    if layout == "strided":
        return torch.randn(shape[::-1], dtype=dtype).permute(3, 2, 1, 0)
    return torch.randn(shape, dtype=dtype)


def _sink_chain(out, lse, sinks, grad, length: int, *, kernel: bool):
    """The scaled output and the gradients of ``out``, ``lse`` and ``sinks``, as the attention scales them; on the
    kernel's side through the Function, the CPU standing in for CUDA."""
    leaves = [t.detach().requires_grad_() for t in (out, lse, sinks)]
    result = attention._sink_scaled(*leaves, length, kernel=kernel)
    return result, torch.autograd.grad(result, leaves, grad)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("case", list(_SINK_CASES))
def test_the_sink_scaling_on_one_launch_is_torchs_bit_for_bit_and_layout_for_layout(monkeypatch, case, dtype):
    """The sink scaling's Function, its two launches stood in for by their torch forms on CPU: the output and the
    gradients of the attention's output, its normalizer and the sinks are torch's chain's in values and strides, and
    the product handed to torch's row sum has the strides ``MulBackward`` gives it, the reduction's order with them. A
    gradient strided in its last dimension takes torch's chain itself. Red when a tensor is laid out otherwise, the
    padding is not zero, the sum reduces another way, or the strided gradient reaches the launch."""
    rows, heads, padded, length, layout = _SINK_CASES[case]
    products = []

    def scale_rows(out, share, result, length):
        result.copy_((out[:, :, :length].float() * share.unsqueeze(-1)).to(out.dtype).transpose(1, 2))

    def scale_rows_backward(grad, out, share, grad_out, product, length):
        products.append(product.stride())
        grad = grad.transpose(1, 2).float()
        grad_out.zero_()[:, :, :length] = (grad * share.unsqueeze(-1)).to(grad_out.dtype)
        product.copy_(grad * out[:, :, :length].float())

    monkeypatch.setattr(relative_kernel, "_scale_rows", scale_rows)
    monkeypatch.setattr(relative_kernel, "_scale_rows_backward", scale_rows_backward)
    monkeypatch.setattr(attention, "sink_scale", relative_kernel._SinkScale.apply)
    generator = torch.Generator().manual_seed(rows * padded + length)
    out = torch.randn(rows, heads, padded, HEAD_DIM // 4, generator=generator).to(dtype)
    lse = torch.randn(rows, heads, padded, generator=generator) * 4
    lse[..., 0] = -torch.inf
    sinks = torch.randn(rows, heads, length, 1, generator=generator).to(dtype)
    grad = _sink_gradient((rows, length, heads, HEAD_DIM // 4), layout, dtype)
    torch_result, torch_grads = _sink_chain(out, lse, sinks, grad, length, kernel=False)
    result, grads = _sink_chain(out, lse, sinks, grad, length, kernel=True)
    pairs = zip(("result", "out", "lse", "sinks"), (result, *grads), (torch_result, *torch_grads), strict=True)
    for name, got, want in pairs:
        assert got.stride() == want.stride(), (name, got.stride(), want.stride())
        assert got.dtype == want.dtype and torch.equal(_bits(got), _bits(want)), name
    torch_product = torch.mul(grad.transpose(1, 2).float(), out[:, :, :length].float()).stride()
    assert products == ([] if layout == "strided" else [torch_product]), (products, torch_product)


def test_the_sink_scaling_switch_is_on_unless_set_off_and_a_cpu_output_takes_torchs_ops(monkeypatch):
    """``HALO_INKLING2_SINK_SCALE_KERNEL`` is on unset and with ``1``, off with ``0``; ``sink_scale`` runs torch's ops
    for an output off CUDA. Red when the default flips or a CPU output reaches the launches."""
    monkeypatch.delenv(SINK, raising=False)
    assert attention.uses_sink_scale_kernel()
    monkeypatch.setenv(SINK, "1")
    assert attention.uses_sink_scale_kernel()
    monkeypatch.setenv(SINK, "0")
    assert not attention.uses_sink_scale_kernel()
    monkeypatch.setattr(relative_kernel._SinkScale, "apply", mock.Mock(side_effect=AssertionError("launched")))
    out, share = torch.randn(1, 2, 129, 16).to(torch.bfloat16), torch.rand(1, 2, 37)
    got = relative_kernel.sink_scale(out, share, 37)
    assert torch.equal(got, relative_kernel.sink_scale_reference(out, share, 37))


def test_only_the_kernels_calls_scale_by_the_sinks_on_the_launches(monkeypatch, calls):
    """The relative-attention kernel's calls scale on ``sink_scale`` with its switch on, on torch's ops with it off,
    and FlexAttention's calls, Mini's with the kernel off and Inkling 2's, on torch's ops, as on the base. Red when a
    FlexAttention path takes it or the switch is not read."""
    _on_hopper(monkeypatch)
    scaled = []
    monkeypatch.setattr(
        attention, "sink_scale", lambda *args: scaled.append("launch") or attention.sink_scale_reference(*args)
    )
    for module, switch, sink in (
        (MINI_MODULE, "1", "1"),
        (MINI_MODULE, "1", "0"),
        (MINI_MODULE, "0", "1"),
        (INKLING2_MODULE, "1", "1"),
    ):
        monkeypatch.setenv(KERNEL, switch)
        monkeypatch.setenv(SINK, sink)
        scaled.clear()
        _call(module, batch=2, length=130)
        takes = module is MINI_MODULE and switch == sink == "1"
        assert scaled == (["launch"] if takes else []), (module, switch, sink, scaled)


def test_the_kernel_refuses_what_it_cannot_run():
    cuda = torch.device("cuda")
    unsupported = relative_kernel.relative_attention_unsupported
    assert unsupported(torch.bfloat16, cuda, HEADS, KV_HEADS, HEAD_DIM, EXTENT) is None
    assert unsupported(torch.float16, cuda, 4, 2, 32, 16) is None
    assert "bf16 or fp16" in unsupported(torch.float32, cuda, HEADS, KV_HEADS, HEAD_DIM, EXTENT)
    for off_alignment in (8, 1000, 1023):
        assert "multiple of 16" in unsupported(torch.bfloat16, cuda, HEADS, KV_HEADS, HEAD_DIM, off_alignment)
    for untested in (8, 64, 96, 256):
        assert "head widths" in unsupported(torch.bfloat16, cuda, HEADS, KV_HEADS, untested, EXTENT)
    assert "do not group" in unsupported(torch.bfloat16, cuda, 5, 2, HEAD_DIM, EXTENT)
    assert "CUDA device" in unsupported(torch.bfloat16, torch.device("cpu"), HEADS, KV_HEADS, HEAD_DIM, EXTENT)


@pytest.mark.parametrize(
    "layer_windows",
    [MINI_WINDOWS, frozenset({WINDOW}), frozenset({None})],
    ids=["sliding and global layers", "sliding layers", "global layers"],
)
@pytest.mark.parametrize("far", [None, "0"], ids=["far loop", "far loop off"])
@pytest.mark.parametrize("wide", [None, "0"], ids=["wide key blocks", "narrow"])
@pytest.mark.parametrize("on_kernel", [True, False], ids=["kernel", "flex"])
def test_the_warmup_runs_the_path_mini_calls_take_and_registers_the_kernel_signature(
    monkeypatch, on_kernel, wide, far, layer_windows
):
    """The warm-up runs each path's calls and registers the kernel's signature, with the forward tiles the switch
    reads: with the far-block loop on, a call under each window of the signature's layers, a global layer's taking the
    far loop's variant and a sliding layer's the one without it; off, a global call and the variant without the loop.
    Red when it registers other tiles or another setting than the calls will note, leaves out the structure a layer of
    the signature takes, or warms one no layer of it takes."""
    for name, setting in ((WIDE_KEY_BLOCKS, wide), (FAR_BLOCKS, far)):
        if setting is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, setting)
    call = attention._WarmupCall(HEADS, KV_HEADS, HEAD_DIM, EXTENT, HEAD_DIM**-0.5, True, layer_windows)
    ran: list[tuple[str, int, bool, int | None]] = []
    registered: list[tuple] = []

    def fake(path):
        def run(query, key, value, attention_mask, scaling, sliding_window, *args, **kwargs):
            ran.append((path, query.shape[0], query.requires_grad, sliding_window))
            return query.transpose(1, 2).float() * 0

        return run

    monkeypatch.delenv(ONE_CALL, raising=False)
    monkeypatch.setattr(attention, "_warmup_calls", lambda model: {call})
    monkeypatch.setattr(attention, "_uses_relative_attention_kernel", lambda *args: on_kernel)
    monkeypatch.setattr(attention, "_attention_on_kernel", fake("kernel"))
    monkeypatch.setattr(attention, "_attention_by_row", fake("flex"))
    monkeypatch.setattr(attention, "register_warmed_variant", registered.append)
    attention.warm_inkling2_relative_flex_kernels(None, dtype=torch.bfloat16, device=torch.device("cpu"))
    # The kernel warms a one-row and a several-row call, FlexAttention the one-row call each of its calls is.
    path, batches = ("kernel", (1, 2)) if on_kernel else ("flex", (1,))
    windows = tuple(layer_windows) if on_kernel and far is None else (None,)
    expected_runs = [(path, batch, grad, window) for window in windows for batch in batches for grad in (True, False)]
    assert sorted(ran, key=str) == sorted(expected_runs, key=str), ran
    cpu, scale, on = torch.device("cpu"), HEAD_DIM**-0.5, far is None
    tiles = relative_kernel.FORWARD_CONFIG if wide == "0" else relative_kernel.WIDE_FORWARD_CONFIG
    expected = [
        relative_kernel.variant_key(
            torch.bfloat16, cpu, HEADS, KV_HEADS, HEAD_DIM, EXTENT, scale, tiles, on and window is None
        )
        for window in windows
    ]
    assert sorted(registered, key=str) == sorted(expected if on_kernel else [], key=str), registered


def _binary(jit, args: tuple, options: dict) -> tuple:
    """The binary a launch selects, as Triton keys it: each tensor's dtype and whether its pointer is 16-byte aligned,
    each specialized integer as 1, a multiple of 16 or neither, each runtime integer by whether it fits 32 bits, then
    the constexprs and launch options."""
    names = list(inspect.signature(jit.fn).parameters)
    runtime = {names[arg] if isinstance(arg, int) else arg for arg in jit.do_not_specialize or ()}
    key = []
    for name, value in zip(names, args, strict=False):
        if isinstance(value, torch.Tensor):
            key.append((name, value.dtype, value.data_ptr() % 16 == 0))
        elif name in runtime:
            key.append((name, "i32" if -(2**31) <= value < 2**31 else "i64"))
        else:
            key.append((name, "1" if value == 1 else "16k" if value % 16 == 0 else "other"))
    return jit.fn.__name__, tuple(key), tuple(sorted(options.items()))


class _Launches:
    """Stand-ins for the warmed kernels: each launch's :func:`_binary` under the phase running, and the launches a
    backward ran (a reentrant checkpoint's recompute among them)."""

    def __init__(self, monkeypatch):
        self.phase = ""
        self.binaries: dict[str, set] = collections.defaultdict(set)
        self.in_backward: collections.Counter = collections.Counter()
        for name in WARMED_KERNELS:
            monkeypatch.setattr(relative_kernel, name, self._stand_in(getattr(relative_kernel, name)))

    def _stand_in(self, jit):
        launches = self

        class StandIn:
            def __getitem__(self, grid):
                def launch(*args, **options):
                    launches.binaries[launches.phase].add(_binary(jit, args, options))
                    if torch._C._current_graph_task_id() != -1:
                        launches.in_backward[jit.fn.__name__] += 1

                return launch

        return StandIn()


def _step_rows(vocab: int, rows: int, length: int) -> dict:
    """A training step's rows, the last with a padded tail: one row packs two documents, as the recipe packs them;
    several rows hold one document each."""
    input_ids = torch.randint(3, vocab, (rows, length), generator=torch.Generator().manual_seed(rows * length))
    attention_mask = torch.ones(rows, length, dtype=torch.long)
    attention_mask[-1, -7:] = 0
    batch = {"input_ids": input_ids, "attention_mask": attention_mask, "use_cache": False}
    if rows == 1:
        first_document = length // 3
        batch["position_ids"] = torch.cat([torch.arange(first_document), torch.arange(length - first_document)])[None]
    return batch


@pytest.mark.parametrize(
    "overrides, forwards_on, forwards_off",
    [({}, 2, 1), ({"rel_extent": 32}, 2, 2)],
    ids=["one signature as Mini's", "a window short of the extent"],
)
@pytest.mark.parametrize("far", [None, "0"], ids=["far loop", "far loop off"])
@pytest.mark.parametrize("wide", [None, "0"], ids=["wide key blocks", "narrow"])
def test_the_warmup_takes_the_binaries_a_mini_step_takes_and_no_other(
    monkeypatch, wide, far, overrides, forwards_on, forwards_off
):
    """Over two LoRA steps of the tiny Inkling-2-Mini model as the 1-GPU recipe runs it (bf16, reentrant
    checkpointing, padded tails), one on a packed row of 200 tokens and one on two rows of 256, a length off the
    multiples of 16 and one on them (the warm-up's rows are odd), the relative-attention and sink-scaling kernels
    launch exactly the binaries the load-time warm-up launched, as Triton keys them, the forward's far-block offset
    among their constexprs, on either side of the wide-key-blocks switch and with the far-block loop on and off: the
    recompute's forward, inside the backward, takes the first pass's binary, and every forward runs the tiles the
    switch reads. Mini's sliding and global layers share one signature (its window is its relative extent), whose two
    forward binaries the loop's switch splits; with a window short of the global extent the sliding layers take a
    signature of their own, which the loop never runs. Red when the warm-up leaves out a binary a step takes, launches
    one no step takes, or a forward runs other tiles."""
    _on_hopper(monkeypatch)
    monkeypatch.setattr(relative_kernel, "relative_attention_unsupported", lambda *args: None)
    # The CPU stands in for CUDA, which takes the launches.
    monkeypatch.setattr(attention, "sink_scale", relative_kernel._SinkScale.apply)
    for name in (KERNEL, ONE_CALL, SINK, WIDE_KEY_BLOCKS, FAR_BLOCKS):
        monkeypatch.delenv(name, raising=False)
    for name, setting in ((WIDE_KEY_BLOCKS, wide), (FAR_BLOCKS, far)):
        if setting is not None:
            monkeypatch.setenv(name, setting)
    launches = _Launches(monkeypatch)
    apply_inkling2_patches()
    register_inkling2_relative_flex()
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_FAMILIES["inkling2_loop_text"], overrides=overrides).to(torch.bfloat16)
    excite_messages(model)
    model.config._attn_implementation = INKLING2_RELATIVE_FLEX
    launches.phase = "warm-up"
    attention.warm_inkling2_relative_flex_kernels(model, dtype=torch.bfloat16, device=torch.device("cpu"))
    model = get_peft_model(model, LoraConfig(r=4, lora_alpha=8, lora_dropout=0.0, target_modules=LORA_TARGETS))
    enable_scoped_gradient_checkpointing(model, gradient_checkpointing_kwargs={"use_reentrant": True})
    model.train()
    launches.phase = "step"
    for rows, length in ((1, 200), (2, 256)):
        model(**_step_rows(model.config.vocab_size, rows, length)).logits.float().square().mean().backward()
    assert launches.in_backward["_forward_kernel"], "no forward ran in the backward: the steps recomputed nothing"
    step, warmed = launches.binaries["step"], launches.binaries["warm-up"]
    assert {binary[0] for binary in step} == set(WARMED_KERNELS), sorted({binary[0] for binary in step})
    tiles = relative_kernel.FORWARD_CONFIG if wide == "0" else relative_kernel.WIDE_FORWARD_CONFIG
    launch = {"BLOCK_M": tiles.block_m, "BLOCK_N": tiles.block_n, "num_warps": tiles.warps, "num_stages": tiles.stages}
    forwards = [dict(binary[2]) for binary in step if binary[0] == "_forward_kernel"]
    assert all(options.items() >= launch.items() for options in forwards), (launch, forwards)
    # The tiny model's global layers take the far-block loop's binary while it is on, its sliding layers the one
    # without it.
    mini = [module for module in model.modules() if isinstance(module, attention._MINI_ATTENTION_CLASSES)]
    offsets = {
        relative_kernel._far_block_offset(module.rel_extent) if far is None and module.sliding_window is None else 0
        for module in mini
    }
    assert len(offsets) == (2 if far is None else 1), f"premise: the tiny model's layers take offsets {offsets}"
    assert {options["FAR_OFFSET"] for options in forwards} == offsets, (forwards, offsets)
    assert len(forwards) == (forwards_on if far is None else forwards_off), forwards
    assert step == warmed, (
        f"binaries the step took and the warm-up did not: {sorted(step - warmed)}; binaries the warm-up took and the "
        f"step did not: {sorted(warmed - step)}"
    )


def test_the_kernel_flag_is_read_through_env_flag(monkeypatch):
    monkeypatch.setattr(attention, "is_hopper_process", lambda: True)
    cuda = torch.device("cuda")
    monkeypatch.setenv(KERNEL, "off")
    assert not attention._uses_relative_attention_kernel(torch.bfloat16, cuda, HEADS, KV_HEADS, HEAD_DIM, EXTENT)
    monkeypatch.setenv(KERNEL, "on")
    assert attention._uses_relative_attention_kernel(torch.bfloat16, cuda, HEADS, KV_HEADS, HEAD_DIM, EXTENT)
    assert not attention._uses_relative_attention_kernel(torch.bfloat16, cuda, HEADS, KV_HEADS, HEAD_DIM, 1000)
    with mock.patch.object(attention, "is_hopper_process", lambda: False):
        assert not attention._uses_relative_attention_kernel(torch.bfloat16, cuda, HEADS, KV_HEADS, HEAD_DIM, EXTENT)


@pytest.mark.parametrize("extent", [1, 16, 127, 128, 129, 1023, 1024, 1025, 2048])
def test_the_far_block_offset_is_the_nearest_block_wholly_past_the_extent(extent):
    """``_far_block_offset`` is the fewest mask blocks a key block lies before a query block when every score between
    them is at or past the extent, against the two blocks' nearest tokens. Red when it is a block short, where a score
    under the extent would lose its logit, or a block long, where a wholly far block would read logits."""
    block = relative_kernel.SPARSE_BLOCK
    offset = relative_kernel._far_block_offset(extent)

    def nearest(apart: int) -> int:
        queries, keys = torch.arange(apart * block, (apart + 1) * block), torch.arange(block)
        return int((queries[:, None] - keys[None, :]).min())

    assert nearest(offset) >= extent, (offset, nearest(offset))
    assert nearest(offset - 1) < extent, (offset, nearest(offset - 1))


def test_the_kernel_masks_list_each_query_blocks_key_blocks_ascending():
    """The forward's far blocks lead each list because ``create_block_mask`` lists a query block's key blocks in
    ascending order: over packed documents, left padding and a window, both of the forward's lists ascend within their
    counts, and the global rows hold far blocks. Red when torch lists them otherwise."""
    rows, length = 2, 3000
    position_ids = torch.cat([torch.arange(1300), torch.arange(length - 1300)]).unsqueeze(0)
    padding = torch.ones(rows, length, dtype=torch.long)
    padding[-1, :1000] = 0
    offset = relative_kernel._far_block_offset(EXTENT)
    far = 0
    for window in (None, WINDOW):
        first, valid = attention._call_bounds(position_ids, padding, window, rows, length)
        mask = attention._block_mask(first, valid)
        for counts, lists in ((mask.kv_num_blocks, mask.kv_indices), (mask.full_kv_num_blocks, mask.full_kv_indices)):
            for row, block in itertools.product(range(rows), range(counts.shape[-1])):
                listed = lists[row, 0, block, : counts[row, 0, block]]
                assert bool((listed[1:] > listed[:-1]).all()), (window, row, block, listed)
                if window is None and lists is mask.full_kv_indices:
                    far += int((listed <= block - offset).sum())
    assert far, "premise: the global rows hold no far block"


@pytest.mark.parametrize("wide", [None, "0"], ids=["wide key blocks", "narrow"])
@pytest.mark.parametrize("window", [None, WINDOW], ids=["global", "sliding"])
@pytest.mark.parametrize(("setting", "on"), [(None, True), ("1", True), ("0", False)], ids=["unset", "on", "off"])
def test_the_far_block_switch_reaches_a_global_layers_forward_launch_alone(monkeypatch, setting, on, window, wide):
    """``HALO_INKLING2_ATTENTION_FAR_BLOCKS`` is on unset and with ``1``, off with ``0``, read per call. A global
    layer's Mini call on the kernel launches its forward with the far-block offset of Mini's extent on and 0 off; a
    sliding layer's, whose window is no wider than the extent, with 0 either way, the binary without the loop. Each
    notes its setting in its variant, beside the forward tiles, on either side of the wide-key-blocks switch. Red when
    the default flips, the switch stops short of the launch, or a sliding layer leaves the binary without the loop."""
    _on_hopper(monkeypatch)
    monkeypatch.setattr(relative_kernel, "relative_attention_unsupported", lambda *args: None)
    monkeypatch.setattr(relative_kernel, "_compiled_variants", set())
    for name, value in ((FAR_BLOCKS, setting), (WIDE_KEY_BLOCKS, wide)):
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)
    launches = _Launches(monkeypatch)
    launches.phase = "call"
    _call(MINI_MODULE, batch=2, length=300, window=window)
    far = on and window is None
    assert attention.uses_far_block_loop(window, EXTENT) is far
    offsets = {name: dict(options).get("FAR_OFFSET") for name, _, options in launches.binaries["call"]}
    assert offsets == {"_forward_kernel": relative_kernel._far_block_offset(EXTENT) if far else 0}, offsets
    tiles = relative_kernel.FORWARD_CONFIG if wide == "0" else relative_kernel.WIDE_FORWARD_CONFIG
    expected = relative_kernel.variant_key(
        torch.bfloat16, torch.device("cpu"), HEADS, KV_HEADS, HEAD_DIM, EXTENT, HEAD_DIM**-0.5, tiles, far
    )
    assert relative_kernel.compiled_variants() == {expected}, relative_kernel.compiled_variants()


@pytest.mark.parametrize(("window", "far"), [(None, True), (EXTENT - 1, False), (EXTENT, False), (EXTENT + 1, True)])
def test_a_layer_takes_the_far_block_loop_where_it_reaches_a_key_past_its_extent(monkeypatch, window, far):
    """With the switch on, a layer's calls take the far-block loop where the layer can reach a key at or past its
    extent: a global layer, or a window wider than the extent (a window of ``w`` reaches distance ``w - 1``). Red when
    the structure's test is a window short or long."""
    monkeypatch.delenv(FAR_BLOCKS, raising=False)
    assert attention.uses_far_block_loop(window, EXTENT) is far


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
