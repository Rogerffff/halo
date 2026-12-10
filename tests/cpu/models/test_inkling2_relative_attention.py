"""Halo's relative-attention kernel off CUDA: the torch sources it was derived from still hash as pinned;
Inkling-2-Mini's calls reach it on Hopper for inputs it takes unless ``HALO_INKLING2_ATTENTION_KERNEL`` is off, and
FlexAttention otherwise, Inkling 2's never; its calls take the whole batch up to the block masks' 32-bit build, the
tensors on its binaries' alignment; the warm-up runs it and registers its signature where Mini's calls will run it."""

from __future__ import annotations

import hashlib
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest
import torch
import torch._inductor as inductor
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling
from torch.nn.attention import flex_attention as flex_attention_module

from halo.kernels import inkling2_relative_attention as relative_kernel
from halo.models.attention import inkling2_relative_flex as attention
from halo.models.attention.inkling2_relative_flex import inkling2_relative_flex_attention

KERNEL = "HALO_INKLING2_ATTENTION_KERNEL"
ONE_CALL = "HALO_INKLING2_FLEX_BATCH"
# Inkling-2-Mini's query and key-value heads, head width and relative extent, and the sliding window.
HEADS, KV_HEADS, HEAD_DIM, EXTENT = 24, 8, 128, 1024
WINDOW = 1024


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

    def relative_attention(self, query, key, value, bias, masks, scale):
        self.kernel_rows.append(query.shape[0])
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


def _call(module, batch: int = 3, length: int = 300, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    query = torch.randn(batch, HEADS, length, HEAD_DIM, dtype=dtype)
    key = torch.randn(batch, KV_HEADS, length, HEAD_DIM, dtype=dtype)
    value = torch.randn(batch, KV_HEADS, length, HEAD_DIM, dtype=dtype)
    bias = torch.randn(batch, length, HEADS, EXTENT, dtype=dtype).transpose(1, 2)
    sinks = torch.randn(batch, HEADS, length, 1, dtype=dtype)
    out, _ = inkling2_relative_flex_attention(
        module, query, key, value, None, HEAD_DIM**-0.5, sliding_window=WINDOW, position_bias=bias, sinks=sinks
    )
    return out


def _on_hopper(monkeypatch, supported: bool = True) -> None:
    """A Hopper process whose device the kernel takes: the CPU stands in for its CUDA device."""
    monkeypatch.setattr(attention, "is_hopper_gpu", lambda: True)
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
    """The measured tiles, warps and stages; a change here is a numerics change, measured before it lands."""
    assert relative_kernel.FORWARD_CONFIG == (64, 64, 4, 2)
    assert relative_kernel.BACKWARD_CONFIG == (32, 128, 128, 32, 8, 3, 8, 4)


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
    monkeypatch.setattr(attention, "is_hopper_gpu", lambda: hopper)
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
    """One forward's cache holds both paths' masks: a one-row FlexAttention call's key would otherwise meet the
    kernel's (``True == 1``), and one path would read the other's masks."""
    position_ids = torch.arange(1500).unsqueeze(0)
    flex_masks = attention._block_masks(position_ids, None, WINDOW, 1, 1500, 1)
    kernel_masks = attention._kernel_masks(position_ids, None, WINDOW, 1, 1500, True)
    assert kernel_masks is not flex_masks and all(isinstance(m, relative_kernel.CallMasks) for m in kernel_masks)
    assert attention._block_masks(position_ids, None, WINDOW, 1, 1500, 1) is flex_masks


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


@pytest.mark.parametrize("on_kernel", [True, False], ids=["kernel", "flex"])
def test_the_warmup_runs_the_path_mini_calls_take_and_registers_the_kernel_signature(monkeypatch, on_kernel):
    call = attention._WarmupCall(HEADS, KV_HEADS, HEAD_DIM, EXTENT, HEAD_DIM**-0.5, True)
    ran: list[tuple[str, int, bool]] = []
    registered: list[tuple] = []

    def fake(path):
        def run(query, *args, **kwargs):
            ran.append((path, query.shape[0], query.requires_grad))
            return query.transpose(1, 2).float() * 0

        return run

    monkeypatch.delenv(ONE_CALL, raising=False)
    monkeypatch.setattr(attention, "_warmup_calls", lambda model: {call})
    monkeypatch.setattr(attention, "_uses_relative_attention_kernel", lambda *args: on_kernel)
    monkeypatch.setattr(attention, "_attention_on_kernel", fake("kernel"))
    monkeypatch.setattr(attention, "_attention_in_calls", fake("flex"))
    monkeypatch.setattr(attention, "register_warmed_variant", registered.append)
    attention.warm_inkling2_relative_flex_kernels(None, dtype=torch.bfloat16, device=torch.device("cpu"))
    path = "kernel" if on_kernel else "flex"
    assert sorted(ran) == sorted((path, batch, grad) for batch in (1, 2) for grad in (True, False)), ran
    expected = [
        relative_kernel.variant_key(
            torch.bfloat16, torch.device("cpu"), HEADS, KV_HEADS, HEAD_DIM, EXTENT, HEAD_DIM**-0.5
        )
    ]
    assert registered == (expected if on_kernel else []), registered


def test_the_kernel_flag_is_read_through_env_flag(monkeypatch):
    monkeypatch.setattr(attention, "is_hopper_gpu", lambda: True)
    cuda = torch.device("cuda")
    monkeypatch.setenv(KERNEL, "off")
    assert not attention._uses_relative_attention_kernel(torch.bfloat16, cuda, HEADS, KV_HEADS, HEAD_DIM, EXTENT)
    monkeypatch.setenv(KERNEL, "on")
    assert attention._uses_relative_attention_kernel(torch.bfloat16, cuda, HEADS, KV_HEADS, HEAD_DIM, EXTENT)
    assert not attention._uses_relative_attention_kernel(torch.bfloat16, cuda, HEADS, KV_HEADS, HEAD_DIM, 1000)
    with mock.patch.object(attention, "is_hopper_gpu", lambda: False):
        assert not attention._uses_relative_attention_kernel(torch.bfloat16, cuda, HEADS, KV_HEADS, HEAD_DIM, EXTENT)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
