#!/usr/bin/env python
"""Inkling 2 on ``inkling2_relative_flex``: the tiny model's logits and parameter gradients match the eager path on a
batch whose rows outrun the sliding window and the relative extent and one of which is left-padded, at 48 and at 300
tokens; a packed row of three documents scores each document as that document alone, in its logits and its gradients;
the tiny Inkling-2-Mini, whose looped layers run three times, does both at 48 tokens;
one Inkling-2-Small attention call at 8,192 tokens runs forward and backward faster and in less memory than eager;
at 2,048 tokens its bf16 gradients are no further from the fp64 eager attention's than the bf16 eager attention's; and
split rows give sliced rows' output and gradients in equal values, without their per-row backward, faster."""

import contextlib
import os
import statistics
import time
from collections import Counter
from typing import NamedTuple
from unittest import mock

import torch
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
from torch._dynamo.utils import counters as dynamo_counters

from halo.models.attention.inkling2_relative_flex import (
    INKLING2_RELATIVE_FLEX,
    inkling2_relative_flex_attention,
    register_inkling2_relative_flex,
)
from halo.models.families.inkling2 import apply_inkling2_patches
from tests.common.harness import gpu_test_main, record_check
from tests.common.inkling2 import excite_messages
from tests.common.rank_log import log
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

DEV = "cuda"
# Past the tiny config's 16-token window and relative extent.
LENGTH = 48
# Past FlexAttention's 128-token tile, where a row's block mask has partial, full and empty blocks.
SEVERAL_TILES = 300
DOCUMENTS = (20, 33, 11)
TOLERANCE = 2e-4
ROW_SPLIT = "HALO_INKLING2_FLEX_ROW_SPLIT"
# Query and KV heads, head width and relative extent of Inkling-2-Mini's and Inkling-2-Small's attention.
MINI = (24, 8, 128, 1024)
SMALL = (48, 8, 128, 1024)
WINDOW = 1024
# Split rows step a 16-row call under this share of sliced rows' time. The sliced rows' backward is about half of it.
SPLIT_TIME_RATIO = 0.85
# Split rows peak no higher than sliced rows', up to the allocator's rounding.
SPLIT_PEAK_SLACK = 1.02


def _model(family: str = "inkling2_text"):
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_FAMILIES[family])
    excite_messages(model)
    return model.to(DEV)


def _use(model, attn_implementation: str) -> None:
    model.config._attn_implementation = attn_implementation


def _forward_backward(model, input_ids, **kwargs):
    model.zero_grad(set_to_none=True)
    logits = model(input_ids=input_ids, use_cache=False, **kwargs).logits
    mask = kwargs.get("attention_mask")
    weights = torch.ones_like(logits[..., 0]) if mask is None else mask.to(logits.dtype)
    (logits.float().square().mean(-1) * weights).sum().backward()
    grads = {name: p.grad.detach().clone() for name, p in model.named_parameters() if p.grad is not None}
    return logits.detach(), grads


def _max_gap(a: dict, b: dict) -> tuple[str, float]:
    assert a.keys() == b.keys(), sorted(a.keys() ^ b.keys())
    gaps = {name: ((a[name] - b[name]).abs().max() / b[name].abs().max().clamp(min=1e-6)).item() for name in a}
    worst = max(gaps, key=gaps.get)
    return worst, gaps[worst]


def check_matches_eager(length: int = LENGTH, family: str = "inkling2_text") -> None:
    model = _model(family)
    generator = torch.Generator(device=DEV).manual_seed(1)
    input_ids = torch.randint(3, model.config.vocab_size, (2, length), device=DEV, generator=generator)
    attention_mask = torch.ones_like(input_ids)
    attention_mask[1, :7] = 0
    _use(model, "eager")
    eager_logits, eager_grads = _forward_backward(model, input_ids, attention_mask=attention_mask)
    _use(model, INKLING2_RELATIVE_FLEX)
    flex_logits, flex_grads = _forward_backward(model, input_ids, attention_mask=attention_mask)
    real = attention_mask.bool()
    gap = ((flex_logits - eager_logits)[real].abs().max() / eager_logits[real].abs().max()).item()
    name, grad_gap = _max_gap(flex_grads, eager_grads)
    log(f"  logits gap {gap:.2e}, worst gradient gap {grad_gap:.2e} ({name})")
    assert gap < TOLERANCE, f"logits differ from eager by {gap:.2e}"
    assert grad_gap < TOLERANCE, f"{name} gradient differs from eager by {grad_gap:.2e}"


def check_packed_documents_stay_apart(family: str = "inkling2_text") -> None:
    model = _model(family)
    _use(model, INKLING2_RELATIVE_FLEX)
    generator = torch.Generator(device=DEV).manual_seed(2)
    documents = [torch.randint(3, model.config.vocab_size, (1, n), device=DEV, generator=generator) for n in DOCUMENTS]
    position_ids = torch.cat([torch.arange(n, device=DEV) for n in DOCUMENTS]).unsqueeze(0)
    packed_logits, packed_grads = _forward_backward(model, torch.cat(documents, dim=1), position_ids=position_ids)

    alone_logits, alone_grads = [], {}
    for document in documents:
        logits, grads = _forward_backward(model, document)
        alone_logits.append(logits)
        for name, grad in grads.items():
            alone_grads[name] = alone_grads.get(name, 0) + grad
    alone = torch.cat(alone_logits, dim=1)
    gap = ((packed_logits - alone).abs().max() / alone.abs().max()).item()
    name, grad_gap = _max_gap(packed_grads, alone_grads)
    log(f"  packed vs alone: logits gap {gap:.2e}, worst gradient gap {grad_gap:.2e} ({name})")
    assert gap < TOLERANCE, f"a packed document's logits differ from the document alone by {gap:.2e}"
    assert grad_gap < TOLERANCE, (
        f"{name} gradient of the packed row differs from the documents alone by {grad_gap:.2e}"
    )


class _Layer(torch.nn.Module):
    num_key_value_groups = 6
    training = True


def _eager_attention(query, key, value, relative, sinks) -> torch.Tensor:
    """The eager path of one full-attention call: the dense relative bias gathered per distance, under a causal
    mask. Returns ``[B, Q, H, D]``."""
    length, extent = query.shape[2], relative.shape[-1]
    positions = torch.arange(length, device=query.device)
    distance = positions[:, None] - positions[None, :]
    index = distance.clamp(0, extent - 1)[None, None].expand(1, query.shape[1], -1, -1)
    bias = relative.gather(-1, index).masked_fill((distance < 0) | (distance >= extent), 0.0)
    causal = torch.full((length, length), float("-inf"), device=query.device, dtype=query.dtype).triu(1)[None, None]
    out, _ = inkling2_modeling.eager_attention_forward(
        _Layer(), query, key, value, causal, scaling=query.shape[-1] ** -0.5, position_bias=bias, sinks=sinks
    )
    return out


def _flex_attention(query, key, value, relative, sinks) -> torch.Tensor:
    out, _ = inkling2_relative_flex_attention(
        _Layer(), query, key, value, None, scaling=query.shape[-1] ** -0.5, position_bias=relative, sinks=sinks
    )
    return out


def _time_and_peak(fn) -> tuple[float, float]:
    fn()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    start = time.perf_counter()
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - start) / 3 * 1e3, (torch.cuda.max_memory_allocated() - base) / 2**30


def check_speed_and_memory() -> None:
    """One full-attention call at Inkling-2-Small's shape: 48 query and 8 KV heads of 128, relative extent 1024, a
    sink per query; bf16, forward and backward."""
    heads, kv_heads, head_dim, extent, length = 48, 8, 128, 1024, 8192
    generator = torch.Generator(device=DEV).manual_seed(3)

    def tensor(*shape):
        return torch.randn(*shape, device=DEV, dtype=torch.bfloat16, generator=generator).requires_grad_()

    q, k, v = (
        tensor(1, heads, length, head_dim),
        tensor(1, kv_heads, length, head_dim),
        tensor(1, kv_heads, length, head_dim),
    )
    rel = tensor(1, heads, length, extent)
    sinks = tensor(1, heads, length, 1)
    positions = torch.arange(length, device=DEV)
    causal = torch.full((length, length), float("-inf"), device=DEV, dtype=torch.bfloat16).triu(1)[None, None]
    layer = _Layer()

    def eager():
        distance = positions[:, None] - positions[None, :]
        index = distance.clamp(0, extent - 1)[None, None].expand(1, heads, -1, -1)
        bias = rel.gather(-1, index).masked_fill((distance < 0) | (distance >= extent), 0.0)
        out, _ = inkling2_modeling.eager_attention_forward(
            layer, q, k, v, causal, scaling=head_dim**-0.5, position_bias=bias, sinks=sinks
        )
        out.float().square().mean().backward()

    def flex():
        out, _ = inkling2_relative_flex_attention(
            layer, q, k, v, None, scaling=head_dim**-0.5, position_bias=rel, sinks=sinks
        )
        out.float().square().mean().backward()

    times = {}
    for name, fn in (("eager", eager), ("flex", flex)):
        times[name] = _time_and_peak(fn)
        q.grad = k.grad = v.grad = rel.grad = sinks.grad = None
    log(
        f"  8,192 tokens fwd+bwd: eager {times['eager'][0]:.1f} ms / {times['eager'][1]:.1f} GiB peak, "
        f"flex {times['flex'][0]:.1f} ms / {times['flex'][1]:.1f} GiB peak"
    )
    assert times["flex"][0] < times["eager"][0], "flex is slower than eager"
    assert times["flex"][1] < times["eager"][1], "flex peaks above eager"


def check_bf16_against_fp64() -> None:
    """One full-attention call at Inkling-2-Small's head shape (48 query and 8 KV heads of 128, relative extent 1024),
    2,048 tokens. The bf16 kernel call takes ``_KERNEL_OPTIONS``, which the fp32 tiny model does not reach."""
    heads, kv_heads, head_dim, extent, length = 48, 8, 128, 1024, 2048
    generator = torch.Generator(device=DEV).manual_seed(4)
    shapes = {
        "query": (1, heads, length, head_dim),
        "key": (1, kv_heads, length, head_dim),
        "value": (1, kv_heads, length, head_dim),
        "relative": (1, heads, length, extent),
        "sinks": (1, heads, length, 1),
    }
    reference_inputs = {
        name: torch.randn(*shape, device=DEV, dtype=torch.float64, generator=generator)
        for name, shape in shapes.items()
    }

    def output_and_gradients(attention, dtype: torch.dtype) -> dict[str, torch.Tensor]:
        inputs = {name: tensor.to(dtype).detach().requires_grad_() for name, tensor in reference_inputs.items()}
        out = attention(**inputs)
        out.double().square().mean().backward()
        return {"output": out.detach().double(), **{name: tensor.grad.double() for name, tensor in inputs.items()}}

    reference = output_and_gradients(_eager_attention, torch.float64)
    errors = {}
    for label, attention in (("eager", _eager_attention), ("flex", _flex_attention)):
        got = output_and_gradients(attention, torch.bfloat16)
        errors[label] = {
            name: ((got[name] - reference[name]).norm() / reference[name].norm()).item() for name in reference
        }
        del got
    for name in reference:
        log(f"  bf16 vs fp64, {name}: eager {errors['eager'][name]:.2e}, flex {errors['flex'][name]:.2e}")
    assert all(torch.isfinite(tensor).all() for tensor in reference.values()), "premise: a finite reference"
    gradients = [name for name in reference if name != "output"]
    flex_error, eager_error = (sum(errors[label][name] for name in gradients) for label in ("flex", "eager"))
    assert flex_error <= eager_error, (
        f"flex gradients are further from fp64 than eager's: summed relative error {flex_error:.2e} against "
        f"{eager_error:.2e}"
    )


@contextlib.contextmanager
def row_split(value: str):
    previous = os.environ.get(ROW_SPLIT)
    os.environ[ROW_SPLIT] = value
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop(ROW_SPLIT)
        else:
            os.environ[ROW_SPLIT] = previous


class _SplitCase(NamedTuple):
    """One attention call: ``padding`` is ``left``, ``right`` or ``row`` (a whole row of padding), ``documents`` packs
    one row."""

    heads: tuple[int, int, int, int]
    batch: int
    length: int
    window: int | None = WINDOW
    dtype: torch.dtype = torch.bfloat16
    padding: str | None = None
    documents: tuple[int, ...] | None = None
    zeros: bool = False

    def label(self) -> str:
        extras = [f"{name}={value}" for name, value in self._asdict().items() if name not in ("batch", "length")]
        return " ".join([f"{self.batch}x{self.length}", *extras])


# Lengths short of a tile, of the window and of the relative extent, on and off their edges, and past them; batches
# from one row to sixteen.
_SPLIT_CASES = (
    *(
        _SplitCase(MINI, batch, length, window)
        for batch, length, window in (
            (1, 1, None),
            (2, 2, WINDOW),
            (3, 3, None),
            (5, 7, WINDOW),
            (7, 31, None),
            (16, 37, WINDOW),
            (1, 127, None),
            (2, 128, WINDOW),
            (3, 129, None),
            (5, 1000, WINDOW),
            (7, 1024, None),
            (16, 1025, WINDOW),
            (16, 1024, WINDOW),
            (1, 8192, WINDOW),
            (2, 8192, None),
        )
    ),
    _SplitCase(MINI, 3, 1000, padding="left"),
    _SplitCase(MINI, 5, 1025, None, padding="right"),
    _SplitCase(MINI, 2, 129, padding="row"),
    _SplitCase(MINI, 1, 1500, documents=(700, 1, 799)),
    _SplitCase(MINI, 1, 1000, None, documents=(1000,)),
    _SplitCase(MINI, 3, 1024, zeros=True),
    _SplitCase(SMALL, 3, 1025),
    _SplitCase(SMALL, 16, 129, None),
    _SplitCase(MINI, 2, 129, None, dtype=torch.float32),
    _SplitCase(MINI, 3, 1000, dtype=torch.float32),
)


def _run_split_case(case: _SplitCase) -> dict[str, torch.Tensor]:
    """The output and the five input gradients of one call, its inputs laid out as the attention layers hand them
    over: transposed views of ``[batch, length, heads, width]`` tensors."""
    heads, kv_heads, head_dim, extent = case.heads
    generator = torch.Generator(device=DEV).manual_seed(case.batch * 100_000 + case.length)

    def leaf(*shape: int) -> torch.Tensor:
        if case.zeros:
            return torch.zeros(shape, device=DEV, dtype=case.dtype, requires_grad=True)
        return torch.randn(*shape, device=DEV, generator=generator).to(case.dtype).requires_grad_(True)

    batch, length = case.batch, case.length
    leaves = {
        "query": leaf(batch, length, heads, head_dim),
        "key": leaf(batch, length, kv_heads, head_dim),
        "value": leaf(batch, length, kv_heads, head_dim),
        "relative": leaf(batch, length, heads, extent),
        "sinks": leaf(batch, length, heads),
    }
    attention_mask = None
    if case.padding is not None:
        attention_mask = torch.ones(batch, length, dtype=torch.long, device=DEV)
        cut = max(1, length // 3)
        if case.padding == "left":
            attention_mask[-1, :cut] = 0
        elif case.padding == "right":
            attention_mask[0, -cut:] = 0
        else:
            attention_mask[-1] = 0
    position_ids = None
    if case.documents is not None:
        position_ids = torch.cat([torch.arange(n, device=DEV) for n in case.documents]).unsqueeze(0)
    out, _ = inkling2_relative_flex_attention(
        _Layer(),
        leaves["query"].transpose(1, 2),
        leaves["key"].transpose(1, 2),
        leaves["value"].transpose(1, 2),
        attention_mask,
        head_dim**-0.5,
        sliding_window=case.window,
        position_bias=leaves["relative"].transpose(1, 2),
        sinks=leaves["sinks"].transpose(1, 2).unsqueeze(-1),
        position_ids=position_ids,
    )
    weights = torch.randn(out.shape, device=DEV, generator=generator)
    (out.float() * weights).sum().backward()
    missing = [name for name, tensor in leaves.items() if tensor.grad is None]
    assert not missing, f"no gradient reached {missing}"
    return {"output": out.detach(), **{name: tensor.grad for name, tensor in leaves.items()}}


def _value_difference(a: torch.Tensor, b: torch.Tensor) -> tuple[str | None, int]:
    """None when ``a`` and ``b`` hold equal values, else how many differ and the first few; and how many elements
    differ only in the sign of zero, which equal values allow: Triton flushes a negative subnormal to -0, and a masked
    product of 0 and a negative number is -0."""
    if a.shape != b.shape or a.dtype != b.dtype:
        return f"{tuple(a.shape)} {a.dtype} against {tuple(b.shape)} {b.dtype}", 0
    bits = {2: torch.int16, 4: torch.int32, 8: torch.int64}[a.element_size()]
    zero_signs = int(((a.contiguous().view(bits) != b.contiguous().view(bits)) & (a == 0) & (b == 0)).sum())
    if torch.equal(a, b):
        return None, zero_signs
    differ = a != b
    count = int(differ.sum())
    first = [tuple(index) for index in differ.nonzero()[:3].tolist()]
    return (
        f"{count} of {differ.numel()} values ({count / differ.numel():.2e}); first at {first}: "
        f"{[a[i].item() for i in first]} against {[b[i].item() for i in first]}"
    ), zero_signs


def _graphs_compiled() -> int:
    return dynamo_counters["stats"]["unique_graphs"]


def check_split_rows_match_sliced_rows(metrics: dict) -> None:
    """Every case runs sliced rows twice (the premise: they replay in equal values) and split rows once: the output and
    the five input gradients must hold equal values, and split rows must compile nothing sliced rows did not. Elements
    that differ only in the sign of zero go to ``metrics``, not to the verdict."""
    failures: list[str] = []
    zero_signs = {"split": Counter(), "replay": Counter()}
    compiled_by_split = 0
    last = None
    with mock.patch.object(torch._dynamo.config, "recompile_limit", 64):
        for case in _SPLIT_CASES:
            try:
                with row_split("0"):
                    sliced = _run_split_case(case)
                    replay = _run_split_case(case)
                before = _graphs_compiled()
                with row_split("1"):
                    split = _run_split_case(case)
                compiled = _graphs_compiled() - before
            except Exception as error:  # noqa: BLE001 - one case's failure is reported with the rest
                failures.append(f"{case.label()}: {type(error).__name__}: {error}")
                continue
            compiled_by_split += compiled
            for name in sliced:
                premise, count = _value_difference(replay[name], sliced[name])
                zero_signs["replay"][name] += count
                difference, count = _value_difference(split[name], sliced[name])
                zero_signs["split"][name] += count
                if premise is not None:
                    failures.append(f"{case.label()}: premise: sliced rows do not replay their {name}: {premise}")
                elif difference is not None:
                    failures.append(f"{case.label()}: split rows' {name}: {difference}")
            if compiled:
                failures.append(f"{case.label()}: split rows compiled {compiled} graph(s) sliced rows did not")
            last = sliced
            del sliced, replay, split
            torch.cuda.empty_cache()
    for run, counts in zero_signs.items():
        metrics[f"split_rows_zero_sign_only_{run}"] = sum(counts.values())
    log(f"  {len(_SPLIT_CASES)} cases, {len(failures)} failure(s); split rows compiled {compiled_by_split} graph(s)")
    log(
        f"  elements differing only in the sign of zero: split against sliced {dict(zero_signs['split'])}, sliced "
        f"against its replay {dict(zero_signs['replay'])}"
    )
    for failure in failures:
        log(f"    {failure}")
    assert last is not None, "no case ran"
    # The control: one element one ulp off fails the values; one zero's sign flipped passes them and is counted.
    grad = last["relative"].clone()
    grad.view(-1)[0] = 0.0
    one_ulp = grad.clone()
    one_ulp.view({2: torch.int16, 4: torch.int32}[grad.element_size()]).view(-1)[grad.numel() // 2] += 1
    flipped = grad.clone()
    flipped.view(-1)[0] = -0.0
    difference, count = _value_difference(one_ulp, grad)
    assert difference is not None and difference.startswith(f"1 of {grad.numel()}") and count == 0, difference
    assert _value_difference(flipped, grad) == (None, 1), "the flipped zero was not counted"
    assert not failures, f"{len(failures)} failure(s), the first: {failures[0]}"


def _op_counts(step) -> Counter:
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
        step()
        torch.cuda.synchronize()
    return Counter(event.name for event in profile.events())


def check_split_rows_drop_the_sliced_backward(metrics: dict) -> None:
    """One Inkling-2-Mini sliding-window call over 16 rows of 1,024 tokens, bf16, forward and backward: split rows run
    no per-row ``slice_backward``, step in under ``SPLIT_TIME_RATIO`` of sliced rows' time and peak no higher."""
    heads, kv_heads, head_dim, extent = MINI
    batch, length = 16, 1024
    generator = torch.Generator(device=DEV).manual_seed(5)

    def leaf(*shape: int) -> torch.Tensor:
        return torch.randn(*shape, device=DEV, generator=generator).to(torch.bfloat16).requires_grad_(True)

    query, relative = (leaf(batch, length, heads, width) for width in (head_dim, extent))
    key, value = (leaf(batch, length, kv_heads, head_dim) for _ in range(2))
    sinks = leaf(batch, length, heads)

    def step() -> None:
        for tensor in (query, key, value, relative, sinks):
            tensor.grad = None
        out, _ = inkling2_relative_flex_attention(
            _Layer(),
            query.transpose(1, 2),
            key.transpose(1, 2),
            value.transpose(1, 2),
            None,
            head_dim**-0.5,
            sliding_window=WINDOW,
            position_bias=relative.transpose(1, 2),
            sinks=sinks.transpose(1, 2).unsqueeze(-1),
        )
        out.float().square().mean().backward()

    counts, peaks = {}, {}
    for flag in ("1", "0"):
        with row_split(flag):
            step()
            counts[flag] = _op_counts(step)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            base = torch.cuda.memory_allocated()
            step()
            torch.cuda.synchronize()
            peaks[flag] = torch.cuda.max_memory_allocated() - base
    slices = {flag: counts[flag]["aten::slice_backward"] for flag in counts}
    times: dict[str, list[float]] = {"split": [], "sliced": [], "sliced again": []}
    for _ in range(5):
        for label, flag in (("split", "1"), ("sliced", "0"), ("sliced again", "0")):
            with row_split(flag):
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                start.record()
                step()
                end.record()
                torch.cuda.synchronize()
                times[label].append(start.elapsed_time(end))
    median = {label: statistics.median(values) for label, values in times.items()}
    ratio, control = median["split"] / median["sliced"], median["sliced again"] / median["sliced"]
    metrics.update(
        split_rows_16x1024_step_ms=median["split"],
        sliced_rows_16x1024_step_ms=median["sliced"],
        split_rows_16x1024_peak_gib=peaks["1"] / 2**30,
        sliced_rows_16x1024_peak_gib=peaks["0"] / 2**30,
    )
    log(
        f"  16x1024: aten::slice_backward split {slices['1']}, sliced {slices['0']}; step split {median['split']:.1f} "
        f"ms, sliced {median['sliced']:.1f} ms (ratio {ratio:.2f}, sliced against itself {control:.2f}); peak split "
        f"{peaks['1'] / 2**30:.2f} GiB, sliced {peaks['0'] / 2**30:.2f} GiB"
    )
    assert slices["0"] - slices["1"] == 4 * batch, f"sliced rows ran {slices['0']} slice_backward, split {slices['1']}"
    assert control > SPLIT_TIME_RATIO, f"premise: sliced rows against themselves give {control:.2f}, too noisy a GPU"
    assert ratio < SPLIT_TIME_RATIO, f"split rows take {ratio:.2f} of sliced rows' time"
    assert peaks["1"] <= peaks["0"] * SPLIT_PEAK_SLACK, f"split rows peak at {peaks['1']}, sliced rows at {peaks['0']}"


@gpu_test_main(exact_world_size=1, prefix="inkling2_relative_flex", partial_state=False)
def run(ctx) -> dict:
    apply_inkling2_patches()
    register_inkling2_relative_flex()
    checks: dict[str, bool] = {}
    metrics: dict[str, float] = {}
    record_check(checks, "matches_eager", check_matches_eager)
    record_check(checks, "matches_eager_over_several_tiles", lambda: check_matches_eager(SEVERAL_TILES))
    record_check(checks, "packed_documents_stay_apart", check_packed_documents_stay_apart)
    record_check(checks, "mini_matches_eager", lambda: check_matches_eager(family="inkling2_loop_text"))
    record_check(
        checks, "mini_packed_documents_stay_apart", lambda: check_packed_documents_stay_apart("inkling2_loop_text")
    )
    record_check(checks, "speed_and_memory", check_speed_and_memory)
    record_check(checks, "bf16_against_fp64", check_bf16_against_fp64)
    record_check(checks, "split_rows_match_sliced_rows", lambda: check_split_rows_match_sliced_rows(metrics))
    record_check(
        checks, "split_rows_drop_the_sliced_backward", lambda: check_split_rows_drop_the_sliced_backward(metrics)
    )
    return {"checks": checks, "metrics": metrics}


if __name__ == "__main__":
    run()
