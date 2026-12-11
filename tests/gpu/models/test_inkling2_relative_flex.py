#!/usr/bin/env python
"""Inkling 2 on ``inkling2_relative_flex``: the tiny model's logits and parameter gradients match the eager path on a
batch whose rows outrun the sliding window and the relative extent and one of which is left-padded, at 48 and at 300
tokens; a packed row of three documents scores each document as that document alone, in its logits and its gradients;
the tiny Inkling-2-Mini, whose looped layers run three times, does both at 48 tokens;
one Inkling-2-Small attention call at 8,192 tokens runs forward and backward faster and in less memory than eager;
at 2,048 tokens its bf16 gradients are no further from the fp64 eager attention's than the bf16 eager attention's.
On Inkling-2-Mini's layers, split rows give sliced rows' output and gradients in equal values, without their per-row
backward, faster; one call over the batch gives per-row calls' output and gradients in equal values with nothing
compiled past the warm-up, faster, its extra backward peak within the batch's fp32 relative-logit gradient, and within
the relative-gradient budget when calls keep to it; calls capped to the 32-bit index range or the budget give one
call's and per-row calls' values on the warmed graphs, where the same batches uncapped compile; and on Hopper the wider
backward tiles with the forward tiles give the narrower tiles' values on the warmed graphs, the forward tiles give
FlexAttention's default forward's output, gradients and forward-only output, and one process unwarmed compiles as many
graphs over sequences of batch shapes on the forward tiles as without them. Each kernel switch, warmed cold on each
setting, has the backward's delta reductions take the same launch configs on both and gives equal values; reading the
relative logits in the patch's own layout hands their gradient back uncopied. Inkling 2's
layers make one call per batch row on the narrower tiles under every setting of the two flags, in the values of each
row run alone. Inkling-2-Mini's calls stay on FlexAttention here, with Halo's relative-attention kernel off; the kernel
has its own test."""

import contextlib
import functools
import os
import statistics
import time
from collections import Counter
from collections.abc import Callable
from typing import NamedTuple
from unittest import mock

import torch
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
import transformers.models.inkling2_loop.configuration_inkling2_loop as inkling2_loop_configuration
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling
from torch._dynamo.eval_frame import _debug_get_cache_entry_list
from torch._dynamo.utils import counters as dynamo_counters
from torch._inductor.runtime.triton_heuristics import CachingAutotuner
from torch._inductor.utils import fresh_cache
from torch.nn.attention.flex_attention import create_block_mask, flex_attention

from halo.models.attention import inkling2_relative_flex as kernel
from halo.models.attention.inkling2_relative_flex import (
    INKLING2_RELATIVE_FLEX,
    inkling2_relative_flex_attention,
    register_inkling2_relative_flex,
    warm_inkling2_relative_flex_kernels,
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
ONE_CALL = "HALO_INKLING2_FLEX_BATCH"
FORWARD_TILES = "HALO_INKLING2_FLEX_FORWARD_TILES"
BIAS_LAYOUT = "HALO_INKLING2_FLEX_BIAS_LAYOUT"
ATTENTION_KERNEL = "HALO_INKLING2_ATTENTION_KERNEL"
# Query and KV heads, head width and relative extent of Inkling-2-Mini's and Inkling-2-Small's attention.
MINI = (24, 8, 128, 1024)
SMALL = (48, 8, 128, 1024)
# The tiny models whose attention layers make the kernel calls of Inkling-2-Mini's and Inkling-2-Small's layers.
MINI_FAMILY = "inkling2_loop_text"
SMALL_FAMILY = "inkling2_text"
WINDOW = 1024
# Split rows step a 16-row call under this share of sliced rows' time. The sliced rows' backward is about half of it.
SPLIT_TIME_RATIO = 0.85
# Split rows peak no higher than sliced rows', up to the allocator's rounding.
SPLIT_PEAK_SLACK = 1.02
# One call over 16 rows of 1,024 tokens steps under this share of per-row calls' time.
ONE_CALL_TIME_RATIO = 0.85
# A row length at which Inkling-2-Mini's relative logits cap a call's rows under the 32-bit index range, and one at
# which two rows' block-mask reduction, though not their tensors, outgrows it.
CAPPED_LENGTH = 1024
MASK_BOUND_LENGTH = 32768
# A relative-gradient budget no batch here reaches, for a call over the whole batch.
UNBUDGETED = 2**62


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
def flag(name: str, value: str):
    previous = os.environ.get(name)
    os.environ[name] = value
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop(name)
        else:
            os.environ[name] = previous


@functools.cache
def _attention_layer(family: str) -> torch.nn.Module:
    """An attention layer of the tiny ``family`` model, the ``module`` of a kernel call, whose class decides the rows
    and the tiles of the call."""
    model = tiny_family_model(TINY_MOE_FAMILIES[family])
    return next(module for module in model.modules() if isinstance(module, kernel._ATTENTION_CLASSES))


class _Case(NamedTuple):
    """One attention call: ``padding`` is ``left``, ``right`` or ``row`` (a whole row of padding), ``documents`` packs
    one ``[1, length]`` row of positions every batch row shares, ``frozen`` names the inputs among ``qkvb`` that need no
    gradient, ``family`` the tiny model whose attention layer makes the call."""

    heads: tuple[int, int, int, int]
    batch: int
    length: int
    window: int | None = WINDOW
    dtype: torch.dtype = torch.bfloat16
    padding: str | None = None
    documents: tuple[int, ...] | None = None
    zeros: bool = False
    frozen: str = ""
    family: str = MINI_FAMILY

    def label(self) -> str:
        extras = [f"{name}={value}" for name, value in self._asdict().items() if name not in ("batch", "length")]
        return " ".join([f"{self.batch}x{self.length}", *extras])


# Lengths short of a tile, of the window and of the relative extent, on and off their edges, and past them; batches
# from one row to sixteen.
_SPLIT_CASES = (
    *(
        _Case(MINI, batch, length, window)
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
    _Case(MINI, 3, 1000, padding="left"),
    _Case(MINI, 5, 1025, None, padding="right"),
    _Case(MINI, 2, 129, padding="row"),
    _Case(MINI, 1, 1500, documents=(700, 1, 799)),
    _Case(MINI, 1, 1000, None, documents=(1000,)),
    _Case(MINI, 3, 1024, zeros=True),
    _Case(MINI, 2, 129, None, dtype=torch.float32),
    _Case(MINI, 3, 1000, dtype=torch.float32),
)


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


def _run_case(
    case: _Case, row: int | None = None, nodes: Counter | None = None, *, train: bool = True
) -> dict[str, torch.Tensor]:
    """The output and the input gradients of one call, its inputs laid out as the attention layers hand them over:
    transposed views of ``[batch, length, heads, width]`` tensors. With ``row``, the call takes that batch row alone;
    ``nodes`` gathers the autograd nodes behind the output. With ``train`` off, the output of the call under
    ``no_grad`` on inputs that need no gradient, as a reentrant checkpoint's first pass computes and runs them: a view
    taken under ``no_grad`` of a leaf that needs one still needs one, and the compiled call guards on it."""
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
    for letter, name in zip("qkvb", ("query", "key", "value", "relative"), strict=True):
        if letter in case.frozen:
            leaves[name].requires_grad_(False)
    weights = torch.randn(batch, length, heads, head_dim, device=DEV, generator=generator)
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
    if row is not None:
        leaves = {name: t[row : row + 1].detach().requires_grad_(t.requires_grad) for name, t in leaves.items()}
        weights = weights[row : row + 1]
        attention_mask = None if attention_mask is None else attention_mask[row : row + 1]
    if not train:
        leaves = {name: t.detach() for name, t in leaves.items()}
    with torch.set_grad_enabled(train):
        out, _ = inkling2_relative_flex_attention(
            _attention_layer(case.family),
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
    if not train:
        return {"output": out}
    if nodes is not None:
        nodes.update(_autograd_nodes(out.grad_fn))
    (out.float() * weights).sum().backward()
    missing = [name for name, tensor in leaves.items() if tensor.requires_grad and tensor.grad is None]
    assert not missing, f"no gradient reached {missing}"
    return {"output": out.detach(), **{name: t.grad for name, t in leaves.items() if t.requires_grad}}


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


def _check_the_comparison(gradient: torch.Tensor) -> None:
    """The control on a real gradient: one element one ulp off fails the values; one zero's sign flipped passes them
    and is counted."""
    grad = gradient.clone()
    grad.view(-1)[0] = 0.0
    one_ulp = grad.clone()
    one_ulp.view({2: torch.int16, 4: torch.int32}[grad.element_size()]).view(-1)[grad.numel() // 2] += 1
    flipped = grad.clone()
    flipped.view(-1)[0] = -0.0
    difference, count = _value_difference(one_ulp, grad)
    assert difference is not None and difference.startswith(f"1 of {grad.numel()}") and count == 0, difference
    assert _value_difference(flipped, grad) == (None, 1), "the flipped zero was not counted"


def check_split_rows_match_sliced_rows(metrics: dict) -> None:
    """Per-row calls. Every case runs sliced rows twice (the premise: they replay in equal values) and split rows once:
    the output and the five input gradients must hold equal values, and split rows must compile nothing sliced rows did
    not. Elements that differ only in the sign of zero go to ``metrics``, not to the verdict."""
    failures: list[str] = []
    zero_signs = {"split": Counter(), "replay": Counter()}
    compiled_by_split = 0
    last = None
    with mock.patch.object(torch._dynamo.config, "recompile_limit", 64), flag(ONE_CALL, "0"):
        for case in _SPLIT_CASES:
            try:
                with flag(ROW_SPLIT, "0"):
                    sliced = _run_case(case)
                    replay = _run_case(case)
                before = _graphs_compiled()
                with flag(ROW_SPLIT, "1"):
                    split = _run_case(case)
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
    _check_the_comparison(last["relative"])
    assert not failures, f"{len(failures)} failure(s), the first: {failures[0]}"


def _op_counts(step) -> Counter:
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
        step()
        torch.cuda.synchronize()
    return Counter(event.name for event in profile.events())


def check_split_rows_drop_the_sliced_backward(metrics: dict) -> None:
    """One Inkling-2-Mini sliding-window call over 16 rows of 1,024 tokens on per-row calls, bf16, forward and backward:
    split rows run no per-row ``slice_backward``, step in under ``SPLIT_TIME_RATIO`` of sliced rows' time and peak no
    higher."""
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
            _attention_layer(MINI_FAMILY),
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
    for setting in ("1", "0"):
        with flag(ONE_CALL, "0"), flag(ROW_SPLIT, setting):
            step()
            counts[setting] = _op_counts(step)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            base = torch.cuda.memory_allocated()
            step()
            torch.cuda.synchronize()
            peaks[setting] = torch.cuda.max_memory_allocated() - base
    slices = {setting: counts[setting]["aten::slice_backward"] for setting in counts}
    times: dict[str, list[float]] = {"split": [], "sliced": [], "sliced again": []}
    for _ in range(5):
        for label, setting in (("split", "1"), ("sliced", "0"), ("sliced again", "0")):
            with flag(ONE_CALL, "0"), flag(ROW_SPLIT, setting):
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


# The micro-benchmark's 18 shapes; then batches of two to seven rows at lengths short of a tile, on and off its edge,
# and past the window and the relative extent, on a sliding and a global layer; a whole row of padding.
_ONE_CALL_CASES = (
    *(
        _Case(MINI, batch, length, window)
        for batch, length in ((16, 1024), (8, 2048), (4, 4096), (2, 8192))
        for window in (WINDOW, None)
    ),
    _Case(MINI, 3, 1000),
    _Case(MINI, 5, 1500, None),
    _Case(MINI, 7, 1000, None),
    _Case(MINI, 4, 100),
    _Case(MINI, 3, 1500, padding="left"),
    _Case(MINI, 2, 1000, None, padding="right"),
    _Case(MINI, 24, 129),
    _Case(MINI, 8, 1024, None),
    _Case(MINI, 2, 1500, documents=(500, 1000)),
    _Case(MINI, 1, 2048, None),
    *(
        _Case(MINI, batch, length, window)
        for batch in (2, 3, 5, 7)
        for length in (1, 2, 31, 127, 128, 129, 1000, 1025)
        for window in (WINDOW, None)
    ),
    _Case(MINI, 2, 129, padding="row"),
)


def _warm(*geometries: tuple[int, int, int, int], mini: bool = True, dtype: torch.dtype = torch.bfloat16) -> None:
    """The load-time warm-up, for ``dtype`` attention calls of these heads, widths and relative extents on
    Inkling-2-Mini's layers, or with ``mini`` off on Inkling 2's."""
    calls = {kernel._WarmupCall(h, kv, d, e, d**-0.5, mini) for h, kv, d, e in geometries}
    with mock.patch.object(kernel, "_warmup_calls", lambda model: calls):
        warm_inkling2_relative_flex_kernels(None, dtype=dtype, device=torch.device(DEV))


def check_one_call_matches_per_row_calls(metrics: dict) -> None:
    """After the warm-up of Inkling-2-Mini's attention, every case runs per-row calls (split rows) and, with the
    relative-gradient budget lifted, one call under ``error_on_recompile``: one kernel call per
    forward, and the output and the five input gradients in equal values; elements that differ only in the sign of zero
    go to ``metrics``. Reverted to per-row calls, the one-call side makes a call per row. The controls: a call at a head
    width no warm-up compiled raises under the same patch, and the comparison fails one ulp."""
    failures: list[str] = []
    zero_signs: Counter = Counter()
    rows_per_call: list[int] = []
    compiled_flex = kernel._compiled_flex

    def counted(query, key, value, **kwargs):
        rows_per_call.append(query.shape[0])
        return compiled_flex(query, key, value, **kwargs)

    last, control = None, "no RecompileError"
    with mock.patch.object(torch._dynamo.config, "recompile_limit", 64), flag(ROW_SPLIT, "1"):
        _warm(MINI)
        with (
            mock.patch.object(kernel, "_compiled_flex", counted),
            mock.patch.object(torch._dynamo.config, "error_on_recompile", True),
            mock.patch.object(kernel, "_RELATIVE_GRADIENT_BUDGET", UNBUDGETED),
        ):
            for case in _ONE_CALL_CASES:
                try:
                    with flag(ONE_CALL, "0"):
                        per_row = _run_case(case)
                    rows_per_call.clear()
                    with flag(ONE_CALL, "1"):
                        one_call = _run_case(case)
                except Exception as error:  # noqa: BLE001 - one case's failure is reported with the rest
                    failures.append(f"{case.label()}: {type(error).__name__}: {str(error)[:500]}")
                    continue
                if rows_per_call != [case.batch]:
                    failures.append(f"{case.label()}: one call ran calls of {rows_per_call} rows")
                for name in per_row:
                    difference, count = _value_difference(one_call[name], per_row[name])
                    zero_signs[name] += count
                    if difference is not None:
                        failures.append(f"{case.label()}: one call's {name}: {difference}")
                last = one_call
                del per_row, one_call
                torch.cuda.empty_cache()
            try:
                with flag(ONE_CALL, "1"):
                    _run_case(_Case((*MINI[:2], MINI[2] // 2, MINI[3]), 3, 200))
            except torch._dynamo.exc.RecompileError:
                control = None
            except Exception as error:  # noqa: BLE001 - the control reports what it met
                control = f"{type(error).__name__}: {error}"
    metrics["one_call_zero_sign_only"] = sum(zero_signs.values())
    log(f"  {len(_ONE_CALL_CASES)} cases, {len(failures)} failure(s); zero signs only {dict(zero_signs)}")
    for failure in failures:
        log(f"    {failure}")
    assert last is not None, "no case ran"
    assert control is None, f"control: an unwarmed head width under error_on_recompile gave {control}"
    _check_the_comparison(last["relative"])
    assert not failures, f"{len(failures)} failure(s), the first: {failures[0]}"


def _backward_peak(loss) -> int:
    """Bytes allocated at the peak of ``loss.backward()`` above those live when it starts."""
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    loss.backward()
    torch.cuda.synchronize()
    return torch.cuda.max_memory_allocated() - base


def check_one_call_speed_and_memory(metrics: dict) -> None:
    """Inkling-2-Mini sliding-window calls, bf16, forward and backward, at 16x1,024, 8x2,048 and 4x4,096 tokens: the
    step milliseconds and backward peaks of one call over the batch (the relative-gradient budget lifted), of calls
    within the budget and of per-row calls go to ``metrics``. At 16x1,024 one call steps under ``ONE_CALL_TIME_RATIO``
    of per-row calls' time; at every shape its backward peaks above theirs by no more than the batch's fp32
    relative-logit gradient, the buffer FlexAttention's backward accumulates it in, and calls within the budget by no
    more than the budget. Reverted to per-row calls, the time ratio is about one."""
    heads, kv_heads, head_dim, extent = MINI
    generator = torch.Generator(device=DEV).manual_seed(6)
    failures: list[str] = []
    for batch, length in ((16, 1024), (8, 2048), (4, 4096)):

        def leaf(*shape: int) -> torch.Tensor:
            return torch.randn(*shape, device=DEV, generator=generator).to(torch.bfloat16).requires_grad_(True)

        query, relative = (leaf(batch, length, heads, width) for width in (head_dim, extent))
        key, value = (leaf(batch, length, kv_heads, head_dim) for _ in range(2))
        sinks = leaf(batch, length, heads)
        position_ids = torch.arange(length, device=DEV).unsqueeze(0)

        def loss(query=query, key=key, value=value, relative=relative, sinks=sinks, position_ids=position_ids):
            for tensor in (query, key, value, relative, sinks):
                tensor.grad = None
            out, _ = inkling2_relative_flex_attention(
                _attention_layer(MINI_FAMILY),
                query.transpose(1, 2),
                key.transpose(1, 2),
                value.transpose(1, 2),
                None,
                head_dim**-0.5,
                sliding_window=WINDOW,
                position_bias=relative.transpose(1, 2),
                sinks=sinks.transpose(1, 2).unsqueeze(-1),
                position_ids=position_ids,
            )
            return out.float().square().mean()

        # Each mode's calls flag and relative-gradient budget.
        modes = {
            "one call": ("1", UNBUDGETED),
            "budgeted": ("1", kernel._RELATIVE_GRADIENT_BUDGET),
            "per row": ("0", kernel._RELATIVE_GRADIENT_BUDGET),
            "per row again": ("0", kernel._RELATIVE_GRADIENT_BUDGET),
        }
        peaks: dict[str, int] = {}
        times: dict[str, list[float]] = {label: [] for label in modes}
        with flag(ROW_SPLIT, "1"):
            for label, (value_flag, budget) in list(modes.items())[:3]:
                with flag(ONE_CALL, value_flag), mock.patch.object(kernel, "_RELATIVE_GRADIENT_BUDGET", budget):
                    loss().backward()
                    peaks[label] = _backward_peak(loss())
            for _ in range(5):
                for label, (value_flag, budget) in modes.items():
                    with flag(ONE_CALL, value_flag), mock.patch.object(kernel, "_RELATIVE_GRADIENT_BUDGET", budget):
                        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                        start.record()
                        loss().backward()
                        end.record()
                        torch.cuda.synchronize()
                        times[label].append(start.elapsed_time(end))
        median = {label: statistics.median(values) for label, values in times.items()}
        tag = f"{batch}x{length}"
        metrics.update(
            {
                f"one_call_{tag}_step_ms": median["one call"],
                f"budgeted_{tag}_step_ms": median["budgeted"],
                f"per_row_{tag}_step_ms": median["per row"],
                f"one_call_{tag}_bwd_peak_gib": peaks["one call"] / 2**30,
                f"budgeted_{tag}_bwd_peak_gib": peaks["budgeted"] / 2**30,
                f"per_row_{tag}_bwd_peak_gib": peaks["per row"] / 2**30,
            }
        )
        ratio, control = median["one call"] / median["per row"], median["per row again"] / median["per row"]
        bounds = {"one call": batch * length * heads * extent * 4, "budgeted": kernel._RELATIVE_GRADIENT_BUDGET}
        extras = {label: peaks[label] - peaks["per row"] for label in bounds}
        peak_text = ", ".join(f"{label} {peak / 2**30:.2f} GiB" for label, peak in peaks.items())
        extra_text = ", ".join(
            f"{label} {extras[label] / 2**30:.2f} within {bound / 2**30:.2f}" for label, bound in bounds.items()
        )
        log(
            f"  {tag}: step one call {median['one call']:.1f} ms, budgeted {median['budgeted']:.1f} ms, per row "
            f"{median['per row']:.1f} ms (ratio {ratio:.2f}, per row against itself {control:.2f}); backward peak "
            f"{peak_text}; extra GiB {extra_text}"
        )
        for label, bound in bounds.items():
            if extras[label] > bound:
                failures.append(
                    f"{tag}: {label} peaks {extras[label] / 2**30:.2f} GiB above per-row calls, past "
                    f"{bound / 2**30:.2f} GiB"
                )
        if (batch, length) == (16, 1024):
            if control <= ONE_CALL_TIME_RATIO:
                failures.append(f"premise: per-row calls against themselves give {control:.2f}, too noisy a GPU")
            elif ratio >= ONE_CALL_TIME_RATIO:
                failures.append(f"{tag}: one call takes {ratio:.2f} of per-row calls' time")
    assert not failures, failures


# Batches that split into two-row calls and a last call of one row or two: on a sliding and a global layer, short of a
# tile, padded, packed, and with the relative logits frozen while another input trains.
_CAPPED_CASES = (
    _Case(MINI, 5, 1024),
    _Case(MINI, 4, 1500, None),
    _Case(MINI, 3, 100),
    _Case(MINI, 3, 1500, padding="left"),
    _Case(MINI, 5, 1025, None, padding="right"),
    _Case(MINI, 3, 1500, documents=(500, 1000)),
    _Case(MINI, 3, 1024, frozen="b"),
    _Case(MINI, 3, 1024, None, frozen="qb"),
)


def _index_range_of_two_rows(case: _Case) -> int:
    """The index range at which a call over the case's rows takes two: past both a row's widest tensor and its mask
    reduction twice over."""
    heads, _, head_dim, extent = case.heads
    padded = max(case.length, kernel._MIN_ROW_LENGTH)
    tiled = -(-padded // kernel._TILE) * kernel._TILE
    return 2 * max(padded * heads * max(extent, head_dim), tiled * tiled)


# Batches whose calls the relative-gradient budget sizes: two, five or one Inkling-2-Mini row of 1,024 to 4,096 tokens a
# call at 512 MiB, and short rows in one call.
_BUDGET_CASES = (
    _Case(MINI, 16, 1024),
    _Case(MINI, 8, 2048, None),
    _Case(MINI, 4, 4096),
    _Case(MINI, 7, 100),
)


def _budget_groups(case: _Case) -> list[int]:
    """The rows of each of the case's calls within the relative-gradient budget, its fp32 gradient of
    ``length * heads * extent`` floats a row."""
    heads, _, _, extent = case.heads
    padded = max(case.length, kernel._MIN_ROW_LENGTH)
    rows = min(case.batch, max(1, kernel._RELATIVE_GRADIENT_BUDGET // (padded * heads * extent * 4)))
    groups = [rows] * (case.batch // rows)
    if case.batch % rows:
        groups.append(case.batch % rows)
    return groups


def check_capped_calls_stay_on_the_warmed_graphs(metrics: dict) -> None:
    """After a fresh warm-up of Inkling-2-Mini's attention, under ``error_on_recompile``. With the relative-gradient
    budget lifted: with the index range cut to two rows a call, each case runs as two-row calls and a
    last call of one row or two, in the values of one call over the batch and of per-row calls; at the real range, a
    batch three rows past the cap at ``CAPPED_LENGTH`` runs as a call of the cap and one of three, in per-row calls'
    values, and two ``MASK_BOUND_LENGTH`` rows run apart. At the budget's value, each budget case runs in the calls it
    sizes, in per-row calls' values. Elements that differ only in the sign of zero go to ``metrics``. The controls,
    uncapped and unbudgeted: the batch past the cap and the two long rows each compile at first use, on the kernel's
    and on the block-mask reduction's 32-bit index guard."""
    heads, _, head_dim, extent = MINI
    with mock.patch.object(kernel, "_RELATIVE_GRADIENT_BUDGET", UNBUDGETED):
        cap = kernel._rows_per_call(CAPPED_LENGTH, heads, head_dim, extent)
        assert kernel._rows_per_call(MASK_BOUND_LENGTH, heads, head_dim, extent) == 1, "premise: two long rows apart"
    past_cap, long_rows = _Case(MINI, cap + 3, CAPPED_LENGTH, None), _Case(MINI, 2, MASK_BOUND_LENGTH)
    width = max(extent, head_dim)
    assert 2 * MASK_BOUND_LENGTH * heads * width <= kernel._INDEXABLE_ELEMENTS, "premise: by their mask reduction"
    failures: list[str] = []
    zero_signs: Counter = Counter()
    rows_per_call: list[int] = []
    compiled_flex = kernel._compiled_flex

    def counted(query, key, value, **kwargs):
        rows_per_call.append(query.shape[0])
        return compiled_flex(query, key, value, **kwargs)

    def compare(case: _Case, result: dict, reference: dict, reference_name: str) -> None:
        for name in reference:
            difference, count = _value_difference(result[name], reference[name])
            zero_signs[name] += count
            if difference is not None:
                failures.append(f"{case.label()}: {name} against {reference_name}: {difference}")

    def run_capped(case: _Case, groups: list[int], index_range: int | None, references: tuple[str, ...]) -> None:
        try:
            results = {}
            if "per-row calls" in references:
                with flag(ONE_CALL, "0"):
                    results["per-row calls"] = _run_case(case)
            if "one call" in references:
                results["one call"] = _run_case(case)
            rows_per_call.clear()
            with contextlib.ExitStack() as stack:
                if index_range is not None:
                    stack.enter_context(mock.patch.object(kernel, "_INDEXABLE_ELEMENTS", index_range))
                capped = _run_case(case)
        except Exception as error:  # noqa: BLE001 - one case's failure is reported with the rest
            failures.append(f"{case.label()}: {type(error).__name__}: {str(error)[:500]}")
            return
        if rows_per_call != groups:
            failures.append(f"{case.label()}: calls of {rows_per_call} rows, not {groups}")
        for reference_name, reference in results.items():
            compare(case, capped, reference, reference_name)
        del results, capped
        torch.cuda.empty_cache()

    controls: dict[str, str] = {}
    torch._dynamo.reset()
    with mock.patch.object(torch._dynamo.config, "recompile_limit", 64), flag(ROW_SPLIT, "1"), flag(ONE_CALL, "1"):
        _warm(MINI)
        with (
            mock.patch.object(kernel, "_compiled_flex", counted),
            mock.patch.object(torch._dynamo.config, "error_on_recompile", True),
        ):
            with mock.patch.object(kernel, "_RELATIVE_GRADIENT_BUDGET", UNBUDGETED):
                for case in _CAPPED_CASES:
                    groups = [2] * (case.batch // 2) + [1] * (case.batch % 2)
                    run_capped(case, groups, _index_range_of_two_rows(case), ("one call", "per-row calls"))
                run_capped(past_cap, [cap, 3], None, ("per-row calls",))
                run_capped(long_rows, [1, 1], None, ())
            for case in _BUDGET_CASES:
                run_capped(case, _budget_groups(case), None, ("per-row calls",))
            with (
                mock.patch.object(kernel, "_INDEXABLE_ELEMENTS", 2**62),
                mock.patch.object(kernel, "_RELATIVE_GRADIENT_BUDGET", UNBUDGETED),
            ):
                for case in (past_cap, long_rows):
                    try:
                        _run_case(case)
                        controls[case.label()] = "no RecompileError"
                    except torch._dynamo.exc.RecompileError as error:
                        log(f"  control {case.label()}: {' '.join(str(error).split())[:400]}")
                    except Exception as error:  # noqa: BLE001 - the control reports what it met
                        controls[case.label()] = f"{type(error).__name__}: {str(error)[:300]}"
                    torch.cuda.empty_cache()
    metrics["capped_zero_sign_only"] = sum(zero_signs.values())
    cases = len(_CAPPED_CASES) + 2 + len(_BUDGET_CASES)
    log(f"  {cases} cases, {len(failures)} failure(s); zero signs only {dict(zero_signs)}")
    for failure in failures:
        log(f"    {failure}")
    assert not controls, f"controls: uncapped under error_on_recompile gave {controls}"
    assert not failures, f"{len(failures)} failure(s), the first: {failures[0]}"


# One-row and several-row calls of Inkling-2-Mini's attention at the budget: 16 rows of 1,024 tokens run as calls of
# five rows and a last of one.
_TILE_CASES = (
    _Case(MINI, 16, 1024),
    _Case(MINI, 1, 8192, None),
    _Case(MINI, 1, 2051, None),
    _Case(MINI, 4, 100),
    _Case(MINI, 3, 1500, None, padding="left"),
    _Case(MINI, 2, 1500, documents=(500, 1000)),
    _Case(MINI, 3, 1024, frozen="b"),
)


def check_this_gpus_tiles_match_the_narrower_tiles(metrics: dict) -> None:
    """On Hopper, after a fresh warm-up on Hopper's tiles (its backward tiles and its forward tiles) and another on the
    narrower backward tiles and FlexAttention's default forward, every case of Inkling-2-Mini's attention runs on both
    under ``error_on_recompile``, compiling nothing: the output and the five input gradients hold equal values, and the
    calls on Hopper's tiles include one-row and several-row calls; elements that differ only in the sign of zero go to
    ``metrics``. Both warm-ups compile at the same length, so the backward's delta reduction, which Inductor compiles
    outside the template and tunes by timing, is one tuned kernel on both sides and the comparison holds the tiles
    alone. The controls: the narrower tiles' warm-up compiles graphs of its own, so the tiles are a guard, and the
    comparison fails one ulp. On any other GPU the tiles are the narrower ones and nothing is compared."""
    tiles = kernel._resolve_kernel_options(torch.bfloat16, mini=True)
    metrics["hopper_tiles"] = int(tiles is kernel._HOPPER_KERNEL_OPTIONS)
    if tiles is not kernel._HOPPER_KERNEL_OPTIONS:
        assert tiles is kernel._KERNEL_OPTIONS, f"this GPU takes tiles of neither set: {tiles}"
        log("  this GPU takes the narrower tiles; nothing to compare")
        return
    failures: list[str] = []
    zero_signs: Counter = Counter()
    calls: list[tuple[int, dict]] = []
    rows_per_call: set[int] = set()
    compiled_flex = kernel._compiled_flex

    def counted(query, key, value, **kwargs):
        calls.append((query.shape[0], kwargs["kernel_options"]))
        return compiled_flex(query, key, value, **kwargs)

    narrower = mock.patch.object(kernel, "is_hopper_process", lambda: False)
    last, compiled_after_warmup = None, 0
    torch._dynamo.reset()
    with (
        mock.patch.object(torch._dynamo.config, "recompile_limit", 64),
        flag(ROW_SPLIT, "1"),
        flag(ONE_CALL, "1"),
        mock.patch.object(kernel, "_compiled_flex", counted),
    ):
        _warm(MINI)
        before = _graphs_compiled()
        with narrower:
            _warm(MINI)
        warmed_narrower = _graphs_compiled() - before
        for case in _TILE_CASES:
            try:
                before = _graphs_compiled()
                with mock.patch.object(torch._dynamo.config, "error_on_recompile", True):
                    calls.clear()
                    wide = _run_case(case)
                    rows_per_call.update(call_rows for call_rows, _ in calls)
                    if any(options is not kernel._HOPPER_KERNEL_OPTIONS for _, options in calls):
                        failures.append(f"{case.label()}: a call passed {[options for _, options in calls]}")
                    with narrower:
                        narrow = _run_case(case)
                compiled_after_warmup += _graphs_compiled() - before
            except Exception as error:  # noqa: BLE001 - one case's failure is reported with the rest
                failures.append(f"{case.label()}: {type(error).__name__}: {str(error)[:500]}")
                continue
            for name in narrow:
                difference, count = _value_difference(wide[name], narrow[name])
                zero_signs[name] += count
                if difference is not None:
                    failures.append(f"{case.label()}: Hopper's tiles' {name}: {difference}")
            last = wide
            del wide, narrow
            torch.cuda.empty_cache()
    metrics["tiles_zero_sign_only"] = sum(zero_signs.values())
    metrics["tiles_compiled_after_warmup"] = compiled_after_warmup
    log(
        f"  {len(_TILE_CASES)} cases, {len(failures)} failure(s); calls of {sorted(rows_per_call)} rows on Hopper's "
        f"tiles; graphs the narrower tiles' warm-up compiled {warmed_narrower}, past both warm-ups "
        f"{compiled_after_warmup}; zero signs only {dict(zero_signs)}"
    )
    for failure in failures:
        log(f"    {failure}")
    assert last is not None, "no case ran"
    assert warmed_narrower, "control: the narrower tiles ran on Hopper's graphs, so the tiles are no guard"
    assert 1 in rows_per_call and max(rows_per_call) > 1, (
        f"premise: one-row and several-row calls on Hopper's tiles, got {rows_per_call}"
    )
    assert compiled_after_warmup == 0, f"the cases compiled {compiled_after_warmup} graph(s) past the warm-ups"
    # The last case freezes the relative logits.
    _check_the_comparison(last["query"])
    assert not failures, f"{len(failures)} failure(s), the first: {failures[0]}"


# Inkling-2-Mini calls for Hopper's forward tiles: rows short of a tile, the 64-query block, the window and the
# relative extent, on and off their edges and past them; one row and several, calls of five rows and a last of one at
# the budget; padded, packed and frozen inputs; and a few in fp16, whose calls take the same tiles.
_FORWARD_TILE_CASES = (
    *(
        _Case(MINI, batch, length, window)
        for batch, length, window in (
            (1, 1, None),
            (2, 2, WINDOW),
            (3, 31, None),
            (5, 63, WINDOW),
            (7, 65, None),
            (2, 127, WINDOW),
            (3, 128, None),
            (5, 129, WINDOW),
            (3, 1000, None),
            (5, 1025, WINDOW),
            (16, 1024, WINDOW),
            (1, 2051, None),
            (1, 8192, WINDOW),
            (1, 8192, None),
        )
    ),
    _Case(MINI, 3, 1500, None, padding="left"),
    _Case(MINI, 5, 1000, padding="right"),
    _Case(MINI, 2, 129, padding="row"),
    _Case(MINI, 2, 1500, documents=(500, 1, 999)),
    _Case(MINI, 3, 1024, frozen="b"),
    _Case(MINI, 16, 1024, dtype=torch.float16),
    _Case(MINI, 3, 1000, None, dtype=torch.float16, padding="right"),
    _Case(MINI, 1, 129, dtype=torch.float16),
    _Case(MINI, 3, 1024, None, frozen="qb"),
)


def check_hopper_forward_tiles_match_the_default_forward(metrics: dict) -> None:
    """On Hopper, after a fresh warm-up of Inkling-2-Mini's attention on the forward tiles and another with
    ``HALO_INKLING2_FLEX_FORWARD_TILES`` off, each in bf16 and fp16, every case runs under ``error_on_recompile``,
    compiling nothing, as a training call and as a forward-only call, on the forward tiles and then with the flag
    off: the output, the five input gradients and the forward-only output hold equal values; elements that differ only
    in the sign of zero go to ``metrics``. Both settings warm at the same length, so the backward's delta reduction,
    which Inductor compiles outside the template and tunes by timing, is one tuned kernel on both sides and the
    comparison holds the forward tiles alone. The controls: the warm-up with the flag off compiles graphs of its own,
    so the forward tiles are a guard, and the comparison fails one ulp. On any other GPU the flag picks nothing: every
    setting gives the narrower tiles."""
    tiles = {}
    for flag_value in ("1", "0"):
        with flag(FORWARD_TILES, flag_value):
            tiles[flag_value] = kernel._resolve_kernel_options(torch.bfloat16, mini=True)
    metrics["forward_tiles"] = int(tiles["1"] is kernel._HOPPER_KERNEL_OPTIONS)
    if tiles["1"] is not kernel._HOPPER_KERNEL_OPTIONS:
        assert tiles == {"1": kernel._KERNEL_OPTIONS, "0": kernel._KERNEL_OPTIONS}, f"off Hopper: {tiles}"
        log("  this GPU takes FlexAttention's default forward whatever the flag; nothing to compare")
        return
    assert tiles["0"] is kernel._HOPPER_BACKWARD_KERNEL_OPTIONS, f"premise: off, the backward tiles alone, not {tiles}"
    failures: list[str] = []
    zero_signs: Counter = Counter()
    calls: list[tuple[int, dict]] = []
    rows_per_call: set[int] = set()
    compiled_flex = kernel._compiled_flex

    def counted(query, key, value, **kwargs):
        calls.append((query.shape[0], kwargs["kernel_options"]))
        return compiled_flex(query, key, value, **kwargs)

    def both_passes(case: _Case) -> dict[str, torch.Tensor]:
        return {**_run_case(case), "forward_only": _run_case(case, train=False)["output"]}

    last, compiled_after_warmup = None, 0
    dtypes = sorted({case.dtype for case in _FORWARD_TILE_CASES}, key=str)
    torch._dynamo.reset()
    with (
        mock.patch.object(torch._dynamo.config, "recompile_limit", 64),
        flag(ROW_SPLIT, "1"),
        flag(ONE_CALL, "1"),
        flag(FORWARD_TILES, "1"),
        mock.patch.object(kernel, "_compiled_flex", counted),
    ):
        for dtype in dtypes:
            _warm(MINI, dtype=dtype)
        before = _graphs_compiled()
        with flag(FORWARD_TILES, "0"):
            for dtype in dtypes:
                _warm(MINI, dtype=dtype)
        warmed_off = _graphs_compiled() - before
        for case in _FORWARD_TILE_CASES:
            try:
                before = _graphs_compiled()
                with mock.patch.object(torch._dynamo.config, "error_on_recompile", True):
                    calls.clear()
                    tiled = both_passes(case)
                    rows_per_call.update(call_rows for call_rows, _ in calls)
                    if any(options is not kernel._HOPPER_KERNEL_OPTIONS for _, options in calls):
                        failures.append(f"{case.label()}: a call passed {[options for _, options in calls]}")
                    with flag(FORWARD_TILES, "0"):
                        default = both_passes(case)
                compiled_after_warmup += _graphs_compiled() - before
            except Exception as error:  # noqa: BLE001 - one case's failure is reported with the rest
                failures.append(f"{case.label()}: {type(error).__name__}: {str(error)[:500]}")
                continue
            for name in default:
                difference, count = _value_difference(tiled[name], default[name])
                zero_signs[name] += count
                if difference is not None:
                    failures.append(f"{case.label()}: the forward tiles' {name}: {difference}")
            last = tiled
            del tiled, default
            torch.cuda.empty_cache()
    metrics["forward_tiles_zero_sign_only"] = sum(zero_signs.values())
    metrics["forward_tiles_compiled_after_warmup"] = compiled_after_warmup
    log(
        f"  {len(_FORWARD_TILE_CASES)} cases, {len(failures)} failure(s); calls of {sorted(rows_per_call)} rows on "
        f"the forward tiles; graphs the flag-off warm-up compiled {warmed_off}, past both warm-ups "
        f"{compiled_after_warmup}; zero signs only {dict(zero_signs)}"
    )
    for failure in failures:
        log(f"    {failure}")
    assert last is not None, "no case ran"
    assert warmed_off, "control: the flag off ran the forward tiles' graphs, so the forward tiles are no guard"
    assert 1 in rows_per_call and max(rows_per_call) > 1, (
        f"premise: one-row and several-row calls on the forward tiles, got {rows_per_call}"
    )
    assert compiled_after_warmup == 0, f"the cases compiled {compiled_after_warmup} graph(s) past the warm-ups"
    # The last case freezes the query and the relative logits.
    _check_the_comparison(last["key"])
    assert not failures, f"{len(failures)} failure(s), the first: {failures[0]}"


# Inkling-2-Small's calls: past a tile and the window, short of a tile on a global layer, at batches Inkling-2-Mini's
# calls group under the budget and in one call, at the longest row a tile case runs, padded, packed, with the relative
# logits frozen, and in fp32.
_SMALL_CASES = tuple(
    case._replace(family=SMALL_FAMILY)
    for case in (
        _Case(SMALL, 3, 1025),
        _Case(SMALL, 16, 129, None),
        _Case(SMALL, 5, 1024),
        _Case(SMALL, 2, 1024),
        _Case(SMALL, 1, 4096, None),
        _Case(SMALL, 3, 1000, padding="left"),
        _Case(SMALL, 2, 129, padding="row"),
        _Case(SMALL, 1, 1500, documents=(700, 1, 799)),
        _Case(SMALL, 3, 1024, None, frozen="b"),
        _Case(SMALL, 2, 129, None, dtype=torch.float32),
    )
)
_FLAG_SETTINGS = (("1", "1"), ("1", "0"), ("0", "1"), ("0", "0"))


def check_inkling2_runs_one_sliced_row_per_call(metrics: dict) -> None:
    """After a fresh warm-up of Inkling-2-Small's attention, every case runs each batch row alone, then the batch under
    each setting of the one-call and split-row flags: each setting makes one kernel call per row on the narrower tiles
    (FlexAttention's defaults in fp32), behind the same autograd nodes as the others and no split, and gives the rows'
    output and five input gradients in equal values; elements that differ only in the sign of zero, and the graphs the
    batches compile past the rows alone, go to ``metrics``. The controls: the first case through an Inkling-2-Mini
    layer makes a call over several rows with one call on, behind other nodes under other flags, and on Hopper passes
    Hopper's tiles; and the comparison fails one ulp."""
    failures: list[str] = []
    zero_signs: Counter = Counter()
    calls: list[tuple[int, dict | None]] = []
    compiled_flex = kernel._compiled_flex

    def counted(query, key, value, **kwargs):
        calls.append((query.shape[0], kwargs["kernel_options"]))
        return compiled_flex(query, key, value, **kwargs)

    def under_each_setting(case: _Case) -> dict[tuple[str, str], tuple[list, Counter, dict]]:
        runs = {}
        for one_call, row_split in _FLAG_SETTINGS:
            calls.clear()
            nodes: Counter = Counter()
            with flag(ONE_CALL, one_call), flag(ROW_SPLIT, row_split):
                result = _run_case(case, nodes=nodes)
            runs[one_call, row_split] = (list(calls), nodes, result)
        return runs

    last, compiled_past_rows_alone = None, 0
    torch._dynamo.reset()
    with (
        mock.patch.object(torch._dynamo.config, "recompile_limit", 64),
        mock.patch.object(kernel, "_compiled_flex", counted),
    ):
        _warm(SMALL, mini=False)
        for case in _SMALL_CASES:
            tiles = None if case.dtype == torch.float32 else kernel._KERNEL_OPTIONS
            try:
                alone = [_run_case(case, row) for row in range(case.batch)]
                rows = {name: torch.cat([result[name] for result in alone]) for name in alone[0]}
                before = _graphs_compiled()
                runs = under_each_setting(case)
                compiled_past_rows_alone += _graphs_compiled() - before
            except Exception as error:  # noqa: BLE001 - one case's failure is reported with the rest
                failures.append(f"{case.label()}: {type(error).__name__}: {str(error)[:500]}")
                continue
            first_nodes = runs[_FLAG_SETTINGS[0]][1]
            for setting, (setting_calls, nodes, result) in runs.items():
                label = f"{case.label()} one call {setting[0]}, split rows {setting[1]}"
                if [rows_of_call for rows_of_call, _ in setting_calls] != [1] * case.batch:
                    failures.append(f"{label}: calls of {[rows_of_call for rows_of_call, _ in setting_calls]} rows")
                if any(options is not tiles for _, options in setting_calls):
                    failures.append(f"{label}: a call passed {[options for _, options in setting_calls]}")
                if nodes != first_nodes or nodes["SplitBackward0"]:
                    failures.append(f"{label}: autograd nodes {dict(nodes)} against {dict(first_nodes)}")
                for name in rows:
                    difference, count = _value_difference(result[name], rows[name])
                    zero_signs[name] += count
                    if difference is not None:
                        failures.append(f"{label}: {name} against each row alone: {difference}")
            last = runs[_FLAG_SETTINGS[0]][2]
            del alone, rows, runs
            torch.cuda.empty_cache()
        control = under_each_setting(_SMALL_CASES[0]._replace(family=MINI_FAMILY))
    metrics["inkling2_rows_zero_sign_only"] = sum(zero_signs.values())
    metrics["inkling2_graphs_compiled_past_rows_alone"] = compiled_past_rows_alone
    control_rows = {setting: [rows_of_call for rows_of_call, _ in run[0]] for setting, run in control.items()}
    log(
        f"  {len(_SMALL_CASES)} cases under {len(_FLAG_SETTINGS)} settings, {len(failures)} failure(s); graphs "
        f"compiled past the rows alone {compiled_past_rows_alone}; zero signs only {dict(zero_signs)}; control on "
        f"Inkling-2-Mini's layer: calls of {control_rows} rows"
    )
    for failure in failures:
        log(f"    {failure}")
    assert last is not None, "no case ran"
    assert any(max(rows_of_calls) > 1 for rows_of_calls in control_rows.values()), (
        f"control: Inkling-2-Mini's layer made calls of {control_rows} rows"
    )
    assert len({frozenset(run[1].items()) for run in control.values()}) > 1, (
        "control: Inkling-2-Mini's layer ran behind the same autograd nodes under every setting"
    )
    if kernel.is_hopper_process():
        assert all(options is kernel._HOPPER_KERNEL_OPTIONS for run in control.values() for _, options in run[0]), (
            "control: Inkling-2-Mini's layer on Hopper passed other tiles than Hopper's"
        )
    _check_the_comparison(last["query"])
    assert not failures, f"{len(failures)} failure(s), the first: {failures[0]}"


# Job 37's sequences of (rows, length) batches one process may train on in turn. Unwarmed, the first two fill the flex
# frame's cache up to Dynamo's recompile limit, and three rows of 1,500 tokens, which no sequence runs, need one more
# entry; three Inkling-2-Mini sliding-layer calls at that length take the whole batch at once.
_SEQUENCES = {
    "blocks-8-first": ((16, 1024), (5, 4096), (1, 16384), (16, 1024)),
    "short-to-long": ((1, 1024), (8, 2048), (2, 8192), (1, 32768)),
    "blocks-24-first": ((1, 3000), (1, 128), (64, 256), (5, 1000)),
}
_NEW_POINT = (3, 1500)


@functools.cache
def _mini_layer(dtype: torch.dtype) -> torch.nn.Module:
    """An attention layer of Inkling-2-Mini's own config on the kernel, in ``dtype``."""
    config = inkling2_loop_configuration.Inkling2LoopTextConfig()
    config._attn_implementation = INKLING2_RELATIVE_FLEX
    return inkling2_loop_modeling.Inkling2LoopSlidingAttention(config, 0).to(DEV, dtype)


def _mini_step(
    rows: int, length: int, dtype: torch.dtype, contiguous: dict[str, bool] | None = None
) -> dict[str, torch.Tensor]:
    """A training step's two calls of one Inkling-2-Mini sliding layer over ``rows`` rows of ``length`` tokens, two
    packed documents a row and the last row's tail padded, its inputs laid out as the layer hands them over: the
    reentrant checkpoint's forward-only pass, then the recompute's training call and its backward. Returns the training
    call's output and its five input gradients. ``contiguous`` receives, per input but the sinks, whether its gradient
    reaches the ``[rows, length, heads, width]`` tensor the call's input views as heads contiguous."""
    heads, kv_heads, head_dim, extent = MINI
    generator = torch.Generator(device=DEV).manual_seed(rows * 100_000 + length)

    def leaf(*shape: int) -> torch.Tensor:
        return torch.randn(*shape, device=DEV, generator=generator).to(dtype).requires_grad_(True)

    leaves = {
        "query": leaf(rows, length, heads, head_dim),
        "key": leaf(rows, length, kv_heads, head_dim),
        "value": leaf(rows, length, kv_heads, head_dim),
        "relative": leaf(rows, length, heads, extent),
        "sinks": leaf(rows, length, heads),
    }
    weights = torch.randn(rows, length, heads, head_dim, device=DEV, generator=generator)
    first = length - length // 3
    position_ids = torch.cat([torch.arange(first), torch.arange(length - first)]).expand(rows, -1).contiguous().to(DEV)
    attention_mask = torch.ones(rows, length, dtype=torch.long, device=DEV)
    attention_mask[-1, length - max(1, length // 16) :] = 0
    layer = _mini_layer(dtype)

    def attend() -> torch.Tensor:
        staged = {name: leaves[name] * 1 for name in ("query", "key", "value", "relative")}
        if contiguous is not None and torch.is_grad_enabled():
            for name, tensor in staged.items():
                tensor.register_hook(lambda grad, name=name: contiguous.__setitem__(name, grad.is_contiguous()))
        query, key, value, relative = (tensor.transpose(1, 2) for tensor in staged.values())
        out, _ = inkling2_relative_flex_attention(
            layer,
            query,
            key,
            value,
            attention_mask,
            layer.scaling,
            sliding_window=layer.sliding_window,
            position_bias=relative,
            sinks=(leaves["sinks"] * 1).transpose(1, 2).unsqueeze(-1),
            position_ids=position_ids,
        )
        return out

    with torch.no_grad():
        attend()
    out = attend()
    (out.float() * weights).sum().backward()
    missing = [name for name, tensor in leaves.items() if tensor.grad is None]
    assert not missing, f"no gradient reached {missing}"
    return {"output": out.detach(), **{name: tensor.grad for name, tensor in leaves.items()}}


def _cache_entries() -> tuple[int, int]:
    """The compiled graphs Dynamo holds for FlexAttention's frame and the block mask's."""
    return len(_debug_get_cache_entry_list(flex_attention)), len(_debug_get_cache_entry_list(create_block_mask))


class _Switch(NamedTuple):
    """A kernel switch whose two settings must give equal values: its name in checks and metrics, its ``HALO_``
    variable, and whether this GPU's 16-bit Inkling-2-Mini calls take its on setting, read with it on."""

    name: str
    env: str
    takes_effect: Callable[[], bool]


_FORWARD_TILES_SWITCH = _Switch(
    "forward_tiles",
    FORWARD_TILES,
    lambda: kernel._resolve_kernel_options(torch.bfloat16, mini=True) is kernel._HOPPER_KERNEL_OPTIONS,
)
_BIAS_LAYOUT_SWITCH = _Switch("bias_layout", BIAS_LAYOUT, lambda: kernel._uses_natural_bias_layout(torch.bfloat16))


def _takes_effect(switch: _Switch) -> bool:
    with flag(switch.env, "1"):
        if switch.takes_effect():
            return True
    log(f"  {switch.env} takes no effect on this GPU; nothing to compare")
    return False


def check_switch_leaves_the_unwarmed_compiles_as_they_were(metrics: dict, switch: _Switch) -> None:
    """On Hopper, in one process with no warm-up: after a Dynamo reset each sequence and then the new point run, each
    point a training step's two calls in bf16, once with ``switch`` on and once off, the recompile limit raised so
    every compile counts. Each point compiles as many graphs on as off, and the flex and block-mask frames end each
    sequence holding as many: the switch adds no kind of call to what an unwarmed run compiles mid-run, so it brings
    it no nearer the recompile limit. The premise: each sequence's first point compiles. Where the switch takes no
    effect nothing is compared."""
    if not _takes_effect(switch):
        return
    counts: dict[tuple[str, str], tuple[list[int], tuple[int, int]]] = {}
    with mock.patch.object(torch._dynamo.config, "recompile_limit", 64), flag(ONE_CALL, "1"), flag(ROW_SPLIT, "1"):
        for setting in ("1", "0"):
            with flag(switch.env, setting):
                for name, sequence in _SEQUENCES.items():
                    torch._dynamo.reset()
                    compiled = []
                    for point in (*sequence, _NEW_POINT):
                        before = _graphs_compiled()
                        _mini_step(*point, torch.bfloat16)
                        compiled.append(_graphs_compiled() - before)
                    counts[(setting, name)] = (compiled, _cache_entries())
                    torch.cuda.empty_cache()
    failures = []
    for name in _SEQUENCES:
        on, off = counts[("1", name)], counts[("0", name)]
        log(f"  {name}: graphs per point and frames with {switch.env} on {on}, off {off}")
        metrics[f"{switch.name}_unwarmed_flex_graphs_{name}"] = on[1][0]
        assert on[0][0] and off[0][0], f"premise: {name}'s first point compiles"
        if on != off:
            failures.append(f"{name}: with {switch.env} on {on}, off {off}")
    assert not failures, f"{len(failures)} failure(s), the first: {failures[0]}"


def check_switch_hands_back_uncopied_gradients(
    switch: _Switch, names: tuple[str, ...], points: tuple[tuple[int, int], ...]
) -> None:
    """On Hopper, a bf16 training step of Inkling-2-Mini's attention at each of ``points`` with ``switch`` on and then
    off: on, the gradients of the inputs ``names`` reach the ``[rows, length, heads, width]`` tensors the layer views
    as heads contiguous; off, they arrive transposed, so the switch changes the layout the layer's backward reads.
    Where the switch takes no effect nothing is compared."""
    if not _takes_effect(switch):
        return
    failures = []
    with flag(ONE_CALL, "1"), flag(ROW_SPLIT, "1"):
        for point in points:
            arrived: dict[str, dict[str, bool]] = {"1": {}, "0": {}}
            for setting, layouts in arrived.items():
                with flag(switch.env, setting):
                    _mini_step(*point, torch.bfloat16, layouts)
            on, off = ({name: layouts[name] for name in names} for layouts in arrived.values())
            log(f"  {point}: contiguous with {switch.env} on {on}, off {off}")
            if not all(on.values()) or any(off.values()):
                failures.append(f"{point}: contiguous gradients on {on}, off {off}")
            torch.cuda.empty_cache()
    assert not failures, f"{len(failures)} failure(s), the first: {failures[0]}"


def _is_delta_reduction(autotuner: CachingAutotuner) -> bool:
    """Whether ``autotuner`` runs the attention backward's delta reduction: the persistent reduction over the head
    width that Inductor compiles outside the FlexAttention template and tunes by timing at its first launch."""
    hints = autotuner.size_hints or {}
    return "PERSISTENT_REDUCTION" in str(autotuner.heuristic_type) and hints.get("r0_") == MINI[2]


# XBLOCK 8 and 32 sum each row of a delta reduction in one order and XBLOCK 1 in another (one H200, launch configs
# forced on one graph), so two delta reductions give the same bits when their block sizes fall in one class.
_DELTA_CLASSES = {1: "XBLOCK 1", 8: "XBLOCK 8 or 32", 32: "XBLOCK 8 or 32"}


class _DeltaChoice(NamedTuple):
    """One delta reduction's first-launch timing: its ``size_hints`` rows, the XBLOCK it took and each candidate's
    milliseconds."""

    rows: int
    xblock: int
    milliseconds: dict[int, float]


@contextlib.contextmanager
def _delta_choices(choices: list[_DeltaChoice]):
    """Inside, each delta reduction's first-launch timing appends its ``_DeltaChoice`` to ``choices``."""
    benchmark = CachingAutotuner.benchmark_all_configs

    def timed(autotuner, *args, **kwargs):
        timings = benchmark(autotuner, *args, **kwargs)
        if _is_delta_reduction(autotuner):
            # As autotune_to_one_config picks: the first of the fastest.
            chosen = min(timings, key=timings.get)
            milliseconds = {launcher.config.kwargs["XBLOCK"]: ms for launcher, ms in timings.items()}
            choices.append(_DeltaChoice(autotuner.size_hints["x"], chosen.config.kwargs["XBLOCK"], milliseconds))
        return timings

    with mock.patch.object(CachingAutotuner, "benchmark_all_configs", timed):
        yield


def check_switch_keeps_the_delta_choice_and_the_values(metrics: dict, switch: _Switch) -> None:
    """On Hopper, after a Dynamo reset, Inkling-2-Mini's attention warmed in each dtype of the forward-tile cases with
    ``switch`` on, and again with it off, each warm-up in Inductor cache directories of its own (``fresh_cache``), so
    each setting compiles its graphs and times its backward's delta reductions anew at the same length. A delta
    reduction, which Inductor compiles outside the FlexAttention template, takes the fastest of its XBLOCK candidates
    at its first launch, and XBLOCK 1 sums a row in another order than 8 and 32: both settings' delta reductions take
    block sizes of one class (``_DELTA_CLASSES``), each logged with its candidates' times. Then every forward-tile case
    runs under ``error_on_recompile``, compiling nothing, as a training call and as a forward-only call with the
    switch on and then off: the output, the five input gradients and the forward-only output hold equal values;
    elements that differ only in the sign of zero go to ``metrics``. Values that differ while the classes differ are
    reported apart, as the timing's draw and not the switch's. The controls: the off setting's warm-up compiles graphs
    of its own, so the switch is a guard, and the comparison fails one ulp. Only the warm-up's length is timed: a
    first call at another length times its own. Where the switch takes no effect nothing is compared."""
    if not _takes_effect(switch):
        return
    choices: dict[str, list[_DeltaChoice]] = {"1": [], "0": []}
    warmed: dict[str, int] = {}
    failures: list[str] = []
    across_classes: list[str] = []
    zero_signs: Counter = Counter()
    last, compiled_after_warmup = None, 0
    dtypes = sorted({case.dtype for case in _FORWARD_TILE_CASES}, key=str)

    def both_passes(case: _Case) -> dict[str, torch.Tensor]:
        return {**_run_case(case), "forward_only": _run_case(case, train=False)["output"]}

    torch._dynamo.reset()
    with mock.patch.object(torch._dynamo.config, "recompile_limit", 64), flag(ROW_SPLIT, "1"), flag(ONE_CALL, "1"):
        for setting in ("1", "0"):
            before = _graphs_compiled()
            with flag(switch.env, setting), fresh_cache(), _delta_choices(choices[setting]):
                for dtype in dtypes:
                    _warm(MINI, dtype=dtype)
            warmed[setting] = _graphs_compiled() - before
        classes = {
            setting: sorted(
                (choice.rows, _DELTA_CLASSES.get(choice.xblock, f"XBLOCK {choice.xblock}")) for choice in made
            )
            for setting, made in choices.items()
        }
        one_class = classes["1"] == classes["0"]
        for case in _FORWARD_TILE_CASES:
            try:
                before = _graphs_compiled()
                with mock.patch.object(torch._dynamo.config, "error_on_recompile", True):
                    with flag(switch.env, "1"):
                        on = both_passes(case)
                    with flag(switch.env, "0"):
                        off = both_passes(case)
                compiled_after_warmup += _graphs_compiled() - before
            except Exception as error:  # noqa: BLE001 - one case's failure is reported with the rest
                failures.append(f"{case.label()}: {type(error).__name__}: {str(error)[:500]}")
                continue
            for name in off:
                difference, count = _value_difference(on[name], off[name])
                zero_signs[name] += count
                if difference is not None:
                    reported = failures if one_class else across_classes
                    reported.append(f"{case.label()}: {name} with {switch.env} on: {difference}")
            last = on
            del on, off
            torch.cuda.empty_cache()
    taken = {setting: sorted((choice.rows, choice.xblock) for choice in made) for setting, made in choices.items()}
    metrics[f"{switch.name}_delta_one_class"] = int(one_class)
    for setting, made in choices.items():
        for choice in made:
            log(
                f"  {switch.env}={setting}: delta reduction over {choice.rows} rows took XBLOCK {choice.xblock} of "
                f"{choice.milliseconds} ms"
            )
    metrics[f"{switch.name}_zero_sign_only"] = sum(zero_signs.values())
    metrics[f"{switch.name}_compiled_after_warmup"] = compiled_after_warmup
    log(
        f"  {len(_FORWARD_TILE_CASES)} cases, {len(failures)} failure(s); graphs the warm-ups compiled on "
        f"{warmed['1']}, off {warmed['0']}, past both {compiled_after_warmup}; frames {_cache_entries()}; zero signs "
        f"only {dict(zero_signs)}"
    )
    for failure in failures:
        log(f"    {failure}")
    for difference in across_classes:
        log(f"    with the delta reductions in different classes: {difference}")
    assert taken["1"] and taken["0"], f"premise: each setting timed its delta reductions, got {taken}"
    assert last is not None, "no case ran"
    assert warmed["0"], f"control: {switch.env} off ran the on setting's graphs, so the switch is no guard"
    assert compiled_after_warmup == 0, f"the cases compiled {compiled_after_warmup} graph(s) past the warm-ups"
    # The last case freezes the query and the relative logits.
    _check_the_comparison(last["key"])
    assert not failures, f"{len(failures)} failure(s), the first: {failures[0]}"
    assert one_class, (
        f"the delta reductions' block sizes fall in different classes, (rows, XBLOCK) on {taken['1']} and off "
        f"{taken['0']}: the bitwise condition does not hold in this run, so its {len(across_classes)} value "
        f"difference(s) say nothing of {switch.env}"
    )


@gpu_test_main(exact_world_size=1, prefix="inkling2_relative_flex", partial_state=False)
def run(ctx) -> dict:
    apply_inkling2_patches()
    register_inkling2_relative_flex()
    # Every check here holds FlexAttention's path, which Inkling-2-Mini's calls take with the kernel off.
    os.environ[ATTENTION_KERNEL] = "0"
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
    record_check(checks, "one_call_matches_per_row_calls", lambda: check_one_call_matches_per_row_calls(metrics))
    record_check(checks, "one_call_speed_and_memory", lambda: check_one_call_speed_and_memory(metrics))
    # These five reset Dynamo, so no graph an earlier check compiled stands in for the warm-up.
    record_check(
        checks, "capped_calls_stay_on_the_warmed_graphs", lambda: check_capped_calls_stay_on_the_warmed_graphs(metrics)
    )
    record_check(
        checks,
        "this_gpus_tiles_match_the_narrower_tiles",
        lambda: check_this_gpus_tiles_match_the_narrower_tiles(metrics),
    )
    record_check(
        checks,
        "hopper_forward_tiles_match_the_default_forward",
        lambda: check_hopper_forward_tiles_match_the_default_forward(metrics),
    )
    record_check(
        checks, "inkling2_runs_one_sliced_row_per_call", lambda: check_inkling2_runs_one_sliced_row_per_call(metrics)
    )
    record_check(
        checks,
        "forward_tiles_leave_the_unwarmed_compiles_as_they_were",
        lambda: check_switch_leaves_the_unwarmed_compiles_as_they_were(metrics, _FORWARD_TILES_SWITCH),
    )
    record_check(
        checks,
        "forward_tiles_keep_the_delta_choice_and_the_values",
        lambda: check_switch_keeps_the_delta_choice_and_the_values(metrics, _FORWARD_TILES_SWITCH),
    )
    record_check(
        checks,
        "bias_layout_hands_back_an_uncopied_gradient",
        lambda: check_switch_hands_back_uncopied_gradients(
            _BIAS_LAYOUT_SWITCH, ("relative",), ((1, 2051), (16, 1024))
        ),
    )
    record_check(
        checks,
        "bias_layout_keeps_the_delta_choice_and_the_values",
        lambda: check_switch_keeps_the_delta_choice_and_the_values(metrics, _BIAS_LAYOUT_SWITCH),
    )
    record_check(
        checks,
        "bias_layout_leaves_the_unwarmed_compiles_as_they_were",
        lambda: check_switch_leaves_the_unwarmed_compiles_as_they_were(metrics, _BIAS_LAYOUT_SWITCH),
    )
    return {"checks": checks, "metrics": metrics}


if __name__ == "__main__":
    run()
