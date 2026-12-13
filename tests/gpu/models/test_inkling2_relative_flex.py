#!/usr/bin/env python
"""Inkling 2 on ``inkling2_relative_flex``: the tiny model's logits and parameter gradients match the eager path on a
batch whose rows outrun the sliding window and the relative extent and one of which is left-padded, at 48 and at 300
tokens; a packed row of three documents scores each document as that document alone, in its logits and its gradients;
the tiny Inkling-2-Mini, whose looped layers run three times, does both at 48 tokens;
one Inkling-2-Small attention call at 8,192 tokens runs forward and backward faster and in less memory than eager;
at 2,048 tokens its bf16 gradients are no further from the fp64 eager attention's than the bf16 eager attention's.
Inkling-2-Small's and Inkling-2-Mini's layers make one FlexAttention call per batch row on the narrower tiles under
either setting of the one-call flag, in the values of each row run alone. Inkling-2-Mini's calls stay on FlexAttention
here, with Halo's relative-attention kernel off; the kernel has its own test."""

import contextlib
import functools
import os
import time
from collections import Counter
from typing import NamedTuple
from unittest import mock

import torch
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
from torch._dynamo.utils import counters as dynamo_counters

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
ONE_CALL = "HALO_INKLING2_FLEX_BATCH"
ATTENTION_KERNEL = "HALO_INKLING2_ATTENTION_KERNEL"
# Query and KV heads, head width and relative extent of Inkling-2-Mini's and Inkling-2-Small's attention.
MINI = (24, 8, 128, 1024)
SMALL = (48, 8, 128, 1024)
# The tiny models whose attention layers make the kernel calls of Inkling-2-Mini's and Inkling-2-Small's layers.
MINI_FAMILY = "inkling2_loop_text"
SMALL_FAMILY = "inkling2_text"
WINDOW = 1024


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
    """An attention layer of the tiny ``family`` model, the ``module`` of a kernel call, whose class decides whether
    the call may run the relative-attention kernel."""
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


def _warm(*geometries: tuple[int, int, int, int], mini: bool = True, dtype: torch.dtype = torch.bfloat16) -> None:
    """The load-time warm-up, for ``dtype`` attention calls of these heads, widths and relative extents on
    Inkling-2-Mini's layers, or with ``mini`` off on Inkling 2's, sliding and global alike."""
    windows = frozenset({WINDOW, None})
    calls = {kernel._WarmupCall(h, kv, d, e, d**-0.5, mini, windows) for h, kv, d, e in geometries}
    with mock.patch.object(kernel, "_warmup_calls", lambda model: calls):
        warm_inkling2_relative_flex_kernels(None, dtype=dtype, device=torch.device(DEV))


# Inkling-2-Small's and Inkling-2-Mini's calls: a batch past the relative extent, many rows short of a tile, batches
# at the window, at the longest row a tile case runs, padded, packed, with the relative logits frozen, and in fp32.
_ROW_CASES = tuple(
    case._replace(family=family)
    for family, heads in ((SMALL_FAMILY, SMALL), (MINI_FAMILY, MINI))
    for case in (
        _Case(heads, 3, 1025),
        _Case(heads, 16, 129, None),
        _Case(heads, 5, 1024),
        _Case(heads, 2, 1024),
        _Case(heads, 1, 4096, None),
        _Case(heads, 3, 1000, padding="left"),
        _Case(heads, 2, 129, padding="row"),
        _Case(heads, 1, 1500, documents=(700, 1, 799)),
        _Case(heads, 3, 1024, None, frozen="b"),
        _Case(heads, 2, 129, None, dtype=torch.float32),
    )
)


def check_flex_runs_one_sliced_row_per_call(metrics: dict) -> None:
    """After a fresh warm-up of Inkling-2-Small's and Inkling-2-Mini's attention, every case runs each batch row
    alone, then the batch under each setting of the one-call flag: each setting makes one FlexAttention call per row on
    the narrower tiles (FlexAttention's defaults in fp32), behind the same autograd nodes as the other and no split,
    and gives the rows' output and five input gradients in equal values; elements that differ only in the sign of zero,
    and the graphs the batches compile past the rows alone, go to ``metrics``. The control: the comparison fails one
    ulp."""
    failures: list[str] = []
    zero_signs: Counter = Counter()
    calls: list[tuple[int, dict | None]] = []
    compiled_flex = kernel._compiled_flex

    def counted(query, key, value, **kwargs):
        calls.append((query.shape[0], kwargs["kernel_options"]))
        return compiled_flex(query, key, value, **kwargs)

    def under_each_setting(case: _Case) -> dict[str, tuple[list, Counter, dict]]:
        runs = {}
        for one_call in ("1", "0"):
            calls.clear()
            nodes: Counter = Counter()
            with flag(ONE_CALL, one_call):
                result = _run_case(case, nodes=nodes)
            runs[one_call] = (list(calls), nodes, result)
        return runs

    last, compiled_past_rows_alone = None, 0
    torch._dynamo.reset()
    with (
        mock.patch.object(torch._dynamo.config, "recompile_limit", 64),
        mock.patch.object(kernel, "_compiled_flex", counted),
    ):
        _warm(SMALL, mini=False)
        _warm(MINI)
        for case in _ROW_CASES:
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
            first_nodes = runs["1"][1]
            for one_call, (setting_calls, nodes, result) in runs.items():
                label = f"{case.label()} one call {one_call}"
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
            last = runs["1"][2]
            del alone, rows, runs
            torch.cuda.empty_cache()
    metrics["flex_rows_zero_sign_only"] = sum(zero_signs.values())
    metrics["flex_graphs_compiled_past_rows_alone"] = compiled_past_rows_alone
    log(
        f"  {len(_ROW_CASES)} cases under both one-call settings, {len(failures)} failure(s); graphs compiled past "
        f"the rows alone {compiled_past_rows_alone}; zero signs only {dict(zero_signs)}"
    )
    for failure in failures:
        log(f"    {failure}")
    assert last is not None, "no case ran"
    _check_the_comparison(last["query"])
    assert not failures, f"{len(failures)} failure(s), the first: {failures[0]}"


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
    # It resets Dynamo, so no graph an earlier check compiled stands in for the warm-up.
    record_check(checks, "flex_runs_one_sliced_row_per_call", lambda: check_flex_runs_one_sliced_row_per_call(metrics))
    return {"checks": checks, "metrics": metrics}


if __name__ == "__main__":
    run()
