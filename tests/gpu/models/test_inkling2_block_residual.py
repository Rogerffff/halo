#!/usr/bin/env python
"""Inkling 2's block attention residual at Inkling-2-Small's width (4608), over the eight finished blocks of the final
residual, 8,192 tokens, one and three queries: the matmul forward matches upstream's residual and peaks no higher, and
with the query frozen Small's residual keeps it and plain autograd. At Inkling-2-Mini's width (2304), with the query
frozen and the small matmuls on cuBLAS, the kernel path gives plain autograd's outputs and gradients bit for bit, on
every call Mini makes and over its
final residual's four finished blocks in no more memory, a lone query's outer products in the kernels, a later
pass's message reads sharing one norm and the forward handing its norm factor to the backward and reading its sources
in place. Then tiny Inkling-2-Mini end to end, bit for bit against the knob-off step: the LoRA row's trainable set on
the kernels, a trained query on plain autograd, decoding, row shapes, the three checkpointing settings and FSDP2, each
with a planted fault; and tiny Inkling-2-Small, whose residuals never reach the kernel path. Another GPU skips: the
kernels serve Hopper alone."""

import contextlib
import copy
import os
import sys
import time
from types import SimpleNamespace
from unittest import mock

import torch
import yaml
from peft import LoraConfig, get_peft_model
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.fsdp import fully_shard
from torch.distributed.tensor import DTensor
from transformers.models.inkling2.modeling_inkling2 import Inkling2BlockAttentionResidual
from transformers.models.inkling2_loop.modeling_inkling2_loop import (
    Inkling2LoopBlockAttentionResidual,
    Inkling2LoopMessageAttentionResidual,
)

from halo.hardware import is_hopper_gpu
from halo.kernels.block_attention_residual import OuterProductFactors
from halo.models.families import inkling2 as inkling2_family
from halo.models.families import inkling2_block_residual
from halo.models.families.inkling2 import (
    UPSTREAM_BLOCK_ATTENTION_RESIDUAL_FORWARD,
    _block_attention_residual_forward,
    _block_attention_residual_kernel_forward,
    _message_attention_residual_forward,
    apply_inkling2_patches,
)
from halo.models.families.inkling2_block_residual import attend_with_kernel_backward, attention_residual_backward
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import fro_rel_err
from tests.common.rank_log import log
from tests.common.repo import REPO_ROOT
from tests.common.tiny_models import TINY_MOE_FAMILIES, TINY_MOE_VLM_FAMILIES, tiny_family_model
from tests.cpu.models.block_attention_residual_reference import expected_backwards
from tests.cpu.models.inkling2_excitation import excite_fused_paths

DEV = "cuda"
HIDDEN, BLOCKS, TOKENS = 4608, 8, 8192
# Inkling-2-Mini's width and the finished blocks of its final residual, one per six of its 24 layers.
MINI_HIDDEN, MINI_BLOCKS = 2304, 4
# Inkling-2-Mini's looped decoder layers, 6 to 17, and one of them by its index in that span, whose message read
# takes the previous pass's blocks.
MINI_LOOP_SPAN, MINI_LOOP_LAYER = (6, 18), 2
KNOB = "HALO_ATTENTION_RESIDUAL_KERNELS"
SHARED_KNOB = "HALO_ATTENTION_RESIDUAL_SHARED_MESSAGE_NORM"
FACTOR_KNOB = "HALO_ATTENTION_RESIDUAL_SAVED_NORM_FACTOR"
IN_PLACE_KNOB = "HALO_ATTENTION_RESIDUAL_IN_PLACE_SOURCES"
SMALL_MATMUL_KNOB = "HALO_ATTENTION_RESIDUAL_SMALL_MATMULS"
LORA_ROW = REPO_ROOT / "examples/sft/inkling2/inkling2-mini-1gpu-lora.yaml"
_LORA_RANK = 4
# Two tokens at least, the first target being the second token; decoding runs the one-token rows.
ROW_SHAPES = ((2, 2), (3, 7), (5, 37), (7, 37))


def knob(value: str):
    """The kernels' knob at ``value``, the small matmuls on cuBLAS: their fixed order on Hopper leaves plain
    autograd's bits, which every check here holds the kernel path to."""
    return mock.patch.dict(os.environ, {KNOB: value, SMALL_MATMUL_KNOB: "0"})


@contextlib.contextmanager
def kernel_backwards(fault=None):
    """Record each backward of the kernel path, its query and source counts and whether the kernels formed its outer
    products; ``fault`` stands in for the backward."""
    record = SimpleNamespace(queries=[], sources=[], formed=[])
    backward = fault or attention_residual_backward
    products = inkling2_block_residual.norm_gradient_products

    def recorded_backward(grad_out, stacked, normed, weights, queries, *args, **kwargs):
        record.queries.append(queries.shape[0])
        record.sources.append(stacked.shape[-2])
        return backward(grad_out, stacked, normed, weights, queries, *args, **kwargs)

    def recorded_products(stacked, normed_grad, *logits_term):
        record.formed.append(isinstance(normed_grad, OuterProductFactors))
        return products(stacked, normed_grad, *logits_term)

    with (
        mock.patch.object(inkling2_block_residual, "attention_residual_backward", recorded_backward),
        mock.patch.object(inkling2_block_residual, "norm_gradient_products", recorded_products),
    ):
        yield record


def _assert_outer_products(record, label: str) -> None:
    """At full fp32 precision each lone query's backward over two sources or more forms its outer products in the
    kernels; no other does. Red when the rule's dispatch is lost or widened; it shows the bitwise checks ran those
    products."""
    outer = not torch.backends.cuda.matmul.allow_tf32
    expected = [
        queries == 1 and sources > 1 and outer for queries, sources in zip(record.queries, record.sources, strict=True)
    ]
    assert record.formed == expected, f"{label}: outer products formed {record.formed}, expected {expected}"


def _bits(t: torch.Tensor) -> torch.Tensor:
    """``t``'s bit patterns, under which a -0 and a +0 differ, as ``torch.equal`` does not tell them."""
    return t.view({8: torch.int64, 4: torch.int32, 2: torch.int16}[t.element_size()])


def _same_bits(got: torch.Tensor | None, want: torch.Tensor | None) -> bool:
    if got is None or want is None:
        return got is want
    return got.dtype == want.dtype and got.shape == want.shape and torch.equal(_bits(got), _bits(want))


def _scored(forward, module, block_states, partial, probe):
    """``(outputs, input gradients, seconds, peak GiB above the inputs)`` of one forward and backward."""
    block_states.grad = partial.grad = None
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    start = time.perf_counter()
    outputs = torch.stack(forward(module, block_states, partial))
    (outputs * probe).sum().backward()
    torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    peak = (torch.cuda.max_memory_allocated() - base) / 2**30
    return outputs.detach(), (block_states.grad.float(), partial.grad.clone()), seconds, peak


def _wide_residual(num_queries: int, *, frozen: bool, mini: bool = False):
    """Small's widest residual, or Mini's, its inputs (the finished blocks in the run dtype, the partial block in fp32)
    and a probe."""
    cls, hidden, blocks = (
        (Inkling2LoopBlockAttentionResidual, MINI_HIDDEN, MINI_BLOCKS)
        if mini
        else (Inkling2BlockAttentionResidual, HIDDEN, BLOCKS)
    )
    config = SimpleNamespace(hidden_size=hidden, _attn_implementation="eager")
    module = cls(config, num_queries=num_queries).to(DEV)
    generator = torch.Generator(device=DEV).manual_seed(num_queries)
    torch.nn.init.normal_(module.query, std=1.0, generator=generator)
    module.requires_grad_(not frozen)
    block_states = torch.randn(
        1, TOKENS, blocks, hidden, device=DEV, dtype=torch.bfloat16, generator=generator
    ).requires_grad_()
    partial = torch.randn(1, TOKENS, hidden, device=DEV, generator=generator).requires_grad_()
    probe = torch.randn(num_queries, 1, TOKENS, hidden, device=DEV, generator=generator)
    return module, block_states, partial, probe


def check_matches_upstream_in_no_more_memory(num_queries: int) -> None:
    """A trained query keeps the matmul form, so the toolkit forward here is the matmul one."""
    module, block_states, partial, probe = _wide_residual(num_queries, frozen=False)
    runs = {}
    for name, forward in (
        ("upstream", UPSTREAM_BLOCK_ATTENTION_RESIDUAL_FORWARD),
        ("toolkit", _block_attention_residual_forward),
    ):
        _scored(forward, module, block_states, partial, probe)
        runs[name] = _scored(forward, module, block_states, partial, probe)
    upstream, toolkit = runs["upstream"], runs["toolkit"]
    log(
        f"  {num_queries} queries, {TOKENS:,} tokens fwd+bwd: upstream {upstream[2] * 1e3:.1f} ms / {upstream[3]:.2f} "
        f"GiB peak, toolkit {toolkit[2] * 1e3:.1f} ms / {toolkit[3]:.2f} GiB peak"
    )
    torch.testing.assert_close(toolkit[0], upstream[0], rtol=1e-4, atol=1e-4)
    # The block states' gradient is bf16: the two fp32 sums round to neighbouring values.
    torch.testing.assert_close(toolkit[1][0], upstream[1][0], rtol=1e-2, atol=2e-2)
    torch.testing.assert_close(toolkit[1][1], upstream[1][1], rtol=1e-4, atol=1e-4)
    assert toolkit[3] <= upstream[3], (
        f"the toolkit residual peaks {(toolkit[3] - upstream[3]) * 2**30:,.0f} bytes above upstream's "
        f"{upstream[3]:.2f} GiB"
    )


def _zero_query_backward(grad_out, stacked, normed, weights, queries, rstd, **kwargs):
    """The planted fault: the backward reads zero queries, which drop the logits' term of every gradient."""
    return attention_residual_backward(grad_out, stacked, normed, weights, torch.zeros_like(queries), rstd, **kwargs)


def check_a_frozen_query_keeps_autograds_bits_on_the_kernels(num_queries: int) -> None:
    """M7. Mini's widest residual with the query frozen: the kernel path's outputs and input gradients are the matmul
    form's under plain autograd bit for bit, both match upstream's and the kernel path peaks no higher. Red when the
    frozen residual leaves the kernels (no backward run), a value or a gradient moves or the peak rises; the planted
    zero query in the backward must move the gradients. Upstream's Inkling 2 forward is Mini's line for line."""
    module, block_states, partial, probe = _wide_residual(num_queries, frozen=True, mini=True)
    runs = {}
    for name, forward, mode in (
        ("upstream", UPSTREAM_BLOCK_ATTENTION_RESIDUAL_FORWARD, "0"),
        ("matmul", _block_attention_residual_kernel_forward, "0"),
        ("kernel", _block_attention_residual_kernel_forward, "1"),
    ):
        with knob(mode), kernel_backwards() as record:
            _scored(forward, module, block_states, partial, probe)
            runs[name] = _scored(forward, module, block_states, partial, probe)
        expected = 2 if mode == "1" else 0
        assert len(record.queries) == expected, f"{name}: {len(record.queries)} kernel backwards"
        _assert_outer_products(record, name)
    upstream, matmul, kernel = runs["upstream"], runs["matmul"], runs["kernel"]
    log(
        f"  frozen, {num_queries} queries: matmul {matmul[2] * 1e3:.1f} ms / {matmul[3]:.2f} GiB, kernel backward "
        f"{kernel[2] * 1e3:.1f} ms / {kernel[3]:.2f} GiB"
    )
    assert _same_bits(kernel[0], matmul[0]), "the kernel path moved a forward value off the matmul form"
    for label, got, want in zip(("blocks'", "partial block's"), kernel[1], matmul[1], strict=True):
        assert _same_bits(got, want), f"the kernel path moved the {label} gradient off autograd's"
    torch.testing.assert_close(matmul[0], upstream[0], rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(matmul[1][0], upstream[1][0], rtol=1e-2, atol=2e-2)
    torch.testing.assert_close(matmul[1][1], upstream[1][1], rtol=1e-4, atol=1e-4)
    assert kernel[3] <= matmul[3], f"the kernel path peaks at {kernel[3]:.2f} GiB, the matmul form at {matmul[3]:.2f}"
    with knob("1"), kernel_backwards(_zero_query_backward):
        planted = _scored(_block_attention_residual_kernel_forward, module, block_states, partial, probe)
    assert fro_rel_err(planted[1][0], matmul[1][0]) > 1e-2, "control: a zero query in the backward matched autograd"


# Each residual call Inkling-2-Mini makes, (queries, sources): a sublayer input over up to four finished blocks and the
# partial one, a looped layer's attention input with three queries, and the message read's four over the previous
# pass's blocks.
MINI_CALLS = (
    *((1, sources) for sources in range(1, 6)),
    *((3, sources) for sources in range(2, 6)),
    *(("message", sources) for sources in range(2, 6)),
)
MINI_CALL_TOKENS = 1024


def _mini_call(
    kind,
    sources: int,
    partial_dtype: torch.dtype,
    *,
    offset_gradient: bool = False,
    saturated: bool = False,
    needs=(True, True),
    fault=None,
):
    """Outputs, input gradients and the backwards' record of one of Mini's calls through its patched forward at the
    knob's value: bf16 blocks, the message read's a slice of a wider stack, the partial block in ``partial_dtype``,
    each leaf taking a gradient as ``needs`` says. ``offset_gradient`` hands the caller's gradient as a view 4 bytes
    into a buffer. ``saturated`` scales the queries so the softmax saturates, many weights underflowing to zero, and
    makes some of the caller's gradient rows zero, -0 or 1e-30 times their values. ``fault`` stands in for the
    backward."""
    generator = torch.Generator(device=DEV).manual_seed(sources)
    if kind == "message":
        start, end = MINI_LOOP_SPAN
        config = SimpleNamespace(
            hidden_size=MINI_HIDDEN,
            loop_layer_index_start=start,
            loop_layer_index_end=end,
            _attn_implementation="eager",
        )
        module, skipped = Inkling2LoopMessageAttentionResidual(config).to(DEV), 2
    else:
        config = SimpleNamespace(hidden_size=MINI_HIDDEN, _attn_implementation="eager")
        module, skipped = Inkling2LoopBlockAttentionResidual(config, num_queries=kind).to(DEV), 0
    torch.nn.init.normal_(module.query, std=100.0 if saturated else 1.0, generator=generator)
    module.to(torch.bfloat16).requires_grad_(False)
    shape = (1, MINI_CALL_TOKENS, sources - 1 + skipped, MINI_HIDDEN)
    stack = torch.randn(shape, device=DEV, generator=generator, dtype=torch.bfloat16).requires_grad_(needs[0])
    partial = torch.randn(1, MINI_CALL_TOKENS, MINI_HIDDEN, device=DEV, generator=generator).to(partial_dtype)
    partial.requires_grad_(needs[1])
    blocks = stack[..., skipped:, :]
    with kernel_backwards(fault) as record:
        if kind == "message":
            outputs = (_message_attention_residual_forward(module, blocks, partial, MINI_LOOP_LAYER),)
        else:
            outputs = _block_attention_residual_kernel_forward(module, blocks, partial)
        grads = []
        for output in outputs:
            grad = torch.randn(output.numel() + offset_gradient, device=DEV, generator=generator)
            grad = grad[int(offset_gradient) :].view(output.shape)
            if saturated:
                rows = grad.view(-1, MINI_HIDDEN)
                rows[::7] = 0.0
                rows[3::7] = -0.0
                rows[5::7] *= 1e-30
            grads.append(grad)
        torch.autograd.backward(outputs, grads)
    return torch.stack([o.detach() for o in outputs]), stack.grad, partial.grad, record


def _mini_call_cases() -> list[tuple[str, tuple, dict]]:
    """``(label, arguments, options)`` of each call ``check_minis_calls_keep_autograds_bits_on_the_kernels`` runs."""
    cases = []
    for kind, sources in MINI_CALLS:
        for partial_dtype in (torch.bfloat16, torch.float32):
            for offset in (False, True) if kind == 1 else (False,):
                options = {"offset_gradient": offset}
                cases.append(
                    (
                        f"{kind} queries, {sources} sources, {partial_dtype}, {options}",
                        (kind, sources, partial_dtype),
                        options,
                    )
                )
        for options in ({"saturated": True}, {"needs": (False, True)}, {"needs": (True, False)}):
            cases.append((f"{kind} queries, {sources} sources, {options}", (kind, sources, torch.float32), options))
    return cases


def check_minis_calls_keep_autograds_bits_on_the_kernels() -> None:
    """Each residual call Inkling-2-Mini makes, at its width on 1,024 tokens, bf16 throughout or with the fp32 partial
    block the MLP input hands it, a lone query's gradient fresh or 4 bytes off an aligned buffer, a saturated softmax
    beside zero, -0 and tiny gradient rows, and either input frozen: the kernel path's outputs and input gradients are
    plain autograd's bit for bit, with one backward per call, a lone query's outer products in the kernels on Hopper.
    Red when CUDA rounds the kernel path apart from autograd (a matmul handed another layout picks another cuBLAS
    kernel; a kernel step fused or written apart; cuBLAS rounding a lone query's products otherwise). The control runs
    the backward with zero queries, which must move the gradients."""
    failures = []
    for label, arguments, options in _mini_call_cases():
        with knob("0"):
            plain = _mini_call(*arguments, **options)
        with knob("1"):
            fused = _mini_call(*arguments, **options)
        assert not plain[3].queries and len(fused[3].queries) == 1, f"{label}: {fused[3].queries} kernel backwards"
        _assert_outer_products(fused[3], label)
        failures += [
            f"{label}: {name}"
            for name, got, want in zip(
                ("outputs", "blocks' gradient", "partial's gradient"), fused[:3], plain[:3], strict=True
            )
            if not _same_bits(got, want)
        ]
    assert not failures, f"{len(failures)} differences, first {failures[:4]}"
    with knob("0"):
        plain = _mini_call(3, 5, torch.float32)
    with knob("1"):
        planted = _mini_call(3, 5, torch.float32, fault=_zero_query_backward)
    assert not _same_bits(planted[1], plain[1]), "control: a zero query in the backward left the gradients equal"


def check_the_forward_hands_its_norm_factor_over_on_hopper() -> None:
    """A. The kernel path's forward writes the norm out and saves its factor, and reads the sources in place: it
    saves the finished blocks and the partial block, which the caller holds anyway, beside the norm, the factor, the
    weights and the queries, six tensors. With ``HALO_ATTENTION_RESIDUAL_IN_PLACE_SOURCES=0`` it saves their fp32 stack
    in place of the two, five; with ``HALO_ATTENTION_RESIDUAL_SAVED_NORM_FACTOR=0`` the stack, the norm, the weights
    and the queries, four, and the backward recomputes the factor. Outputs and input gradients are plain autograd's bit
    for bit each way, on Mini's lone-query, three-query and message calls at its width, whose layouts the kernels read
    in place. Red when a knob stops turning its part off, or a bit moves."""
    failures = []
    for kind, sources in ((1, 5), (3, 3), ("message", 2)):
        with knob("0"):
            plain = _mini_call(kind, sources, torch.float32)
        for saved, in_place in (("1", "1"), ("1", "0"), ("0", "1")):
            packed = []
            with (
                knob("1"),
                mock.patch.dict(os.environ, {FACTOR_KNOB: saved, IN_PLACE_KNOB: in_place}),
                torch.autograd.graph.saved_tensors_hooks(lambda t: packed.append(t) or t, lambda t: t),
            ):
                fused = _mini_call(kind, sources, torch.float32)
            label = f"{kind} queries, {sources} sources, {FACTOR_KNOB}={saved}, {IN_PLACE_KNOB}={in_place}"
            expected = {("1", "1"): 6, ("1", "0"): 5}.get((saved, in_place), 4)
            if len(packed) != expected:
                failures.append(f"{label}: {len(packed)} tensors saved, expected {expected}")
            failures += [
                f"{label}: {name}"
                for name, got, want in zip(
                    ("outputs", "blocks' gradient", "partial's gradient"), fused[:3], plain[:3], strict=True
                )
                if not _same_bits(got, want)
            ]
    assert not failures, f"{len(failures)} failures, first {failures[:4]}"


def check_a_passs_message_reads_share_one_norm() -> None:
    """D. A later pass's twelve message reads at Mini's width on 1,024 tokens, every looped layer's off one bf16 block
    stack and bf16 partial block in upstream's order: shared, they normalize once and save, and leave allocated after
    the forward, eleven norms fewer than when each read normalizes its own, and eleven fp32 stacks of the sources
    fewer where the forward stacks them rather than read them in place; outputs and input gradients are the knob-off
    pass's bit for bit either way, with one kernel backward per read. Red when the reads stop sharing (count, saved
    bytes, allocated bytes), a read saves a stack it reads in place, or a shared read moves a bit."""
    start, end = MINI_LOOP_SPAN
    config = SimpleNamespace(
        hidden_size=MINI_HIDDEN, loop_layer_index_start=start, loop_layer_index_end=end, _attn_implementation="eager"
    )
    generator = torch.Generator(device=DEV).manual_seed(12)
    module = Inkling2LoopMessageAttentionResidual(config).to(DEV)
    torch.nn.init.normal_(module.query, generator=generator)
    module.to(torch.bfloat16).requires_grad_(False)
    stack = torch.randn(1, MINI_CALL_TOKENS, 3, MINI_HIDDEN, device=DEV, generator=generator, dtype=torch.bfloat16)
    partial = torch.randn(1, MINI_CALL_TOKENS, MINI_HIDDEN, device=DEV, generator=generator, dtype=torch.bfloat16)
    probe = torch.randn(end - start, 1, MINI_CALL_TOKENS, 4, MINI_HIDDEN, device=DEV, generator=generator)
    normalize = inkling2_block_residual._normalized_sources
    runs = {}
    for label, mode, shared in (("knob off", "0", "1"), ("shared", "1", "1"), ("per read", "1", "0")):
        leaves = [t.detach().clone().requires_grad_() for t in (stack, partial)]
        # One slice for the pass, as upstream's loop takes the previous pass's blocks once.
        blocks = leaves[0][..., 2:, :]
        norms = []

        def counted(*args):
            norms.append(args[0])
            return normalize(*args)

        saved = []
        with (
            knob(mode),
            mock.patch.dict(os.environ, {SHARED_KNOB: shared}),
            mock.patch.object(inkling2_block_residual, "_normalized_sources", counted),
            kernel_backwards() as record,
        ):
            torch.cuda.synchronize()
            base = torch.cuda.memory_allocated()
            with torch.autograd.graph.saved_tensors_hooks(lambda t: saved.append(t) or t, lambda t: t):
                outputs = torch.stack(
                    [
                        _message_attention_residual_forward(module, blocks, leaves[1], layer)
                        for layer in range(end - start)
                    ]
                )
            held = torch.cuda.memory_allocated() - base
            (outputs * probe).sum().backward()
        storages = {t.untyped_storage().data_ptr(): t.untyped_storage().nbytes() for t in saved}
        skipped = {t.untyped_storage().data_ptr() for t in (*leaves, module.query)}
        saved_bytes = sum(nbytes for pointer, nbytes in storages.items() if pointer not in skipped)
        runs[label] = SimpleNamespace(
            values=(outputs.detach(), leaves[0].grad, leaves[1].grad),
            norms=len(norms),
            backwards=len(record.queries),
            saved=saved_bytes,
            held=held,
        )
    # Two rows a token: the fp32 norm; the norm factor the forward hands over; and the fp32 stack of the sources where
    # the forward does not read them in place (it reads them in place unless the knob is off).
    in_place = inkling2_block_residual._in_place_sources_reason() is None
    width = (1 if in_place else 2) * MINI_HIDDEN + inkling2_block_residual._saves_norm_factor()
    norm_bytes = MINI_CALL_TOKENS * 2 * width * 4
    reads = end - start
    weights_bytes = MINI_CALL_TOKENS * 2 * 4 * 4
    expected = {"shared": norm_bytes + reads * weights_bytes, "per read": reads * (norm_bytes + weights_bytes)}
    log(
        f"  a pass's message reads save {runs['shared'].saved / 2**20:.1f} MiB shared, "
        f"{runs['per read'].saved / 2**20:.1f} MiB per read; allocated after the forward "
        f"{runs['shared'].held / 2**20:.1f}, {runs['per read'].held / 2**20:.1f} and "
        f"{runs['knob off'].held / 2**20:.1f} MiB under plain autograd"
    )
    assert [runs[label].norms for label in ("shared", "per read")] == [1, reads], "normalizations, shared and per read"
    assert runs["shared"].backwards == runs["per read"].backwards == reads, "kernel backwards"
    assert runs["knob off"].backwards == 0, "kernel backwards with the knob off"
    assert {label: runs[label].saved for label in expected} == expected, "bytes saved for the backwards"
    # The allocator may hand a tensor a cached block up to 1 MiB larger than it asked for, at most once per stack or
    # norm of either run.
    spared = runs["per read"].held - runs["shared"].held
    assert abs(spared - (reads - 1) * norm_bytes) <= 2 * reads * 2**20, f"sharing spared {spared:,} bytes"
    for label in ("shared", "per read"):
        for name, got, want in zip(
            ("messages", "blocks'", "partial's"), runs[label].values, runs["knob off"].values, strict=True
        ):
            assert _same_bits(got, want), f"{label}: the {name} moved off the knob-off pass"


def check_smalls_frozen_residual_keeps_plain_autograd(num_queries: int) -> None:
    """Small's widest residual with the query frozen, called through its class: with the knob on it runs no kernel
    backward, and its outputs and input gradients are the knob-off call's bit for bit. Red when Small's class takes the
    kernel path, whose backward M7 counts under the same instrument."""
    module, block_states, partial, probe = _wide_residual(num_queries, frozen=True)
    runs = {}
    for mode in ("0", "1"):
        with knob(mode), kernel_backwards() as record:
            runs[mode] = _scored(torch.nn.Module.__call__, module, block_states, partial, probe)
        assert not record.queries, f"knob {mode}: {len(record.queries)} kernel backwards on Small's residual"
    on, off = runs["1"], runs["0"]
    assert _same_bits(on[0], off[0]), "the knob moved an output of Small's residual"
    assert all(_same_bits(a, b) for a, b in zip(on[1], off[1], strict=True)), "the knob moved an input gradient"


def _tiny_mini(*, composite: bool = True) -> torch.nn.Module:
    torch.manual_seed(0)
    family = TINY_MOE_VLM_FAMILIES["inkling2_loop"] if composite else TINY_MOE_FAMILIES["inkling2_loop_text"]
    model = tiny_family_model(family)
    excite_fused_paths(model)
    return model.to(DEV)


def _row_lora_model(dtype: torch.dtype = torch.float32) -> torch.nn.Module:
    """Tiny Mini in ``dtype`` with the LoRA SFT row's trainable set: adapters on the targets its config names, every
    base parameter, the queries among them, frozen."""
    targets = yaml.safe_load(LORA_ROW.read_text())["lora_target_modules"]
    torch.manual_seed(1)
    model = get_peft_model(_tiny_mini(), LoraConfig(r=_LORA_RANK, target_modules=targets, init_lora_weights=False))
    assert not any(p.requires_grad for n, p in model.named_parameters() if n.endswith(".query"))
    return model.to(dtype)


def _batch(text_config, rows=(2, 37), *, packed: bool = False) -> dict:
    generator = torch.Generator().manual_seed(rows[0] * 100 + rows[1])
    input_ids = torch.randint(0, text_config.vocab_size, rows, generator=generator).to(DEV)
    batch = {"input_ids": input_ids, "labels": input_ids}
    if packed:
        # Two documents in one row (the layout packing hands the model), positions restarting at the second.
        cut = rows[1] // 2
        positions = torch.cat([torch.arange(cut), torch.arange(rows[1] - cut)]).expand(rows[0], -1)
        batch["position_ids"] = positions.to(DEV)
    return batch


def _loss_and_grads(model, batch: dict, mode: str, *, fault=None):
    """Loss, gradients of the trainable parameters and the kernel backwards' record of one step under the knob at
    ``mode``; ``fault`` replaces the backward."""
    model.zero_grad(set_to_none=True)
    with knob(mode), kernel_backwards(fault) as record:
        loss = model(**batch, use_cache=False).loss
        loss.backward()
    grads = {
        name: (p.grad.full_tensor() if isinstance(p.grad, DTensor) else p.grad).detach().clone()
        for name, p in model.named_parameters()
        if p.grad is not None
    }
    return loss.item(), grads, record


def _moved_gradients(run, reference) -> list[str]:
    assert run[1].keys() == reference[1].keys(), sorted(run[1].keys() ^ reference[1].keys())
    return [name for name, grad in reference[1].items() if not _same_bits(run[1][name], grad)]


def _assert_bitwise(run, reference, label: str) -> None:
    """The loss and every gradient bit for bit: the kernel path's forward is the knob-off one, its backward
    autograd's."""
    assert run[0] == reference[0], f"{label}: loss {run[0]!r} where the knob off gives {reference[0]!r}"
    moved = _moved_gradients(run, reference)
    assert not moved, f"{label}: {len(moved)} gradients moved off the knob-off step, first {moved[:3]}"


def _assert_kernel_step(run, expected: int, label: str) -> None:
    """``expected`` kernel backwards, each lone query's outer products formed as the rule says."""
    assert len(run[2].queries) == expected, f"{label}: {len(run[2].queries)} of {expected} calls ran the kernels"
    assert 1 in run[2].queries, f"{label}: no lone-query call reached the kernels"
    _assert_outer_products(run[2], label)


def _assert_fault_is_caught(run, reference, label: str) -> None:
    assert _moved_gradients(run, reference), f"control {label}: a zero query in the backward moved no gradient"


def check_the_lora_row_runs_every_residual_on_the_kernels(dtype: torch.dtype):
    """M1/M2. Every residual call of the LoRA row's step runs its backward on the kernels, as many as the config
    implies, and the loss and the adapter gradients are the knob-off step's bit for bit, in fp32 and in the row's
    bf16. Red when dispatch is lost (count), a call runs under autocast or with a trained query (count), the forward
    moves (loss) or the backward rounds apart from autograd (gradients); the planted zero query is the control."""
    model = _row_lora_model(dtype)
    batch = _batch(model.config.text_config)
    stock, fused = _loss_and_grads(model, batch, "0"), _loss_and_grads(model, batch, "1")
    assert not stock[2].queries, f"the knob off ran {len(stock[2].queries)} kernel backwards"
    _assert_kernel_step(fused, expected_backwards(model.config.text_config), f"lora row, {dtype}")
    assert any("lora_B" in name and g.abs().sum() > 0 for name, g in fused[1].items()), "no adapter gradient"
    _assert_bitwise(fused, stock, f"lora row, {dtype}")
    _assert_fault_is_caught(_loss_and_grads(model, batch, "1", fault=_zero_query_backward), stock, "lora row")


def check_a_trained_query_keeps_the_matmul_form():
    """M3. The tiny model as built trains every parameter, the queries among them: no call reaches the kernels and the
    step is bitwise the knob-off step, query gradients included. The control forces the dispatch, which must fail
    loudly (the kernel path refuses a query that takes a gradient)."""
    model = _tiny_mini()
    batch = _batch(model.config.text_config)
    stock, on = _loss_and_grads(model, batch, "0"), _loss_and_grads(model, batch, "1")
    assert not on[2].queries, f"{len(on[2].queries)} calls with a trained query ran the kernels"
    assert any(name.endswith(".query") for name in on[1]), "no query gradient"
    _assert_bitwise(on, stock, "trained query")
    with mock.patch.object(inkling2_family, "is_attention_residual_fusable", return_value=True):
        try:
            _loss_and_grads(model, batch, "1")
        except ValueError as error:
            assert "no gradient for a residual's queries" in str(error)
        else:
            raise AssertionError("control: a forced dispatch with a trained query ran")


def _nudged_entry(module, blocks, partial, loop_layer_idx=None):
    """The planted fault of a forward check: the kernel path's values a few ulp off."""
    return attend_with_kernel_backward(module, blocks, partial, loop_layer_idx) * (1 + 2**-20)


def check_decoding_with_a_cache_matches():
    """M4. Greedy decoding with the KV cache under no-grad takes the kernel path and gives bitwise the knob-off tokens
    and per-step logits. Red when the path fails under no-grad or inference mode or moves a value; the control nudges
    its output by a few ulp, which must move the logits."""
    model = _row_lora_model().eval()
    prompt = _batch(model.config.text_config, (2, 9))["input_ids"]

    def generate(mode: str, fault=None):
        patch = {"side_effect": fault} if fault is not None else {"wraps": attend_with_kernel_backward}
        with knob(mode), mock.patch.object(inkling2_family, "attend_with_kernel_backward", **patch) as calls:
            out = model.generate(
                input_ids=prompt, max_new_tokens=8, do_sample=False, output_logits=True, return_dict_in_generate=True
            )
        return out.sequences, torch.stack(out.logits), calls.call_count

    stock, fused, planted = generate("0"), generate("1"), generate("1", _nudged_entry)
    assert fused[2] > 0 and stock[2] == 0, (fused[2], stock[2])
    assert torch.equal(fused[0], stock[0]), "decoded tokens differ"
    assert _same_bits(fused[1], stock[1]), f"the logits moved by {fro_rel_err(fused[1], stock[1]):.2e}"
    assert not torch.equal(planted[1], stock[1]), "control: a nudged residual left the logits bitwise equal"


def check_row_shapes_and_packed_rows():
    """M5. Batches of 2 to 7 rows of 2 to 37 tokens, and a packed row whose positions restart: each step runs every
    residual's backward on the kernels, and its loss and gradients are the knob-off step's bit for bit. Red when a
    shape escapes the kernels or is computed apart from autograd there."""
    model = _row_lora_model()
    text_config = model.config.text_config
    batches = {f"rows={rows}": _batch(text_config, rows) for rows in ROW_SHAPES}
    batches["packed"] = _batch(text_config, (1, 74), packed=True)
    for label, batch in batches.items():
        stock, fused = _loss_and_grads(model, batch, "0"), _loss_and_grads(model, batch, "1")
        _assert_kernel_step(fused, expected_backwards(text_config), label)
        _assert_bitwise(fused, stock, label)
    _assert_fault_is_caught(_loss_and_grads(model, batch, "1", fault=_zero_query_backward), stock, "packed")


def check_checkpointing_matches_the_plain_backward(reentrant: bool | None):
    """M6. Without checkpointing, and under reentrant and non-reentrant gradient checkpointing, where a decoder layer's
    residuals run again in the recompute, which alone runs their backward: one kernel backward per call, and the loss
    and the gradients are the knob-off step's under the same setting bit for bit, the no-grad pass and the recompute
    alike. Red when the recompute takes another path or the Function misbehaves inside it."""
    model = _row_lora_model()
    batch = _batch(model.config.text_config)
    label = "no checkpointing" if reentrant is None else f"reentrant={reentrant}"
    if reentrant is not None:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": reentrant})
    model.train()
    try:
        stock = _loss_and_grads(model, batch, "0")
        checkpointed = _loss_and_grads(model, batch, "1")
        planted = _loss_and_grads(model, batch, "1", fault=_zero_query_backward)
    finally:
        model.gradient_checkpointing_disable()
    _assert_kernel_step(checkpointed, expected_backwards(model.config.text_config), label)
    _assert_bitwise(checkpointed, stock, label)
    _assert_fault_is_caught(planted, stock, label)


def check_fsdp2_matches_a_plain_run():
    """M8. Under FSDP2 the layer's pre-forward hook hands each residual its unsharded query as a plain parameter, so
    the backward runs on the kernels, and a reshard between forward and backward refills the query it reads. Red when
    the predicate refuses FSDP2's parameters (count 0), the forward moves off the knob-off one (loss) or the backward
    reads a freed query (gradients off)."""
    model = _tiny_mini(composite=False)
    for name, param in model.named_parameters():
        param.requires_grad_(not name.endswith(".query"))
    batch = _batch(model.config)
    mesh = DeviceMesh("cuda", [0])
    for reshard in (False, True):
        sharded = copy.deepcopy(model)
        for layer in sharded.model.layers:
            fully_shard(layer, mesh=mesh, reshard_after_forward=reshard)
        fully_shard(sharded, mesh=mesh, reshard_after_forward=reshard)
        assert isinstance(sharded.model.layers[1].attention_input.query, DTensor)
        stock, run = _loss_and_grads(sharded, batch, "0"), _loss_and_grads(sharded, batch, "1")
        _assert_kernel_step(run, expected_backwards(model.config), f"reshard={reshard}")
        _assert_bitwise(run, stock, f"reshard={reshard}")
    _assert_fault_is_caught(_loss_and_grads(sharded, batch, "1", fault=_zero_query_backward), stock, "fsdp2")


def _small_step(model, batch: dict, mode: str) -> tuple:
    """Loss, logits, every gradient and the calls into the kernel path (its entry and its backward) of one step under
    the knob at ``mode``."""
    model.zero_grad(set_to_none=True)
    with (
        knob(mode),
        kernel_backwards() as record,
        mock.patch.object(
            inkling2_family, "attend_with_kernel_backward", wraps=attend_with_kernel_backward
        ) as entries,
    ):
        out = model(**batch, use_cache=False)
        out.loss.backward()
    grads = {name: p.grad.detach().clone() for name, p in model.named_parameters() if p.grad is not None}
    return out.loss.detach(), out.logits.detach(), grads, entries.call_count + len(record.queries)


def check_smalls_residuals_never_reach_the_kernels():
    """M9. Tiny Inkling-2-Small in fp32 with its queries frozen, the trainable set on which Mini's residuals take the
    kernels: on a row of one document, a packed row, without checkpointing and under both checkpointing modes, with the
    knob on no residual call enters the kernel path or runs its backward, and the loss, logits and every gradient are
    the knob-off step's bit for bit. Red when one of Small's residuals takes the kernel path, whose calls M1 to M8 count
    on Mini under the same instruments."""
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_FAMILIES["inkling2_text"])
    excite_fused_paths(model)
    model.to(DEV)
    for name, param in model.named_parameters():
        param.requires_grad_(not name.endswith(".query"))
    cases = {"one document": _batch(model.config), "packed": _batch(model.config, (1, 74), packed=True)}
    for reentrant in (None, True, False):
        if reentrant is not None:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": reentrant})
            model.train()
        for rows, batch in cases.items():
            label = f"{rows}, " + ("no checkpointing" if reentrant is None else f"reentrant={reentrant}")
            off, on = _small_step(model, batch, "0"), _small_step(model, batch, "1")
            assert on[3] == off[3] == 0, f"{label}: the kernel path ran {on[3]} times on Small"
            assert on[2] and on[2].keys() == off[2].keys(), f"{label}: {sorted(on[2].keys() ^ off[2].keys())}"
            assert _same_bits(on[0], off[0]) and _same_bits(on[1], off[1]), f"{label}: the loss or logits moved"
            differ = [name for name, grad in off[2].items() if not _same_bits(on[2][name], grad)]
            assert not differ, f"{label}: {len(differ)} gradients moved, first {differ[:3]}"


@gpu_test_main(exact_world_size=1, prefix="inkling2_block_residual", partial_state=False)
def run(ctx) -> dict:
    if not is_hopper_gpu():
        # The launcher reads exit 0 with a SKIP line as a skip.
        log("SKIP: the attention residual's kernels serve Inkling-2-Mini on Hopper alone")
        sys.exit(0)
    apply_inkling2_patches()
    checks: dict[str, bool] = {}
    record_check(checks, "one_query", lambda: check_matches_upstream_in_no_more_memory(1))
    record_check(checks, "three_queries", lambda: check_matches_upstream_in_no_more_memory(3))
    # Full fp32, as model loading pins it for a run; the two above compare matmul forms at the image's own precision.
    torch.backends.cuda.matmul.allow_tf32 = False
    frozen = check_a_frozen_query_keeps_autograds_bits_on_the_kernels
    record_check(checks, "frozen_one_query", lambda: frozen(1))
    record_check(checks, "frozen_three_queries", lambda: frozen(3))
    record_check(checks, "minis_calls", check_minis_calls_keep_autograds_bits_on_the_kernels)
    record_check(checks, "message_reads_share_one_norm", check_a_passs_message_reads_share_one_norm)
    record_check(checks, "norm_factor_handed_over", check_the_forward_hands_its_norm_factor_over_on_hopper)
    small_frozen = check_smalls_frozen_residual_keeps_plain_autograd
    record_check(checks, "small_frozen_one_query", lambda: small_frozen(1))
    record_check(checks, "small_frozen_three_queries", lambda: small_frozen(3))
    for dtype in (torch.float32, torch.bfloat16):
        record_check(
            checks, f"lora_row[{dtype}]", lambda: check_the_lora_row_runs_every_residual_on_the_kernels(dtype)
        )
    record_check(checks, "trained_query_matmul", check_a_trained_query_keeps_the_matmul_form)
    record_check(checks, "cached_decoding", check_decoding_with_a_cache_matches)
    record_check(checks, "row_shapes_and_packing", check_row_shapes_and_packed_rows)
    for reentrant in (None, True, False):
        record_check(
            checks,
            f"checkpointing[reentrant={reentrant}]",
            lambda: check_checkpointing_matches_the_plain_backward(reentrant),
        )
    record_check(checks, "fsdp2", check_fsdp2_matches_a_plain_run)
    record_check(checks, "small_never_reaches_the_kernels", check_smalls_residuals_never_reach_the_kernels)
    return {"checks": checks}


if __name__ == "__main__":
    run()
