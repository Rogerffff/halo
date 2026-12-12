#!/usr/bin/env python
"""The softcapped SwiGLU kernel against upstream's Inkling 2 module on CUDA. First the premises its bit-for-bit claim
rests on, each checked alone (libdevice, every bf16 intermediate, tanh_backward's form, scalar division, extreme
values); then output and both gradients bit for bit on realistic and exhaustive inputs, the shape list, views and
separate storage, the error against fp64, saved bytes and time, compiles after the warm-up, repeatability, the
dispatch, and the tiny Inkling-2-Mini model on the main row's EP layer: one launch per MoE call each way, upstream's
bits at every call. Inkling-2-Small's class and its tiny model's EP layers launch no kernel."""

import functools
import hashlib
import os
import sys
import time
from pathlib import Path
from unittest import mock

import torch
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling
import triton
import triton.language as tl
from transformers.models.inkling2.configuration_inkling2 import Inkling2TextConfig
from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig

from halo.distributed.expert_parallel.moe_layer.layer import named_ep_layers
from halo.distributed.expert_parallel.parallelize import apply_ep_layers
from halo.hardware import is_hopper_gpu
from halo.kernels import softcapped_glu as kernels
from halo.kernels.rounded_arithmetic import fp32_scalar_and_reciprocal, sigmoid_rn, tanh_keeping_subnormals
from halo.kernels.softcapped_glu import (
    _softcapped_glu_tanh_grad,
    _softcapped_glu_terms,
    softcapped_glu,
    warm_softcapped_glu_kernels,
)
from halo.model_loading.finalization import finalize_loaded_model
from halo.models.families import inkling2_softcapped_glu as family
from halo.models.families.inkling2 import UPSTREAM_LOOP_SOFTCAPPED_SWIGLU_FORWARD, apply_inkling2_patches
from halo.models.moe.config_fields import require_expert_count
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import max_abs_rel_err
from tests.common.parallelism import single_process_ep_config
from tests.common.rank_log import log
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model
from tests.cpu.models.inkling2_excitation import excite_fused_paths
from tests.cpu.models.softcapped_glu_reference import (
    CPU_ORDER,
    CUDA_ORDER,
    bf16_patterns,
    bits_equal,
    exhaustive_sets,
    mirror_backward,
    mirror_forward,
    mirror_terms,
    mismatch_report,
    oracle,
    realistic_inputs,
    saved_tensor_bytes,
    special_values,
    vjp,
)

DEVICE = torch.device("cuda")
BF16 = torch.bfloat16
KNOB = "HALO_SOFTCAPPED_GLU"
# The releases' bounds, then a pair whose gate bound is no power of two, so its reciprocal rounds as well.
CAPS = ((4.0, 25.0), (3.0, 30.0))
MINI_WIDTH, SMALL_WIDTH = 1152, 2304
# The shape list: rows are batch x sequence length at Inkling-2-Mini's width.
LENGTHS = (1, 2, 3, 7, 31, 37, 127, 128, 129, 1000, 1024, 1025, 8192)
BATCHES = (1, 2, 3, 5, 7, 16)
# Widths off the 128-column tile: one column, a prime, one past a tile, a non-power of two.
ODD_WIDTHS = (1, 37, 129, 1000)
# A kernel output or gradient holds under this or ``STOCK_ERROR_RATIO`` times upstream's error against fp64.
BF16_FLOOR = 2e-3
STOCK_ERROR_RATIO = 1.5
# What a wrongly computed result must miss the same bound by.
CONTROL_MARGIN = 10.0
# What upstream's graph keeps per output element at the least (it keeps six fp32 tensors): the saved-bytes meter's
# control.
UPSTREAM_SAVED_FLOOR = 16
# The timed calls' rows: one EP4 rank's share of an MoE call over 8,192 tokens routed top-8.
TIMED_ROWS = 16384
TIMING_WARMUPS, TIMING_REPEATS = 3, 20
_TERMS = ("t", "sg", "s", "p", "tu", "su")
_PROBE_BLOCK = 1024
_FP32_SWEEP_CHUNK = 1 << 26
# The tiny model whose EP layers take the kernel, and Inkling-2-Small's, whose EP layers keep upstream's activation.
EP_FAMILIES = ("inkling2_loop_text",)
EP_SMALL = "inkling2_text"
EP_BATCH, EP_SEQ = 2, 64
_KERNEL_FUNCTIONS = (kernels._softcapped_glu_fwd_kernel, kernels._softcapped_glu_bwd_kernel)


@triton.jit
def _terms_probe(gate_ptr, up_ptr, terms_ptr, n, gate_cap, inv_gate_cap, up_cap, inv_up_cap, BLOCK: tl.constexpr):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    gate = tl.load(gate_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    up = tl.load(up_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    t, sg, s, p, tu, su = _softcapped_glu_terms(gate, up, gate_cap, inv_gate_cap, up_cap, inv_up_cap)
    tl.store(terms_ptr + offs, t, mask=mask)
    tl.store(terms_ptr + n + offs, sg, mask=mask)
    tl.store(terms_ptr + 2 * n + offs, s, mask=mask)
    tl.store(terms_ptr + 3 * n + offs, p, mask=mask)
    tl.store(terms_ptr + 4 * n + offs, tu, mask=mask)
    tl.store(terms_ptr + 5 * n + offs, su, mask=mask)


@triton.jit
def _transcendental_probe(x_ptr, tanh_ptr, sigmoid_ptr, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    tl.store(tanh_ptr + offs, tanh_keeping_subnormals(x), mask=mask)
    tl.store(sigmoid_ptr + offs, sigmoid_rn(x), mask=mask)


@triton.jit
def _tanh_grad_probe(grad_ptr, t_ptr, out_ptr, n, FMA: tl.constexpr, BLOCK: tl.constexpr):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    grad = tl.load(grad_ptr + offs, mask=mask, other=0.0)
    t = tl.load(t_ptr + offs, mask=mask, other=0.0)
    tl.store(out_ptr + offs, _softcapped_glu_tanh_grad(grad, t, FMA), mask=mask)


def _probe_grid(n: int) -> tuple[int]:
    return (triton.cdiv(n, _PROBE_BLOCK),)


@functools.cache
def _upstream_module(gate_cap: float, up_cap: float) -> torch.nn.Module:
    config = Inkling2LoopTextConfig(mlp_gate_softcap=gate_cap, mlp_up_softcap=up_cap)
    return inkling2_loop_modeling.Inkling2LoopSoftcappedSwiGLU(config)


def _upstream(caps=CAPS[0]):
    module = _upstream_module(*caps)
    return lambda gate, up: UPSTREAM_LOOP_SOFTCAPPED_SWIGLU_FORWARD(module, gate, up)


def _kernel(caps=CAPS[0]):
    return lambda gate, up: softcapped_glu(gate, up, *caps)


def _first(report: dict, limit: int = 3) -> list:
    return report["first"][:limit]


def _compare(label: str, got, want, inputs: dict, metrics: dict) -> list[str]:
    """Record a mismatch report for each of output, gate gradient and up gradient that differs in bits; return one
    line per difference."""
    failures = []
    for name, a, b in zip(("out", "d_gate", "d_up"), got, want, strict=True):
        if a.shape != b.shape or a.dtype != b.dtype:
            failures.append(f"{label} {name}: {tuple(a.shape)} {a.dtype} against {tuple(b.shape)} {b.dtype}")
            continue
        report = mismatch_report(a, b, inputs)
        if report["mismatched"]:
            metrics[f"{label}.{name}"] = report
            failures.append(
                f"{label} {name}: {report['mismatched']} of {report['total']} differ "
                f"({report['share_equal']:.6%} equal), first {_first(report, 2)}"
            )
    return failures


def _bitwise_case(label: str, gate, up, grad, metrics: dict, caps=CAPS[0], packed=True) -> list[str]:
    got = vjp(_kernel(caps), gate, up, grad, packed=packed)
    want = vjp(_upstream(caps), gate, up, grad, packed=packed)
    return _compare(label, got, want, {"gate": gate, "up": up, "grad": grad}, metrics)


def _assert_none(failures: list[str]) -> None:
    assert not failures, f"{len(failures)} differences:\n  " + "\n  ".join(failures[:12])


def _libdevice_candidates() -> dict[str, list[Path]]:
    triton_paths = [Path(p) for p in (os.environ.get("TRITON_LIBDEVICE_PATH"),) if p]
    triton_paths.append(Path(triton.__file__).parent / "backends" / "nvidia" / "lib" / "libdevice.10.bc")
    homes = (os.environ.get("CUDA_HOME"), os.environ.get("CUDA_PATH"), "/usr/local/cuda")
    toolkit = [Path(h) / "nvvm" / "libdevice" / "libdevice.10.bc" for h in homes if h]
    return {"triton": triton_paths, "toolkit": toolkit}


def test_premise_a_libdevice_files(metrics: dict) -> None:
    """Triton links its own libdevice, torch's kernels were built against a toolkit's: identical files make tanh and
    exp the same code. A difference is recorded, not failed, as (b) decides whether it reaches a result. Red only when
    Triton's copy is at no probed path, which would leave the comparison stale."""
    found = {}
    for side, paths in _libdevice_candidates().items():
        metrics[f"premise_a.{side}_probed"] = [str(p) for p in paths]
        found[side] = next((p for p in paths if p.is_file()), None)
        if found[side] is not None:
            data = found[side].read_bytes()
            metrics[f"premise_a.{side}"] = {
                "path": str(found[side]),
                "bytes": len(data),
                "sha256": hashlib.sha256(data).hexdigest(),
            }
    both = found["triton"] is not None and found["toolkit"] is not None
    identical = metrics["premise_a.triton"]["sha256"] == metrics["premise_a.toolkit"]["sha256"] if both else None
    metrics["premise_a.identical"] = identical
    metrics["versions"] = {
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "triton": triton.__version__,
        "gpu": torch.cuda.get_device_name(),
    }
    log(f"  premise (a): libdevice identical={identical}, found={ {k: str(v) for k, v in found.items()} }")
    assert found["triton"] is not None, f"Triton's libdevice is at none of {metrics['premise_a.triton_probed']}"


def _kernel_terms(gate, up, caps, **options) -> dict[str, torch.Tensor]:
    n = gate.numel()
    terms = torch.empty(len(_TERMS), n, device=gate.device, dtype=torch.float32)
    scalars = (*fp32_scalar_and_reciprocal(caps[0]), *fp32_scalar_and_reciprocal(caps[1]))
    _terms_probe[_probe_grid(n)](gate, up, terms, n, *scalars, BLOCK=_PROBE_BLOCK, **options)
    return dict(zip(_TERMS, terms.unbind(0), strict=True))


def _terms_mismatches(patterns, metrics: dict, key: str, **options) -> list[str]:
    """The kernel's six intermediates against upstream's ops step by step (``CPU_ORDER`` calls torch's own division
    and sigmoid, so on CUDA it is upstream's graph), for every bf16 value as gate and as up."""
    failures = []
    for caps in CAPS:
        got = _kernel_terms(patterns, patterns, caps, **options)
        want = mirror_terms(patterns, patterns, *caps, CPU_ORDER)
        for name in _TERMS:
            report = mismatch_report(got[name], want[name], {"input": patterns})
            metrics[f"{key}.caps={caps}.{name}"] = report["mismatched"]
            if report["mismatched"]:
                metrics[f"{key}.caps={caps}.{name}.first"] = report["first"]
                failures.append(f"caps={caps} {name}: {report['mismatched']} of 65536 differ, first {_first(report)}")
    return failures


def _sweep_every_fp32(metrics: dict, key: str, **options) -> None:
    """Every fp32 bit pattern through the kernel's tanh and sigmoid against torch's, recorded: fp32 operands stay on
    upstream's forward, so this is for the record, beyond what bf16 operands reach."""
    counts, first = {"tanh": 0, "sigmoid": 0}, {"tanh": [], "sigmoid": []}
    for lo in range(-(1 << 31), 1 << 31, _FP32_SWEEP_CHUNK):
        x = torch.arange(lo, lo + _FP32_SWEEP_CHUNK, device=DEVICE, dtype=torch.int64).to(torch.int32)
        x = x.view(torch.float32)
        tanh, sigmoid = torch.empty_like(x), torch.empty_like(x)
        _transcendental_probe[_probe_grid(x.numel())](x, tanh, sigmoid, x.numel(), BLOCK=_PROBE_BLOCK, **options)
        for name, got, want in (("tanh", tanh, torch.tanh(x)), ("sigmoid", sigmoid, torch.sigmoid(x))):
            differ = ~bits_equal(got, want)
            count = int(differ.sum().item())
            counts[name] += count
            if count and len(first[name]) < 5:
                report = mismatch_report(got, want, {"x": x}, limit=5 - len(first[name]))
                first[name] += report["first"]
    metrics[f"{key}.every_fp32"] = {"mismatched": counts, "first": first}
    log(f"  {key}: every fp32 input, tanh off torch at {counts['tanh']}, sigmoid at {counts['sigmoid']}")


def test_premise_b_every_bf16_intermediate(metrics: dict) -> None:
    """Each forward intermediate depends on one bf16 value, so the 65,536 patterns as gate and as up decide them for
    every input. Red if libdevice's tanh or exp, the PTX arithmetic or a conversion rounds off torch's anywhere. The
    same probes without Triton's multiply-add fusion, and every fp32 input of tanh and sigmoid, are recorded beside."""
    patterns = bf16_patterns(DEVICE)
    failures = _terms_mismatches(patterns, metrics, "premise_b")
    _sweep_every_fp32(metrics, "premise_b")
    try:  # Diagnostic only: which compile option would match, should the default not.
        unfused = _terms_mismatches(patterns, metrics, "premise_b.no_fp_fusion", enable_fp_fusion=False)
        metrics["premise_b.no_fp_fusion.failures"] = unfused[:6]
        _sweep_every_fp32(metrics, "premise_b.no_fp_fusion", enable_fp_fusion=False)
    except Exception as error:
        metrics["premise_b.no_fp_fusion.error"] = f"{type(error).__name__}: {error}"
    _assert_none(failures)


def _tanh_grad_inputs() -> tuple[torch.Tensor, torch.Tensor]:
    """``t`` from every bf16 value under both release bounds and from a Gaussian, against log-spread cotangents."""
    generator = torch.Generator(device=DEVICE).manual_seed(5)
    patterns = bf16_patterns(DEVICE).float()
    reached = torch.cat([torch.tanh(patterns / cap) for cap in CAPS[0]])
    gaussian = torch.tanh(torch.randn(1 << 22, generator=generator, device=DEVICE) * 3)
    t = torch.cat([reached, gaussian])
    spread = torch.logspace(-6, 6, t.numel(), device=DEVICE)
    return t, torch.randn(t.numel(), generator=generator, device=DEVICE) * spread


def test_premise_c_tanh_and_sigmoid_backward_forms(metrics: dict) -> None:
    """torch's CUDA ``tanh_backward`` against both forms of the kernel's helper: ``TANH_GRAD_FMA`` must name the one it
    matches everywhere. The other form must differ somewhere, or the inputs could not tell the two apart (the
    control). ``sigmoid_backward`` must be ``(g * (1 - s)) * s`` rounded per op, as the backward kernel runs it."""
    t, grad = _tanh_grad_inputs()
    want = torch.ops.aten.tanh_backward(grad, t)
    mismatched = {}
    for fma in (True, False):
        got = torch.empty_like(t)
        _tanh_grad_probe[_probe_grid(t.numel())](grad, t, got, t.numel(), FMA=fma, BLOCK=_PROBE_BLOCK)
        report = mismatch_report(got, want, {"grad": grad, "t": t})
        mismatched[fma] = report["mismatched"]
        metrics[f"premise_c.tanh_backward_off_{'fma' if fma else 'plain'}_form"] = {
            "mismatched": report["mismatched"],
            "total": report["total"],
            "first": report["first"],
        }
    s = torch.sigmoid(t * 8)
    sigmoid_report = mismatch_report(
        torch.ops.aten.sigmoid_backward(grad, s), (grad * (1 - s)) * s, {"g": grad, "s": s}
    )
    metrics["premise_c.sigmoid_backward_off_per_op_form"] = sigmoid_report["mismatched"]
    log(f"  premise (c): tanh_backward off fma {mismatched[True]}, off plain {mismatched[False]} of {t.numel()}")
    assert mismatched[kernels.TANH_GRAD_FMA] == 0, (
        f"torch's tanh_backward is not the form TANH_GRAD_FMA={kernels.TANH_GRAD_FMA} selects: {mismatched}"
    )
    assert mismatched[not kernels.TANH_GRAD_FMA] > 0, "the two forms agree on every input: the check cannot tell them"
    assert sigmoid_report["mismatched"] == 0, f"sigmoid_backward differs: {_first(sigmoid_report)}"


def test_premise_d_scalar_division_is_a_reciprocal_multiply(metrics: dict) -> None:
    """torch's CUDA division by a Python scalar multiplies by the host's fp32 reciprocal, which the kernel takes as an
    argument. Red if torch divides: x / cap would then leave x * fl32(1 / cap), which the control shows differs from
    a true division on these inputs."""
    generator = torch.Generator(device=DEVICE).manual_seed(6)
    gaussian = torch.randn(1 << 24, generator=generator, device=DEVICE)
    x = torch.cat([bf16_patterns(DEVICE).float(), gaussian * torch.logspace(-30, 30, 1 << 24, device=DEVICE)])
    failures = []
    for cap in sorted({cap for caps in CAPS for cap in caps}):
        divided, multiplied = x / cap, x * fp32_scalar_and_reciprocal(cap)[1]
        true = x / torch.full_like(x, cap)
        counts = {
            "off_reciprocal_multiply": int((~bits_equal(divided, multiplied)).sum().item()),
            "off_true_division": int((~bits_equal(divided, true)).sum().item()),
            "reciprocal_multiply_off_true_division": int((~bits_equal(multiplied, true)).sum().item()),
        }
        metrics[f"premise_d.cap={cap}"] = counts
        if counts["off_reciprocal_multiply"]:
            report = mismatch_report(divided, multiplied, {"x": x})
            failures.append(f"cap={cap}: {counts}, first {_first(report)}")
    _assert_none(failures)
    assert metrics["premise_d.cap=25.0"]["reciprocal_multiply_off_true_division"] > 0, "the control saw no difference"


def test_premise_e_extreme_values(metrics: dict) -> None:
    """Zeros of both signs, subnormals, the smallest normal, both saturations, where exp(-x) overflows, the largest
    values, infinities and NaN, as gate x up, under cotangents from a subnormal to 3e38. Red if a flushed subnormal,
    a sign of zero or a NaN path differs from upstream."""
    values = special_values(DEVICE)
    gate = values[:, None].expand(-1, values.numel()).contiguous()
    up = values[None, :].expand(values.numel(), -1).contiguous()
    failures = []
    for go in (1.0, 0.37, -1e-3, 1e-39, 3e38, -0.0):
        grad = torch.full(gate.shape, go, device=DEVICE).to(BF16)
        for caps in CAPS:
            failures += _bitwise_case(f"premise_e[grad={go},caps={caps}]", gate, up, grad, metrics, caps=caps)
    _assert_none(failures)


def test_the_cuda_order_mirror_is_upstream_on_cuda(metrics: dict) -> None:
    """Without Triton: the mirror in ``CUDA_ORDER`` (reciprocal multiply, sigmoid as 1 / (1 + exp(-x)), FMA'd
    tanh_backward) against upstream on CUDA, so the fallback decision has data even if the kernel fails to build. The
    forward must match bit for bit; the gradient shares under both tanh_backward forms are recorded (the mirror's FMA
    rounds twice through fp64, wrong on rare ties)."""
    sets = exhaustive_sets(DEVICE)
    sets["realistic"] = realistic_inputs(4099, MINI_WIDTH, BF16, 10, device=DEVICE)
    failures = []
    for name, (gate, up, grad) in sets.items():
        want = vjp(_upstream(), gate, up, grad, packed=True)
        out = mirror_forward(gate, up, *CAPS[0], CUDA_ORDER)
        report = mismatch_report(out, want[0], {"gate": gate, "up": up})
        metrics[f"cuda_mirror.{name}.out"] = report["share_equal"]
        if report["mismatched"]:
            failures.append(f"{name} out: {report['mismatched']} differ, first {_first(report)}")
        for fma in (True, False):
            order = CUDA_ORDER if fma else CUDA_ORDER.__class__(CUDA_ORDER.division, CUDA_ORDER.sigmoid, False)
            grads = mirror_backward(gate, up, grad, *CAPS[0], order)
            shares = [bits_equal(a, b).double().mean().item() for a, b in zip(grads, want[1:], strict=True)]
            metrics[f"cuda_mirror.{name}.grads[tanh_fma={fma}]"] = shares
    _assert_none(failures)


def test_realistic_inputs_bit_for_bit(metrics: dict) -> None:
    """Gaussian bodies with heavy tails into both saturations, at both widths, both scales and both bound pairs."""
    failures = []
    for seed, scale, width in ((10, 3.0, MINI_WIDTH), (11, 0.05, MINI_WIDTH), (12, 3.0, SMALL_WIDTH)):
        gate, up, grad = realistic_inputs(4099, width, BF16, seed, device=DEVICE, gate_scale=scale, up_scale=scale)
        for caps in CAPS:
            failures += _bitwise_case(f"realistic[{seed},{scale},{width},{caps}]", gate, up, grad, metrics, caps)
    _assert_none(failures)


def test_every_bf16_gate_and_up_bit_for_bit(metrics: dict) -> None:
    """Every bf16 gate against 64 up values and the reverse, with Gaussian cotangents, through the backward as well:
    (b) decides the forward, this the gradients' arithmetic and order."""
    failures = []
    for name, (gate, up, grad) in exhaustive_sets(DEVICE).items():
        for caps in CAPS:
            failures += _bitwise_case(f"exhaustive[{name},{caps}]", gate, up, grad, metrics, caps)
    _assert_none(failures)


def test_the_shape_list_bit_for_bit(metrics: dict) -> None:
    """Every batch x length of the shape list at Mini's width, short row counts at odd widths and Small's, all zeros,
    and no rows at all. Red if a mask, the int64 row offset or the grid's edge drops or repeats an element."""
    failures = []
    for batch in BATCHES:
        for length in LENGTHS:
            rows = batch * length
            gate, up, grad = realistic_inputs(rows, MINI_WIDTH, BF16, rows, device=DEVICE)
            failures += _bitwise_case(f"shape[{batch}x{length}]", gate, up, grad, metrics)
    for width in (*ODD_WIDTHS, SMALL_WIDTH):
        for rows in (1, 2, 3, 7, 129):
            gate, up, grad = realistic_inputs(rows, width, BF16, rows * width, device=DEVICE)
            failures += _bitwise_case(f"shape[{rows}x{width}]", gate, up, grad, metrics)
    zeros = torch.zeros(37, MINI_WIDTH, device=DEVICE, dtype=BF16)
    failures += _bitwise_case("all zeros", zeros, zeros, torch.ones_like(zeros), metrics)
    empty = torch.empty(0, MINI_WIDTH, device=DEVICE, dtype=BF16)
    got = vjp(_kernel(), empty, empty, empty, packed=True)
    assert [tuple(t.shape) for t in got] == [(0, MINI_WIDTH)] * 3, [t.shape for t in got]
    _assert_none(failures)


def _strided_vjp(forward, gate, up, grad, layout: str):
    """``vjp`` with the operands, or the cotangent, held at the strides ``layout`` names."""
    rows, width = gate.shape
    if layout == "separate, padded rows":  # ETP's apart halves; up also off 16-byte alignment
        gate_buffer = torch.zeros(rows, width + 8, device=DEVICE, dtype=BF16)
        up_buffer = torch.zeros(rows, width + 3, device=DEVICE, dtype=BF16)
        gate_buffer[:, :width], up_buffer[:, 3:] = gate, up
        views = (lambda b: b[:, :width], lambda b: b[:, 3:])
    elif layout == "every other row":
        gate_buffer = torch.zeros(2 * rows, width, device=DEVICE, dtype=BF16)
        up_buffer = torch.zeros(2 * rows, width, device=DEVICE, dtype=BF16)
        gate_buffer[::2], up_buffer[1::2] = gate, up
        views = (lambda b: b[::2], lambda b: b[1::2])
    else:  # "strided cotangent": the chunk views of one block, against a cotangent sliced from a wider buffer
        padded = torch.cat([grad.new_zeros(rows, 5), grad], dim=-1)
        return vjp(forward, gate, up, padded[:, 5:], packed=True)
    gate_buffer.requires_grad_()
    up_buffer.requires_grad_()
    out = forward(views[0](gate_buffer), views[1](up_buffer))
    out.backward(grad)
    return out.detach(), views[0](gate_buffer.grad), views[1](up_buffer.grad)


def test_views_and_separate_storage_bit_for_bit(metrics: dict) -> None:
    """The EP layer hands chunk views of one block; ETP and a sliced batch hand halves at other row strides and
    alignments, and a cotangent may arrive strided. Red if the kernel read a stride or an offset wrong."""
    gate, up, grad = realistic_inputs(1031, MINI_WIDTH, BF16, 21, device=DEVICE)
    want = vjp(_upstream(), gate, up, grad, packed=False)
    inputs = {"gate": gate, "up": up, "grad": grad}
    failures = _compare("chunk views", vjp(_kernel(), gate, up, grad, packed=True), want, inputs, metrics)
    failures += _compare("contiguous", vjp(_kernel(), gate, up, grad, packed=False), want, inputs, metrics)
    for layout in ("separate, padded rows", "every other row", "strided cotangent"):
        failures += _compare(layout, _strided_vjp(_kernel(), gate, up, grad, layout), want, inputs, metrics)
    _assert_none(failures)


def _worst(candidate, reference) -> float:
    return max(max_abs_rel_err(a, b) for a, b in zip(candidate, reference, strict=True))


def _lost_gradients(ctx, grad_out):
    return (*(torch.zeros_like(saved) for saved in ctx.saved_tensors), None, None)


def test_error_against_fp64_no_worse_than_upstream(metrics: dict) -> None:
    """Holds whether or not the bits match. The controls, bounds swapped and a backward that returns zeros, must miss
    the bound by ``CONTROL_MARGIN``, so the bound catches a wrong kernel."""
    gate, up, grad = realistic_inputs(2048, MINI_WIDTH, BF16, 31, device=DEVICE)
    reference = oracle(gate, up, grad, *CAPS[0])
    fused = _worst(vjp(_kernel(), gate, up, grad, packed=True), reference)
    stock = _worst(vjp(_upstream(), gate, up, grad, packed=True), reference)
    bound = max(BF16_FLOOR, STOCK_ERROR_RATIO * stock)
    swapped = _worst(vjp(_kernel(CAPS[0][::-1]), gate, up, grad, packed=True), reference)
    with mock.patch.object(kernels._SoftcappedGLU, "backward", _lost_gradients):
        lost = _worst(vjp(_kernel(), gate, up, grad, packed=True), reference)
    metrics["error_vs_fp64"] = {"kernel": fused, "upstream": stock, "bound": bound, "swapped": swapped, "lost": lost}
    assert fused <= bound, f"kernel {fused:.3e} > bound {bound:.3e} (upstream {stock:.3e})"
    assert swapped > CONTROL_MARGIN * bound, f"swapped bounds scored {swapped:.3e} against {bound:.3e}"
    assert lost > CONTROL_MARGIN * bound, f"a lost backward scored {lost:.3e} against {bound:.3e}"


def test_the_graph_keeps_only_the_operands(metrics: dict) -> None:
    """The kernel's graph keeps the bf16 block alive and allocates nothing for the backward. Red if the Function saved
    an intermediate. Upstream's count, six fp32 tensors, is the meter's control."""
    rows, width = 512, MINI_WIDTH
    block = torch.randn(rows, 2 * width, device=DEVICE).to(BF16).requires_grad_()
    elements = rows * width
    kernel_new, kernel_held = saved_tensor_bytes(lambda b: _kernel()(*b.chunk(2, dim=-1)), block)
    upstream_new, upstream_held = saved_tensor_bytes(lambda b: _upstream()(*b.chunk(2, dim=-1)), block)
    metrics["saved_bytes_per_element"] = {
        "kernel_new": kernel_new / elements,
        "kernel_held": kernel_held / elements,
        "upstream_new": upstream_new / elements,
        "upstream_held": upstream_held / elements,
    }
    assert upstream_new >= UPSTREAM_SAVED_FLOOR * elements, f"the meter saw {upstream_new / elements} B/elem upstream"
    assert kernel_new == 0, f"the kernel's graph allocated {kernel_new / elements} B/elem"
    assert kernel_held == block.untyped_storage().nbytes()


def _forward_backward_ms(forward, block: torch.Tensor, grad: torch.Tensor) -> float:
    """Median CUDA-event time of ``forward`` over the halves of ``block`` plus its backward for ``grad``."""
    times = []
    for repeat in range(TIMING_WARMUPS + TIMING_REPEATS):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        torch.autograd.grad(forward(*block.chunk(2, dim=-1)), block, grad)
        end.record()
        torch.cuda.synchronize()
        if repeat >= TIMING_WARMUPS:
            times.append(start.elapsed_time(end))
    return sorted(times)[len(times) // 2]


def test_the_kernel_takes_less_time_than_upstream(metrics: dict) -> None:
    """Forward plus backward at both widths, timed with CUDA events. Red if the kernel lost to the eager form it
    replaces."""
    timings = {}
    for width in (MINI_WIDTH, SMALL_WIDTH):
        gate, up, grad = realistic_inputs(TIMED_ROWS, width, BF16, 81, device=DEVICE)
        block = torch.cat([gate, up], dim=-1).requires_grad_()
        timings[f"{TIMED_ROWS}x{width}"] = {
            "kernel_ms": _forward_backward_ms(_kernel(), block, grad),
            "upstream_ms": _forward_backward_ms(_upstream(), block, grad),
        }
    metrics["forward_backward_ms"] = timings
    log(f"  forward + backward: {timings}")
    assert all(t["kernel_ms"] < t["upstream_ms"] for t in timings.values()), timings


def test_calls_without_a_gradient_run_the_forward_kernel_alone(metrics: dict) -> None:
    """Under ``no_grad``, ``inference_mode`` or on frozen operands no autograd Function runs, and the output is the
    gradient path's bits. The control: with a gradient to record, the trap on the Function fires."""
    gate, up, _ = realistic_inputs(37, MINI_WIDTH, BF16, 51, device=DEVICE)
    block = torch.cat([gate, up], dim=-1).requires_grad_()
    want = softcapped_glu(*block.chunk(2, dim=-1), *CAPS[0]).detach()
    trap = mock.patch.object(kernels._SoftcappedGLU, "apply", side_effect=AssertionError("the Function ran"))
    outputs = {}
    with trap:
        with torch.no_grad():
            outputs["no_grad"] = softcapped_glu(*block.chunk(2, dim=-1), *CAPS[0])
        with torch.inference_mode():
            outputs["inference_mode"] = softcapped_glu(*block.detach().chunk(2, dim=-1), *CAPS[0])
        outputs["frozen"] = softcapped_glu(*block.detach().chunk(2, dim=-1), *CAPS[0])
        try:
            softcapped_glu(*block.chunk(2, dim=-1), *CAPS[0])
        except AssertionError:
            outputs["control"] = None
    assert "control" in outputs, "the trap did not fire on a call that records a gradient"
    for name in ("no_grad", "inference_mode", "frozen"):
        assert outputs[name].grad_fn is None, name
        assert bits_equal(outputs[name], want).all(), f"{name} differs from the gradient path"


def test_runs_repeat_bit_for_bit(metrics: dict) -> None:
    gate, up, grad = realistic_inputs(1025, MINI_WIDTH, BF16, 41, device=DEVICE)
    first, second = (vjp(_kernel(), gate, up, grad, packed=True) for _ in range(2))
    assert all(torch.equal(a, b) for a, b in zip(first, second, strict=True))


def _compiled_binaries() -> int:
    device = torch.cuda.current_device()
    return sum(len(fn.device_caches[device][0]) for fn in _KERNEL_FUNCTIONS)


def _clear_kernel_caches() -> None:
    for fn in _KERNEL_FUNCTIONS:
        fn.device_caches.clear()


# Triton specializes an integer on 1 and on divisibility by 16, and a pointer on 16-byte alignment: 1, 16 and 512 are
# in beside odd counts, and the odd widths put the up half off alignment.
COMPILE_ROWS = (1, 2, 16, 17, 37, 512, 4100)
COMPILE_WIDTHS = (MINI_WIDTH, SMALL_WIDTH, 37, 16, 1)


def test_no_compile_after_the_warm_up_for_any_shape_or_layout(metrics: dict) -> None:
    """After ``warm_softcapped_glu_kernels`` no row count, width, layout, bound or gradient mode compiles a binary.
    Red if a size or stride argument were specialized (each class would compile mid-step)."""
    _clear_kernel_caches()
    assert _compiled_binaries() == 0
    start = time.perf_counter()
    warm_softcapped_glu_kernels(DEVICE, BF16, MINI_WIDTH)
    torch.cuda.synchronize()
    metrics["warm_up_seconds"] = time.perf_counter() - start
    warm = _compiled_binaries()
    metrics["binaries_after_warm_up"] = warm
    assert warm > 0, "the warm-up compiled nothing"
    for rows in COMPILE_ROWS:
        for width in COMPILE_WIDTHS:
            gate, up, grad = realistic_inputs(rows, width, BF16, rows + width, device=DEVICE)
            for caps in CAPS:
                vjp(_kernel(caps), gate, up, grad, packed=True)
            vjp(_kernel(), gate, up, grad, packed=False)
            for layout in ("separate, padded rows", "every other row", "strided cotangent"):
                _strided_vjp(_kernel(), gate, up, grad, layout)
            with torch.no_grad():
                softcapped_glu(gate, up, *CAPS[0])
    metrics["binaries_after_every_shape"] = _compiled_binaries()
    assert _compiled_binaries() == warm, f"{_compiled_binaries() - warm} binaries compiled after the warm-up"
    for fn in _KERNEL_FUNCTIONS:
        sizes = [
            param
            for param, name in zip(fn.params, fn.arg_names, strict=True)
            if name in ("n_rows", "width") or name.startswith("stride")
        ]
        assert sizes and not any(param.is_constexpr for param in sizes), f"{fn.__name__} compiles per size"


def test_a_removed_warm_up_is_caught_by_the_count(metrics: dict) -> None:
    """Control for the count above: with no warm-up the first call compiles."""
    _clear_kernel_caches()
    vjp(_kernel(), *realistic_inputs(37, 37, BF16, 61, device=DEVICE), packed=True)
    assert _compiled_binaries() > 0


def test_a_one_rounding_change_fails_the_bitwise_comparison(metrics: dict) -> None:
    """Control for every bit-for-bit check: the backward with tanh_backward's other form, one rounding apart per
    element, differs from upstream on realistic inputs."""
    gate, up, grad = realistic_inputs(4099, MINI_WIDTH, BF16, 10, device=DEVICE)
    with mock.patch.object(kernels, "TANH_GRAD_FMA", not kernels.TANH_GRAD_FMA):
        failures = _bitwise_case("control", gate, up, grad, {})
    metrics["control_other_tanh_backward_form"] = failures[:3]
    assert failures, "the comparison did not see tanh_backward's other form"


def test_the_patched_modules_dispatch_on_cuda(metrics: dict) -> None:
    """Inkling-2-Mini's patched module runs a CUDA bf16 call on the kernel with its own bounds and returns upstream's
    bits; with the knob off it runs upstream without it. Inkling-2-Small's module, which keeps upstream's forward, runs
    the same call without the kernel. Red if the patch did not reach Mini's class or reached Small's."""
    gate, up, grad = realistic_inputs(129, MINI_WIDTH, BF16, 71, device=DEVICE)
    module = inkling2_loop_modeling.Inkling2LoopSoftcappedSwiGLU(Inkling2LoopTextConfig())
    with mock.patch.object(family, "softcapped_glu", wraps=softcapped_glu) as kernel:
        got = vjp(module, gate, up, grad, packed=True)
    assert kernel.call_count == 1, f"Inkling2LoopSoftcappedSwiGLU: the kernel ran {kernel.call_count} times"
    want = vjp(functools.partial(UPSTREAM_LOOP_SOFTCAPPED_SWIGLU_FORWARD, module), gate, up, grad, packed=True)
    failures = _compare("Inkling2LoopSoftcappedSwiGLU", got, want, {"gate": gate, "up": up, "grad": grad}, metrics)
    with mock.patch.dict(os.environ, {KNOB: "0"}), mock.patch.object(family, "softcapped_glu") as kernel:
        vjp(module, gate, up, grad, packed=True)
    assert kernel.call_count == 0, f"Inkling2LoopSoftcappedSwiGLU: the kernel ran with {KNOB}=0"
    small = inkling2_modeling.Inkling2SoftcappedSwiGLU(Inkling2TextConfig())
    with mock.patch.object(family, "softcapped_glu", wraps=softcapped_glu) as kernel:
        vjp(small, gate, up, grad, packed=True)
    assert kernel.call_count == 0, f"Inkling2SoftcappedSwiGLU: the kernel ran {kernel.call_count} times"
    _assert_none(failures)


def _ep_model(name: str) -> torch.nn.Module:
    """``name``'s tiny model in bf16 on the main row's EP layer (EP1, grouped GEMM, the expert FFN under autocast),
    its zero-initialized paths given values."""
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_FAMILIES[name]).to(device=DEVICE, dtype=BF16)
    finalize_loaded_model(model)
    excite_fused_paths(model)
    apply_ep_layers(model, single_process_ep_config(require_expert_count(model.config), use_grouped_gemm=True))
    return model


def _ep_input_ids(model: torch.nn.Module) -> torch.Tensor:
    generator = torch.Generator().manual_seed(1)
    return torch.randint(0, model.config.vocab_size, (EP_BATCH, EP_SEQ), generator=generator).to(DEVICE)


def _model_step(model: torch.nn.Module, input_ids: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    model.zero_grad(set_to_none=True)
    logits = model(input_ids=input_ids).logits
    logits.float().square().mean().backward()
    return logits.detach(), {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}


def _steps_equal(a, b) -> bool:
    (logits_a, grads_a), (logits_b, grads_b) = a, b
    return (
        torch.equal(logits_a, logits_b)
        and grads_a.keys() == grads_b.keys()
        and all(torch.equal(grads_a[n], grads_b[n]) for n in grads_a)
    )


def _counted_step(model: torch.nn.Module, input_ids: torch.Tensor) -> dict[str, int]:
    """One step's MoE-layer calls and kernel launches in each direction."""
    moe_calls = []
    handles = [
        layer.register_forward_pre_hook(lambda *_: moe_calls.append(None)) for _, layer in named_ep_layers(model)
    ]
    try:
        with (
            mock.patch.object(kernels, "_forward", wraps=kernels._forward) as forward,
            mock.patch.object(kernels, "_backward", wraps=kernels._backward) as backward,
        ):
            _model_step(model, input_ids)
    finally:
        for handle in handles:
            handle.remove()
    return {"moe_calls": len(moe_calls), "forward": forward.call_count, "backward": backward.call_count}


def _falls_back_under_any_autocast(x: torch.Tensor) -> bool:
    return not torch.is_autocast_enabled(x.device.type)


def test_the_ep_grouped_path_launches_the_kernel_once_per_moe_call(metrics: dict) -> None:
    """On the main row's path each MoE-layer call, looped passes included, launches the kernel once forward and once
    backward, and no step compiles it after the EP layers' own warm-up. Red if the EP latch kept upstream's forward or
    the predicate refused the EP layer's autocast; the controls, the knob off and that predicate, launch nothing."""
    for name in EP_FAMILIES:
        model = _ep_model(name)
        input_ids = _ep_input_ids(model)
        _model_step(model, input_ids)  # each EP layer warms its kernels inside its first call
        binaries = _compiled_binaries()
        counts = _counted_step(model, input_ids)
        with mock.patch.dict(os.environ, {KNOB: "0"}):
            knob_off = _counted_step(model, input_ids)
        with mock.patch.object(family, "_matches_autocast", _falls_back_under_any_autocast):
            refused = _counted_step(model, input_ids)
        layers = len(named_ep_layers(model))
        compiled = _compiled_binaries() - binaries
        metrics[f"ep_launches.{name}"] = {
            "ep_layers": layers,
            "on": counts,
            "knob_off": knob_off,
            "fallback_under_any_autocast": refused,
            "compiled_after_first_step": compiled,
        }
        log(f"  {name}: {counts} over {layers} EP layers")
        assert counts["moe_calls"] >= layers > 0, (name, counts, layers)
        assert counts["forward"] == counts["backward"] == counts["moe_calls"], (name, counts)
        assert knob_off["forward"] == knob_off["backward"] == 0, (name, knob_off)
        assert refused["forward"] == 0 and refused["moe_calls"] == counts["moe_calls"], (name, refused)
        assert compiled == 0, f"{name}: {compiled} binaries compiled after the EP layers' warm-up"


class _KernelCallRecorder:
    """Stands in for the patched forward's kernel call and runs the kernel, keeping per call the operands as the EP
    layer hands them over, the output, the cotangent reaching it and the gradients it returns. ``swap_caps`` runs the
    kernel with the two bounds exchanged, the injected error."""

    def __init__(self, *, swap_caps: bool = False):
        self.records: list[dict] = []
        self._swap_caps = swap_caps

    def __call__(self, gate, up, gate_cap, up_cap):
        record = {"caps": (gate_cap, up_cap), "gate": gate.detach().clone(), "up": up.detach().clone()}
        out = softcapped_glu(gate, up, *((up_cap, gate_cap) if self._swap_caps else (gate_cap, up_cap)))
        record["out"] = out.detach().clone()
        for key, tensor in (("grad", out), ("d_gate", gate), ("d_up", up)):
            if tensor.requires_grad:
                tensor.register_hook(functools.partial(self._keep, record, key))
        self.records.append(record)
        return out

    @staticmethod
    def _keep(record: dict, key: str, grad: torch.Tensor) -> None:
        record[key] = grad.detach().clone()


def _in_situ_failures(label: str, records: list[dict], metrics: dict) -> list[str]:
    """Each recorded call against upstream's eager form on its operands, bounds and cotangent, under the autocast the
    EP layer runs the expert FFN in."""
    failures = []
    for index, record in enumerate(records):
        missing = {"grad", "d_gate", "d_up"} - record.keys()
        if missing:
            failures.append(f"{label} call {index}: no {sorted(missing)} reached it")
            continue
        with torch.autocast("cuda", dtype=BF16):
            want = vjp(_upstream(record["caps"]), record["gate"], record["up"], record["grad"], packed=False)
        got = (record["out"], record["d_gate"], record["d_up"])
        inputs = {key: record[key] for key in ("gate", "up", "grad")}
        failures += _compare(f"{label} call {index}", got, want, inputs, metrics)
    return failures


def test_the_ep_grouped_path_is_upstream_bit_for_bit(metrics: dict) -> None:
    """On the main row's path every kernel call returns upstream's output and gradients for the operands, autocast and
    cotangent it met there, and the model's logits and gradients match the knob-off model's wherever two knob-off steps
    match each other. The control: the kernel with its two bounds swapped fails the per-call comparison (and the
    model-level one, where that one applies)."""
    failures = []
    for name in EP_FAMILIES:
        model = _ep_model(name)
        input_ids = _ep_input_ids(model)
        _model_step(model, input_ids)
        recorder, swapped = _KernelCallRecorder(), _KernelCallRecorder(swap_caps=True)
        with mock.patch.object(family, "softcapped_glu", recorder):
            on = _model_step(model, input_ids)
        with mock.patch.object(family, "softcapped_glu", swapped):
            control = _model_step(model, input_ids)
        with mock.patch.dict(os.environ, {KNOB: "0"}):
            off, off_again = _model_step(model, input_ids), _model_step(model, input_ids)
        failures += _in_situ_failures(f"ep {name}", recorder.records, metrics)
        entry = {
            "kernel_calls": len(recorder.records),
            "knob_off_steps_repeat": _steps_equal(off, off_again),
            "on_equals_off": _steps_equal(on, off),
            "control_equals_off": _steps_equal(control, off),
            "control_call_differences": len(_in_situ_failures("control", swapped.records, {})),
        }
        metrics[f"ep_bitwise.{name}"] = entry
        assert recorder.records, f"{name}: the kernel never ran on the EP path"
        assert entry["control_call_differences"] > 0, f"{name}: the per-call comparison missed swapped bounds"
        if entry["knob_off_steps_repeat"]:
            assert not entry["control_equals_off"], f"{name}: the model comparison missed swapped bounds"
            if not entry["on_equals_off"]:
                failures.append(f"{name}: the model's logits or gradients differ from the knob-off model's")
    _assert_none(failures)


def test_smalls_ep_layers_keep_upstreams_activation(metrics: dict) -> None:
    """Inkling-2-Small's tiny model on the main row's EP layer: every MoE-layer call runs upstream's activation and
    launches the kernel neither way, and with the knob on the logits and gradients are the knob-off model's bit for bit
    wherever two knob-off steps match each other. Red when Small's EP layers latch the kernel's forward, whose launches
    the Mini checks count under the same instrument."""
    model = _ep_model(EP_SMALL)
    input_ids = _ep_input_ids(model)
    _model_step(model, input_ids)
    counts = _counted_step(model, input_ids)
    on = _model_step(model, input_ids)
    with mock.patch.dict(os.environ, {KNOB: "0"}):
        off, off_again = _model_step(model, input_ids), _model_step(model, input_ids)
    layers = len(named_ep_layers(model))
    entry = {
        "on": counts,
        "knob_off_steps_repeat": _steps_equal(off, off_again),
        "on_equals_off": _steps_equal(on, off),
    }
    metrics[f"ep_small.{EP_SMALL}"] = entry
    log(f"  {EP_SMALL}: {entry} over {layers} EP layers")
    assert counts["moe_calls"] >= layers > 0, (counts, layers)
    assert counts["forward"] == counts["backward"] == 0, f"Small's EP layers launched the kernel: {counts}"
    if entry["knob_off_steps_repeat"]:
        assert entry["on_equals_off"], "Small's logits or gradients moved with the knob on"


@gpu_test_main(exact_world_size=1, prefix="softcapped_glu", partial_state=False)
def run(ctx) -> dict:
    if not is_hopper_gpu():
        # The launcher reads exit 0 with a SKIP line as a skip.
        log("SKIP: the softcapped SwiGLU kernel serves Inkling-2-Mini on Hopper alone")
        sys.exit(0)
    apply_inkling2_patches()
    checks: dict[str, bool] = {}
    metrics: dict = {}
    record_check(checks, "premise_a_libdevice", lambda: test_premise_a_libdevice_files(metrics))
    record_check(checks, "premise_b_bf16_intermediates", lambda: test_premise_b_every_bf16_intermediate(metrics))
    record_check(checks, "premise_c_backward_forms", lambda: test_premise_c_tanh_and_sigmoid_backward_forms(metrics))
    record_check(
        checks, "premise_d_scalar_division", lambda: test_premise_d_scalar_division_is_a_reciprocal_multiply(metrics)
    )
    record_check(checks, "premise_e_extreme_values", lambda: test_premise_e_extreme_values(metrics))
    record_check(checks, "cuda_order_mirror", lambda: test_the_cuda_order_mirror_is_upstream_on_cuda(metrics))
    record_check(
        checks, "no_compile_after_warm_up", lambda: test_no_compile_after_the_warm_up_for_any_shape_or_layout(metrics)
    )
    record_check(checks, "removed_warm_up_compiles", lambda: test_a_removed_warm_up_is_caught_by_the_count(metrics))
    record_check(checks, "realistic", lambda: test_realistic_inputs_bit_for_bit(metrics))
    record_check(checks, "exhaustive", lambda: test_every_bf16_gate_and_up_bit_for_bit(metrics))
    record_check(checks, "shape_list", lambda: test_the_shape_list_bit_for_bit(metrics))
    record_check(checks, "views_and_storage", lambda: test_views_and_separate_storage_bit_for_bit(metrics))
    record_check(checks, "error_vs_fp64", lambda: test_error_against_fp64_no_worse_than_upstream(metrics))
    record_check(checks, "saved_bytes", lambda: test_the_graph_keeps_only_the_operands(metrics))
    record_check(checks, "faster_than_upstream", lambda: test_the_kernel_takes_less_time_than_upstream(metrics))
    record_check(
        checks, "no_grad_forward_only", lambda: test_calls_without_a_gradient_run_the_forward_kernel_alone(metrics)
    )
    record_check(checks, "repeatable", lambda: test_runs_repeat_bit_for_bit(metrics))
    record_check(
        checks, "one_rounding_control", lambda: test_a_one_rounding_change_fails_the_bitwise_comparison(metrics)
    )
    record_check(checks, "dispatch", lambda: test_the_patched_modules_dispatch_on_cuda(metrics))
    record_check(
        checks, "ep_launches", lambda: test_the_ep_grouped_path_launches_the_kernel_once_per_moe_call(metrics)
    )
    record_check(checks, "ep_bitwise", lambda: test_the_ep_grouped_path_is_upstream_bit_for_bit(metrics))
    record_check(checks, "ep_small_upstream", lambda: test_smalls_ep_layers_keep_upstreams_activation(metrics))
    return {"checks": checks, "metrics": metrics}


if __name__ == "__main__":
    run()
