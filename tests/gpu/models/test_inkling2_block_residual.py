#!/usr/bin/env python
"""Inkling 2's block attention residual at Inkling-2-Small's width (4608), over the eight finished blocks of the final
residual, 8,192 tokens, one and three queries: the matmul forward matches upstream's residual and peaks no higher, and
with the query frozen Small's residual keeps it and plain autograd. At Inkling-2-Mini's width (2304) over its four
finished blocks, with the query frozen, the kernel path keeps the matmul form's values bit for bit, its backward on the
kernel, in no more memory. Then tiny Inkling-2-Mini end to end: the LoRA row's trainable set on the kernel, a trained
query on plain autograd, decoding, row shapes, checkpointing and FSDP2, each with a planted fault; and tiny
Inkling-2-Small, whose residuals reach no kernel and keep the knob-off step's bits."""

import copy
import os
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
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopBlockAttentionResidual

from halo.kernels.block_attention_residual import block_attention_residual_backward
from halo.models.families import inkling2 as inkling2_family
from halo.models.families import inkling2_block_residual
from halo.models.families.inkling2 import (
    UPSTREAM_BLOCK_ATTENTION_RESIDUAL_FORWARD,
    _block_attention_residual_forward,
    _block_attention_residual_kernel_forward,
    apply_inkling2_patches,
)
from halo.models.families.inkling2_block_residual import attend_with_kernel_backward
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import fro_rel_err, worst_relative_l2
from tests.common.rank_log import log
from tests.common.repo import REPO_ROOT
from tests.common.tiny_models import TINY_MOE_FAMILIES, TINY_MOE_VLM_FAMILIES, tiny_family_model
from tests.cpu.models.inkling2_excitation import excite_fused_paths

DEV = "cuda"
HIDDEN, BLOCKS, TOKENS = 4608, 8, 8192
# Inkling-2-Mini's width and the finished blocks of its final residual, one per six of its 24 layers.
MINI_HIDDEN, MINI_BLOCKS = 2304, 4
KNOB = "HALO_ATTENTION_RESIDUAL_KERNELS"
LORA_ROW = REPO_ROOT / "examples/sft/inkling2/inkling2-mini-1gpu-lora.yaml"
# The two residual backwards differ by fp32 summation order (about 1e-6); a planted fault moves these by far more.
MODEL_FP32_GRAD_TOL = 1e-4
_LORA_RANK = 4
# Two tokens at least, the first target being the second token; decoding runs the one-token rows.
ROW_SHAPES = ((2, 2), (3, 7), (5, 37), (7, 37))


def knob(value: str):
    return mock.patch.dict(os.environ, {KNOB: value})


def kernel_backwards(fault=None):
    """The kernel's backward entry, counted, or replaced by ``fault``."""
    patch = {"side_effect": fault} if fault is not None else {"wraps": block_attention_residual_backward}
    return mock.patch.object(inkling2_block_residual, "block_attention_residual_backward", **patch)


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


def _zero_query_backward(grad_out, blocks, partial, query, eps):
    """The planted fault: the kernel's backward reads a zero query, which makes every softmax uniform."""
    return block_attention_residual_backward(grad_out, blocks, partial, torch.zeros_like(query), eps)


def check_a_frozen_query_keeps_its_values_and_runs_its_backward_on_the_kernel(num_queries: int) -> None:
    """M7. Mini's widest residual with the query frozen: the kernel path's outputs are the matmul form's bit for bit,
    its gradients match upstream's and it peaks no higher than the matmul form. Red when the frozen residual leaves the
    kernel (no backward launched), a forward value moves, a gradient drifts or the peak rises; the planted zero query
    in the backward must break the gradients' agreement. Upstream's Inkling 2 forward is Mini's line for line."""
    module, block_states, partial, probe = _wide_residual(num_queries, frozen=True, mini=True)
    runs = {}
    for name, forward, mode in (
        ("upstream", UPSTREAM_BLOCK_ATTENTION_RESIDUAL_FORWARD, "0"),
        ("matmul", _block_attention_residual_kernel_forward, "0"),
        ("kernel", _block_attention_residual_kernel_forward, "1"),
    ):
        with knob(mode), kernel_backwards() as launches:
            _scored(forward, module, block_states, partial, probe)
            runs[name] = _scored(forward, module, block_states, partial, probe)
        assert launches.call_count == (2 if mode == "1" else 0), f"{name}: {launches.call_count} kernel backwards"
    upstream, matmul, kernel = runs["upstream"], runs["matmul"], runs["kernel"]
    log(
        f"  frozen, {num_queries} queries: matmul {matmul[2] * 1e3:.1f} ms / {matmul[3]:.2f} GiB, kernel backward "
        f"{kernel[2] * 1e3:.1f} ms / {kernel[3]:.2f} GiB"
    )
    assert torch.equal(kernel[0], matmul[0]), "the kernel path moved a forward value off the matmul form"
    torch.testing.assert_close(kernel[0], upstream[0], rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(kernel[1][0], upstream[1][0], rtol=1e-2, atol=2e-2)
    torch.testing.assert_close(kernel[1][1], upstream[1][1], rtol=1e-4, atol=1e-4)
    assert kernel[3] <= matmul[3], f"the kernel path peaks at {kernel[3]:.2f} GiB, the matmul form at {matmul[3]:.2f}"
    with knob("1"), kernel_backwards(_zero_query_backward):
        planted = _scored(_block_attention_residual_kernel_forward, module, block_states, partial, probe)
    assert fro_rel_err(planted[1][0], upstream[1][0]) > 1e-2, "control: a zero query in the backward matched upstream"


def check_smalls_frozen_residual_keeps_plain_autograd(num_queries: int) -> None:
    """Small's widest residual with the query frozen, called through its class: with the knob on it launches no kernel
    backward, and its outputs and input gradients are the knob-off call's bit for bit. Red when Small's class takes the
    kernel path, whose backward M7 counts under the same instrument."""
    module, block_states, partial, probe = _wide_residual(num_queries, frozen=True)
    runs = {}
    for mode in ("0", "1"):
        with knob(mode), kernel_backwards() as launches:
            runs[mode] = _scored(torch.nn.Module.__call__, module, block_states, partial, probe)
        assert launches.call_count == 0, f"knob {mode}: {launches.call_count} kernel backwards on Small's residual"
    on, off = runs["1"], runs["0"]
    assert torch.equal(on[0], off[0]), "the knob moved an output of Small's residual"
    assert all(torch.equal(a, b) for a, b in zip(on[1], off[1], strict=True)), "the knob moved an input gradient"


def expected_kernel_backwards(text_config) -> int:
    """Attention residual backwards of one step: every decoder layer run (a looped layer once per pass) has an MLP
    input and, past layer 0, an attention input, then the final residual and one message read per looped layer and
    later pass. Each runs its backward once, a checkpointed layer's after its recompute."""
    looped = text_config.loop_layer_index_end - text_config.loop_layer_index_start
    later_passes = text_config.loop_num_passes - 1
    decoder = 2 * (text_config.num_hidden_layers + looped * later_passes) - 1
    return decoder + 1 + looped * later_passes


def _tiny_mini(*, composite: bool = True) -> torch.nn.Module:
    torch.manual_seed(0)
    family = TINY_MOE_VLM_FAMILIES["inkling2_loop"] if composite else TINY_MOE_FAMILIES["inkling2_loop_text"]
    model = tiny_family_model(family)
    excite_fused_paths(model)
    return model.to(DEV)


def _row_lora_model() -> torch.nn.Module:
    """Tiny Mini in fp32 with the LoRA SFT row's trainable set: adapters on the targets its config names, every base
    parameter, the queries among them, frozen."""
    targets = yaml.safe_load(LORA_ROW.read_text())["lora_target_modules"]
    torch.manual_seed(1)
    model = get_peft_model(_tiny_mini(), LoraConfig(r=_LORA_RANK, target_modules=targets, init_lora_weights=False))
    assert not any(p.requires_grad for n, p in model.named_parameters() if n.endswith(".query"))
    return model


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
    """Loss, gradients of the trainable parameters and kernel backwards of one step under the knob at ``mode``;
    ``fault`` replaces the kernel's backward."""
    model.zero_grad(set_to_none=True)
    with knob(mode), kernel_backwards(fault) as launches:
        loss = model(**batch, use_cache=False).loss
        loss.backward()
    grads = {
        name: (p.grad.full_tensor() if isinstance(p.grad, DTensor) else p.grad).detach().clone()
        for name, p in model.named_parameters()
        if p.grad is not None
    }
    return loss.item(), grads, launches.call_count


def _gradient_gap(run, reference) -> tuple[float, str | None]:
    """The worst relative gradient gap of two ``_loss_and_grads`` runs and its parameter: NaN when any parameter's gap
    is, wherever it sits, and ``inf`` where a gradient zero in ``reference`` is not zero in ``run``."""
    grads, ref_grads = run[1], reference[1]
    assert grads.keys() == ref_grads.keys(), sorted(set(grads) ^ set(ref_grads))
    return worst_relative_l2(grads, ref_grads)


def _assert_agrees(run, reference, label: str) -> None:
    """The loss bit for bit, as the kernel path's forward is the knob-off one; the gradients within fp32 order."""
    assert run[0] == reference[0], f"{label}: loss {run[0]!r} where the knob off gives {reference[0]!r}"
    gap, worst = _gradient_gap(run, reference)
    assert gap <= MODEL_FP32_GRAD_TOL, f"{label}: gradients {gap:.2e} apart at {worst}"


def _assert_fault_is_caught(run, reference, label: str) -> None:
    gap, _ = _gradient_gap(run, reference)
    # The agreement bound negated, so a NaN, which fails that bound, counts as caught.
    assert not gap <= MODEL_FP32_GRAD_TOL, f"control {label}: a zero query in the backward agreed ({gap:.2e})"


def _assert_planted_gradients_fail_the_bound(run, reference) -> None:
    """Controls for the gradient bound on two runs that agree: a NaN in the last nonzero gradient, behind another
    nonzero one, where the builtin ``max`` drops it, and that gradient against a reference holding zero there must each
    fail ``_assert_agrees``."""
    nonzero = [name for name, grad in reference[1].items() if grad.any()]
    assert len(nonzero) > 1, f"control: {len(nonzero)} nonzero gradients leave none behind another"
    last = nonzero[-1]
    with_nan = {**run[1], last: run[1][last].clone()}
    with_nan[last][(0,) * with_nan[last].dim()] = float("nan")
    zeroed = {**reference[1], last: torch.zeros_like(reference[1][last])}
    cases = {"a NaN": (with_nan, reference[1]), "a gradient the reference holds at zero": (run[1], zeroed)}
    for fault, (grads, ref_grads) in cases.items():
        try:
            _assert_agrees((run[0], grads, run[2]), (reference[0], ref_grads, reference[2]), "control")
        except AssertionError:
            continue
        raise AssertionError(f"control: {fault} at {last} passed the gradient bound")


def check_the_lora_row_runs_on_the_kernels():
    """M1/M2. Every residual call of the LoRA row's step runs its backward on the kernel, as many as the config
    implies, the loss is the knob-off loss bit for bit and the adapter gradients match it. Red when dispatch is lost
    (count), a call runs under autocast or with a trained query (count), the forward moves (loss) or the kernel reads
    wrongly (gradients; the planted zero query). The gradient bound's own controls plant a NaN past the first gradient
    and move a gradient the reference holds at zero."""
    model = _row_lora_model()
    batch = _batch(model.config.text_config)
    expected = expected_kernel_backwards(model.config.text_config)
    stock, fused = _loss_and_grads(model, batch, "0"), _loss_and_grads(model, batch, "1")
    assert stock[2] == 0, f"the knob off ran {stock[2]} kernel backwards"
    assert fused[2] == expected, f"{fused[2]} of {expected} residual calls ran their backward on the kernel"
    assert any("lora_B" in name and g.abs().sum() > 0 for name, g in fused[1].items()), "no adapter gradient"
    _assert_agrees(fused, stock, "lora row")
    _assert_planted_gradients_fail_the_bound(fused, stock)
    _assert_fault_is_caught(_loss_and_grads(model, batch, "1", fault=_zero_query_backward), stock, "lora row")


def check_a_trained_query_keeps_the_matmul_form():
    """M3. The tiny model as built trains every parameter, the queries among them: no call reaches the kernel and the
    step is bitwise the knob-off step, query gradients included. The control forces the dispatch, which must fail
    loudly (the kernel path refuses a query that takes a gradient)."""
    model = _tiny_mini()
    batch = _batch(model.config.text_config)
    stock, fused = _loss_and_grads(model, batch, "0"), _loss_and_grads(model, batch, "1")
    assert fused[2] == 0, f"{fused[2]} calls with a trained query ran their backward on the kernel"
    assert any(name.endswith(".query") for name in fused[1]), "no query gradient"
    assert fused[0] == stock[0] and all(torch.equal(fused[1][n], g) for n, g in stock[1].items())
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
    assert torch.equal(fused[1], stock[1]), f"the logits moved by {fro_rel_err(fused[1], stock[1]):.2e}"
    assert not torch.equal(planted[1], stock[1]), "control: a nudged residual left the logits bitwise equal"


def check_row_shapes_and_packed_rows():
    """M5. Batches of 2 to 7 rows of 2 to 37 tokens, and a packed row whose positions restart: each step runs every
    residual's backward on the kernel, its loss is the knob-off loss bit for bit and its gradients match. Red when a
    shape escapes the kernel or is computed wrong there."""
    model = _row_lora_model()
    expected = expected_kernel_backwards(model.config.text_config)
    text_config = model.config.text_config
    batches = {f"rows={rows}": _batch(text_config, rows) for rows in ROW_SHAPES}
    batches["packed"] = _batch(text_config, (1, 74), packed=True)
    for label, batch in batches.items():
        stock, fused = _loss_and_grads(model, batch, "0"), _loss_and_grads(model, batch, "1")
        assert fused[2] == expected, f"{label}: {fused[2]} of {expected} calls ran their backward on the kernel"
        _assert_agrees(fused, stock, label)
    _assert_fault_is_caught(_loss_and_grads(model, batch, "1", fault=_zero_query_backward), stock, "packed")


def check_checkpointing_matches_the_plain_backward(reentrant: bool):
    """M6. Under gradient checkpointing a decoder layer's residuals run again in the recompute, which alone runs their
    backward, once per call; the loss is the knob-off checkpointed loss bit for bit, the no-grad pass and the
    recompute alike, and the gradients match it. Red when the recompute takes another path or the Function misbehaves
    inside it."""
    model = _row_lora_model()
    batch = _batch(model.config.text_config)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": reentrant})
    model.train()
    try:
        stock = _loss_and_grads(model, batch, "0")
        checkpointed = _loss_and_grads(model, batch, "1")
        planted = _loss_and_grads(model, batch, "1", fault=_zero_query_backward)
    finally:
        model.gradient_checkpointing_disable()
    expected = expected_kernel_backwards(model.config.text_config)
    assert checkpointed[2] == expected, f"reentrant={reentrant}: {checkpointed[2]} of {expected} kernel backwards"
    _assert_agrees(checkpointed, stock, f"reentrant={reentrant}")
    _assert_fault_is_caught(planted, stock, f"reentrant={reentrant}")


def check_fsdp2_matches_a_plain_run():
    """M8. Under FSDP2 the layer's pre-forward hook hands each residual its unsharded query as a plain parameter, so
    the kernel backward runs, and a reshard between forward and backward refills the query it reads. Red when the
    predicate refuses FSDP2's parameters (count 0), the forward moves off the knob-off one (loss) or the backward reads
    a freed query (gradients off)."""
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
        assert run[2] == expected_kernel_backwards(model.config), f"reshard={reshard}: {run[2]} kernel backwards"
        _assert_agrees(run, stock, f"reshard={reshard}")
    _assert_fault_is_caught(_loss_and_grads(sharded, batch, "1", fault=_zero_query_backward), stock, "fsdp2")


def _small_step(model, batch: dict, mode: str) -> tuple:
    """Loss, logits, every gradient and the calls into the kernel path (its entry and its backward) of one step under
    the knob at ``mode``."""
    model.zero_grad(set_to_none=True)
    with (
        knob(mode),
        kernel_backwards() as launches,
        mock.patch.object(
            inkling2_family, "attend_with_kernel_backward", wraps=attend_with_kernel_backward
        ) as entries,
    ):
        out = model(**batch, use_cache=False)
        out.loss.backward()
    grads = {name: p.grad.detach().clone() for name, p in model.named_parameters() if p.grad is not None}
    return out.loss.detach(), out.logits.detach(), grads, entries.call_count + launches.call_count


def check_smalls_residuals_reach_no_kernel():
    """M9. Tiny Inkling-2-Small in fp32 with its queries frozen, the trainable set on which Mini's residuals take the
    kernel: on a row of one document, a packed row and under both checkpointing modes, with the knob on no residual
    call enters the kernel path or launches its backward, and the loss, logits and every gradient are the knob-off
    step's bit for bit. Red when one of Small's residuals takes the kernel path, whose calls M1 to M8 count on Mini
    under the same instruments."""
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
            assert torch.equal(on[0], off[0]) and torch.equal(on[1], off[1]), f"{label}: the loss or logits moved"
            differ = [name for name, grad in off[2].items() if not torch.equal(on[2][name], grad)]
            assert not differ, f"{label}: {len(differ)} gradients moved, first {differ[:3]}"


@gpu_test_main(exact_world_size=1, prefix="inkling2_block_residual", partial_state=False)
def run(ctx) -> dict:
    apply_inkling2_patches()
    checks: dict[str, bool] = {}
    record_check(checks, "one_query", lambda: check_matches_upstream_in_no_more_memory(1))
    record_check(checks, "three_queries", lambda: check_matches_upstream_in_no_more_memory(3))
    # Full fp32 for the checks against the kernel backward, which sums in fp32; the two above compare matmul forms at
    # the image's own precision.
    torch.backends.cuda.matmul.allow_tf32 = False
    frozen = check_a_frozen_query_keeps_its_values_and_runs_its_backward_on_the_kernel
    record_check(checks, "frozen_one_query", lambda: frozen(1))
    record_check(checks, "frozen_three_queries", lambda: frozen(3))
    small_frozen = check_smalls_frozen_residual_keeps_plain_autograd
    record_check(checks, "small_frozen_one_query", lambda: small_frozen(1))
    record_check(checks, "small_frozen_three_queries", lambda: small_frozen(3))
    record_check(checks, "lora_row_on_kernels", check_the_lora_row_runs_on_the_kernels)
    record_check(checks, "trained_query_matmul", check_a_trained_query_keeps_the_matmul_form)
    record_check(checks, "cached_decoding", check_decoding_with_a_cache_matches)
    record_check(checks, "row_shapes_and_packing", check_row_shapes_and_packed_rows)
    for reentrant in (True, False):
        record_check(
            checks,
            f"checkpointing[reentrant={reentrant}]",
            lambda: check_checkpointing_matches_the_plain_backward(reentrant),
        )
    record_check(checks, "fsdp2", check_fsdp2_matches_a_plain_run)
    record_check(checks, "small_reaches_no_kernel", check_smalls_residuals_reach_no_kernel)
    return {"checks": checks}


if __name__ == "__main__":
    run()
