#!/usr/bin/env python
"""Inkling-2-Mini's static short convolutions on the causal depthwise convolution kernel in tiny bf16 models: the
LoRA row's step equal bit for bit to the knob-off step on both of causal-conv1d's backward paths, one forward launch
per call and one backward launch per call recording a gradient; trained weights and autocast on upstream's path; row
shapes, padding, packed rows, checkpointing, FSDP2 and decoding. Each check where the kernel runs has a planted fault
the comparison must see. Inkling-2-Small's LoRA row launches no kernel and keeps the knob-off bits."""

import copy
import os
import sys
from contextlib import ExitStack, contextmanager
from unittest import mock

import torch
import yaml
from peft import LoraConfig, get_peft_model
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.fsdp import fully_shard
from torch.distributed.tensor import DTensor
from transformers.models.inkling2.modeling_inkling2 import Inkling2ShortConvolution
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopShortConvolution

from halo.hardware import is_hopper_gpu
from halo.kernels import causal_depthwise_conv as kernels
from halo.models.families import inkling2_short_convolution as family
from halo.models.families.inkling2 import apply_inkling2_patches
from tests.common.harness import gpu_test_main, record_check
from tests.common.rank_log import log
from tests.common.repo import REPO_ROOT
from tests.common.tiny_models import TINY_MOE_FAMILIES, TINY_MOE_VLM_FAMILIES, tiny_family_model
from tests.cpu.models.inkling2_excitation import excite_fused_paths

DEV = "cuda"
BF16 = torch.bfloat16
KNOB = "HALO_SHORT_CONVOLUTION_KERNELS"
# causal-conv1d's backward reads this per call: "1" its deterministic path, the harness's default, "0" its atomic one.
PACKAGE_PATH_ENV = "CAUSAL_CONV1D_DETERMINISTIC"
LORA_ROW = REPO_ROOT / "examples/sft/inkling2/inkling2-mini-1gpu-lora.yaml"
STATIC_CONVOLUTIONS = (Inkling2ShortConvolution, Inkling2LoopShortConvolution)
FAMILIES = {"small": ("inkling2", "inkling2_text"), "mini": ("inkling2_loop", "inkling2_loop_text")}
# Upstream initializes the taps at std 0.02, where a misread tap can hide under bf16 rounding.
TAP_STD = 0.5
_LORA_RANK = 4
# Two tokens at least, the first target being the second token; decoding runs the one-token rows.
ROW_SHAPES = ((2, 2), (3, 7), (5, 37), (7, 37))


@contextmanager
def step_counts(model):
    """``model``'s static convolution calls (all, and those recording a gradient) and the kernel's launches each
    way."""
    counts = {"calls": 0, "recording": 0, "forward": 0, "backward": 0}
    launch = kernels._launch

    def counted_launch(kernel, *args, **kwargs):
        counts["backward" if kernel is kernels._causal_depthwise_conv_bwd_kernel else "forward"] += 1
        return launch(kernel, *args, **kwargs)

    def count_call(module, args, kwargs):
        hidden_states = args[0] if args else kwargs["hidden_states"]
        counts["calls"] += 1
        counts["recording"] += int(torch.is_grad_enabled() and hidden_states.requires_grad)

    convolutions = [module for module in model.modules() if isinstance(module, STATIC_CONVOLUTIONS)]
    assert convolutions, "no static convolution to count"
    handles = [module.register_forward_pre_hook(count_call, with_kwargs=True) for module in convolutions]
    try:
        with mock.patch.object(kernels, "_launch", counted_launch):
            yield counts
    finally:
        for handle in handles:
            handle.remove()


def _reversed_taps(x, weight, mask, divisor):
    """A planted fault: the kernel reading the taps in reverse."""
    return kernels.causal_depthwise_conv(x, weight.flip(-1), mask, divisor)


def _dropped_mask(x, weight, mask, divisor):
    """A planted fault: the kernel convolving the padding it should zero."""
    return kernels.causal_depthwise_conv(x, weight, None, divisor)


def _environment(knob: str, package_path: str = "1", fault=None):
    stack = ExitStack()
    stack.enter_context(mock.patch.dict(os.environ, {KNOB: knob, PACKAGE_PATH_ENV: package_path}))
    if fault is not None:
        stack.enter_context(mock.patch.object(family, "causal_depthwise_conv", fault))
    return stack


def _excite_taps(model) -> None:
    generator = torch.Generator().manual_seed(7)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name.endswith("conv1d.weight"):
                param.copy_(torch.randn(param.shape, generator=generator) * TAP_STD)


def _tiny(name: str, *, composite: bool = True) -> torch.nn.Module:
    """The family's tiny model in bf16 on the GPU, the paths upstream starts neutral and its taps given values."""
    torch.manual_seed(0)
    vlm, text = FAMILIES[name]
    model = tiny_family_model(TINY_MOE_VLM_FAMILIES[vlm] if composite else TINY_MOE_FAMILIES[text])
    excite_fused_paths(model)
    _excite_taps(model)
    return model.to(DEV, BF16)


def _row_lora_model(name: str) -> torch.nn.Module:
    """The tiny composite with the LoRA SFT row's trainable set: adapters on its targets, every base parameter (the
    taps among them) frozen."""
    targets = yaml.safe_load(LORA_ROW.read_text())["lora_target_modules"]
    torch.manual_seed(1)
    model = get_peft_model(_tiny(name), LoraConfig(r=_LORA_RANK, target_modules=targets, init_lora_weights=False))
    model = model.to(DEV, BF16)
    assert not any(p.requires_grad for n, p in model.named_parameters() if n.endswith("conv1d.weight"))
    return model


def _text_config(model):
    config = model.config
    return getattr(config, "text_config", config)


def _batch(text_config, rows=(2, 37), *, padded: bool = False, packed: bool = False, positions: bool = False) -> dict:
    """``padded``: right padding, each row three tokens shorter than the one before; ``packed``: two documents per
    row, positions restarting at the second; ``positions``: the arange positions a row of one document carries."""
    generator = torch.Generator().manual_seed(rows[0] * 100 + rows[1])
    input_ids = torch.randint(0, text_config.vocab_size, rows, generator=generator).to(DEV)
    batch = {"input_ids": input_ids, "labels": input_ids.clone()}
    if padded:
        mask = torch.ones(rows, dtype=torch.int64)
        for row in range(rows[0]):
            mask[row, rows[1] - 3 * row :] = 0
        batch["attention_mask"] = mask.to(DEV)
        batch["labels"] = torch.where(mask.to(DEV).bool(), input_ids, -100)
    if packed:
        cut = rows[1] // 2
        batch["position_ids"] = torch.cat([torch.arange(cut), torch.arange(rows[1] - cut)]).expand(rows[0], -1).to(DEV)
    if positions:
        batch["position_ids"] = torch.arange(rows[1]).expand(rows[0], -1).to(DEV)
    return batch


def _step(model, batch: dict, knob: str, *, package_path: str = "1", fault=None, autocast: bool = False):
    """Loss, logits, the trainable parameters' gradients and the step's counts under the knob at ``knob``, the forward
    under a bf16 autocast if ``autocast``."""
    model.zero_grad(set_to_none=True)
    with _environment(knob, package_path, fault), step_counts(model) as counts:
        with torch.autocast(DEV, dtype=BF16, enabled=autocast):
            out = model(**batch, use_cache=False)
        out.loss.backward()
    grads = {
        name: (p.grad.full_tensor() if isinstance(p.grad, DTensor) else p.grad).detach().clone()
        for name, p in model.named_parameters()
        if p.grad is not None
    }
    return out.loss.detach(), out.logits.detach(), grads, counts


def _steps_equal(a, b) -> bool:
    return (
        torch.equal(a[0], b[0])
        and torch.equal(a[1], b[1])
        and a[2].keys() == b[2].keys()
        and all(torch.equal(a[2][n], b[2][n]) for n in a[2])
    )


def _assert_equal_steps(run, reference, label: str) -> None:
    assert run[2], f"{label}: no gradient"
    assert run[2].keys() == reference[2].keys(), f"{label}: {sorted(set(run[2]) ^ set(reference[2]))}"
    assert torch.equal(run[0], reference[0]), f"{label}: loss {run[0].item()!r} against {reference[0].item()!r}"
    assert torch.equal(run[1], reference[1]), f"{label}: the logits differ"
    differ = [n for n in run[2] if not torch.equal(run[2][n], reference[2][n])]
    assert not differ, f"{label}: {len(differ)} gradients differ, first {differ[:3]}"


def _assert_on_kernel(counts: dict, label: str, backward: int | None = None) -> None:
    """One forward launch per convolution call, and one backward launch per call that recorded a gradient or, under
    checkpointing (whose no-grad pass or discarded recompute records one no backward reads), ``backward``."""
    assert counts["calls"] > 0, f"{label}: no static convolution ran"
    assert counts["forward"] == counts["calls"], f"{label}: {counts}"
    expected = counts["recording"] if backward is None else backward
    assert counts["backward"] == expected > 0, f"{label}: {counts}, {expected} backward launches expected"


def _compare_on_off(
    model,
    batch: dict,
    label: str,
    *,
    package_path: str = "1",
    on_kernel: bool = True,
    backward: int | None = None,
    faults=(_reversed_taps,),
) -> tuple:
    """The knob-on step against the knob-off step, which must repeat itself for a bitwise comparison to mean anything;
    then each planted fault, which must move the step where the kernel runs."""
    off = _step(model, batch, "0", package_path=package_path)
    off_again = _step(model, batch, "0", package_path=package_path)
    assert _steps_equal(off, off_again), f"{label}: two knob-off steps differ, so no comparison can be bitwise"
    assert off[3]["forward"] == off[3]["backward"] == 0, f"{label}: the knob off launched {off[3]}"
    on = _step(model, batch, "1", package_path=package_path)
    _assert_equal_steps(on, off, label)
    if on_kernel:
        _assert_on_kernel(on[3], label, backward)
        for fault in faults:
            planted = _step(model, batch, "1", package_path=package_path, fault=fault)
            assert not _steps_equal(planted, off), f"control {label}: {fault.__name__} left the step bitwise equal"
    else:
        assert on[3]["forward"] == on[3]["backward"] == 0, f"{label}: the kernel launched {on[3]}"
    log(f"  {label}: {on[3]}")
    return on, off


def check_the_lora_row_runs_on_the_kernel():
    """Both of causal-conv1d's backward paths: every static convolution call of Mini's LoRA row's step launches the
    kernel once forward and, recording a gradient, once backward; loss, logits and every adapter gradient are the
    knob-off step's bit for bit. Red when dispatch is lost (counts), a value moves, or the planted reversed taps go
    unseen."""
    model = _row_lora_model("mini")
    batch = _batch(_text_config(model))
    for package_path in ("0", "1"):
        on, _ = _compare_on_off(model, batch, f"mini lora row path={package_path}", package_path=package_path)
        assert any("lora_B" in n and g.abs().sum() > 0 for n, g in on[2].items()), "no adapter gradient"


def check_smalls_lora_row_reaches_no_kernel():
    """Small's LoRA row, its taps frozen as Mini's are where they take the kernel, on both of causal-conv1d's backward
    paths and on rows carrying their positions: its static convolutions run and launch no kernel, and loss, logits and
    every adapter gradient are the knob-off step's bit for bit. Red when Small's convolution takes the kernel, whose
    launches Mini's LoRA row counts under the same instrument."""
    model = _row_lora_model("small")
    text_config = _text_config(model)
    cases = {f"path={path}": (_batch(text_config), path) for path in ("0", "1")}
    cases["rows with their positions"] = (_batch(text_config, (3, 37), positions=True), "1")
    for label, (batch, package_path) in cases.items():
        on, _ = _compare_on_off(model, batch, f"small lora row {label}", package_path=package_path, on_kernel=False)
        assert on[3]["calls"] > 0, f"small lora row {label}: no static convolution ran"


def check_a_trained_weight_runs_upstream():
    """The tiny model as built trains every parameter, the taps among them: no call reaches the kernel and the step is
    bitwise the knob-off step, tap gradients included. The control forces the dispatch, which must fail loudly (the
    kernel refuses a weight that takes a gradient)."""
    model = _tiny("mini")
    batch = _batch(_text_config(model))
    on, _ = _compare_on_off(model, batch, "trained taps", on_kernel=False)
    assert any(n.endswith("conv1d.weight") for n in on[2]), "no tap gradient"
    with mock.patch.object(family, "_unfusable_reason", return_value=None):
        try:
            _step(model, batch, "1")
        except ValueError as error:
            assert "computes no weight gradient" in str(error)
        else:
            raise AssertionError("control: a forced dispatch with a trained weight ran")


def check_autocast_runs_upstream(metrics: dict):
    """Under autocast every call runs upstream's forward and the step is the knob-off one bit for bit: where
    causal-conv1d is absent, upstream's convolution runs in the autocast dtype. Red if a call under autocast launched
    the kernel. Whether the kernel would have matched this image's upstream there is recorded, not asserted."""
    model = _row_lora_model("mini")
    batch = _batch(_text_config(model))
    off = _step(model, batch, "0", autocast=True)
    assert _steps_equal(off, _step(model, batch, "0", autocast=True)), "two knob-off autocast steps differ"
    on = _step(model, batch, "1", autocast=True)
    assert on[3]["forward"] == on[3]["backward"] == 0, f"autocast: the kernel launched {on[3]}"
    _assert_equal_steps(on, off, "autocast")
    with mock.patch.object(family, "_unfusable_reason", return_value=None):
        forced = _step(model, batch, "1", autocast=True)
    metrics["autocast.forced_kernel_launches"] = forced[3]["forward"]
    metrics["autocast.forced_kernel_matches_upstream"] = _steps_equal(forced, off)


def check_row_shapes_padding_and_packed_rows():
    """Batches of 2 to 7 rows of 2 to 37 tokens, a right-padded batch, rows carrying their own positions, and a
    packed row whose positions restart, which keeps the existing path. The padded batch's control drops the mask,
    which must move the logits at the padding: red if the mask never reaches the kernel."""
    model = _row_lora_model("mini")
    text_config = _text_config(model)
    for rows in ROW_SHAPES:
        _compare_on_off(model, _batch(text_config, rows), f"rows={rows}")
    padded = _batch(text_config, (4, 37), padded=True)
    _compare_on_off(model, padded, "right padding", faults=(_reversed_taps, _dropped_mask))
    _compare_on_off(model, _batch(text_config, (3, 37), positions=True), "rows with their positions")
    _compare_on_off(model, _batch(text_config, (1, 74), packed=True), "packed row", on_kernel=False)


def check_checkpointing(reentrant: bool):
    """Under gradient checkpointing a decoder layer's convolutions run again in the recompute: every pass launches
    the forward kernel, and the backward launches once per call of the plain step, as the reentrant no-grad pass and
    the non-reentrant discarded recompute leave no node a backward reads; the step is the knob-off checkpointed step
    bit for bit."""
    model = _row_lora_model("mini")
    batch = _batch(_text_config(model))
    plain = _step(model, batch, "1")[3]
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": reentrant})
    model.train()
    try:
        label = f"checkpointing reentrant={reentrant}"
        on, _ = _compare_on_off(model, batch, label, backward=plain["backward"])
    finally:
        model.gradient_checkpointing_disable()
    assert on[3]["calls"] > plain["calls"], f"{label}: no recompute counted, {on[3]} against {plain}"


def check_fsdp2(reshard: bool):
    """Under FSDP2 the layer's pre-forward hook hands each convolution its unsharded weight as a plain parameter, so
    the kernel runs, and a reshard between forward and backward refills the weight its backward reads. Red when the
    predicate refuses FSDP2's parameters (counts), or the backward reads a freed weight (gradients)."""
    model = _tiny("mini", composite=False)
    for name, param in model.named_parameters():
        param.requires_grad_(not name.endswith("conv1d.weight"))
    sharded = copy.deepcopy(model)
    mesh = DeviceMesh("cuda", [0])
    for layer in sharded.model.layers:
        fully_shard(layer, mesh=mesh, reshard_after_forward=reshard)
    fully_shard(sharded, mesh=mesh, reshard_after_forward=reshard)
    assert isinstance(sharded.model.layers[0].post_mlp_convolution.conv1d.weight, DTensor)
    _compare_on_off(sharded, _batch(model.config), f"fsdp2 reshard={reshard}")


def check_decoding():
    """Greedy decoding: with the KV cache no call takes the kernel (a cached call is upstream's), without it every
    step's full forward runs the forward kernel alone; tokens and per-step logits are the knob-off ones bit for bit.
    The control reverses the taps in the uncached run, which must move the logits."""
    model = _row_lora_model("mini").eval()
    prompt = _batch(_text_config(model), (2, 9))["input_ids"]

    def generate(knob: str, use_cache: bool, fault=None):
        with _environment(knob, fault=fault), step_counts(model) as counts:
            out = model.generate(
                input_ids=prompt,
                max_new_tokens=6,
                do_sample=False,
                use_cache=use_cache,
                output_logits=True,
                return_dict_in_generate=True,
            )
        return out.sequences, torch.stack(out.logits), counts

    stock = {}
    for use_cache in (True, False):
        stock[use_cache], on = generate("0", use_cache), generate("1", use_cache)
        assert torch.equal(on[0], stock[use_cache][0]), f"use_cache={use_cache}: decoded tokens differ"
        assert torch.equal(on[1], stock[use_cache][1]), f"use_cache={use_cache}: the logits moved"
        launched = on[2]["forward"]
        assert on[2]["backward"] == 0 and launched == (0 if use_cache else on[2]["calls"]), (use_cache, on[2])
    planted = generate("1", False, _reversed_taps)
    assert not torch.equal(planted[1], stock[False][1]), "control: reversed taps left the logits bitwise equal"


@gpu_test_main(exact_world_size=1, prefix="inkling2_short_convolution", partial_state=False)
def run(ctx) -> dict:
    if not is_hopper_gpu():
        # The launcher reads exit 0 with a SKIP line as a skip.
        log("SKIP: the causal depthwise convolution kernel serves Inkling-2-Mini on Hopper alone")
        sys.exit(0)
    apply_inkling2_patches()
    checks: dict[str, bool] = {}
    metrics: dict = {}
    record_check(checks, "lora_row[mini]", check_the_lora_row_runs_on_the_kernel)
    record_check(checks, "small_reaches_no_kernel", check_smalls_lora_row_reaches_no_kernel)
    record_check(checks, "trained_weight_upstream", check_a_trained_weight_runs_upstream)
    record_check(checks, "autocast_upstream", lambda: check_autocast_runs_upstream(metrics))
    record_check(checks, "row_shapes_padding_packing", check_row_shapes_padding_and_packed_rows)
    for reentrant in (True, False):
        record_check(
            checks, f"checkpointing[reentrant={reentrant}]", lambda reentrant=reentrant: check_checkpointing(reentrant)
        )
    for reshard in (False, True):
        record_check(checks, f"fsdp2[reshard={reshard}]", lambda reshard=reshard: check_fsdp2(reshard))
    record_check(checks, "decoding", check_decoding)
    return {"checks": checks, "metrics": metrics}


if __name__ == "__main__":
    run()
