#!/usr/bin/env python
"""The tiny Inkling-2-Mini model in bf16 with the head-vector norms on Halo's kernels against the same model with
``HALO_INKLING2_NORM_KERNELS=0``. On rows of one document every query, key, value and relative-state norm call runs on
the kernels; on a packed row exactly the calls whose input is contiguous and 16-byte aligned do, each call site's
layouts and paths recorded. Each call returns upstream's output and input gradient for the operands and cotangent it
met there; the loss, the logits and every parameter gradient are equal (``torch.equal``) on eager attention and
``inkling2_relative_flex``, under both checkpointing modes, on packed, padded and short rows, on the composite with
the LoRA row's adapters, under FSDP2 and in cached greedy decoding; a trained scale runs upstream's forward, logged
once. A planted fault turns each comparison red, and each rests on the premise that two knob-off steps repeat bit for
bit. The tiny Inkling 2 (Small) model, on the same rows and modes, calls no kernel and keeps the knob-off bits."""

import contextlib
import copy
import os
import sys
from unittest import mock

import torch
import yaml
from peft import LoraConfig, get_peft_model
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.fsdp import fully_shard
from torch.distributed.tensor import DTensor

from halo.hardware import is_hopper_gpu
from halo.kernels import head_vector_norm as kernels
from halo.kernels.head_vector_norm import has_kernel_layout, head_vector_l2_clip, head_vector_rms_norm
from halo.models.attention.inkling2_relative_flex import INKLING2_RELATIVE_FLEX, register_inkling2_relative_flex
from halo.models.families import inkling2_head_norm as family
from halo.models.families.inkling2 import UPSTREAM_HEAD_NORM_FORWARDS, apply_inkling2_patches
from tests.common.harness import gpu_test_main, record_check
from tests.common.rank_log import log, logged_messages
from tests.common.repo import REPO_ROOT
from tests.common.tiny_models import TINY_MOE_FAMILIES, TINY_MOE_VLM_FAMILIES, tiny_family_model
from tests.cpu.models.inkling2_excitation import TINY_INKLING2_CLIPPING, excite_fused_paths
from tests.cpu.models.softcapped_glu_reference import mismatch_report

DEV = "cuda"
BF16 = torch.bfloat16
KNOB = "HALO_INKLING2_NORM_KERNELS"
LORA_ROW = REPO_ROOT / "examples/sft/inkling2/inkling2-mini-1gpu-lora.yaml"
# The text models whose norms take the kernels, and Inkling-2-Small's, whose norms never do.
KERNEL_FAMILIES = ("inkling2_loop_text",)
SMALL = "inkling2_text"
# Past the tiny models' 16-token window and relative extent, and short of inkling2_relative_flex's 129-token minimum row,
# to which a shorter row is padded.
LENGTH = 48
# Past that minimum: a row flex takes unpadded.
LONG_ROW = 160
# Short and odd-length rows beside the default batch; one-token rows run in decoding, where a step has a target.
ROW_SHAPES = ((1, 3), (3, 7), (5, 37))
_LORA_RANK = 4
# The planted fault's threshold factor: a clip a hair looser moves every clipped vector.
_FAULT_FACTOR = 1.01
_HEAD_NORM_CLASSES = family._L2_CLIP_CLASSES + family._SCALED_L2_CLIP_CLASSES + family._LOG_SCALED_L2_CLIP_CLASSES
# The fallback a packed row's channel-major keys and values take, logged once.
_LAYOUT_FALLBACK = "not contiguous at a 16-byte-aligned address"


def _model(name: str, *, composite: bool = False, train_scales: bool = False, attention: str = "eager"):
    """``name``'s tiny model in bf16 under the clipping overrides, its zero-initialized paths and its norm scales given
    values, the scales frozen (the kernels take no trained scale) unless ``train_scales``."""
    torch.manual_seed(0)
    families = TINY_MOE_VLM_FAMILIES if composite else TINY_MOE_FAMILIES
    model = tiny_family_model(families[name], overrides=TINY_INKLING2_CLIPPING)
    excite_fused_paths(model)
    model.to(device=DEV, dtype=BF16)
    for param_name, param in model.named_parameters():
        if param_name.endswith("norm.scale"):
            param.requires_grad_(train_scales)
    _text_config(model)._attn_implementation = attention
    return model


def _text_config(model):
    return getattr(model.config, "text_config", model.config)


def _batch(text_config, rows=(2, LENGTH), *, packed: bool = False, padded: bool = False) -> dict:
    generator = torch.Generator().manual_seed(rows[0] * 100 + rows[1])
    input_ids = torch.randint(3, text_config.vocab_size, rows, generator=generator)
    batch = {"input_ids": input_ids, "labels": input_ids.clone()}
    if packed:  # two documents a row, positions restarting at the second
        cut = rows[1] // 3
        batch["position_ids"] = torch.cat([torch.arange(cut), torch.arange(rows[1] - cut)]).expand(rows[0], -1)
    if padded:  # the second row left-padded
        mask = torch.ones_like(input_ids)
        mask[1, :7] = 0
        batch["attention_mask"] = mask
        batch["labels"] = input_ids.masked_fill(mask == 0, -100)
    return {key: value.to(DEV) for key, value in batch.items()}


def _layer_calls(text_config) -> int:
    """Decoder-layer calls of one forward: a looped layer runs once per pass."""
    if not hasattr(text_config, "loop_num_passes"):
        return text_config.num_hidden_layers
    looped = text_config.loop_layer_index_end - text_config.loop_layer_index_start
    return text_config.num_hidden_layers + looped * (text_config.loop_num_passes - 1)


def _expected_calls(model, forwards: int = 1) -> dict[str, int]:
    """Each layer call clips its queries, keys and relative states and normalizes its values."""
    layers = _layer_calls(_text_config(model)) * forwards
    return {"clip": 3 * layers, "rms": layers}


def _nudged_clip(x, threshold, scale=None, tau=None):
    """The planted fault: the kernels' clip at a slightly larger threshold."""
    return head_vector_l2_clip(x, threshold * _FAULT_FACTOR, scale, tau)


@contextlib.contextmanager
def _kernel_calls(fault=None):
    """The calls into each kernel entry point inside the block, counted; ``fault`` stands in for the clip's."""
    with (
        mock.patch.object(family, "head_vector_l2_clip", wraps=fault or head_vector_l2_clip) as clip,
        mock.patch.object(family, "head_vector_rms_norm", wraps=head_vector_rms_norm) as rms,
    ):
        yield lambda: {"clip": clip.call_count, "rms": rms.call_count}


def _local(grad: torch.Tensor) -> torch.Tensor:
    return grad.full_tensor() if isinstance(grad, DTensor) else grad


def _step(model, batch: dict, knob: str, *, fault=None) -> dict:
    """One forward and backward with the knob at ``knob``: loss, logits, every gradient and the kernel calls."""
    model.zero_grad(set_to_none=True)
    with mock.patch.dict(os.environ, {KNOB: knob}), _kernel_calls(fault) as calls:
        out = model(**batch, use_cache=False)
        out.loss.backward()
    grads = {name: _local(p.grad).detach().clone() for name, p in model.named_parameters() if p.grad is not None}
    return {"loss": out.loss.detach(), "logits": out.logits.detach(), "grads": grads, "calls": calls()}


def _differences(run: dict, reference: dict) -> list[str]:
    """What of two steps differs in any bit: the loss, the logits, which parameters hold a gradient, a gradient."""
    found = []
    if not torch.equal(run["loss"], reference["loss"]):
        found.append(f"loss {run['loss'].item()!r} against {reference['loss'].item()!r}")
    if not torch.equal(run["logits"], reference["logits"]):
        found.append("logits")
    if run["grads"].keys() != reference["grads"].keys():
        found.append(f"gradients held by {sorted(run['grads'].keys() ^ reference['grads'].keys())[:4]}")
    found += [
        f"gradient of {name}"
        for name, grad in reference["grads"].items()
        if name in run["grads"] and not torch.equal(run["grads"][name], grad)
    ]
    return found


class _NormCallRecorder:
    """Forward hooks on the model's head-vector norms keeping, per call that records a gradient, the module, its input
    and positions, whether the input had the kernels' layout, the path the call took, its output, the cotangent
    reaching the output and the input's gradient. The L2 clip inside a log-scaled clip carries no hook: a hook there
    sends the call to upstream's forward."""

    def __init__(self, model):
        self.records: list[dict] = []
        inner = {id(m.l2_clip) for m in model.modules() if isinstance(m, family._LOG_SCALED_L2_CLIP_CLASSES)}
        # A call site: the decoder layer's class and the norm's path within the layer.
        layers = {
            name: type(module).__name__
            for name, module in model.named_modules()
            if type(module).__name__.endswith("DecoderLayer")
        }
        self._sites = {}
        for name, module in model.named_modules():
            if (isinstance(module, _HEAD_NORM_CLASSES) and id(module) not in inner) or (
                isinstance(module, family._RMS_NORM_CLASSES) and name.endswith("v_proj.norm")
            ):
                layer = max((prefix for prefix in layers if name.startswith(f"{prefix}.")), key=len)
                self._sites[module] = f"{layers[layer]} {name[len(layer) + 1 :]}"
        self._handles = [module.register_forward_hook(self._keep, with_kwargs=True) for module in self._sites]

    def _keep(self, module, args, kwargs, output) -> None:
        x = args[0]
        if x.dtype != BF16 or not output.requires_grad:
            return
        positions = args[1] if len(args) > 1 else kwargs.get("position_ids")
        record = {
            "module": module,
            "site": self._sites[module],
            "x": x.detach().clone(),
            "kernel_layout": has_kernel_layout(x),
            "path": "kernels"
            if getattr(output.grad_fn, "_forward_cls", None) is kernels._HeadVectorNorm
            else "upstream",
            "positions": positions,
            "out": output.detach().clone(),
        }
        # Kept as it arrives, strides and all: upstream's backward then meets the layout the kernels met.
        output.register_hook(lambda grad: record.__setitem__("grad", grad.detach()))
        x.register_hook(lambda grad: record.__setitem__("dx", grad.detach().clone()))
        self.records.append(record)

    def remove(self) -> None:
        for handle in self._handles:
            handle.remove()


def _upstream_vjp(record: dict) -> tuple[torch.Tensor, torch.Tensor]:
    """Upstream's forward of the recorded module on the recorded input and positions, and its input gradient for the
    recorded cotangent."""
    module = record["module"]
    forward = UPSTREAM_HEAD_NORM_FORWARDS[type(module).__name__]
    x = record["x"].clone().requires_grad_()
    if type(module).__name__.endswith("ScaledL2Clip"):
        out = forward(module, x, record["positions"])
    else:
        out = forward(module, x)
    out.backward(record["grad"])
    return out.detach(), x.grad


def _in_situ_differences(label: str, records: list[dict], metrics: dict) -> list[str]:
    """Each recorded call's output and input gradient against upstream's for its operands and cotangent."""
    found = []
    for index, record in enumerate(records):
        missing = {"grad", "dx"} - record.keys()
        if missing:
            found.append(f"{label} call {index}: no {sorted(missing)} reached it")
            continue
        want = _upstream_vjp(record)
        for name, got, expected in zip(("out", "dx"), (record["out"], record["dx"]), want, strict=True):
            report = mismatch_report(got, expected, {"x": record["x"]})
            if report["mismatched"]:
                metrics[f"{label}.call{index}.{name}"] = report
                found.append(
                    f"{label} call {index} ({type(record['module']).__name__}) {name}: {report['mismatched']}"
                )
    return found


def _recorded_step(model, batch: dict, *, fault=None) -> list[dict]:
    recorder = _NormCallRecorder(model)
    try:
        _step(model, batch, "1", fault=fault)
    finally:
        recorder.remove()
    return recorder.records


def _layout_name(t: torch.Tensor) -> str:
    """A ``[B, N, H, D]`` tensor's layout: token-major (contiguous), head-major (``[B, H, N, D]`` storage),
    channel-major (``[B, H, D, N]`` storage, a packed short convolution's), or its strides."""
    if t.is_contiguous():
        return "token-major"
    if t.transpose(1, 2).is_contiguous():
        return "head-major"
    if t.permute(0, 2, 3, 1).is_contiguous():
        return "channel-major"
    return f"strides {t.stride()}"


def _call_site_layouts(records: list[dict]) -> dict[str, dict[str, dict[str, int]]]:
    """Per call site (decoder layer class and module path), how many calls met each input and cotangent layout and
    took each path."""
    sites: dict[str, dict[str, dict[str, int]]] = {}
    for record in records:
        site = sites.setdefault(record["site"], {"input": {}, "cotangent": {}, "path": {}})
        grad = record.get("grad")
        input_layout = _layout_name(record["x"]) + ("" if record["kernel_layout"] else " (not the kernels')")
        for side, name in (
            ("input", input_layout),
            ("cotangent", "none" if grad is None else _layout_name(grad)),
            ("path", record["path"]),
        ):
            site[side][name] = site[side].get(name, 0) + 1
    return sites


def _kernel_layout_calls(label: str, records: list[dict], *, packed: bool) -> dict[str, int]:
    """The calls into each kernel entry point the recorded calls make: every call on a row of one document; on a
    packed row those whose input has the kernels' layout. Raises where a call took another path."""
    wrong = [
        f"{record['site']}: {record['path']} on a {_layout_name(record['x'])} input"
        for record in records
        if (record["path"] == "kernels") != (record["kernel_layout"] or not packed)
    ]
    assert not wrong, f"{label}: {len(wrong)} calls took another path:\n  " + "\n  ".join(wrong[:12])
    rms = sum(isinstance(record["module"], family._RMS_NORM_CLASSES) for record in records if record["kernel_layout"])
    return {"clip": sum(record["kernel_layout"] for record in records) - rms, "rms": rms}


def _compare_knobs(label: str, model, batch: dict, *, forwards: int = 1, packed_metrics: dict | None = None) -> dict:
    """The premise (two knob-off steps equal in every bit), then the knob-on step equal to them in every bit, then the
    planted fault, which must move the step. On a row of one document every norm call runs on the kernels and no
    fallback is logged; on a packed row (``packed_metrics``, where each call site's layouts and paths go) exactly the
    calls whose input has the kernels' layout do, the rest logging the layout's fallback alone. Returns the knob-on
    step."""
    off, again = _step(model, batch, "0"), _step(model, batch, "0")
    repeat = _differences(again, off)
    assert not repeat, f"{label}: premise: two knob-off steps differ in {repeat[:3]}, so no comparison holds"
    with mock.patch.object(family, "_warned_fallbacks", set()) as warned:
        on = _step(model, batch, "1")
    differences = _differences(on, off)
    assert not differences, f"{label}: the kernels' step differs from the knob-off step in {differences[:5]}"
    expected = _expected_calls(model, forwards)
    if packed_metrics is not None:
        records = _recorded_step(model, batch)
        assert len(records) == sum(expected.values()), f"{label}: {len(records)} calls recorded a gradient"
        expected = _kernel_layout_calls(label, records, packed=True)
        packed_metrics[f"{label}.call_sites"] = _call_site_layouts(records)
        warned = {reason for reason in warned if _LAYOUT_FALLBACK not in reason}
    assert on["calls"] == expected, f"{label}: {on['calls']} norm calls on the kernels where {expected} run"
    assert off["calls"] == {"clip": 0, "rms": 0}, f"{label}: the knob off ran the kernels {off['calls']}"
    assert not warned, f"{label}: fallbacks logged: {sorted(warned)}"
    planted = _step(model, batch, "1", fault=_nudged_clip)
    assert _differences(planted, off), f"{label}: control: the nudged clip left the step unchanged"
    log(f"  {label}: equal in every bit over {len(on['grads'])} gradients, {on['calls']}")
    return on


def check_every_call_is_upstream_in_situ(metrics: dict) -> None:
    """Every norm call of a step, on eager attention and on ``inkling2_relative_flex`` (a packed row shorter than its
    129-token minimum, which it pads and slices back, and a longer row it takes unpadded), returns upstream's output
    and input gradient bit for bit for the operands, positions and cotangent it met there, in the layout it met it in;
    on the rows of one document each on the kernels, on the packed row each whose input has the kernels' layout, the
    layouts and paths of each call site in ``metrics``. Red if a call in the model departs from upstream even where the
    model-level sums hide it; the control's nudged clip must differ."""
    found = []
    for name in KERNEL_FAMILIES:
        for attention, rows, packed in (
            ("eager", (2, LENGTH), False),
            (INKLING2_RELATIVE_FLEX, (1, 2 * LENGTH), True),
            (INKLING2_RELATIVE_FLEX, (1, LONG_ROW), False),
        ):
            model = _model(name, attention=attention)
            batch = _batch(model.config, rows, packed=packed)
            label = f"{name} {attention} rows={rows}"
            records = _recorded_step(model, batch)
            expected = sum(_expected_calls(model).values())
            assert len(records) == expected, f"{label}: {len(records)} recorded calls where {expected} run"
            metrics[f"{label}.call_sites"] = _call_site_layouts(records)
            _kernel_layout_calls(label, records, packed=packed)
            found += _in_situ_differences(label, records, metrics)
            control = _in_situ_differences(f"control {label}", _recorded_step(model, batch, fault=_nudged_clip), {})
            assert control, f"{label}: control: the per-call comparison missed the nudged clip"
    assert not found, f"{len(found)} calls differ from upstream:\n  " + "\n  ".join(found[:12])


def check_eager_and_flex_steps_are_equal() -> None:
    """Mini's text model on eager attention and on ``inkling2_relative_flex``."""
    for name in KERNEL_FAMILIES:
        for attention in ("eager", INKLING2_RELATIVE_FLEX):
            model = _model(name, attention=attention)
            _compare_knobs(f"{name} {attention}", model, _batch(model.config))


def check_packed_padded_and_short_rows(metrics: dict) -> None:
    """On both attentions: a packed row (positions restarting, so each document's log scale restarts), a left-padded
    batch, and short and odd-length rows, every one shorter than ``inkling2_relative_flex``'s 129-token minimum."""
    for name in KERNEL_FAMILIES:
        for attention in ("eager", INKLING2_RELATIVE_FLEX):
            model = _model(name, attention=attention)
            packed = _batch(model.config, (1, 2 * LENGTH), packed=True)
            _compare_knobs(f"{name} {attention} packed", model, packed, packed_metrics=metrics)
            _compare_knobs(f"{name} {attention} padded", model, _batch(model.config, padded=True))
            for rows in ROW_SHAPES:
                _compare_knobs(f"{name} {attention} rows={rows}", model, _batch(model.config, rows))


def check_checkpointing(reentrant: bool) -> None:
    """Under gradient checkpointing each layer's norms run again in the recompute (after a no-grad pass when
    reentrant): twice the calls, the same bits."""
    for name in KERNEL_FAMILIES:
        model = _model(name)
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": reentrant})
        model.train()
        _compare_knobs(f"{name} reentrant={reentrant}", model, _batch(model.config), forwards=2)


def check_the_lora_row(metrics: dict) -> None:
    """The main row's setup scaled down: the composite Inkling-2-Mini with the LoRA row's adapters (every base
    parameter frozen, the scales among them) on ``inkling2_relative_flex``, on a row of one document as the main row's
    are (every call on the kernels) and on a packed row. Red also if no adapter gradient reached a step. The layouts
    and paths each call site met go to ``metrics``."""
    model = _model("inkling2_loop", composite=True, attention=INKLING2_RELATIVE_FLEX)
    targets = yaml.safe_load(LORA_ROW.read_text())["lora_target_modules"]
    torch.manual_seed(1)
    model = get_peft_model(model, LoraConfig(r=_LORA_RANK, target_modules=targets, init_lora_weights=False))
    for packed in (False, True):
        label = f"lora row packed={packed}"
        batch = _batch(_text_config(model), (1, LONG_ROW), packed=packed)
        on = _compare_knobs(label, model, batch, packed_metrics=metrics if packed else None)
        assert any("lora_B" in name and grad.abs().sum() > 0 for name, grad in on["grads"].items()), label
        assert all("lora_" in name for name in on["grads"]), f"{label}: a base parameter trained beside the adapters"
        if not packed:
            metrics[f"{label}.call_sites"] = _call_site_layouts(_recorded_step(model, batch))
        log(f"  {label} layouts and paths per call site: {metrics[f'{label}.call_sites']}")


def check_fsdp2() -> None:
    """Under FSDP2 each layer's pre-forward hook hands the norms their unsharded scale as a plain parameter, so the
    kernels run, and a reshard between forward and backward refills the scale the backward reads."""
    model = _model("inkling2_loop_text")
    batch = _batch(model.config)
    mesh = DeviceMesh("cuda", [0])
    for reshard in (False, True):
        sharded = copy.deepcopy(model)
        for layer in sharded.model.layers:
            fully_shard(layer, mesh=mesh, reshard_after_forward=reshard)
        fully_shard(sharded, mesh=mesh, reshard_after_forward=reshard)
        scales = [m.scale for m in sharded.modules() if isinstance(m, family._SCALED_L2_CLIP_CLASSES)]
        assert scales and all(isinstance(scale, DTensor) for scale in scales), "FSDP2 left a scale unsharded"
        _compare_knobs(f"fsdp2 reshard={reshard}", sharded, batch)


def _generate(model, prompt: torch.Tensor, knob: str, fault=None) -> tuple:
    """Greedy decoding with the KV cache under no-grad: the tokens, the per-step logits and the kernel calls."""
    with mock.patch.dict(os.environ, {KNOB: knob}), _kernel_calls(fault) as calls, torch.no_grad():
        out = model.generate(
            input_ids=prompt,
            attention_mask=torch.ones_like(prompt),
            max_new_tokens=8,
            do_sample=False,
            output_logits=True,
            return_dict_in_generate=True,
        )
    return out.sequences, torch.stack(out.logits), calls()


def check_cached_decoding() -> None:
    """Greedy decoding with the KV cache under no-grad: every norm call of the prefill and of each one-token step on
    the kernels, the tokens and per-step logits the knob-off ones bit for bit; the nudged clip must move the logits."""
    for name in KERNEL_FAMILIES:
        model = _model(name).eval()
        prompt = _batch(model.config, (2, 9))["input_ids"]
        off, again = _generate(model, prompt, "0"), _generate(model, prompt, "0")
        on, planted = _generate(model, prompt, "1"), _generate(model, prompt, "1", _nudged_clip)
        assert torch.equal(again[0], off[0]) and torch.equal(again[1], off[1]), f"{name}: premise: decoding repeats"
        assert torch.equal(on[0], off[0]), f"{name}: decoded tokens differ"
        assert torch.equal(on[1], off[1]), f"{name}: per-step logits differ"
        expected = _expected_calls(model, forwards=on[1].shape[0])
        assert on[2] == expected, f"{name}: {on[2]} norm calls on the kernels where {expected} run"
        assert not torch.equal(planted[1], off[1]), f"{name}: control: the nudged clip left the logits unchanged"


def check_a_trained_scale_runs_upstreams_forward() -> None:
    """With the scales trained, as a full fine-tune trains them, the scaled clips (queries, relative states) run
    upstream's forward and say why once on rank 0, while keys and values stay on the kernels; the step is the knob-off
    step bit for bit, the scales' gradients included."""
    model = _model("inkling2_loop_text", train_scales=True)
    batch = _batch(model.config)
    off = _step(model, batch, "0")
    with mock.patch.object(family, "_warned_fallbacks", set()), logged_messages(family.logger) as messages:
        on = _step(model, batch, "1")
    differences = _differences(on, off)
    assert not differences, f"the trained-scale step differs in {differences[:5]}"
    layers = _layer_calls(model.config)
    assert on["calls"] == {"clip": layers, "rms": layers}, on["calls"]
    assert any(name.endswith("norm.scale") for name in on["grads"]), "no scale gradient"
    trained = [message for message in messages if "a trained scale" in message]
    assert len(trained) == 1, f"the fallback was logged {len(trained)} times: {messages}"


def check_smalls_norms_reach_no_kernel() -> None:
    """Tiny Inkling-2-Small on the rows and modes on which Mini's norms take the kernels: eager attention and
    ``inkling2_relative_flex`` on a row of one document, a packed row and a padded batch, both checkpointing modes, and
    cached greedy decoding. With the knob on no call enters a kernel entry point, and the loss, logits and every
    gradient, and the decoded tokens and per-step logits, are the knob-off ones bit for bit. Red when one of Small's
    norms takes the kernels, whose calls Mini's checks count under the same instruments."""
    cases = []
    for attention in ("eager", INKLING2_RELATIVE_FLEX):
        model = _model(SMALL, attention=attention)
        cases += [
            (f"{attention} one document", model, _batch(model.config)),
            (f"{attention} packed", model, _batch(model.config, (1, 2 * LENGTH), packed=True)),
            (f"{attention} padded", model, _batch(model.config, padded=True)),
        ]
    for reentrant in (True, False):
        model = _model(SMALL)
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": reentrant})
        model.train()
        cases.append((f"reentrant={reentrant}", model, _batch(model.config)))
    nothing = {"clip": 0, "rms": 0}
    for label, model, batch in cases:
        off, on = _step(model, batch, "0"), _step(model, batch, "1")
        differences = _differences(on, off)
        assert not differences, f"Small {label}: the knob moved the step in {differences[:5]}"
        assert on["calls"] == nothing, f"Small {label}: {on['calls']} norm calls on the kernels"
    model = _model(SMALL).eval()
    prompt = _batch(model.config, (2, 9))["input_ids"]
    off, on = _generate(model, prompt, "0"), _generate(model, prompt, "1")
    assert torch.equal(on[0], off[0]) and torch.equal(on[1], off[1]), "Small: decoding moved with the knob on"
    assert on[2] == nothing, f"Small decoding: {on[2]} norm calls on the kernels"


@gpu_test_main(exact_world_size=1, prefix="inkling2_head_norm", partial_state=False)
def run(ctx) -> dict:
    if not is_hopper_gpu():
        # The launcher reads exit 0 with a SKIP line as a skip.
        log("SKIP: the head-vector norm kernels serve Inkling-2-Mini on Hopper alone")
        sys.exit(0)
    apply_inkling2_patches()
    register_inkling2_relative_flex()
    checks: dict[str, bool] = {}
    metrics: dict = {}
    record_check(checks, "every_call_in_situ", lambda: check_every_call_is_upstream_in_situ(metrics))
    record_check(checks, "eager_and_flex", check_eager_and_flex_steps_are_equal)
    record_check(checks, "packed_padded_short_rows", lambda: check_packed_padded_and_short_rows(metrics))
    for reentrant in (True, False):
        record_check(checks, f"checkpointing[reentrant={reentrant}]", lambda: check_checkpointing(reentrant))
    record_check(checks, "lora_row", lambda: check_the_lora_row(metrics))
    record_check(checks, "fsdp2", check_fsdp2)
    record_check(checks, "cached_decoding", check_cached_decoding)
    record_check(checks, "trained_scale_upstream", check_a_trained_scale_runs_upstreams_forward)
    record_check(checks, "small_reaches_no_kernel", check_smalls_norms_reach_no_kernel)
    return {"checks": checks, "metrics": metrics}


if __name__ == "__main__":
    run()
