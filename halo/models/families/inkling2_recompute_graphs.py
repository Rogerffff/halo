"""Inkling-2-Mini's decoder-layer recompute under reentrant gradient checkpointing, from CUDA graphs behind
``HALO_INKLING2_RECOMPUTE_GRAPHS``: per call structure, the grad-enabled forward (F) and its local backward (B), captured
on the main thread at the start of the forward after the structure's first eager recompute and replayed by an autograd
node the recompute returns; the records a capture reads (no tensor of the call), the statics outside the pool, and the
memory check after a capture of either tier's graphs."""

from __future__ import annotations

import functools
import re
import threading
import traceback
import weakref
from collections import Counter, deque

import torch
import torch.nn as nn

from halo.env import env_flag
from halo.log import info_logger, warn_once
from halo.models.attention.inkling2_relative_flex import (
    block_mask_cache,
    block_mask_capture,
    refill_block_masks,
    stage_block_masks,
)
from halo.models.families.inkling2_first_pass_graphs import (
    FIRST_SIGHT,
    KEPT_FORWARD_COUNTS,
    POSITION_IDS,
    RECAPTURE_BUDGET,
    RETIRED_POOL_WAITS,
    CallInputs,
    CudaGraphBackend,
    PassTally,
    apply_first_pass_graphs,
    call_key,
    call_settings,
    find_first_pass_graphs,
    find_mini_parts,
    find_process_refusal,
    forward_shape,
    input_versions,
    is_out_of_memory,
    memory_savers_off,
    private_pools,
    register_run_summary,
    settings_of_key,
    span_elements,
    tensor_attributes,
)
from halo.models.families.inkling2_logit_softcap import HEAD_MEMORY_ATTR
from halo.models.families.inkling2_short_convolution import carry_position_caches
from halo.models.gradient_checkpointing import active_recompute_scope
from halo.runtime.ranks import is_global_main_process

# INFO: the warm-up's status line is the record of whether a run's recompute replays graphs.
logger = info_logger(__name__)

_FLAG = "HALO_INKLING2_RECOMPUTE_GRAPHS"
# The state's attribute on Mini's first decoder layer, which owns it.
_STATE_ATTR = "_halo_recompute_graphs"
# The recompute scope's slot each Mini layer call takes in both passes, whatever the knob says.
_SLOT = "recompute_graphs"
_DRAWS = "its recompute draws random numbers"
_MULTIPLE_OUTPUTS = "the layer returns more than one tensor"
_GRAD_LAYOUT = "the upstream gradient's layout differs from the one captured"
_NO_READING = "no forward without first-pass graphs reached its head"
_LAYER_HOOK = "a hook on a decoder layer, which would read the recompute's unwritten output"
_RESURVEYED = "the first pass's survey of the layers changed"
_REFUSED_FORWARD_CAPTURED = "a forward that does not qualify captured at its start"
_UNCHECKED_CAPTURES = "a forward raised between its start's captures and their check"
_SETTINGS_SINCE_RECORD = "a setting changed between a structure's record and its capture"
_REBINDS = "its forward rebinds a module's tensor attribute"
# A replay would write the static copy, never the call's own tensor, which the eager recompute writes.
_WRITES_INPUTS = "its recompute writes one of its inputs in place"
# The node hands gradients to the positional tensor arguments and the parameters alone.
_UNTAKEN = "a tensor it takes outside its positional arguments carries a gradient"
_MASKS_MISSING = "a block mask of the forward is missing or shaped otherwise"
_FROZEN = "past the recapture budget, no new call structure captures"
_SHAPE_RECORDS = "a change of shape took its records before they were captured"
_UNCHECKED = (
    "a forward that captured reached its head with no memory check after its last capture and its last checkpointed "
    "call"
)
_ATTENTION_MASK = "attention_mask"
# The roles ``CallInputs`` gives a call's own positional arguments.
_POSITIONAL = re.compile(r"arg\d+")

_warned: set = set()
# The state of the forward whose first pass this thread runs, set at its first layer.
_forward = threading.local()


def uses_recompute_graphs() -> bool:
    """Read at each forward's first layer, so a test or an A/B toggles without reinstalling."""
    return env_flag(_FLAG, True)


def _static_layout(tensor: torch.Tensor) -> tuple:
    """What a static view of ``tensor`` takes: its shape, strides, storage offset, dtype, device, and the elements from
    its first to past its last."""
    return (
        tuple(tensor.shape),
        tuple(tensor.stride()),
        tensor.storage_offset(),
        tensor.dtype,
        tensor.device,
        span_elements(tensor),
    )


class DeviceMemory:
    """The memory check's readings: the caching allocator's host-side counters (no device sync), the bytes each private
    pool holds, and the device's free and total bytes. CPU tests pass a stand-in."""

    def allocated(self) -> int:
        return torch.cuda.memory_allocated()

    def peak_allocated(self) -> int:
        return torch.cuda.max_memory_allocated()

    def reserved(self) -> int:
        return torch.cuda.memory_reserved()

    def pools(self) -> dict[tuple, tuple[int, int]]:
        return private_pools()

    def device(self) -> tuple[int, int]:
        return torch.cuda.mem_get_info()


class _Statics:
    """One buffer per role and dtype outside the pools, as long as the longest view a plan takes of it: a backward runs
    one call's F and B at a time, so every plan shares them. A view keeps its tensor's storage offset, so a kernel sees
    the alignment the eager call saw. ``masks`` holds the staged block masks by key and ``copied`` the cache entry each
    was last refilled from; ``loaded`` notes, per buffer, the source its last load copied (address, version, layout).
    So the calls of one backward copy a tensor or a mask once; both notes go at each forward's start, before the first
    pass's replays rewrite in place the masks they lend."""

    def __init__(self):
        self.buffers: dict = {}
        self.masks: dict = {}
        self.copied: dict = {}
        self.loaded: dict = {}

    def missing(self, layouts: dict) -> dict:
        """The (role, dtype, device) buffers ``layouts`` need longer than they are, with the length."""
        need: dict = {}
        for role, layout in layouts.items():
            key = (role, layout[3], layout[4])
            length = max(layout[2] + layout[5], need.get(key, 0))
            buffer = self.buffers.get(key)
            if buffer is None or buffer.numel() < length:
                need[key] = length
        return need

    def grow(self, need: dict) -> None:
        for key, length in need.items():
            self.buffers[key] = torch.empty(length, dtype=key[1], device=key[2])
        self.loaded.clear()

    def view(self, role: str, layout: tuple) -> torch.Tensor:
        buffer = self.buffers[(role, layout[3], layout[4])]
        return buffer.as_strided(layout[0], layout[1], layout[2]).detach()

    def clear(self) -> None:
        self.buffers.clear()
        self.masks.clear()
        self.copied.clear()
        self.loaded.clear()


class _HeadMemory:
    """What a training forward's head calls off its model (``HEAD_MEMORY_ATTR``) once the forward returned: a forward
    whose first pass ran no graph then notes its allocated bytes for the memory check, whichever path the head took."""

    def __init__(self, state: RecomputeGraphs):
        self._state = weakref.ref(state)

    def note_head(self) -> None:
        state = self._state()
        if state is not None:
            state.note_head()


class _Record:
    """A layer call kept from its first pass until the next forward's start captures it, without its tensors (they die
    when the checkpoint drops them): its structure with each tensor left out, each tensor's layout and grad flag, the
    position ids whose caches F reads, and from the eager recompute the layouts of the gradients its backward took and
    gave."""

    __slots__ = (
        "layer",
        "upstream",
        "roles",
        "layouts",
        "taking",
        "untaken",
        "skeleton",
        "positions",
        "grad_out",
        "input_grads",
    )

    def __init__(self, layer: nn.Module, upstream, inputs: CallInputs):
        self.layer, self.upstream = layer, upstream
        self.roles = list(inputs.roles)
        self.layouts: dict = {}
        # The positional tensors that take a gradient, by role, in the order B returns their gradients, and whether a
        # tensor elsewhere (a keyword, a nested one) takes one, which the node would not hand back.
        self.taking: list[str] = []
        self.untaken = False
        self.positions: torch.Tensor | None = None
        stand_ins = []
        for role, leaf in zip(inputs.roles, inputs.leaves, strict=True):
            if not isinstance(leaf, torch.Tensor):
                stand_ins.append(leaf)
                continue
            stand_ins.append(None)
            self.layouts[role] = _static_layout(leaf)
            if _POSITIONAL.fullmatch(role) and leaf.requires_grad:
                self.taking.append(role)
            elif leaf.requires_grad:
                self.untaken = True
            if role == POSITION_IDS:
                self.positions = leaf
        self.skeleton = inputs.rebuilt(stand_ins)
        self.grad_out: tuple | None = None
        self.input_grads: dict = {}

    def watch(self, output: torch.Tensor, args: tuple) -> None:
        """Hooks on the recompute's output and on its grad-taking positional leaves, which note the layouts the inner
        backward passes."""
        output.register_hook(self._note_grad_out)
        for index, arg in enumerate(args):
            if isinstance(arg, torch.Tensor) and arg.requires_grad:
                arg.register_hook(functools.partial(self._note_input_grad, index))

    def _note_grad_out(self, grad: torch.Tensor) -> None:
        self.grad_out = _static_layout(grad)

    def _note_input_grad(self, index: int, grad: torch.Tensor) -> None:
        self.input_grads[index] = _static_layout(grad)

    def is_ready(self) -> bool:
        return self.grad_out is not None and all(int(role[3:]) in self.input_grads for role in self.taking)


class _Plan:
    """One call structure's F and B: the statics they read and write, the graphs, the output's metadata. A capture keeps
    nothing of its own past it, so the pool holds no data between two replays, and a plan holds no tensor of the call
    it was recorded from."""

    def __init__(self, record: _Record, statics: _Statics):
        self.layer, self.upstream = record.layer, record.upstream
        self.params = [param for param in self.layer.parameters() if param.requires_grad]
        self.roles = record.roles
        self.taking = record.taking
        self.tensor_roles = frozenset(record.layouts)
        self.layouts = dict(record.layouts)
        for role in self.taking:
            self.layouts[f"grad.{role}"] = record.input_grads[int(role[3:])]
        self.layouts["grad_out"] = record.grad_out
        self.statics = statics
        # Until ``bind``: the call's structure and the position ids whose caches F reads.
        self._skeleton, self._positions = record.skeleton, record.positions
        self.static_keys: list = []
        self.mask_keys: list = []
        self.arguments: tuple | None = None
        self.leaves: list = []
        self.grad_out: torch.Tensor | None = None
        self.grads: list = []
        self.needs: list = []
        self.position_views: list = []
        self.fwd = self.bwd = None
        self.out_layout: tuple | None = None
        # The gradients B's capture found no path to, by index: the node hands None for them, as autograd does.
        self.unused: frozenset = frozenset()
        self.replayed = 0
        self._live = None

    def bind(self) -> None:
        """The static leaves (views; a positional tensor that took a gradient is a leaf that takes one), the position
        ids' view carrying the first pass's Python caches and, staged on it, copies of the block masks the recorded
        forward built (F reads them, refilled before each replay, and builds none; it builds in the graph any mask
        :func:`stage_block_masks` leaves out), and the gradient statics. The recorded structure and position ids are
        let go."""
        skeleton, statics = CallInputs(*self._skeleton), self.statics
        leaves, keys, positions = [], [], None
        for role, stand_in in zip(self.roles, skeleton.leaves, strict=True):
            if role not in self.tensor_roles:
                leaves.append(stand_in)
                keys.append(None)
                continue
            layout = self.layouts[role]
            view = statics.view(role, layout)
            if role == POSITION_IDS:
                carry_position_caches(self._positions, view)
                self.position_views.append(view)
                positions = view
            leaves.append(view.requires_grad_(role in self.taking))
            keys.append((role, layout[3], layout[4]))
        self.leaves, self.static_keys = leaves, keys
        self.arguments = skeleton.rebuilt(leaves)
        by_role = dict(zip(self.roles, leaves, strict=True))
        if positions is not None:
            self.mask_keys = stage_block_masks(self._positions, positions, by_role.get(_ATTENTION_MASK), statics.masks)
        self._skeleton = self._positions = None
        self.needs = [by_role[role] for role in self.taking] + self.params
        self.grad_out = statics.view("grad_out", self.layouts["grad_out"])
        grads = [statics.view(f"grad.{role}", self.layouts[f"grad.{role}"]) for role in self.taking]
        self.grads = grads + [torch.empty_like(param) for param in self.params]

    def load(self, leaves: list) -> int:
        """Each tensor leaf's elements, first to last, into its static: as storage spans, so a view whose elements
        overlap (an expanded tensor) copies as the first pass's slots do. A leaf its static already holds (the same
        address, version and layout as that static's last load, within one backward) is not copied again. Returns how
        many were not."""
        reused = 0
        with torch.no_grad():
            for static, leaf, key in zip(self.leaves, leaves, self.static_keys, strict=True):
                if key is None:
                    continue
                source = (leaf.data_ptr(), leaf._version, _static_layout(leaf), static.storage_offset())
                if self.statics.loaded.get(key) == source:
                    reused += 1
                    continue
                extent = span_elements(leaf)
                if extent:
                    static.as_strided((extent,), (1,), static.storage_offset()).copy_(
                        leaf.as_strided((extent,), (1,), leaf.storage_offset())
                    )
                self.statics.loaded[key] = source
        return reused

    def forward_body(self) -> torch.Tensor:
        args, kwargs = self.arguments
        with torch.enable_grad(), block_mask_capture(None):
            output = self.upstream(self.layer, *args, **kwargs)
        if not isinstance(output, torch.Tensor):
            raise RuntimeError(f"{type(self.layer).__name__}: {_MULTIPLE_OUTPUTS}")
        self.out_layout = (tuple(output.shape), output.dtype, output.device)
        self._live = output
        return output

    def backward_body(self) -> torch.Tensor:
        grads = torch.autograd.grad(self._live, self.needs, grad_outputs=self.grad_out, allow_unused=True)
        self._live = None
        self.unused = frozenset(index for index, grad in enumerate(grads) if grad is None)
        with torch.no_grad():
            for static, grad in zip(self.grads, grads, strict=True):
                if grad is None:
                    static.zero_()
                else:
                    static.copy_(grad)
        return self.grad_out

    def forget_masks(self) -> None:
        """The masks F built at its capture, beside the staged ones, let go: its replays rebuild them in place, and the
        blocks they sit in are free for other captures between two replays."""
        for view in self.position_views:
            cache = block_mask_cache(view)
            for key in [key for key in cache if key not in self.mask_keys]:
                del cache[key]


def _eager_local_backward(plan: _Plan, grad: torch.Tensor) -> list:
    """The local backward run eager from the statics the node loaded: F's forward again with grad, then the gradients
    of its grad-taking leaves and parameters, as the checkpoint's inner backward computes them."""
    args, kwargs = plan.arguments
    with torch.enable_grad():
        output = plan.upstream(plan.layer, *args, **kwargs)
    return list(torch.autograd.grad(output, plan.needs, grad_outputs=grad, allow_unused=True))


class _GraphedRecompute(torch.autograd.Function):
    """The recompute's node: F replayed forward, B backward. Its output only roots the checkpoint's inner backward, so
    it is an unwritten tensor of the output's shape. Gradients go to the call's grad-taking positional leaves, then to
    its trained parameters, which the engine's AccumulateGrad adds to their ``.grad``."""

    @staticmethod
    def forward(ctx, plan: _Plan, state: RecomputeGraphs, *tensors):
        ctx.plan, ctx.state = plan, state
        count = len(plan.leaves)
        state.replay_forward(plan, list(tensors[:count]))
        shape, dtype, device = plan.out_layout
        return torch.empty(shape, dtype=dtype, device=device)

    @staticmethod
    def backward(ctx, grad):
        plan, state = ctx.plan, ctx.state
        grads = state.replay_backward(plan, grad)
        taken = dict(zip(plan.taking, grads, strict=False))
        leaf_grads = [taken.get(role) for role in plan.roles]
        return (None, None, *leaf_grads, *grads[len(plan.taking) :])


def _reads_output(layer: nn.Module | None) -> bool:
    """Whether a hook on ``layer`` itself reads what its call returns or its gradients: in a recompute that is the
    node's unwritten output. Its pre-hooks read the inputs, which are real."""
    return layer is not None and bool(layer._forward_hooks or layer._backward_hooks or layer._backward_pre_hooks)


def _note_backward(
    tally: PassTally, record: dict, first: tuple | None, recomputed: set, waiting: int
) -> tuple[bool, int, int] | None:
    """``record``'s backward into ``tally``, with ``waiting``, the captures of the forwards that waited for it: whether
    it replayed whole, its counted recomputes, and the forwards they ran for (``recomputed``). A whole replay counts as
    many recomputes per forward as ``first``, its shape's first whole replay's (recomputes, forwards), where there is
    one. None where a qualifying forward none of whose recomputes ran yet waits: two forwards before one backward count
    as one."""
    eager = sum(record["eager"].values())
    calls = record["replays"] + eager
    if not calls and record["reason"] is None:
        return None
    forwards = len(recomputed)
    qualified = record["reason"] is None and (first is None or calls * first[1] == first[0] * forwards)
    return tally.note(record["replays"], calls, record["captures"] + waiting, eager, qualified), calls, forwards


class RecomputeGraphs:
    """The recompute's graphs of one Mini model, held by its first decoder layer: the plans in one private pool, the
    records waiting for a capture, the statics, and the counts. Captures go through the first pass's backend, and a
    forward qualifies only where the first pass's check of the forward found nothing against graphs, whatever its own
    knob says. ``memory`` reads the device for the check after a capture (a seam for tests); ``reading`` is this
    forward's for that check (the process's peak at its first layer, its allocated bytes after its last checkpointed
    call and at its head)."""

    def __init__(self, layers: list[nn.Module], head: nn.Module, first_pass, *, memory: DeviceMemory | None = None):
        self._layers = [weakref.ref(layer) for layer in layers]
        self._index = {id(layer): index for index, layer in enumerate(layers)}
        self.first_pass = first_pass
        first_pass.register_structure_reader(self.uses_structure_verdict)
        self.backend = first_pass.backend
        self.memory = memory or DeviceMemory()
        # The plans' private pool, made at the first capture after the plans were last dropped: one whose graphs are
        # all gone takes no capture.
        self.pool = None
        head.__dict__[HEAD_MEMORY_ATTR] = _HeadMemory(self)
        self.statics = _Statics()
        self.plans: dict = {}
        self.records: dict = {}
        self.refused: dict = {}
        self.disabled: str | None = None
        self.frozen = False
        self.recaptures = 0
        # The counts of the forward in whose backward a plan last went for its gradient's layout.
        self._layout_drops: dict | None = None
        # How far the allocated bytes of a forward whose first pass ran no graph rose from before its head to its step's
        # peak (to its head where an earlier peak of the process hides the step's): the largest since the plans were
        # last dropped, which starts again from the latest reading.
        self.free_tail: int | None = None
        self._latest_tail: int | None = None
        self.reading: dict | None = None
        self.last_check: dict | None = None
        self.checks = 0
        self.unchecked = 0
        # The checkpointed first-pass calls of this forward so far, and of the latest forward that ran them all: the
        # memory check runs at that count, the last checkpointed call, whichever layers checkpoint.
        self._calls = 0
        self._calls_per_forward: int | None = None
        # This forward's captures and calls when its check ran.
        self._checked_at: tuple | None = None
        self._checked_calls: int | None = None
        # The first pass's fingerprint version the plans were last checked against.
        self.surveyed: int | None = None
        self.captured_now: set = set()
        # Whether this forward's verdict checked the plans its start captured, and whether its refusal, at its start
        # or at a layer, was judged against them.
        self._captures_checked = True
        self._refusal_followed = False
        # The shape of the forwards the plans and records were made in: one shape's at a time.
        self.shape: tuple | None = None
        # Keys whose records went uncaptured, with the reason their recomputes run eager until one captures.
        self.lost: dict = {}
        # Forward starts whose ready records waited for a retired pool that still holds a live tensor.
        self.deferred = 0
        self.eligible = False
        self.positions = None
        self.current: dict | None = None
        self.finished: deque = deque(maxlen=KEPT_FORWARD_COUNTS)
        # The run's backwards, each counted at the next forward's start; by forward shape, the layer recomputes and
        # forwards of the first whole replay (told once), and the shapes a later backward of which was no whole replay
        # (warned once); the captures of the forwards waiting for a backward to run their recomputes, the forwards
        # begun, and those whose recomputes ran since the last backward counted.
        self.tally = PassTally()
        self.whole_calls: dict = {}
        self.lost_shapes: set = set()
        self._waiting_captures = 0
        self._forwards_begun = 0
        self._recomputed: set = set()

    def __deepcopy__(self, memo):
        return None

    def __reduce__(self):
        return (_no_state, ())

    def begin_forward(self, args: tuple, kwargs: dict) -> None:
        """At the first layer's first pass, before the first pass's own boundary: the plans of another shape gone, the
        records ready since captured, this forward's reading opened, and whether the first pass walks the layers for
        this forward."""
        if self.current is not None:
            self._close_pass(self.current)
            self.finished.append(self.current)
        self._follow_shape(forward_shape(args, kwargs))
        self.current = {"replays": 0, "eager": Counter(), "captures": 0, "reused_inputs": 0, "reason": None}
        self._forwards_begun += 1
        self.tally.open = functools.partial(
            _note_backward,
            record=self.current,
            first=self.whole_calls.get(self.shape),
            recomputed=self._recomputed,
            waiting=self._waiting_captures,
        )
        if self._calls:
            self._calls_per_forward = self._calls
        self._calls, self._checked_at, self._checked_calls = 0, None, None
        if not self._captures_checked and any(key in self.plans for key in self.captured_now):
            self._drop_plans(_UNCHECKED_CAPTURES)
        self._captures_checked = False
        self.captured_now = set()
        self.statics.loaded.clear()
        self.statics.copied.clear()
        self._capture_ready()
        self.records.clear()
        self.reading = None
        if self.disabled is None:
            self.reading = {"peak": self.memory.peak_allocated(), "before_head": None, "head": None}

    def _close_pass(self, finished: dict) -> None:
        """At the next forward's start, the closed forward's backward: into the run's tally, then, once per forward
        shape and on rank 0, its first whole replay told (every layer recompute replayed a plan captured before its
        forward), and after it the first backward of that shape that is not one warned, with its eager recomputes'
        reasons."""
        first = self.whole_calls.get(self.shape)
        noted = _note_backward(self.tally, finished, first, self._recomputed, self._waiting_captures)
        if noted is None:
            self._waiting_captures += finished["captures"]
            return
        whole, calls, forwards = noted
        captures = finished["captures"] + self._waiting_captures
        self._waiting_captures = 0
        self._recomputed.clear()
        if self.disabled is not None:
            return
        if first is None:
            if whole:
                self.whole_calls[self.shape] = (calls, forwards)
                if is_global_main_process():
                    logger.info(
                        "Inkling-2-Mini's recompute graphs replay a whole backward: %d of %d layer recomputes "
                        "replayed, %d plans held (logged once per forward shape).",
                        finished["replays"],
                        calls,
                        len(self.plans),
                    )
        elif not whole and self.shape not in self.lost_shapes:
            self.lost_shapes.add(self.shape)
            if is_global_main_process():
                logger.warning(
                    "Inkling-2-Mini's recompute graphs no longer replay a whole backward of a shape they replayed "
                    "whole: backward %d, %d of %d layer recomputes replayed over %d forwards (%d over %d at its first "
                    "whole replay), %d captured at its forwards' start, %d eager (%s); reason: %s.",
                    self.tally.passes,
                    finished["replays"],
                    calls,
                    forwards,
                    first[0],
                    first[1],
                    captures,
                    sum(finished["eager"].values()),
                    ", ".join(f"{reason}: {count}" for reason, count in finished["eager"].most_common()) or "none",
                    finished["reason"] or "none",
                )

    def uses_structure_verdict(self) -> bool:
        """Whether this forward's calls may take graphs, so the first pass's walk of the layers is read."""
        return self.disabled is None and uses_recompute_graphs()

    def qualify(self, forward_before: int, positions) -> None:
        """After the first layer's first pass: whether this forward's calls take graphs, and the forward's position ids,
        which tell its later calls from another forward's. A forward that does not qualify drops the plans captured at
        its start."""
        self.positions = weakref.ref(positions) if isinstance(positions, torch.Tensor) else None
        first_pass = self.first_pass
        # With the reason, whether the modules stood as a qualifying forward's (None: the first pass answers).
        reason, stood = None, True
        if self.disabled is not None:
            reason = self.disabled
        elif not uses_recompute_graphs():
            reason = f"{_FLAG}=0"
        elif first_pass.forward_index == forward_before or first_pass.current is None:
            reason, stood = "the first pass checked no forward", False
        elif first_pass.current.get("structure") is not None:
            reason, stood = first_pass.current["structure"], None
        elif torch.is_anomaly_enabled():
            reason, stood = "under anomaly detection", False
            self._warn(f"runs eager: {reason}")
        elif any(_reads_output(ref()) for ref in self._layers):
            # A capture calls the layer's forward, not the layer, so no capture ran this hook.
            reason = _LAYER_HOOK
            self._warn(f"runs eager: {_LAYER_HOOK}")
        captured = {key: self.plans[key] for key in self.captured_now if key in self.plans}
        if captured and stood is None:
            # Ahead of the fingerprint's follow: a forward its position ids refused is checked here, layer by layer.
            stood = first_pass.modules_stand()
        # A plan captured here stays only where the state it ran under is what its key and this forward's verdict
        # describe: no survey records a gate (a hook, a merged adapter, dropout) or a setting its key took a forward
        # earlier, so nothing would drop it once that is undone.
        if captured and not stood:
            self._drop_plans(_REFUSED_FORWARD_CAPTURED)
        elif any(
            settings_of_key(key) != call_settings(plan.layer, first_pass.step_key) for key, plan in captured.items()
        ):
            self._drop_plans(_SETTINGS_SINCE_RECORD)
        self.eligible = reason is None
        self.current["reason"] = reason
        # A refusal at the forward's start was judged above, with what its start captured.
        self._refusal_followed = first_pass.current is not None and first_pass.current.get("structure") is not None
        self.follow_first_pass()

    def follow_first_pass(self) -> None:
        """After each first-pass call, once the first pass checked its layer: a layer found against graphs ends this
        forward's eligibility from that call on, with the plans captured at its start (they ran under what it found),
        and a layer surveyed anew under another fingerprint drops the plans captured before this forward. Plans
        captured at its start ran the modules as they stood then; they count as checked once every layer is checked or
        a refusal judged them, and the next start drops those that never were."""
        first_pass = self.first_pass
        if first_pass.fingerprint_version != self.surveyed:
            if any(key not in self.captured_now for key in self.plans):
                # The first pass dropped its graphs for the same change: a rebound tensor, a flipped grad flag.
                self._drop_plans(_RESURVEYED)
            self.surveyed = first_pass.fingerprint_version
        structure = first_pass.current.get("structure") if first_pass.current is not None else None
        if structure is not None and not self._refusal_followed:
            # A refusal the first pass found at a layer, whether or not this tier still ran the forward (a hook reading
            # a layer's output holds it out, yet keeps what its start captured).
            self._refusal_followed = True
            if self.eligible:
                self.eligible = False
                self.current["reason"] = structure
            # A plan of a layer this forward checked clean ran its modules as the check found them; any other may have
            # run what the refusal found.
            if any(key in self.plans and key[0] not in first_pass.clean_layers for key in self.captured_now):
                self._drop_plans(_REFUSED_FORWARD_CAPTURED)
        if self._refusal_followed or first_pass.layers_checked():
            # Every plan its start captured has its verdict: the forward need not reach the head (a trainer scoring
            # the backbone's hidden states never does).
            self._captures_checked = True

    def note_call_done(self) -> None:
        """After a checkpointed first-pass call: a forward whose first pass ran no graph notes its allocated bytes (the
        last call's stand); at the last checkpointed call (as many as the latest whole forward ran), a forward in which
        either tier captured checks the memory, every pool it opened now in place."""
        self._calls += 1
        reading = self.reading
        if reading is not None and not self._first_pass_ran_graphs():
            reading["before_head"] = self.memory.allocated()
        captures = self._captures()
        if self._calls == self._calls_per_forward and any(captures):
            self._check_memory()
            self._checked_at, self._checked_calls = captures, self._calls

    def _captures(self) -> tuple:
        first = self.first_pass.current or {}
        return (first.get("captures", 0), self.current["captures"] if self.current else 0)

    def note_first_pass(self, layer: nn.Module, upstream, args: tuple, kwargs: dict, slot: dict) -> None:
        """A first-pass call of a qualifying forward: its key into the slot, and a record when its key may capture."""
        inputs = CallInputs(args, kwargs)
        if inputs.unsupported is not None:
            slot["unsupported"] = inputs.unsupported
            return
        key = call_key(self._index.get(id(layer)), layer, inputs, self.first_pass.step_key)
        slot["state"], slot["key"] = self, key
        if key not in self.plans and key not in self.refused and not self.frozen:
            slot["record"] = _Record(layer, upstream, inputs)

    def recompute(self, layer: nn.Module, upstream, args: tuple, kwargs: dict, slot: dict):
        """A recompute: the node over the key's plan, else upstream eager with the reason counted. The first call of a
        forward that noted its head notes the step's peak once its gradients are in, near the backward's end."""
        reading = slot.get("reading")
        if reading is not None and reading["head"] is not None:
            taking = next((arg for arg in args if isinstance(arg, torch.Tensor) and arg.requires_grad), None)
            if taking is not None:
                taking.register_hook(functools.partial(self._note_peak, reading))
        self._recomputed.add(slot.get("forward"))
        key = slot.get("key")
        if key is None:
            if slot.get("unsupported") is not None:
                self._count_eager(slot["unsupported"])
            return upstream(layer, *args, **kwargs)
        plan = self.plans.get(key)
        if plan is not None and self.disabled is None:
            positions, copied = kwargs.get(POSITION_IDS), self.statics.copied
            if not plan.mask_keys or refill_block_masks(positions, self.statics.masks, plan.mask_keys, copied):
                inputs = CallInputs(args, kwargs)
                return _GraphedRecompute.apply(plan, self, *inputs.leaves, *plan.params)
            reason = _MASKS_MISSING
        elif self.disabled is not None:
            reason = self.disabled
        elif key in self.refused:
            reason = f"refused: {self.refused[key]}"
        else:
            reason = _FROZEN if self.frozen else self.lost.get(key, FIRST_SIGHT)
        self._count_eager(reason)
        record = slot.get("record") if key not in self.refused else None
        attributes, position = tensor_attributes(layer), self.backend.random_position()
        versions = input_versions(CallInputs(args, kwargs))
        output = upstream(layer, *args, **kwargs)
        if tensor_attributes(layer) != attributes:
            self._refuse(key, _REBINDS)
        elif self.backend.random_position() != position:
            self._refuse(key, _DRAWS)
        elif not isinstance(output, torch.Tensor):
            self._refuse(key, _MULTIPLE_OUTPUTS)
        elif input_versions(CallInputs(args, kwargs)) != versions:
            self._refuse(key, _WRITES_INPUTS)
        elif record is not None and record.untaken:
            self._refuse(key, _UNTAKEN)
        elif record is not None:
            record.watch(output, args)
            self.records[key] = record
        return output

    def note_head(self) -> None:
        """Once a training forward returned: a forward whose first pass ran no graph notes its allocated bytes, the
        memory check's tail until its backward finds a higher peak. A forward that captured is counted and warned
        about where its check missed a capture or a call: it captured after its check, or its checkpointed calls
        outran the latest whole forward's (the check ran early) or fell short of them (it never ran)."""
        captures = self._captures() if self.current is not None else (0, 0)
        checked = self._checked_at == captures and self._checked_calls == self._calls
        if any(captures) and not checked and self.disabled is None:
            self.unchecked += 1
            self._warn(_UNCHECKED)
            self._checked_at, self._checked_calls = captures, self._calls
        reading = self.reading
        if reading is None or reading["before_head"] is None or reading["head"] is not None:
            return
        reading["head"] = self.memory.allocated()
        self._note_tail(reading["head"] - reading["before_head"])

    def _note_peak(self, reading: dict, grad: torch.Tensor) -> None:
        """The backward of a forward that noted its head, at its first call's input gradient: the step's peak where it
        passed the process's peak before the forward (else that earlier peak hides it, and the head's reading stands)."""
        peak = self.memory.peak_allocated()
        if peak > reading["peak"]:
            self._note_tail(peak - reading["before_head"])

    def _note_tail(self, tail: int) -> None:
        self._latest_tail = tail
        self.free_tail = tail if self.free_tail is None else max(self.free_tail, tail)

    def replay_forward(self, plan: _Plan, leaves: list) -> None:
        reused = plan.load(leaves)
        position = self.backend.random_position()
        self.backend.replay(plan.fwd)
        if plan.replayed == 0 and self.backend.random_position() != position:
            self.disable("a captured recompute draws random numbers")
        if self.current is not None:
            self.current["replays"] += 1
            self.current["reused_inputs"] += reused

    def replay_backward(self, plan: _Plan, grad: torch.Tensor) -> list:
        if (
            grad is None
            or _static_layout(grad)[:2] != plan.layouts["grad_out"][:2]
            or grad.dtype != plan.grad_out.dtype
        ):
            # The plan goes and its structure records and captures again: a changed checkpoint configuration hands the
            # call this layout from now on. A backward's drops count once against the recapture budget, as one change
            # meets many structures.
            self._count_eager(_GRAD_LAYOUT)
            key = self._key_of(plan)
            if key is not None:
                del self.plans[key]
                self._let_go([plan.fwd, plan.bwd])
                if self._layout_drops is not self.current:
                    self._layout_drops = self.current
                    self._count_recapture()
                    self._warn(f"recaptures call structures: {_GRAD_LAYOUT}")
            return _eager_local_backward(plan, grad)
        with torch.no_grad():
            plan.grad_out.copy_(grad)
        position = self.backend.random_position()
        self.backend.replay(plan.bwd)
        if plan.replayed == 0 and self.backend.random_position() != position:
            self.disable("a captured local backward draws random numbers")
        plan.replayed += 1
        return [None if index in plan.unused else static.clone() for index, static in enumerate(plan.grads)]

    def _grow_statics(self, need: dict) -> bool:
        """The statics grown to ``need``; where that runs out of memory, the graphs go off for the run instead (the
        statics live in the default pool, at the forward's start). Whether they grew."""
        try:
            self.statics.grow(need)
        except torch.OutOfMemoryError as error:
            traceback.clear_frames(error.__traceback__)
            self.disable("growing the statics ran out of memory; every later recompute runs upstream's path")
            return False
        return True

    def _capture_ready(self) -> int:
        ready = [(key, record) for key, record in self.records.items() if record.is_ready()]
        if not ready or self.disabled is not None or self.frozen or not uses_recompute_graphs():
            return 0
        if self.first_pass.retired:
            # Ahead of the first pass's forward start, so a pool nothing holds any more does not hold this capture back.
            self.first_pass.release_retired()
        if self.first_pass.retired:
            # A tensor lives in a retired pool (two forwards before one backward, a caller keeping an output): a new pool
            # beside it would hold two shapes' pools at once.
            # Each start held back counts against the recapture budget, so a tensor kept for good stops the graphs.
            self.deferred += 1
            if self.recaptures + 1 >= RECAPTURE_BUDGET:
                self.disable(
                    f"{RETIRED_POOL_WAITS} through as many forward starts as the recapture budget allows; every later "
                    "recompute runs upstream's path"
                )
                return 0
            self._count_recapture()
            self.lost.update(dict.fromkeys((key for key, _ in ready), RETIRED_POOL_WAITS))
            self._warn(
                f"captures nothing at a forward's start while {RETIRED_POOL_WAITS}, and captures once it is freed; each "
                "start held back counts against the recapture budget"
            )
            return 0
        plans = [(key, _Plan(record, self.statics)) for key, record in ready]
        need = self._statics_missing(plans)
        if need and self.plans:
            # A longer buffer moves the address every captured graph reads: they all go, and capture again.
            self._drop_plans("a call structure needed longer statics")
            need = self._statics_missing(plans)
        if not self._grow_statics(need):
            return 0
        captured = 0
        for key, plan in plans:
            if self.disabled is not None or self.frozen:
                break
            failure = self._capture(plan)
            if failure is None:
                self.plans[key] = plan
                self.captured_now.add(key)
                self.lost.pop(key, None)
                captured += 1
            elif failure.get("disable"):
                self.disable(failure["disable"])
            else:
                self._refuse(key, failure["reason"])
        self.current["captures"] += captured
        if captured and self.disabled is None:
            allocated = self.memory.pools().get(tuple(self.pool), (0, 0))[1]
            if allocated:
                # A block a capture keeps (a cuBLAS workspace made inside it, a mask F built and kept) lies where the
                # other plans' replays write.
                self.disable(
                    f"the captures left {allocated} allocated bytes in the plans' pool, held past the capture by a "
                    "reference to its tensors (a cuBLAS workspace made inside a capture, or a debugger, profiler or "
                    "stack sampler keeping the main thread's frames), where later replays would write; every later "
                    "recompute of this run runs eager. A run with no such tool holding frames while the graphs capture "
                    f"replays; {_FLAG}=0 skips the captures"
                )
        return captured

    def _statics_missing(self, plans: list) -> dict:
        need: dict = {}
        for _, plan in plans:
            for key, length in self.statics.missing(plan.layouts).items():
                need[key] = max(length, need.get(key, 0))
        return need

    def _capture(self, plan: _Plan) -> dict | None:
        try:
            plan.bind()
        except Exception as error:  # noqa: BLE001 - any failure leaves this structure eager, counted
            failure = {"reason": f"binding its statics failed: {type(error).__name__}: {str(error)[:200]}"}
            if is_out_of_memory(error):
                failure["disable"] = "binding a plan ran out of memory; every later recompute runs upstream's path"
            traceback.clear_frames(error.__traceback__)
            return failure
        if self.pool is None:
            self.pool = self.backend.new_pool()
        for name, body in (("F", plan.forward_body), ("B", plan.backward_body)):
            graph, _, error, end_error = self.backend.capture(body, self.pool)
            failed = error if error is not None else end_error
            if failed is None:
                if name == "F":
                    plan.fwd = graph
                else:
                    plan.bwd = graph
                continue
            plan._live = None
            self._let_go([held for held in (plan.fwd, graph) if held is not None])
            failure = {"reason": f"capture of {name} failed: {type(failed).__name__}: {str(failed)[:200]}"}
            if is_out_of_memory(error) or is_out_of_memory(end_error):
                failure["disable"] = "a capture ran out of memory; every later recompute runs upstream's path"
            elif graph is None:
                failure["disable"] = "a capture did not begin; every later recompute runs upstream's path"
            elif end_error is not None:
                failure["disable"] = "a capture did not end cleanly; every later recompute runs upstream's path"
            # The failed capture's tensors live in its traceback's frames until those are cleared.
            for raised in (error, end_error):
                if raised is not None and raised.__traceback__ is not None:
                    traceback.clear_frames(raised.__traceback__)
            return failure
        plan.forget_masks()
        return None

    def _check_memory(self) -> None:
        """In a forward where either tier captured, at its last checkpointed first-pass call, with every pool it opened
        in place: the step predicted from what the default pool holds now, plus the tail a forward without first-pass
        graphs showed from there to its step's peak (the layers past that call checkpoint nothing and are part of it),
        plus every private pool's reserved bytes and the device bytes outside the allocator, against the device's
        total. No margin. A check that fails turns both tiers off, gives the recompute's pool and statics back before
        the head, and leaves this step's recompute eager; a pool the first pass opened in this forward goes after its
        backward. Without a tail reading it checks nothing, counts and warns. Where it misjudges is in
        ``agent-docs/models/inkling2.md``."""
        if self.free_tail is None:
            self.unchecked += 1
            self._warn(f"skips its memory check after a capture: {_NO_READING}")
            return
        self.checks += 1
        pools = self.memory.pools()
        free, total = self.memory.device()
        outside = (total - free) - self.memory.reserved()
        private_reserved = sum(reserved for reserved, _ in pools.values())
        default_now = self.memory.allocated() - sum(allocated for _, allocated in pools.values())
        need = default_now + self.free_tail + private_reserved + outside
        self.last_check = {
            "default_now": default_now,
            "tail": self.free_tail,
            "private_reserved": private_reserved,
            "outside": outside,
            "need": need,
            "total": total,
        }
        if need <= total:
            return
        gib = float(1 << 30)
        reason = (
            f"the default pool holds {default_now / gib:.2f} GiB before the head and a step without first-pass graphs "
            f"grew {self.free_tail / gib:.2f} GiB past that, so with the graphs' pools ({private_reserved / gib:.2f} "
            f"GiB) and the bytes outside the allocator a step needs {need / gib:.2f} GiB of the device's "
            f"{total / gib:.2f} GiB"
        )
        self.disable(reason)
        if not self.first_pass.disabled:
            self.first_pass.disable(reason)

    def _refuse(self, key, reason: str) -> None:
        """``key`` refused for the run, its plan let go; rank 0 warns once per reason."""
        self.refused[key] = reason
        plan = self.plans.pop(key, None)
        if plan is not None:
            self._count_recapture()
            self._let_go([plan.fwd, plan.bwd])
        self._warn(f"refuses a call structure: {reason}")

    def _let_go(self, graphs: list) -> None:
        """``graphs`` leave the plans' pool. Where no plan keeps the pool in use any more, it goes with them to the first
        pass's retired pools, and the next capture opens a new one: the allocator refuses a capture into a pool whose
        graphs are all gone."""
        if self.pool is not None and not self.plans:
            self.first_pass.retire(self.pool, graphs)
            self.pool = None

    def _retire_pool(self) -> None:
        """Every plan goes, its graphs with the pool to the first pass's retired pools. The first pass's forward start,
        which follows this state's in every forward, or its ``disable`` releases the pool once no tensor sits in it:
        between two replays none does, unless something kept a tensor past a capture."""
        graphs = [graph for plan in self.plans.values() for graph in (plan.fwd, plan.bwd)]
        self.plans.clear()
        self._let_go(graphs)
        self.statics.clear()

    def _follow_shape(self, shape: tuple) -> None:
        """At a forward's start: where its shape is not the one the plans and records were made in, the records go and
        so do the plans, their pool released at the first pass's forward start right after, where nothing in it lives.
        A change that drops plans or records counts against the recapture budget, past which the graphs go off for the
        run, so a schedule changing shape before each record is captured stops too."""
        if shape == self.shape:
            return
        self.shape = shape
        recorded = list(self.records)
        self.records.clear()
        if (not self.plans and self.pool is None and not recorded) or self.disabled is not None:
            return
        self.lost.update(dict.fromkeys(recorded, _SHAPE_RECORDS))
        if self.recaptures + 1 >= RECAPTURE_BUDGET:
            self.disable(
                "the forward's shape changed as often as the recapture budget allows; every later recompute runs "
                "upstream's path"
            )
            return
        self._drop_plans("the forward's shape changed")

    def _drop_plans(self, reason: str) -> None:
        self._retire_pool()
        self.free_tail = self._latest_tail
        self._count_recapture()
        if is_global_main_process():
            warn_once(
                logger, _warned, reason, "Inkling-2-Mini's recompute graphs are dropped and recaptured: %s.", reason
            )

    def _count_recapture(self) -> None:
        self.recaptures += 1
        if self.recaptures >= RECAPTURE_BUDGET and not self.frozen:
            self.frozen = True
            if is_global_main_process():
                warn_once(
                    logger,
                    _warned,
                    "frozen",
                    "Inkling-2-Mini's recompute captured %d times past drops: it captures no new call structure, and "
                    "keeps replaying the graphs it holds.",
                    self.recaptures,
                )

    def disable(self, reason: str) -> None:
        """Every plan, the pool and the statics released (the pool once no tensor sits in it), and no later recompute
        replays."""
        self.disabled = reason
        self.records.clear()
        self.lost.clear()
        self._retire_pool()
        # Here, not only at the next forward: a check that fails after the first pass stopped leaves no other release
        # before the head.
        self.first_pass.release_retired()
        self._warn(f"stops replaying graphs: {reason}")

    def _warn(self, message: str) -> None:
        if is_global_main_process():
            warn_once(logger, _warned, message, "Inkling-2-Mini's recompute %s.", message)

    def _count_eager(self, reason: str) -> None:
        if self.current is not None:
            self.current["eager"][reason] += 1

    def _first_pass_ran_graphs(self) -> bool:
        first = self.first_pass.current or {}
        return bool(first.get("replays") or first.get("captures"))

    def _key_of(self, plan: _Plan):
        return next((key for key, held in self.plans.items() if held is plan), None)

    def counts(self) -> dict:
        """The latest finished forwards' counts and the state's own."""
        return {
            "forwards": [dict(entry, eager=dict(entry["eager"])) for entry in self.finished],
            "plans": len(self.plans),
            "refused": dict(Counter(self.refused.values())),
            "recaptures": self.recaptures,
            "frozen": self.frozen,
            "disabled": self.disabled,
            "deferred": self.deferred,
            "free_tail": self.free_tail,
            "checks": self.checks,
            "unchecked": self.unchecked,
            "last_check": self.last_check,
        }


def _no_state():
    return None


def _state_of_first_pass(layer: nn.Module, kwargs: dict) -> RecomputeGraphs | None:
    """The state a first-pass call belongs to: a training forward's first pass under a reentrant checkpoint (grad off
    inside a scope whose caller had it on), at its first layer or behind it (the same position ids, and one of its
    model's layers: another model's, a copy's, fed the same position ids, takes no key that would stand for them all)."""
    scope = active_recompute_scope()
    if scope is None or scope.is_recompute or not scope.grad_enabled or torch.is_grad_enabled():
        return None
    state = layer.__dict__.get(_STATE_ATTR)
    if state is not None:
        return state
    held = getattr(_forward, "state", None)
    state = held() if held is not None else None
    if state is None or state.positions is None or kwargs.get(POSITION_IDS) is not state.positions():
        return None
    # By identity too: a layer of the model that went away may leave its id to a new object.
    index = state._index.get(id(layer))
    return state if index is not None and state._layers[index]() is layer else None


def build_recompute_graph_forward(upstream):
    """A Mini decoder layer's forward, outside the first pass's: in a training forward's first pass, the call recorded
    for the recompute; in a reentrant checkpoint's recompute, through the graphs its model's state keeps; every other
    call ``upstream``. Inside a checkpoint the call takes its scope's slot in both passes, whatever the knob says, so
    the two passes always take the same number."""

    @functools.wraps(upstream)
    def forward(self, *args, **kwargs):
        scope = active_recompute_scope()
        if scope is None:
            return upstream(self, *args, **kwargs)
        slot = scope.slot(self, _SLOT)
        if scope.is_recompute:
            state = slot.get("state")
            if state is None or not torch.is_grad_enabled():
                return upstream(self, *args, **kwargs)
            return state.recompute(self, upstream, args, kwargs, slot)
        state = _state_of_first_pass(self, kwargs)
        if state is None:
            return upstream(self, *args, **kwargs)
        first = self.__dict__.get(_STATE_ATTR) is state
        if first:
            _forward.state = None
            state.begin_forward(args, kwargs)
            before = state.first_pass.forward_index
        output = upstream(self, *args, **kwargs)
        if first:
            state.qualify(before, kwargs.get(POSITION_IDS))
            # Weakly: the thread outlives the model.
            _forward.state = weakref.ref(state)
            slot["reading"] = state.reading
        elif state.eligible or state.captured_now:
            state.follow_first_pass()
        state.note_call_done()
        # Every call of the forward reaches the state in its recompute.
        slot["state"], slot["forward"] = state, state._forwards_begun
        if state.eligible:
            state.note_first_pass(self, upstream, args, kwargs, slot)
        return output

    return forward


def find_recompute_graphs(model: nn.Module) -> RecomputeGraphs | None:
    """``model``'s state, or None when it has none."""
    parts = find_mini_parts(model)
    return parts[0][0].__dict__.get(_STATE_ATTR) if parts is not None else None


def apply_recompute_graphs(model: nn.Module, *, backend=None, memory: DeviceMemory | None = None):
    """``model``'s state, set on its first decoder layer if it has none, with the first pass's state it reads (set too,
    whatever that knob says, with ``backend``): the state, or None for a model that is not Inkling-2-Mini's with its
    head. Idempotent."""
    parts = find_mini_parts(model)
    if parts is None:
        return None
    layers, head = parts
    state = layers[0].__dict__.get(_STATE_ATTR)
    if state is None:
        first_pass = find_first_pass_graphs(model)
        if first_pass is None:
            first_pass = apply_first_pass_graphs(model, backend=backend or CudaGraphBackend())
        state = RecomputeGraphs(layers, head, first_pass, memory=memory)
        layers[0].__dict__[_STATE_ATTR] = state
    return state


def _warm_device_thread(stream) -> None:
    """A backward whose GEMMs run on the capture stream, on the autograd engine's thread, as a captured local backward's
    do: that thread's cuBLAS and cuBLASLt workspaces for the stream are made here, not inside a capture, where they would
    stay allocated in the plans' pool."""
    with torch.cuda.stream(stream):
        a = torch.ones(256, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        b = torch.ones(384, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        bias = torch.zeros(384, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        out = torch.nn.functional.linear(a, b, bias).float() + torch.nn.functional.linear(a.float(), b.float())
    out.sum().backward()
    torch.cuda.synchronize()


def warm_recompute_graphs(model: nn.Module) -> None:
    """For Inkling-2-Mini with its head, on a single Hopper process: the state set on the first decoder layer whatever
    the knob says (with the first pass's, whose backend and checks it shares), the device thread's workspaces made, its
    run summary registered for the exit with the knob on, and a line on rank 0 saying whether the recompute replays
    graphs. Captures nothing: each call structure captures at the start of the forward after its first recompute. Any
    other model does nothing. Rank-local."""
    if find_mini_parts(model) is None:
        return
    reason = find_process_refusal()
    if reason is not None:
        if is_global_main_process():
            logger.info("Inkling-2-Mini's recompute runs eager: %s.", reason)
        return
    # Set whatever the knob says: the memory check after a capture of either tier lives here.
    state = apply_recompute_graphs(model)
    _warm_device_thread(state.backend.stream)
    if uses_recompute_graphs():
        register_run_summary(state.tally, "recompute graphs", "backward", logger)
    if is_global_main_process():
        off = memory_savers_off(find_mini_parts(model)[1])
        if off and uses_recompute_graphs():
            logger.warning(
                "Inkling-2-Mini's recompute replays CUDA graphs with %s off (read once, at load): those kernels pay for "
                "the graphs' pool, so a step's peak may now pass the peak without the graphs. Turn them back on, or set "
                "%s=0.",
                " and ".join(off),
                _FLAG,
            )
        if not uses_recompute_graphs():
            logger.info("Inkling-2-Mini's recompute runs eager: %s=0.", _FLAG)
            return
        logger.info(
            "Inkling-2-Mini's recompute replays CUDA graphs where a training forward qualifies (the first pass's "
            "checks of the forward, a reentrant checkpoint, no hook on a decoder layer that reads its output); every "
            "other recompute runs eager."
        )
