"""Inkling-2-Mini's decoder layers' first pass under reentrant gradient checkpointing, the no-grad forward before each
recompute, as CUDA graphs behind ``HALO_INKLING2_FIRST_PASS_GRAPHS``: which forwards qualify, the keys and guards, the
state Mini's first layer holds, the warm-up and its warning when a kernel that frees the pools' memory is off.
A replay assumes nothing changes after capture that no forward compares: a value past one plain dict, list or tuple of
a layer module's attributes, inside a subclass of one (an OrderedDict, a set) or inside an object such as the config."""

from __future__ import annotations

import atexit
import contextlib
import copy
import functools
import gc
import logging
import operator
import threading
import traceback
import types
import weakref
from collections import Counter, deque
from collections.abc import Callable

import torch
import torch.nn as nn
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling

from halo.env import env_flag, env_snapshot
from halo.hardware import is_hopper_process
from halo.log import info_logger, warn_once
from halo.models.attention.inkling2_relative_flex import block_mask_cache, block_mask_capture
from halo.models.families.inkling2_block_residual import uses_attention_residual_kernels, uses_shared_message_norm
from halo.models.families.inkling2_logit_softcap import is_head_softcap_on_kernel
from halo.models.families.inkling2_short_convolution import carry_position_caches, crossing_taps, has_restart
from halo.models.gradient_checkpointing import active_recompute_scope
from halo.models.moe.balancing import BALANCING_BIASES_ATTR
from halo.runtime.ranks import get_global_world_size, is_global_main_process

# INFO: the warm-up's status line is the record of whether a run's first pass replays graphs.
logger = info_logger(__name__)

# The sight of a call structure that captures it: the first runs eager, so every kernel compiles, tunes and loads there.
CAPTURE_AT_SIGHT = 2
# Live private pools. One serves a run of fixed shapes; a second leaves room for an occasional other structure while
# the memory held stays within two pools. A capture past them evicts the least recently run.
MAX_LIVE_POOLS = 2
# Evictions and fingerprint drops after which a process captures no new structure; its graphs keep replaying.
RECAPTURE_BUDGET = 8
# Sightings the planner keeps before it forgets them all, so a stream of shapes seen once cannot grow its table.
MAX_TRACKED_KEYS = 4096
# Finished forwards whose counts a reader gets.
KEPT_FORWARD_COUNTS = 64
_FLAG = "HALO_INKLING2_FIRST_PASS_GRAPHS"
# The state's attribute on Mini's first decoder layer, which owns it.
_STATE_ATTR = "_halo_first_pass_graphs"
_DECODER_CLASSES = (
    inkling2_loop_modeling.Inkling2LoopSlidingDecoderLayer,
    inkling2_loop_modeling.Inkling2LoopFullDecoderLayer,
    inkling2_loop_modeling.Inkling2LoopSlidingLoopDecoderLayer,
    inkling2_loop_modeling.Inkling2LoopFullLoopDecoderLayer,
)
_HEAD_CLASSES = (
    inkling2_loop_modeling.Inkling2LoopForCausalLM,
    inkling2_loop_modeling.Inkling2LoopForConditionalGeneration,
)
_DROPOUT_CLASSES = (nn.Dropout, nn.Dropout1d, nn.Dropout2d, nn.Dropout3d, nn.AlphaDropout, nn.FeatureAlphaDropout)
_SCALAR_TYPES = (int, float, bool, str, type(None))
_PLAIN_TENSORS = (torch.Tensor, nn.Parameter)
_CONTAINER_TYPES = (dict, list, tuple)
# nn.Module's own entries in every module's ``__dict__``, left to the module walk, the tensor signature and the live
# hook checks (the state-dict and load hooks no forward reads); ``training`` stays a compared value.
_MODULE_BOOKKEEPING = frozenset(nn.Module().__dict__) - {"training"}
_GLOBAL_HOOK_DICTS = (
    "_global_forward_hooks",
    "_global_forward_pre_hooks",
    "_global_backward_hooks",
    "_global_backward_pre_hooks",
)
POSITION_IDS = "position_ids"
FIRST_SIGHT = "first sight"
RETIRED_POOL_WAITS = "a retired pool still holds a live tensor"
_LIVE = "an output of its graph is still referenced, by a backward not run yet or by its caller"
_MOVED = "an input read in place moved"
_DRAWS = "its forward draws random numbers"
_WRITES_INPUTS = "its forward writes one of its inputs in place"
# torch's error for a draw while a CUDA generator is left in capture mode outside a capture.
_GENERATOR_CAPTURING = "Offset increment outside graph capture"

# The forward a first layer's first pass opened on this thread (:class:`_Forward`). The recompute, on autograd's device
# threads, never reads it.
_forward = threading.local()
_warned: set[str] = set()
# Each run summary for the process's exit, by its tally's id (the entry holds the tally, so no other takes the id):
# the tally, the tier and its pass, its logger, and whether this process is rank 0.
_run_summaries: dict[int, tuple] = {}


def uses_first_pass_graphs() -> bool:
    """Read at each forward's first layer, so a test or an A/B toggles without reinstalling."""
    return env_flag(_FLAG, True)


@functools.cache
def _count_overhead() -> int:
    """The references reading a storage's count adds itself (the storage object it reads through)."""
    probe = torch.empty(1)
    return torch._C._storage_Use_Count(probe.untyped_storage()._cdata) - 1


def _storage_count(tensor: torch.Tensor) -> int:
    """How many tensors share ``tensor``'s storage, plus :func:`_count_overhead`."""
    return torch._C._storage_Use_Count(tensor.untyped_storage()._cdata)


def _tensor_leaves(value) -> list[torch.Tensor]:
    if isinstance(value, torch.Tensor):
        return [value]
    if isinstance(value, (list, tuple)):
        return [leaf for item in value for leaf in _tensor_leaves(item)]
    if isinstance(value, dict):
        return [leaf for item in value.values() for leaf in _tensor_leaves(item)]
    return []


def _map_tensors(value, fn: Callable[[torch.Tensor], torch.Tensor]):
    if isinstance(value, torch.Tensor):
        return fn(value)
    if isinstance(value, tuple) and hasattr(value, "_fields"):
        return type(value)(*(_map_tensors(item, fn) for item in value))
    if isinstance(value, (list, tuple)):
        return type(value)(_map_tensors(item, fn) for item in value)
    if isinstance(value, dict):
        return {key: _map_tensors(item, fn) for key, item in value.items()}
    return value


def _walk(value, path: str, leaves: list, layout: list, roles: list) -> None:
    if type(value) in (list, tuple) or (isinstance(value, tuple) and hasattr(value, "_fields")):
        layout.append((path, type(value).__name__, len(value)))
        for index, item in enumerate(value):
            _walk(item, f"{path}.{index}", leaves, layout, roles)
    elif type(value) is dict:
        layout.append((path, "dict", tuple(value)))
        for key, item in value.items():
            _walk(item, f"{path}.{key}", leaves, layout, roles)
    else:
        leaves.append(value)
        roles.append(path)


def _rebuild(value, leaves):
    if type(value) in (list, tuple):
        return type(value)(_rebuild(item, leaves) for item in value)
    if isinstance(value, tuple) and hasattr(value, "_fields"):
        return type(value)(*(_rebuild(item, leaves) for item in value))
    if type(value) is dict:
        return {key: _rebuild(item, leaves) for key, item in value.items()}
    return next(leaves)


def _describe(value) -> tuple:
    """A leaf without its address: a plain tensor's shape, strides, offset, dtype, device and grad flag; a Python
    scalar's type and value; anything else its type, behind which no graph stands (``O``)."""
    if isinstance(value, torch.Tensor):
        if type(value) not in _PLAIN_TENSORS:
            return ("O", type(value).__qualname__)
        return (
            "T",
            tuple(value.shape),
            tuple(value.stride()),
            value.storage_offset(),
            value.dtype,
            value.device,
            value.requires_grad,
        )
    if type(value) in _SCALAR_TYPES:
        return ("V", type(value).__name__, value)
    if isinstance(value, (torch.dtype, torch.device)):
        return ("V", type(value).__name__, str(value))
    return ("O", type(value).__qualname__)


def span_elements(tensor: torch.Tensor) -> int:
    """The elements from a tensor's first to past its last: what a slot holds of its storage."""
    if tensor.numel() == 0:
        return 0
    return 1 + sum((size - 1) * stride for size, stride in zip(tensor.shape, tensor.stride(), strict=True))


def _byte_span(tensor: torch.Tensor) -> tuple[int, int]:
    return tensor.data_ptr(), tensor.data_ptr() + span_elements(tensor) * tensor.element_size()


def is_out_of_memory(error: BaseException | None) -> bool:
    return isinstance(error, torch.OutOfMemoryError) or (error is not None and "out of memory" in str(error))


def private_pools() -> dict[tuple, tuple[int, int]]:
    """Every pool but the default one, by id: its reserved and allocated bytes, from one snapshot."""
    pools: dict[tuple, tuple[int, int]] = {}
    for segment in torch.cuda.memory_snapshot():
        pool = tuple(segment["segment_pool_id"])
        if pool != (0, 0):
            reserved, allocated = pools.get(pool, (0, 0))
            pools[pool] = (reserved + segment["total_size"], allocated + segment["allocated_size"])
    return pools


def _numeric_settings() -> tuple:
    """The process settings a kernel's choice of algorithm reads, outside the ``HALO_`` knobs."""
    return (
        torch.are_deterministic_algorithms_enabled(),
        torch.get_float32_matmul_precision(),
        torch.backends.cuda.matmul.allow_tf32,
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction,
        torch.backends.cudnn.enabled,
        torch.backends.cudnn.allow_tf32,
        torch.backends.cudnn.deterministic,
        torch.backends.cudnn.benchmark,
        torch.backends.cuda.preferred_blas_library(),
        torch.backends.cuda.flash_sdp_enabled(),
        torch.backends.cuda.mem_efficient_sdp_enabled(),
        torch.backends.cuda.math_sdp_enabled(),
        torch.backends.cuda.cudnn_sdp_enabled(),
        torch.get_default_dtype(),
    )


def input_versions(inputs: CallInputs) -> list[int]:
    """The version counters of a call's tensor leaves: an in-place write moves one."""
    return [leaf._version for leaf in inputs.leaves if isinstance(leaf, torch.Tensor)]


def tensor_attributes(layer: nn.Module) -> tuple:
    """The tensors ``layer``'s modules hold as plain attributes, by identity: a forward that rebinds one has a Python
    effect a replay skips."""
    return tuple(
        (id(module), name, id(value))
        for module in layer.modules()
        for name, value in vars(module).items()
        if isinstance(value, torch.Tensor)
    )


def _modules_under(layers: list[nn.Module]) -> list[nn.Module]:
    """Every module of ``layers`` once, parents before children, in ``Module.modules`` order."""
    found, seen = [], set()
    stack = list(reversed(layers))
    while stack:
        module = stack.pop()
        if id(module) not in seen:
            seen.add(id(module))
            found.append(module)
            stack.extend(reversed([child for child in module._modules.values() if child is not None]))
    return found


def _layout(tensor: torch.Tensor) -> tuple:
    return (tensor.data_ptr(), tensor.dtype, tensor.shape, tensor.stride(), tensor.requires_grad)


def _tensor_signature(modules: list[nn.Module], tensor_keys: list[tuple[str, ...]]) -> list:
    """Every parameter, buffer and tensor attribute at ``tensor_keys`` of ``modules``, in order: a plain tensor's
    address, dtype, shape, strides and grad flag, a parameter's identity and whether it holds a gradient hook too, any
    other value's type."""
    signature = []
    for module, keys in zip(modules, tensor_keys, strict=True):
        # A parameter by identity and its gradient hooks as well: the recompute's graphs hand a gradient to the object
        # they captured, and a hook added later has to take the survey again.
        for parameter in module._parameters.values():
            if type(parameter) in _PLAIN_TENSORS:
                signature.append((id(parameter), _layout(parameter), bool(parameter._backward_hooks)))
            else:
                signature.append(type(parameter))
        # Most modules hold neither: no sequence is built for them, as the walk runs at every forward.
        if module._buffers or keys:
            for tensor in (*module._buffers.values(), *map(module.__dict__.get, keys)):
                signature.append(_layout(tensor) if type(tensor) in _PLAIN_TENSORS else type(tensor))
    return signature


def _member(value):
    """A container's member as a forward compares it: a scalar's value, a plain tensor's layout, else its type."""
    if isinstance(value, _SCALAR_TYPES):
        return value
    if type(value) in _PLAIN_TENSORS:
        return _layout(value)
    return type(value)


def _contents(container) -> tuple:
    if type(container) is dict:
        return tuple((key, _member(value)) for key, value in container.items())
    return tuple(map(_member, container))


class _Identity:
    """An object as a summary compares it, by identity: held weakly where it takes a weak reference (a dead one
    compares unequal), else by its id alone."""

    __slots__ = ("id", "ref")

    def __init__(self, value):
        self.id = id(value)
        try:
            self.ref = weakref.ref(value)
        except TypeError:
            self.ref = None

    def __eq__(self, other) -> bool:
        return (
            type(other) is _Identity
            and self.id == other.id
            and (self.ref is None or self.ref() is not None)
            and (other.ref is None or other.ref() is not None)
        )


def _scalar_or_identity(value):
    return value if isinstance(value, _SCALAR_TYPES) else _Identity(value)


def _cell_contents(cell, unfold_partials: bool):
    try:
        value = cell.cell_contents
    except ValueError:  # an empty cell
        return None
    if unfold_partials and type(value) is functools.partial:
        return _partial_summary(value)
    return _scalar_or_identity(value)


def _function_summary(function: types.FunctionType, unfold_partials: bool) -> tuple:
    """A plain function as a forward compares it: its code by identity, its defaults, the scalars of its own
    ``__dict__`` (the ``__wrapped__`` ``functools.wraps`` sets is a new object at each re-enable) and its closure's
    cells, a ``functools.partial`` among them unfolded where ``unfold_partials``."""
    defaults, kwdefaults = function.__defaults__, function.__kwdefaults__
    return (
        _Identity(function.__code__),
        None if defaults is None else tuple(map(_scalar_or_identity, defaults)),
        None if kwdefaults is None else tuple((key, _scalar_or_identity(value)) for key, value in kwdefaults.items()),
        tuple((key, value) for key, value in function.__dict__.items() if isinstance(value, _SCALAR_TYPES)),
        tuple(_cell_contents(cell, unfold_partials) for cell in function.__closure__ or ()),
    )


def _partial_summary(partial: functools.partial) -> tuple:
    """A ``functools.partial`` as a forward compares it: its function (a plain one by its contents, its cells by
    identity), and its positional and keyword arguments, scalars by value and the rest by identity."""
    func = partial.func
    return (
        _function_summary(func, unfold_partials=False) if type(func) is types.FunctionType else _Identity(func),
        tuple(map(_scalar_or_identity, partial.args)),
        tuple((key, _scalar_or_identity(value)) for key, value in partial.keywords.items()),
    )


def _summary(value):
    """An attribute object as a forward compares it: a plain function or a ``functools.partial`` by its contents, so
    the checkpoint function transformers and Halo build anew at each re-enable compares equal while another function
    or other arguments do not; anything else by identity. The depth stops at a partial's function."""
    if type(value) is types.FunctionType:
        return _function_summary(value, unfold_partials=True)
    if type(value) is functools.partial:
        return _partial_summary(value)
    return _Identity(value)


class _Watch:
    """What a forward compares of one module's own attributes, besides its tensors: the type of every entry in order,
    the class's ``forward``, each scalar's value, each dict, list or tuple's members (a scalar's value, a tensor's
    layout, else a type) and each other object by :func:`_summary` (an instance ``forward`` among them)."""

    __slots__ = ("kinds", "class_forward", "take_values", "values", "contents_at", "contents", "objects_at", "objects")

    def __init__(self, module: nn.Module):
        entries = list(module.__dict__.values())
        self.kinds = list(map(type, entries))
        self.class_forward = type(module).forward
        values_at, contents_at, objects_at = [], [], []
        for index, (name, value) in enumerate(module.__dict__.items()):
            if name in _MODULE_BOOKKEEPING or isinstance(value, torch.Tensor):
                continue
            if isinstance(value, _SCALAR_TYPES):
                values_at.append(index)
            elif type(value) in _CONTAINER_TYPES:
                contents_at.append(index)
            else:
                objects_at.append(index)
        # Always a tuple, one index or several, so a NaN that is the same object compares equal to itself.
        self.take_values = operator.itemgetter(*values_at, values_at[0]) if values_at else None
        self.values = self.take_values(entries) if values_at else ()
        self.contents_at = tuple(contents_at)
        self.contents = tuple(_contents(entries[index]) for index in contents_at)
        self.objects_at = tuple(objects_at)
        self.objects = tuple(_summary(entries[index]) for index in objects_at)

    def holds(self, module: nn.Module) -> bool:
        entries = list(module.__dict__.values())
        if list(map(type, entries)) != self.kinds or type(module).forward is not self.class_forward:
            return False
        if self.take_values is not None and self.take_values(entries) != self.values:
            return False
        if self.contents_at and tuple(_contents(entries[index]) for index in self.contents_at) != self.contents:
            return False
        if self.objects_at:
            return tuple(_summary(entries[index]) for index in self.objects_at) == self.objects
        return True

    def fingerprint(self) -> tuple:
        return (_Identity(self.class_forward), self.values, self.contents, self.objects)


class _Survey:
    """One full look at the layers' modules, kept while each forward finds them as it left them: the modules (weakly,
    so the state holds none), their types, what :class:`_Watch` compares of each, the attributes that hold tensors
    and every tensor's address, layout and grad flag. With what only this look decides (a trained tensor outside the
    LoRA adapters, a tensor of another type) and the fingerprint the graphs were captured under: any module object,
    class, ``forward``, compared value or tensor that moves, moves it (PEFT keeps a layer's active adapters in such a
    value)."""

    __slots__ = ("modules", "types", "watches", "tensor_keys", "signature", "reason", "fingerprint")

    def __init__(self, modules: list[nn.Module]):
        self.modules = [weakref.ref(module) for module in modules]
        self.types = [type(module) for module in modules]
        self.watches = [_Watch(module) for module in modules]
        self.tensor_keys = [
            tuple(name for name, value in module.__dict__.items() if isinstance(value, torch.Tensor))
            for module in modules
        ]
        self.signature = _tensor_signature(modules, self.tensor_keys)
        self.reason = self._reason(modules)
        attributes = tuple(watch.fingerprint() for watch in self.watches)
        self.fingerprint = (tuple(map(id, modules)), tuple(self.types), attributes, tuple(self.signature))

    def holds(self, modules: list[nn.Module]) -> bool:
        """Whether ``modules`` are the surveyed ones, of the same types, each as its :class:`_Watch` left it and every
        tensor where and as it was."""
        if len(modules) != len(self.modules):
            return False
        for ref, module, kind, watch in zip(self.modules, modules, self.types, self.watches, strict=True):
            if ref() is not module or type(module) is not kind or not watch.holds(module):
                return False
        return _tensor_signature(modules, self.tensor_keys) == self.signature

    def _reason(self, modules: list[nn.Module]) -> str | None:
        adapters = set()
        for module in modules:
            if "merged_adapters" in module.__dict__:
                base = {id(parameter) for parameter in module.get_base_layer().parameters()}
                adapters.update(id(parameter) for parameter in module.parameters() if id(parameter) not in base)
        for module, keys in zip(modules, self.tensor_keys, strict=True):
            for name, tensor in (*module._parameters.items(), *module._buffers.items()):
                if tensor is None:
                    continue
                if type(tensor) not in _PLAIN_TENSORS:
                    return f"{name} is a {type(tensor).__name__}"
                if tensor.requires_grad and id(tensor) not in adapters:
                    return "a trained parameter outside the LoRA adapters"
                if tensor._backward_hooks:
                    # The recompute's capture runs it on the gradient it hands out, and accumulation runs it again.
                    return f"a gradient hook on {name}, which a replay of the recompute would run twice"
            for name in keys:
                if type(module.__dict__[name]) not in _PLAIN_TENSORS:
                    return f"{name} is a {type(module.__dict__[name]).__name__}"
        return None


def call_settings(layer: nn.Module, step_key: tuple) -> tuple:
    """The settings a layer call's key ends with: the attention implementation, the training flag and the step's."""
    return layer.self_attn.config._attn_implementation, layer.training, step_key


def call_key(index: int | None, layer: nn.Module, inputs: CallInputs, step_key: tuple) -> tuple:
    """A layer call's structure, which a graph of either tier is captured and looked up under: the layer's index, every
    input's layout and description, then :func:`call_settings`."""
    return (
        index,
        tuple(inputs.layout),
        tuple(inputs.roles),
        tuple(inputs.descriptions),
        *call_settings(layer, step_key),
    )


def settings_of_key(key: tuple) -> tuple:
    """The :func:`call_settings` a :func:`call_key` ends with."""
    return key[-3:]


def forward_shape(args: tuple, kwargs: dict) -> tuple:
    """A forward's shape, read off its first layer's call: every input's layout and description (each tensor's shape,
    strides and dtype, which masks are present), from which every later layer's inputs follow."""
    inputs = CallInputs(args, kwargs)
    return tuple(inputs.layout), tuple(inputs.roles), tuple(inputs.descriptions)


class CallInputs:
    """A first-pass call's inputs flat, in the order the forward takes them: the leaves, their layout and
    descriptions, the position ids' leaf, and why no graph can stand behind the call, if it cannot."""

    __slots__ = ("args", "kwargs", "leaves", "roles", "layout", "descriptions", "unsupported")

    def __init__(self, args: tuple, kwargs: dict):
        self.args, self.kwargs = args, kwargs
        self.leaves: list = []
        self.roles: list[str] = []
        self.layout: list = []
        for index, value in enumerate(args):
            _walk(value, f"arg{index}", self.leaves, self.layout, self.roles)
        for name, value in kwargs.items():
            _walk(value, name, self.leaves, self.layout, self.roles)
        self.descriptions = [_describe(leaf) for leaf in self.leaves]
        self.unsupported = next(
            (f"{role} is a {d[1]}" for role, d in zip(self.roles, self.descriptions, strict=True) if d[0] == "O"),
            None,
        )

    @property
    def position_ids(self) -> torch.Tensor | None:
        value = self.kwargs.get(POSITION_IDS)
        return value if isinstance(value, torch.Tensor) else None

    def rebuilt(self, leaves: list) -> tuple[tuple, dict]:
        """The call's arguments with ``leaves`` in place of its own, in order."""
        iterator = iter(leaves)
        args = tuple(_rebuild(value, iterator) for value in self.args)
        return args, {name: _rebuild(value, iterator) for name, value in self.kwargs.items()}

    def call(self, upstream, layer: nn.Module):
        return upstream(layer, *self.args, **self.kwargs)


class _Planner:
    """Per first-pass call of a forward: run it eager, capture it, or replay its graph. A key captures at its
    :data:`CAPTURE_AT_SIGHT`-th sight and never again once refused. Once a call of a forward runs eager, no later call
    of it captures or replays, so whatever an earlier graph leaves a later one is never stale."""

    def __init__(self):
        self.seen: Counter = Counter()
        self.graphs: dict = {}
        self.refused: dict[tuple, str] = {}
        self.ordinal = 0
        self.broken = False
        self.frozen = False

    def begin_forward(self, eligible: bool) -> None:
        self.ordinal = 0
        self.broken = not eligible

    def decide(self, base_key: tuple, check: Callable[[_Graph], str | None]) -> tuple[str, tuple, object]:
        """``("eager", key, reason)``, ``("capture", key, None)`` or ``("replay", key, graph)``; ``check`` names why a
        graph cannot replay now."""
        key = (self.ordinal, base_key)
        self.ordinal += 1
        graph = self.graphs.get(key)
        if graph is None and key not in self.refused:
            if len(self.seen) >= MAX_TRACKED_KEYS:
                self.seen.clear()
            self.seen[key] += 1
        reason = None
        if self.broken:
            reason = "an earlier call of this forward ran eager"
        elif key in self.refused:
            reason = f"refused: {self.refused[key]}"
        elif graph is not None:
            reason = check(graph)
        elif self.frozen:
            reason = "the capture budget is spent"
        elif self.seen[key] < CAPTURE_AT_SIGHT:
            reason = FIRST_SIGHT
        if reason is not None:
            self.broken = True
            return "eager", key, reason
        return ("capture", key, None) if graph is None else ("replay", key, graph)

    def refuse(self, key: tuple, reason: str) -> None:
        self.refused[key] = reason
        self.graphs.pop(key, None)
        self.broken = True


def _is_generator_capturing(device: int) -> bool:
    """Whether a draw on ``device`` raises the error the default CUDA generator raises in capture mode outside a
    capture; the probe's offset is put back, and any other error is raised."""
    generator = torch.cuda.default_generators[device]
    offset = generator.get_offset()
    try:
        torch.empty(1, device=torch.device("cuda", device)).normal_()
    except RuntimeError as error:
        if _GENERATOR_CAPTURING not in str(error):
            raise
        return True
    finally:
        generator.set_offset(offset)
    return False


class CudaGraphBackend:
    """Captures on a side stream of its own into a given private pool, ``thread_local`` so another thread's calls that
    are unsafe during a capture (a loader's pinning) do not fail, and replays on the current stream. Not through
    ``torch.cuda.graph``, whose entry synchronizes and empties the allocator's cache. Built at load, when its stream's
    cuBLAS and cuBLASLt workspaces are made, so none is allocated inside a capture."""

    def __init__(self):
        self.stream = torch.cuda.Stream()
        self._warm()

    def new_pool(self):
        return torch.cuda.graph_pool_handle()

    def capture(self, body: Callable[[], object], pool):
        """``(graph, outputs, error, end_error)``: ``body`` run under capture on the side stream; the capture ends
        whatever ``body`` raised, and one that does not end is undone (:meth:`_abandon`). A capture that does not begin
        (the allocator refusing the pool) is undone as far as it got (:meth:`_undo_begin`) and returns no graph and its
        error as ``end_error``."""
        graph = torch.cuda.CUDAGraph()
        outputs = error = end_error = None
        self.stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.stream):
            try:
                graph.capture_begin(pool=pool, capture_error_mode="thread_local")
            except Exception as exc:  # noqa: BLE001 - the caller stops capturing
                graph, end_error = None, exc
                self._undo_begin(pool)
            else:
                try:
                    outputs = body()
                except Exception as exc:  # noqa: BLE001 - the caller records it and runs the call eager
                    error = exc
                finally:
                    try:
                        graph.capture_end()
                    except Exception as exc:  # noqa: BLE001 - recorded the same way
                        end_error = exc
                        self._abandon(graph, pool)
        torch.cuda.current_stream().wait_stream(self.stream)
        return graph, outputs, error, end_error

    def replay(self, graph) -> None:
        graph.replay()

    def release(self) -> None:
        torch.cuda.empty_cache()

    def pools(self) -> dict[tuple, tuple[int, int]]:
        return private_pools()

    def random_position(self) -> int:
        """The current device's default CUDA generator's offset, which every CUDA draw moves."""
        return torch.cuda.default_generators[torch.cuda.current_device()].get_offset()

    def _abandon(self, graph, pool) -> None:
        """After ``capture_end`` raised (CUDA refuses to end a capture it invalidated): undoes what it stopped short of,
        each read from its own state. The allocator's routing to ``pool`` ends unless it ended. The capture's use of the
        pool is released when ``graph.pool()`` refuses, the flag on which the graph's reset alone releases it. The
        default generator is taken out of capture mode (:meth:`_restore_generator`)."""
        device = torch.cuda.current_device()
        with contextlib.suppress(RuntimeError):  # raised when nothing routes to the pool any more
            torch._C._cuda_endAllocateToPool(device, pool)
        try:
            graph.pool()
        except RuntimeError:
            torch._C._cuda_releasePool(device, pool)
        self._restore_generator(device)

    def _undo_begin(self, pool) -> None:
        """After ``capture_begin`` raised, which rolls nothing back. Where it got as far as the allocator's routing to
        ``pool`` (it adds the pool's use just before), the routing ends and the use is released; where the allocator
        refused the pool, before adding its use, nothing routes and nothing is released. The default generator, which
        it registers first, is taken out of capture mode. The host (pinned-memory) allocator's routing, begun just
        before the stream capture, stays where the begin failed after it: Python reaches nothing that ends it, and
        that allocator holds back only the frees of a stream that is capturing, which this one is not. Our captures
        never nest, so no other capture routes to ``pool`` for the end to remove."""
        device = torch.cuda.current_device()
        try:
            torch._C._cuda_endAllocateToPool(device, pool)
            routed = True
        except RuntimeError:  # nothing routes to the pool: the allocator refused it
            routed = False
        if routed:
            torch._C._cuda_releasePool(device, pool)
        self._restore_generator(device)

    def _restore_generator(self, device: int) -> None:
        """A probe draw that finds the default generator still in capture mode takes it out with a capture never
        instantiated; raises when a second probe still finds it there. That capture runs on the side stream the
        failed one ran on, so a failure that lies with the stream raises again here, out of :meth:`capture`: the run
        stops instead of going on with the generator in capture mode."""
        if not _is_generator_capturing(device):
            return
        mark = torch.zeros(1, device=torch.device("cuda", device))
        empty = torch.cuda.CUDAGraph(keep_graph=True)  # never instantiated, so nothing to allocate
        empty.capture_begin(pool=self.new_pool(), capture_error_mode="thread_local")
        mark.add_(1)  # a node, so the capture is not an empty graph
        empty.capture_end()
        if _is_generator_capturing(device):
            raise RuntimeError(
                "Inkling-2-Mini's first-pass graphs left the default CUDA generator in capture mode after a capture "
                f"CUDA would not end, so every later draw raises; run with {_FLAG}=0."
            )

    def _warm(self) -> None:
        """cuBLAS and cuBLASLt make a workspace at a stream's first GEMM of each kind, and the probe of
        :func:`_is_generator_capturing` loads its kernel here, not in a failure under memory pressure. The generator
        ends where it began, as with the knob off."""
        self.stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.stream):
            a = torch.ones(256, 512, device="cuda", dtype=torch.bfloat16)
            b = torch.ones(384, 512, device="cuda", dtype=torch.bfloat16)
            torch.nn.functional.linear(a, b)
            torch.nn.functional.linear(a, b, torch.zeros(384, device="cuda", dtype=torch.bfloat16))
            torch.nn.functional.linear(a.float(), b.float())
            torch.bmm(a.unsqueeze(0), b.t().unsqueeze(0))
            _is_generator_capturing(torch.cuda.current_device())
        torch.cuda.current_stream().wait_stream(self.stream)
        torch.cuda.synchronize()


class _Pool:
    """One capturing forward's private pool: its slots (one buffer per dtype, span and occurrence, shared by its
    graphs), one static view per slot layout (the position ids' carries their caches), what each slot holds this
    forward, every graph captured into it (the allocator refuses a capture into a pool whose graphs are all gone while
    its slots live), its graphs' keys and the forward it last ran."""

    def __init__(self, handle, forward_index: int):
        self.handle = handle
        self.created = forward_index
        self.slots: dict = {}
        self.views: dict = {}
        self.holders: dict = {}
        self.held: list = []
        self.keys: list = []
        self.last_used = forward_index

    def slot(self, dtype: torch.dtype, numel: int, occurrence: int, device: torch.device):
        key = (dtype, numel, occurrence)
        if key not in self.slots:
            self.slots[key] = torch.empty(numel, dtype=dtype, device=device)
        return key, self.slots[key]

    def view(self, slot_key, slot: torch.Tensor, tensor: torch.Tensor) -> torch.Tensor:
        key = (slot_key, tuple(tensor.shape), tuple(tensor.stride()), tensor.storage_offset())
        if key not in self.views:
            self.views[key] = slot.as_strided(tuple(tensor.shape), tuple(tensor.stride()), tensor.storage_offset())
        return self.views[key]

    def slot_spans(self) -> list[tuple[int, int]]:
        return [_byte_span(slot) for slot in self.slots.values()]

    def clear(self) -> None:
        self.slots.clear()
        self.views.clear()
        self.holders.clear()
        self.held.clear()


class _Graph:
    """A captured call: the graph, its static outputs with each one's reference count when only the state held it,
    the leaves read in place and their addresses (integers, so the state never adds to a count it watches), the leaves
    staged into slots, its pool, the block masks it builds, the graphs whose masks it reads, and where it lent its
    masks last."""

    __slots__ = ("graph", "outputs", "watched", "pointers", "slots", "pool", "masks", "produces", "depends", "lent")

    def __init__(self, graph, outputs, pointers: list, slots: list, pool: _Pool, masks, produces: set, depends: set):
        self.graph = graph
        self.outputs = outputs
        self.pointers = pointers
        self.slots = slots
        self.pool = pool
        self.masks = masks
        self.produces = produces
        self.depends = depends
        self.lent: list = []
        tensors = _tensor_leaves(outputs)
        sharing = Counter(tensor.untyped_storage()._cdata for tensor in tensors)
        self.watched = [(tensor, sharing[tensor.untyped_storage()._cdata] + _count_overhead()) for tensor in tensors]

    def aliases(self):
        return _map_tensors(self.outputs, torch.Tensor.detach)


class PassTally:
    """One tier's passes over a run (forwards for the first pass, backwards for the recompute), each counted once
    closed: all of them, whole replays, those that captured, those with a call run eager (a capture's first sight is
    both), those no call of which reached the tier, and the number of the first whole replay. ``open`` notes the pass in
    progress from its counts alone, which outlive the tier's state."""

    __slots__ = ("passes", "whole", "captured", "eager", "refused", "first_whole", "open")

    def __init__(self):
        self.passes = self.whole = self.captured = self.eager = self.refused = 0
        self.first_whole: int | None = None
        self.open: Callable[[PassTally], object] | None = None

    def note(self, replays: int, calls: int, captures: int, eager: int, qualified: bool) -> bool:
        """One closed pass of ``calls`` counted layer calls; whether it was a whole replay: it qualified, and every call
        replayed a graph held before it, none eager, none captured. A pass with counted calls that does not qualify (it
        lost its eligibility at a layer, or counted other calls than its shape's first whole replay) counts as one with
        calls run eager."""
        self.passes += 1
        if captures:
            self.captured += 1
        if eager or (calls and not qualified):
            self.eager += 1
        if not calls:
            self.refused += 1
        whole = bool(calls) and qualified and replays == calls and not captures and not eager
        if whole:
            self.whole += 1
            if self.first_whole is None:
                self.first_whole = self.passes
        return whole

    def resolve_with_open_pass(self) -> PassTally:
        """This run's counts, the pass in progress, which no later pass's start closed, counted in."""
        tally = copy.copy(self)
        tally.open = None
        if self.open is not None:
            self.open(tally)
        return tally


def _note_forward(tally: PassTally, record: dict, first: int | None) -> tuple[bool, int]:
    """``record``'s forward into ``tally``: whether it replayed whole, and its counted calls. A whole replay counts as
    many as ``first``, its shape's first whole replay's, where there is one: a call that reached no counter leaves
    fewer."""
    calls = record["replays"] + record["eager"]
    qualified = record["reason"] is None and first in (None, calls)
    return tally.note(record["replays"], calls, record["captures"], record["eager"], qualified), calls


class _Forward:
    """The forward a first layer's first pass opened: the state, its position ids, whether its calls reach the state (to
    run graphs, or only to check their layers for the recompute's graphs) and the key every call of it shares."""

    __slots__ = ("state", "positions", "eligible", "step_key")

    def __init__(self, state: FirstPassGraphs, positions: torch.Tensor | None, eligible: bool, step_key: tuple):
        self.state = weakref.ref(state)
        self.positions = weakref.ref(positions) if positions is not None else None
        self.eligible = eligible
        self.step_key = step_key


def _default_verified_device(hidden_states: torch.Tensor) -> bool:
    return hidden_states.is_cuda and is_hopper_process()


def _no_state():
    return None


class FirstPassGraphs:
    """The first pass's graphs of one Mini model, held by its first decoder layer: the planner, the graphs and pools,
    the survey of the layers' modules the graphs were captured under, and the counts of the latest forwards. It holds
    no strong reference to a layer or the model, so deleting the model frees it, its graphs and its pools. ``backend``
    captures and replays; ``verified_device`` answers for the hidden states (a seam for tests)."""

    def __init__(
        self,
        layers: list[nn.Module],
        head: nn.Module,
        *,
        backend,
        verified_device: Callable[[torch.Tensor], bool] = _default_verified_device,
    ):
        self.backend = backend
        self._verified_device = verified_device
        self._layers = [weakref.ref(layer) for layer in layers]
        self._index = {id(layer): index for index, layer in enumerate(layers)}
        self._head = weakref.ref(head)
        self.planner = _Planner()
        self.pools: list[_Pool] = []
        # Each live graph's static outputs by address: a later capture reads one in place, as itself.
        self.static_outputs: dict[int, torch.Tensor] = {}
        self.replayed: set = set()
        self.disabled: str | None = None
        self.recaptures = 0
        # Each layer's last survey and convolution kernel sizes; how many times a layer was surveyed again, and how
        # many times a survey moved a layer's fingerprint (which the recompute's plans are captured under).
        self.layer_surveys: list[_Survey | None] = [None] * len(layers)
        self._layer_kernels: list[frozenset] = [frozenset()] * len(layers)
        self.surveys = 0
        self.fingerprint_version = 0
        self.kernel_sizes: tuple[int, ...] = ()
        # This forward's layers not checked yet, those its checks found holding nothing against graphs, and whether it
        # runs this tier's graphs.
        self._unchecked: set = set()
        self.clean_layers: set = set()
        self._runs_graphs = False
        self.forward_index = 0
        self.step_key: tuple = ()
        self._structure_readers: list[weakref.WeakMethod] = []
        self.current: dict | None = None
        self.finished: deque = deque(maxlen=KEPT_FORWARD_COUNTS)
        # The run's forwards, each counted at the next forward's start; by forward shape, the layer calls of the first
        # whole replay (told once), and the shapes a later forward of which was no whole replay (warned once).
        self.tally = PassTally()
        self.whole_calls: dict = {}
        self.lost_shapes: set = set()
        # Pools of either tier no graph replays again, each with its graphs (:meth:`retire`), and the pools released so
        # far: the allocator frees a private pool's segments only once no graph holds the pool.
        self.retired: list[tuple[tuple, list]] = []
        # The shape (:func:`forward_shape`) of the forwards the pools were captured in: one shape's pools at a time.
        self.shape: tuple | None = None
        self.released = 0
        # Forwards whose captures waited for a retired pool that still holds a live tensor.
        self.deferred = 0
        # Whether this forward's position ids refused it before its walk of the layers' modules.
        self._unwalked = False
        # Once no tier may capture: forward starts between two tries to release a pool still held, and those left.
        self._release_period = 1
        self._release_countdown = 0

    def __deepcopy__(self, memo):
        return None

    def __reduce__(self):
        return (_no_state, ())

    def begin_forward(self, layer: nn.Module, args: tuple, kwargs: dict) -> FirstPassGraphs | None:
        """At the first layer's first pass: close the last forward's counts, release the retired pools no live tensor
        sits in any more, check this forward as a whole, open it for every later layer, each of which :meth:`run`
        checks at its first call. This state where the forward's calls reach it (to run graphs or only to check their
        layers), else None."""
        if self.current is not None:
            self._close_pass(self.current)
            self.finished.append(self.current)
        self._follow_shape(forward_shape(args, kwargs))
        self._release_at_start()
        self._unwalked = False
        self.forward_index += 1
        self.replayed.clear()
        positions = kwargs.get(POSITION_IDS)
        walk = self._graphs_may_run()
        structure = self._structure_of_forward(layer, args, positions) if walk else None
        if structure is not None:
            self._warn_refusal(structure)
        reason = self.disabled or (None if uses_first_pass_graphs() else f"{_FLAG}=0") or structure
        self.step_key = (env_snapshot("HALO_"), _numeric_settings())
        self.current = {
            "replays": 0,
            "captures": 0,
            "eager": 0,
            "eager_live": 0,
            "reason": reason,
            "structure": structure,
        }
        self.tally.open = functools.partial(_note_forward, record=self.current, first=self.whole_calls.get(self.shape))
        self._runs_graphs = reason is None
        reached = walk and structure is None
        self._unchecked = self._checkpointed_layers() if reached else set()
        self.clean_layers = set()
        self.planner.begin_forward(self._runs_graphs)
        _forward.current = _Forward(
            self, positions if isinstance(positions, torch.Tensor) else None, reached, self.step_key
        )
        return self if reached else None

    def _close_pass(self, finished: dict) -> None:
        """At the next forward's start, the closed forward: into the run's tally, then, once per forward shape and on
        rank 0, its first whole replay told, and after it the first forward of that shape that is not one warned."""
        first = self.whole_calls.get(self.shape)
        whole, calls = _note_forward(self.tally, finished, first)
        if self.disabled is not None:
            return
        if first is None:
            if whole:
                self.whole_calls[self.shape] = calls
                if is_global_main_process():
                    logger.info(
                        "Inkling-2-Mini's first-pass graphs replay a whole forward: %d of %d layer calls replayed, %d "
                        "graphs held (logged once per forward shape).",
                        finished["replays"],
                        calls,
                        len(self.planner.graphs),
                    )
        elif not whole and self.shape not in self.lost_shapes:
            self.lost_shapes.add(self.shape)
            if is_global_main_process():
                logger.warning(
                    "Inkling-2-Mini's first-pass graphs no longer replay a whole forward of a shape they replayed "
                    "whole: forward %d, %d of %d layer calls replayed (%d at its first whole replay), %d captured, %d "
                    "eager (%d while a graph's output lived); reason: %s.",
                    self.tally.passes,
                    finished["replays"],
                    calls,
                    first,
                    finished["captures"],
                    finished["eager"],
                    finished["eager_live"],
                    finished["reason"] or "none",
                )

    def _graphs_may_run(self) -> bool:
        """Whether either tier may still capture or replay: this tier on and not stopped, or a reader of the structure
        verdict (the recompute's graphs, whatever this tier's knob says) that reads it."""
        return (self.disabled is None and uses_first_pass_graphs()) or any(
            reader() is not None and reader()() for reader in self._structure_readers
        )

    def _release_at_start(self) -> None:
        """A forward start's release of the retired pools. Once no tier may capture, only memory waits on it, so a
        release that leaves a pool held doubles the forward starts until the next try: a tensor kept for good then costs
        a collection and a snapshot at doubling intervals, not at every forward. A newly retired pool is tried at once."""
        if not self.retired:
            return
        if self._graphs_may_run():
            self.release_retired()
            return
        if self._release_countdown:
            self._release_countdown -= 1
            return
        self.release_retired()
        if self.retired:
            self._release_period *= 2
            self._release_countdown = self._release_period

    def layers_checked(self) -> bool:
        """Whether this forward has no layer left to check: each checked at its first call, or none to check (refused at
        its start)."""
        return not self._unchecked

    def modules_stand(self) -> bool:
        """Whether this forward's layers' modules hold nothing a graph would miss: it qualified, or only its position
        ids refused it at its start and every layer, each surveyed before and checked now, holds nothing."""
        structure = self.current["structure"] if self.current is not None else None
        if structure is None or not self._unwalked:
            return structure is None and self.current is not None
        self._unwalked = False
        return all(
            self.layer_surveys[index] is not None and self._layer_reason(index) is None
            for index in self._checkpointed_layers()
        )

    def _checkpointed_layers(self) -> set[int]:
        # A layer that takes no checkpoint runs no first pass through this state: neither tier stands behind it, and
        # nothing checks it.
        return {index for index, ref in enumerate(self._layers) if getattr(ref(), "gradient_checkpointing", False)}

    def register_structure_reader(self, reader: Callable[[], bool]) -> None:
        """``reader``, a bound method held weakly, answers at each forward's start whether its owner reads that
        forward's structure verdict: the layers are walked where one does, whatever this tier's knob says."""
        self._structure_readers.append(weakref.WeakMethod(reader))

    def _structure_of_forward(self, layer: nn.Module, args: tuple, positions) -> str | None:
        """Why no graph can stand behind this forward's layer calls, whichever tier and whatever its knob, or None."""
        hidden_states = args[0] if args and isinstance(args[0], torch.Tensor) else None
        if hidden_states is None or not self._verified_device(hidden_states):
            return "hidden states off a Hopper GPU"
        if hidden_states.dtype != torch.bfloat16:
            return "hidden states not bf16"
        if get_global_world_size() > 1:
            return "more than one process"
        if torch.compiler.is_compiling():
            return "under torch.compile"
        if torch.is_autocast_enabled("cuda") or torch.is_autocast_enabled("cpu"):
            return "under autocast"
        if not isinstance(positions, torch.Tensor) or positions.dim() != 2:
            return "no [rows, seq] position ids"
        if any(ref() is None for ref in self._layers):
            return "a decoder layer is gone"
        if any(getattr(torch.nn.modules.module, name) for name in _GLOBAL_HOOK_DICTS):
            return "a global module hook"
        # With the layers' last kernel sizes; a layer whose sizes moved checks the positions again at its call.
        reason = self._positions_reason(positions)
        self._unwalked = reason is not None
        return reason

    def _layer_reason(self, index: int) -> str | None:
        """At the layer's first call in a forward, before any graph of it replays: what a replay would skip or misread
        in its modules. It reads each gate live (hooks, dropout, bias balancing, the family, merged or disabled
        adapters, the convolutions' kernel sizes) and compares the modules, their attributes and tensors with the
        layer's survey, which a change of any of them takes again, dropping every graph when its fingerprint moved.
        A graph depends on its own layer's modules alone, so the layers before it keep what they replayed."""
        modules = _modules_under([self._layers[index]()])
        kernel_sizes = set()
        for module in modules:
            attributes = module.__dict__
            kind = type(module)
            if id(module) not in self._index and (
                module._forward_hooks
                or module._forward_pre_hooks
                or module._backward_hooks
                or module._backward_pre_hooks
                or "_hf_hook" in attributes
            ):
                return f"a hook on {kind.__name__}, which a replay does not call"
            if module.training:
                if isinstance(module, _DROPOUT_CLASSES) and module.p > 0:
                    return f"a {kind.__name__} of p={module.p}, whose random draws a replay does not make"
                dropout = attributes.get("attention_dropout", getattr(kind, "attention_dropout", 0))
                if (dropout or 0) > 0:
                    return "attention dropout"
            if (
                BALANCING_BIASES_ATTR in attributes
                or BALANCING_BIASES_ATTR in module._buffers
                or hasattr(kind, BALANCING_BIASES_ATTR)
            ) and getattr(module, BALANCING_BIASES_ATTR, None) is not None:
                return "MoE bias balancing, whose load counts the forward keeps in Python"
            family = getattr(kind, "FAMILY", None)
            if family is not None and getattr(family, "supports_routing_replay", True):
                return f"{kind.__name__}'s family takes routing replay"
            kernel_size = attributes.get("conv_kernel_size", getattr(kind, "conv_kernel_size", None))
            if isinstance(kernel_size, int):
                kernel_sizes.add(kernel_size)
            if "merged_adapters" in attributes and (module.merged or module.disable_adapters):
                return "a merged or disabled adapter"
        if frozenset(kernel_sizes) != self._layer_kernels[index]:
            self._layer_kernels[index] = frozenset(kernel_sizes)
            self.kernel_sizes = tuple(sorted(frozenset().union(*self._layer_kernels)))
            positions = _forward.current.positions() if _forward.current.positions is not None else None
            reason = self._positions_reason(positions) if positions is not None else None
            if reason is not None:
                return reason
        survey = self.layer_surveys[index]
        if survey is None:
            # Surveyed after this call instead (:meth:`_first_survey`): no graph of the layer exists before it.
            return None
        if not survey.holds(modules):
            survey = self._resurvey(index, modules)
        return survey.reason

    def _first_survey(self, index: int) -> str | None:
        """A layer's first survey, after its first call, so the attributes its forward sets on its own modules at that
        call are in it. Returns what the survey finds against graphs."""
        survey = _Survey(_modules_under([self._layers[index]()]))
        self.layer_surveys[index] = survey
        return survey.reason

    def _refuse_forward(self, reason: str) -> None:
        """From this call on, the forward runs eager; the recompute's graphs read the same verdict."""
        self.current["structure"] = reason
        self.current["reason"] = self.current["reason"] or reason
        self.planner.broken = True
        self._warn_refusal(reason)

    def _warn_refusal(self, reason: str) -> None:
        # Once per reason: a recipe that packs rows refuses every forward, as the other structural gates do.
        if is_global_main_process():
            warn_once(
                logger,
                _warned,
                ("structure", reason),
                "Inkling-2-Mini's layer calls run upstream's path, without the first-pass or recompute graphs, wherever "
                "a forward is refused for this reason (warned once): %s.",
                reason,
            )

    def _resurvey(self, index: int, modules: list[nn.Module]) -> _Survey:
        survey, last = _Survey(modules), self.layer_surveys[index]
        if last is not None:
            self.surveys += 1
            if survey.fingerprint != last.fingerprint:
                self.fingerprint_version += 1
                if self.planner.graphs:
                    self._drop_graphs("the layers' modules, their attributes or their tensors changed")
        self.layer_surveys[index] = survey
        return survey

    def _positions_reason(self, positions: torch.Tensor) -> str | None:
        """Packed documents and restarting rows run upstream's path: the convolutions' taps and the restart check read
        the device, which a graph cannot. Read as the first layer would read them, so they cost no extra sync."""
        if positions.shape[0] == 1:
            if any(crossing_taps(positions, size) for size in self.kernel_sizes):
                return "a row holds more than one document"
        elif has_restart(positions):
            return "a row's positions restart"
        return None

    def run(self, layer: nn.Module, upstream, args: tuple, kwargs: dict):
        """The layer's first-pass call: its layer checked at its first call in the forward, then eager, captured then
        replayed, or replayed, as the planner says; in a forward that runs no graph of this tier, upstream's call."""
        index = self._index.get(id(layer))
        surveying = False
        if index in self._unchecked and self.current["structure"] is None:
            self._unchecked.discard(index)
            reason = self._layer_reason(index)
            if reason is not None:
                self._refuse_forward(reason)
            surveying = reason is None and self.layer_surveys[index] is None
            if reason is None and not surveying:
                self.clean_layers.add(index)
        if not self._runs_graphs:
            out = upstream(layer, *args, **kwargs)
        elif self.current["structure"] is not None:
            # From the layer found against graphs on, upstream's call outside the planner, as a forward refused at its
            # start runs: no sight counted, and no call refused for what the gate itself does (dropout's draws).
            self.current["eager"] += 1
            out = upstream(layer, *args, **kwargs)
        else:
            out = self._call(layer, upstream, args, kwargs, index)
        if surveying:
            reason = self._first_survey(index)
            if reason is not None:
                self._refuse_forward(reason)
            else:
                self.clean_layers.add(index)
        return out

    def _call(self, layer: nn.Module, upstream, args: tuple, kwargs: dict, index: int | None):
        inputs = CallInputs(args, kwargs)
        if index is None or inputs.unsupported is not None:
            self.planner.broken = True
            return self._eager(layer, upstream, inputs, None, inputs.unsupported or "a layer of another model")
        action, key, detail = self.planner.decide(
            call_key(index, layer, inputs, self.step_key), lambda graph: self._miss(graph, inputs)
        )
        if action == "eager":
            if detail == _MOVED:
                # Its producer was captured again elsewhere: this graph would never replay again, so it goes, and
                # the call captures anew at its next sight.
                self._forget(key)
            return self._eager(layer, upstream, inputs, key, detail)
        if action == "replay":
            return self._replay(detail, key, inputs)
        pool = self._pool_for()
        if pool is None and self.retired:
            # Each forward held back counts against the recapture budget, so a tensor kept for good stops the graphs.
            self.deferred += 1
            self.planner.broken = True
            if self.recaptures + 1 >= RECAPTURE_BUDGET:
                self.disable(
                    f"{RETIRED_POOL_WAITS} through as many forwards as the recapture budget allows; every later call "
                    "runs upstream's path"
                )
            else:
                self._count_recapture()
                if is_global_main_process():
                    warn_once(
                        logger,
                        _warned,
                        RETIRED_POOL_WAITS,
                        "Inkling-2-Mini's first pass opens no pool while %s, and captures once it is freed; each "
                        "forward held back counts against the recapture budget.",
                        RETIRED_POOL_WAITS,
                    )
            return self._eager(layer, upstream, inputs, key, RETIRED_POOL_WAITS)
        if pool is None:
            self.planner.broken = True
            return self._eager(layer, upstream, inputs, None, "every live pool ran in this forward")
        graph, failure = self._capture(layer, upstream, inputs, key, pool)
        if graph is None:
            if failure.get("disable"):
                # The stop's own warning names the failure, so the refusal warns nothing more.
                self.planner.refuse(key, failure["reason"])
                # Here, once the capture's frames are cleared: a pool none of whose tensors lives goes back before this
                # forward's eager calls and its head; this forward's own waits for its backward.
                self.disable(failure["disable"])
            else:
                self._refuse(key, failure["reason"])
            return self._eager(layer, upstream, inputs, None, failure["reason"])
        self.planner.graphs[key] = graph
        self.current["captures"] += 1
        position = self.backend.random_position()
        out = self._replay(graph, key, inputs)
        if self.backend.random_position() != position:
            # Its eager sight drew none, so its draws depend on the step: this replay drew them as an eager call would.
            self.disable("a captured call draws random numbers; every later call runs upstream's path")
        return out

    def _miss(self, graph: _Graph, inputs: CallInputs) -> str | None:
        for index, address in graph.pointers:
            if inputs.leaves[index].data_ptr() != address:
                return _MOVED
        for producer in graph.depends:
            if producer not in self.replayed:
                return "the graph building a block mask it reads did not replay in this forward"
        if any(_storage_count(tensor) > baseline for tensor, baseline in graph.watched):
            return _LIVE
        return None

    def _eager(self, layer: nn.Module, upstream, inputs: CallInputs, key: tuple | None, reason: str):
        self.current["eager"] += 1
        if reason == _LIVE:
            self.current["eager_live"] += 1
        if key is None or key in self.planner.graphs or key in self.planner.refused:
            return inputs.call(upstream, layer)
        # A call that may capture later: a forward rebinding a module's tensor attribute or writing one of its inputs
        # has an effect no replay makes (a replay writes the static copy), and one that draws is never captured.
        before, position, versions = tensor_attributes(layer), self.backend.random_position(), input_versions(inputs)
        out = inputs.call(upstream, layer)
        if tensor_attributes(layer) != before:
            self._refuse(key, "its forward rebinds a module's tensor attribute")
        elif self.backend.random_position() != position:
            self._refuse(key, _DRAWS)
        elif input_versions(inputs) != versions:
            self._refuse(key, _WRITES_INPUTS)
        return out

    def _refuse(self, key: tuple, reason: str) -> None:
        """``key`` refused for the run; rank 0 warns once per reason."""
        self.planner.refuse(key, reason)
        if is_global_main_process():
            warn_once(
                logger,
                _warned,
                f"refused: {reason}",
                "Inkling-2-Mini's first pass refuses a call structure for the run, so each forward runs upstream's "
                "path from that call on: %s.",
                reason,
            )

    def _replay(self, graph: _Graph, key: tuple, inputs: CallInputs):
        self._withdraw_masks(graph)
        self._stage(graph, inputs.leaves)
        self.backend.replay(graph.graph)
        self.replayed.add(key)
        graph.pool.last_used = self.forward_index
        self._lend_masks(graph, inputs.position_ids)
        self.current["replays"] += 1
        return graph.aliases()

    def _stage(self, graph: _Graph, leaves: list) -> None:
        for index, slot_key, slot, offset, span in graph.slots:
            live = leaves[index]
            holder = (id(live), live.data_ptr(), live._version, self.forward_index)
            if graph.pool.holders.get(slot_key) == holder:
                continue
            slot.as_strided((span,), (1,), offset).copy_(live.as_strided((span,), (1,), live.storage_offset()))
            graph.pool.holders[slot_key] = holder

    def _lend_masks(self, graph: _Graph, positions: torch.Tensor | None) -> None:
        """The masks this graph just rebuilt, onto the forward's position ids, where its eager calls and its recompute
        read them. Never over a mask an eager call built."""
        if not graph.produces or positions is None:
            return
        cache = block_mask_cache(positions)
        for mask_key in graph.produces:
            if mask_key not in cache and mask_key in graph.masks:
                value = graph.masks.get(mask_key)
                cache[mask_key] = value
                graph.lent.append((weakref.ref(positions), mask_key, value))

    def _withdraw_masks(self, graph: _Graph) -> None:
        """Before a builder rebuilds its masks in place: the masks it lent to earlier position ids, taken back, so an
        eager forward over those position ids builds its own. A lent mask's backward has run by then: until it has, the
        first graph's output is still referenced and no graph of the forward replays."""
        for ref, mask_key, value in graph.lent:
            positions = ref()
            if positions is not None:
                cache = block_mask_cache(positions)
                if cache.get(mask_key) is value:
                    del cache[mask_key]
        graph.lent.clear()

    def _pool_for(self) -> _Pool | None:
        """The pool this forward's captures go to: a new one at its first capture, past :data:`MAX_LIVE_POOLS` after
        evicting the least recently run; None when every live pool ran in this forward, or while a retired pool the
        forward's start could not release still holds a tensor (two forwards before one backward, a caller keeping an
        output), where a new pool would sit beside it."""
        if self.pools and self.pools[-1].created == self.forward_index:
            return self.pools[-1]
        if self.retired:
            return None
        if len(self.pools) >= MAX_LIVE_POOLS:
            idle = [pool for pool in self.pools if pool.last_used < self.forward_index]
            if not idle:
                return None
            self._evict(min(idle, key=lambda pool: pool.last_used))
        pool = _Pool(self.backend.new_pool(), self.forward_index)
        self.pools.append(pool)
        return pool

    def _drop_static_outputs(self, graph: _Graph | None) -> None:
        if graph is not None:
            for tensor in _tensor_leaves(graph.outputs):
                self.static_outputs.pop(tensor.data_ptr(), None)

    def _evict(self, pool: _Pool) -> None:
        # No local keeps a graph past the loop: one would hold the pool through the release below.
        for key in pool.keys:
            self._drop_static_outputs(self.planner.graphs.pop(key, None))
        self.retire(pool.handle, pool.held)
        pool.clear()
        self.pools.remove(pool)
        self._count_recapture()
        # Now, not only at the next forward: this forward goes on to capture into a new pool, and the evicted one's
        # segments would sit beside both live pools until then. An idle pool's forward has had its backward, so none of
        # its tensors lives; one that still does waits.
        self.release_retired()

    def _forget(self, key: tuple) -> None:
        graph = self.planner.graphs.pop(key)
        graph.pool.keys.remove(key)
        self._drop_static_outputs(graph)
        self._count_recapture()

    def _count_recapture(self) -> None:
        self.recaptures += 1
        if self.recaptures >= RECAPTURE_BUDGET and not self.planner.frozen:
            self.planner.frozen = True
            if is_global_main_process():
                warn_once(
                    logger,
                    _warned,
                    "frozen",
                    "Inkling-2-Mini's first pass captured %d times past evictions and changes: it captures no new call "
                    "structure, and keeps replaying the graphs it holds.",
                    self.recaptures,
                )

    def _chained(self, leaf: torch.Tensor) -> torch.Tensor | None:
        """The static output ``leaf`` is an alias of, with its layout, or None."""
        static = self.static_outputs.get(leaf.data_ptr())
        if static is None or (static.shape, static.stride(), static.dtype) != (leaf.shape, leaf.stride(), leaf.dtype):
            return None
        return static

    def _kind(self, leaf, role: str) -> str:
        if not isinstance(leaf, torch.Tensor):
            return "value"
        if leaf.numel() == 0:
            return "empty"
        if role != POSITION_IDS and self._chained(leaf) is not None:
            return "chained"
        return "slot"

    def _capture(self, layer: nn.Module, upstream, inputs: CallInputs, key: tuple, pool: _Pool):
        # The body keeps the static arguments alone once planned: the call's own inputs, the previous layers' outputs
        # among them, must not outlive the capture through it.
        pointers, slots, plan = [], [], {"inputs": inputs}

        def body():
            # Planned once, inside the capture so the slots come from its pool; a stand-in backend re-running the body
            # at each replay reuses the plan.
            if "arguments" not in plan:
                inputs = plan.pop("inputs")
                occurrences: Counter = Counter()
                statics = []
                for index, (role, leaf) in enumerate(zip(inputs.roles, inputs.leaves, strict=True)):
                    kind = self._kind(leaf, role)
                    if kind == "chained":
                        # The producer's static output itself: an alias would count as a reference the liveness guard
                        # watches.
                        pointers.append((index, leaf.data_ptr()))
                        statics.append(self._chained(leaf))
                        continue
                    if kind != "slot":
                        statics.append(leaf)
                        continue
                    offset, span = leaf.storage_offset(), span_elements(leaf)
                    klass = (leaf.dtype, offset + span)
                    slot_key, slot = pool.slot(leaf.dtype, offset + span, occurrences[klass], leaf.device)
                    occurrences[klass] += 1
                    view = pool.view(slot_key, slot, leaf)
                    if role == POSITION_IDS:
                        carry_position_caches(leaf, view)
                        plan["masks"] = block_mask_cache(view)
                    slots.append((index, slot_key, slot, offset, span))
                    statics.append(view)
                plan["arguments"] = inputs.rebuilt(statics)
            args, kwargs = plan["arguments"]
            with block_mask_capture(key if "captured" not in plan else None):
                try:
                    return upstream(layer, *args, **kwargs)
                finally:
                    plan["captured"] = True

        graph, outputs, error, end_error = self.backend.capture(body, pool.handle)
        if graph is not None:
            pool.held.append(graph)
        masks = plan.get("masks")
        if error is not None or end_error is not None:
            if masks is not None:
                masks.drop_built_by(key)
            failure = {
                "reason": f"capture failed: {type(error or end_error).__name__}: {str(error or end_error)[:200]}"
            }
            if is_out_of_memory(error) or is_out_of_memory(end_error):
                failure["disable"] = "a capture ran out of memory; every later call runs upstream's path"
            elif graph is None:
                failure["disable"] = "a capture did not begin; every later call runs upstream's path"
            elif end_error is not None:
                failure["disable"] = "a capture did not end cleanly; every later call runs upstream's path"
            # The failed capture's tensors live in its traceback's frames until those are cleared.
            for raised in (error, end_error):
                if raised is not None and raised.__traceback__ is not None:
                    traceback.clear_frames(raised.__traceback__)
            return None, failure
        spans = pool.slot_spans()
        for tensor in _tensor_leaves(outputs):
            start, end = _byte_span(tensor)
            if any(start < slot_end and slot_start < end for slot_start, slot_end in spans):
                if masks is not None:
                    masks.drop_built_by(key)
                return None, {"reason": "an output lies in an input slot, which a later staging would overwrite"}
        produces = masks.built_by(key) if masks is not None else set()
        depends = masks.builders_read_by(key) if masks is not None else set()
        entry = _Graph(graph, outputs, pointers, slots, pool, masks, produces, depends)
        for tensor in _tensor_leaves(outputs):
            self.static_outputs[tensor.data_ptr()] = tensor
        pool.keys.append(key)
        pool.last_used = self.forward_index
        return entry, None

    def _retire_pools(self) -> None:
        for pool in self.pools:
            self.retire(pool.handle, pool.held)
            pool.clear()
        self.pools.clear()
        self.planner.graphs.clear()
        self.static_outputs.clear()

    def _follow_shape(self, shape: tuple) -> None:
        """At a forward's start: where its shape is not the one the pools were captured in, every pool is retired
        (released right after, where nothing in it lives) and the change counted against the recapture budget, past
        which the graphs go off for the run. So one shape's pools alone stay resident."""
        if shape == self.shape:
            return
        self.shape = shape
        if not self.pools or self.disabled is not None:
            return
        if self.recaptures + 1 >= RECAPTURE_BUDGET:
            self.disable(
                "the forward's shape changed as often as the recapture budget allows; every later call runs upstream's "
                "path"
            )
            return
        self._retire_pools()
        self._count_recapture()

    def _drop_graphs(self, reason: str) -> None:
        # At a layer's check, before any call of it replays (its first call, or after the first layer's call of a
        # forward its position ids refused): the pools go at a later release, once nothing they handed out lives.
        self._retire_pools()
        self.planner.seen.clear()
        # The calls this forward replayed before the drop count as seen once, so the next forward captures every call
        # again, as after a drop at a forward's start.
        self.planner.seen.update(self.replayed)
        self._count_recapture()
        if is_global_main_process():
            warn_once(
                logger, _warned, reason, "Inkling-2-Mini's first-pass graphs are dropped and recaptured: %s.", reason
            )

    def disable(self, reason: str) -> None:
        """Every graph and pool retired, each released once nothing it handed out lives, and no later forward captures
        or replays: ``reason`` is what each forward reports. The recompute's graphs call it too when the memory check
        after a capture fails."""
        self.disabled = reason
        self.planner.broken = True
        # A pool whose graphs' outputs this forward handed on (layer outputs its checkpoints keep until the backward)
        # waits for a later forward's start; one none of whose tensors lives goes now.
        self._retire_pools()
        self.release_retired()
        if is_global_main_process():
            warn_once(logger, _warned, reason, "Inkling-2-Mini's first pass stops replaying graphs: %s.", reason)

    def retire(self, pool: tuple, graphs: list) -> None:
        """``pool``, whose ``graphs`` (of either tier) no state replays again: held with them until
        :meth:`release_retired` finds no live tensor in it. A release of the allocator's cache frees a private pool no
        graph holds: one released while a tensor captured into it lives is freed again once that tensor dies, which,
        as we read PyTorch 2.11's allocator, breaks its count of the pool's mappings under ``expandable_segments``."""
        self.retired.append((tuple(pool), list(graphs)))
        self._release_period, self._release_countdown = 1, 0

    def release_retired(self) -> int:
        """Every retired pool no live tensor sits in, released: its graphs dropped, then one release of the allocator's
        cache. A pool a tensor still sits in keeps its graphs and waits; one the release left reserved (a graph of it
        held elsewhere, its pool in use) is released at a later call. A live tensor is an allocated block: a block
        whose free waits on another stream's event is freed by the release itself, before it frees the pool. Reading
        the pools costs a garbage collection and the allocator's snapshot, so only while one is retired. Returns how
        many the release freed."""
        if not self.retired:
            return 0
        # A tensor only a reference cycle holds (a failed capture's frames) reads as gone.
        gc.collect()
        held = self.backend.pools()
        ready = [graphs for pool, graphs in self.retired if not held.get(pool, (0, 0))[1]]
        if not ready:
            return 0
        for graphs in ready:
            graphs.clear()
        self.backend.release()
        held = self.backend.pools()
        waiting = [(pool, graphs) for pool, graphs in self.retired if held.get(pool, (0, 0))[0]]
        gone = len(self.retired) - len(waiting)
        self.retired = waiting
        self.released += gone
        return gone

    def is_first_layer_checkpointed(self) -> bool:
        """Whether the first decoder layer checkpoints, so each forward opens at it (``every_n_layers`` may skip it)."""
        first = self._layers[0]()
        return first is not None and bool(first.gradient_checkpointing)

    def counts(self) -> dict:
        """The latest finished forwards' counts and the state's own."""
        return {
            "forwards": list(self.finished),
            "graphs": len(self.planner.graphs),
            "pools": len(self.pools),
            "refused": dict(Counter(self.planner.refused.values())),
            "recaptures": self.recaptures,
            "surveys": self.surveys,
            "frozen": self.planner.frozen,
            "disabled": self.disabled,
            "retired": len(self.retired),
            "released": self.released,
            "deferred": self.deferred,
        }


def _state_of_call(layer: nn.Module, kwargs: dict) -> FirstPassGraphs | None:
    """The state a call runs graphs under, or None: only a training forward's first pass, which runs inside a recompute
    scope with grad off under a grad-enabled caller. The recompute returns before reading the thread's forward."""
    scope = active_recompute_scope()
    if scope is None or scope.is_recompute or not scope.grad_enabled or torch.is_grad_enabled():
        return None
    if layer.__dict__.get(_STATE_ATTR) is not None:
        return layer.__dict__[_STATE_ATTR]
    current = getattr(_forward, "current", None)
    if current is None or not current.eligible or current.positions is None:
        return None
    if kwargs.get(POSITION_IDS) is not current.positions():
        return None
    state = current.state()
    return state if state is not None and state.is_first_layer_checkpointed() else None


def build_first_pass_graph_forward(upstream):
    """A Mini decoder layer's forward: in a training forward's first pass, through the graphs its model's state keeps;
    on every other call, the recompute included, ``upstream``."""

    @functools.wraps(upstream)
    def forward(self, *args, **kwargs):
        state = _state_of_call(self, kwargs)
        if state is not None and self.__dict__.get(_STATE_ATTR) is state:
            state = state.begin_forward(self, args, kwargs)
        if state is None:
            return upstream(self, *args, **kwargs)
        return state.run(self, upstream, args, kwargs)

    return forward


def find_mini_parts(model: nn.Module) -> tuple[list[nn.Module], nn.Module] | None:
    """A Mini model's decoder layers in order and its head, or None when ``model`` holds no Mini head or its first layer
    loops (a forward would then call it more than once)."""
    head = next((module for module in model.modules() if isinstance(module, _HEAD_CLASSES)), None)
    text = next(
        (module for module in model.modules() if isinstance(module, inkling2_loop_modeling.Inkling2LoopTextModel)),
        None,
    )
    if head is None or text is None:
        return None
    layers = list(text.layers)
    if not layers or not all(isinstance(layer, _DECODER_CLASSES) for layer in layers):
        return None
    if text.config.loop_layer_index_start <= 0 or layers[0].attention_input is not None:
        return None
    return layers, head


def apply_first_pass_graphs(
    model: nn.Module,
    *,
    backend,
    verified_device: Callable[[torch.Tensor], bool] = _default_verified_device,
) -> FirstPassGraphs | None:
    """``model``'s state, set on its first decoder layer if it has none: the state, or None for a model that is not
    Inkling-2-Mini's with its head. Idempotent."""
    parts = find_mini_parts(model)
    if parts is None:
        return None
    layers, head = parts
    state = layers[0].__dict__.get(_STATE_ATTR)
    if state is None:
        state = FirstPassGraphs(layers, head, backend=backend, verified_device=verified_device)
        layers[0].__dict__[_STATE_ATTR] = state
    return state


def find_first_pass_graphs(model: nn.Module) -> FirstPassGraphs | None:
    """``model``'s state, or None when it has none."""
    parts = find_mini_parts(model)
    return parts[0][0].__dict__.get(_STATE_ATTR) if parts is not None else None


def find_process_refusal() -> str | None:
    """Why this process runs no CUDA graph of Mini's, whatever either tier's knob says (no CUDA, a GPU other than Hopper,
    more than one process), or None."""
    if not torch.cuda.is_available():
        return "no CUDA device"
    if not is_hopper_process():
        return "a GPU other than Hopper (SM90), on which it is not verified"
    if get_global_world_size() > 1:
        return "more than one process"
    return None


def _inactive_reason() -> str | None:
    if not uses_first_pass_graphs():
        return f"{_FLAG}=0"
    return find_process_refusal()


def memory_savers_off(head: nn.Module) -> list[str]:
    """The knobs of the kernels that free the memory the graphs' pools take, of those this run has off: the head's
    softcap kernel (one fp32 copy of the logits fewer) and the attention residuals' shared message norm (which runs on
    their kernels). Together they free more per token than the graphs' pools take."""
    off = []
    if not is_head_softcap_on_kernel(head):
        off.append("HALO_INKLING2_LOGIT_SOFTCAP_KERNELS")
    if not uses_attention_residual_kernels():
        off.append("HALO_ATTENTION_RESIDUAL_KERNELS")
    elif not uses_shared_message_norm():
        off.append("HALO_ATTENTION_RESIDUAL_SHARED_MESSAGE_NORM")
    return off


def _log_run_summaries() -> None:
    """At the process's exit: each registered tally's summary on rank 0, the pass in progress counted in. Never raises
    and logs no traceback: a run's exit code is its verdict."""
    try:
        entries = list(_run_summaries.values())
    except Exception:  # noqa: BLE001 - nothing at exit may change the process's exit code
        return
    for entry in entries:
        try:
            tally, tier, unit, log, main = entry
            if not main:
                continue
            counts = tally.resolve_with_open_pass()
            log.info(
                "Inkling-2-Mini's %s over this run: %ss %d, whole replays %d, captured %d, eager %d, refused %d, first "
                "whole replay at %s %s.",
                tier,
                unit,
                counts.passes,
                counts.whole,
                counts.captured,
                counts.eager,
                counts.refused,
                unit,
                "none" if counts.first_whole is None else counts.first_whole,
            )
        except Exception as error:  # noqa: BLE001 - nothing at exit may change the process's exit code
            with contextlib.suppress(Exception):
                logger.warning("Inkling-2-Mini's graphs logged no run summary: %s: %s.", type(error).__name__, error)


def register_run_summary(tally: PassTally, tier: str, unit: str, log: logging.Logger) -> None:
    """``tally``'s summary line, logged on rank 0 when the process exits (``atexit``), as ``log``: the ``tier``'s
    ``unit`` passes over the run, by kind. Once per tally; the tally alone is kept, so the line counts the pass in
    progress whether or not its state still stands. Whether this process is rank 0 is read now, while the process group
    stands."""
    if id(tally) not in _run_summaries:
        _run_summaries[id(tally)] = (tally, tier, unit, log, is_global_main_process())
    atexit.unregister(_log_run_summaries)
    atexit.register(_log_run_summaries)


def warm_first_pass_graphs(model: nn.Module) -> None:
    """For Inkling-2-Mini with its head, on a single Hopper process with the knob on: the capture stream's cuBLAS
    workspaces made, the state set on the first decoder layer and its run summary registered for the exit, and a line
    on rank 0 saying so or why not. Captures nothing: each call structure captures at its second sight. Any other model
    does nothing. Rank-local."""
    if find_mini_parts(model) is None:
        return
    reason = _inactive_reason()
    if reason is not None:
        if is_global_main_process():
            logger.info("Inkling-2-Mini's first pass runs eager: %s.", reason)
        return
    register_run_summary(
        apply_first_pass_graphs(model, backend=CudaGraphBackend()).tally, "first-pass graphs", "forward", logger
    )
    if is_global_main_process():
        logger.info(
            "Inkling-2-Mini's first pass replays CUDA graphs where a training forward qualifies (single process, bf16, "
            "LoRA without dropout, unpacked rows); every other forward runs eager."
        )
        off = memory_savers_off(find_mini_parts(model)[1])
        if off and uses_first_pass_graphs():
            logger.warning(
                "Inkling-2-Mini's first pass replays CUDA graphs with %s off: those kernels pay for the graphs' pools, "
                "so a step's peak may now pass the peak without the graphs. Turn them back on, or set %s=0.",
                " and ".join(off),
                _FLAG,
            )
