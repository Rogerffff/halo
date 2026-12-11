"""A stand-in for ``inkling2_first_pass_graphs``' CUDA graph backend, for CPU tests of its bookkeeping: a capture runs
the body once, a replay runs it again and writes the results into the captured outputs without moving their version
counters, as a graph's kernels do, after the work a test registered in ``RECORDED_KERNELS`` during the capture. It
keeps the caching allocator's pool rule, fails chosen captures, and refuses a release that empties a pool whose graphs
are all gone while a tensor a capture allocated in it is still referenced."""

import weakref
from collections import Counter

import torch
from torch.overrides import TorchFunctionMode
from torch.utils._pytree import tree_leaves

# Work a capture records besides its body's outputs, rerun at each replay: a test's stand-in for a kernel a graph would
# replay into the same buffer (a block mask rebuilt in place). Appended to while a capture runs.
RECORDED_KERNELS: list[list] = []
# The attribute of a captured closure's first output that holds the closure for its replays.
_BODY_ATTR = "_stand_in_body"


class LiveBlocksReleased(AssertionError):
    """A release emptied a pool whose graphs are all gone while a tensor a capture allocated in it was still
    referenced: the caching allocator returns that pool's free blocks now and the rest at a later release, which its
    expandable segments' count of a private pool's mappings does not survive."""


def _leaves(value) -> list[torch.Tensor]:
    if isinstance(value, torch.Tensor):
        return [value]
    if isinstance(value, (list, tuple)):
        return [leaf for item in value for leaf in _leaves(item)]
    return []


def _storage(value) -> torch.UntypedStorage | None:
    """``value``'s storage; None for a non-tensor or a tensor without one (a functorch wrapper inside ``vmap``)."""
    if not isinstance(value, torch.Tensor):
        return None
    try:
        return value.untyped_storage()
    except (NotImplementedError, RuntimeError):
        return None


class _PoolAllocations(TorchFunctionMode):
    """Notes, weakly, each storage a torch function under it returns that none of its inputs had: what a capture
    allocates in its pool. A function runs whole, so a higher-order operator's outputs are noted and its temporaries
    are not; nothing is noted while dynamo traces (flex attention compiles its CPU path), which runs on stand-ins.
    ``read`` holds every storage a function under it took, so a body's output that is one of them (a view of a buffer
    made outside the capture, such as the recompute's statics) is not taken for one the capture allocated. The cost: a
    storage a compiled region returns inside the body (unseen here) and a later function of the body takes is taken for
    such a buffer too, and goes unnoted; no body under test returns one."""

    def __init__(self, storages: dict):
        super().__init__()
        self.storages = storages
        self.read: set = set()

    def __torch_function__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        if not torch.compiler.is_compiling():
            inputs = {id(storage) for leaf in tree_leaves((args, kwargs)) if (storage := _storage(leaf)) is not None}
            self.read |= inputs
            for leaf in tree_leaves(out):
                self.note(leaf, inputs)
        return out

    def note(self, value, inputs=frozenset()) -> None:
        storage = _storage(value)
        if storage is None or id(storage) in inputs:
            return
        held = self.storages.get(id(storage))
        if held is None or held() is None:
            self.storages[id(storage)] = weakref.ref(storage)


class GraphStandIn:
    """A captured body and its outputs, held so the stand-in keeps no tensor alive, as a CUDA graph keeps none: the
    outputs weakly, and the body while its caller keeps what the body belongs to, a bound method's instance or else
    the first output (whose attribute holds it)."""

    def __init__(self):
        self._body = None
        self._outputs: list = []
        self.kernels: list = []

    def keep(self, body, outputs) -> None:
        leaves = _leaves(outputs)
        self._outputs = [weakref.ref(leaf) for leaf in leaves]
        if hasattr(body, "__self__"):
            self._body = weakref.WeakMethod(body)
        elif leaves:
            setattr(leaves[0], _BODY_ATTR, body)
            anchor = self._outputs[0]
            self._body = lambda: getattr(anchor(), _BODY_ATTR, None)
        else:
            self._body = lambda: body

    @property
    def body(self):
        body = self._body() if self._body is not None else None
        if body is None:
            raise AssertionError("a replay of a graph whose caller let go of what it replays")
        return body

    def targets(self) -> list:
        """Each output, or None where its caller dropped it."""
        return [ref() for ref in self._outputs]


class FakeGraphBackend:
    """Captures counted from 0: ``oom_captures`` fail out of memory and ``failing_captures`` with a capture error, each
    after the body ran; ``invalidated_captures`` end with the error ``capture_end`` raises for a capture CUDA
    invalidated. A capture into a pool whose every graph is gone is refused as the backend reports a ``capture_begin``
    the allocator refuses (no graph, the error as ``end_error``), counted in ``refused_begins``. ``watched`` holds
    weak references whose liveness each release records in ``live_at_release``. ``allocated`` holds, by pool, weak
    references to the storages its captures allocated, failed ones included (no count a liveness guard reads moves);
    ``dropped_pool_releases`` counts, by pool, the releases that found its graphs all gone, until the one that finds
    none of its storages alive and returns it whole. A release that finds one alive raises
    :class:`LiveBlocksReleased` (``strict`` off notes the case in ``live_blocks_released`` instead). :meth:`pools`
    reads the pools as the allocator's snapshot does."""

    def __init__(self, *, oom_captures=(), failing_captures=(), invalidated_captures=(), strict=True):
        self.oom_captures = set(oom_captures)
        self.failing_captures = set(failing_captures)
        self.invalidated_captures = set(invalidated_captures)
        self.made = 0
        self.refused_begins = 0
        self.captures = 0
        self.replays = 0
        self.releases = 0
        self.uses: dict = {}
        self.watched: list = []
        self.live_at_release: list[int] = []
        self.strict = strict
        self.allocated: dict = {}
        self.dropped_pool_releases: Counter = Counter()
        self.live_blocks_released: list[dict] = []

    def new_pool(self):
        self.made += 1
        return ("pool", self.made)

    def _graph(self, pool) -> GraphStandIn:
        graph = GraphStandIn()
        self.uses[pool] = self.uses.get(pool, 0) + 1
        weakref.finalize(graph, self._drop_use, pool)
        return graph

    def _drop_use(self, pool) -> None:
        self.uses[pool] -= 1

    def capture(self, body, pool):
        if self.uses.get(pool) == 0:
            # As the real backend reports a capture_begin the allocator refuses: no graph, the error as end_error.
            self.refused_begins += 1
            return (
                None,
                None,
                None,
                RuntimeError('it->second->use_count > 0 INTERNAL ASSERT FAILED at "CUDACachingAllocator.cpp"'),
            )
        index = self.captures
        self.captures += 1
        graph = self._graph(pool)
        outputs = error = None
        RECORDED_KERNELS.append([])
        allocations = _PoolAllocations(self.allocated.setdefault(pool, {}))
        try:
            with allocations:
                outputs = body()
            # What the capture hands out, a compiled region's outputs among them.
            for leaf in _leaves(outputs):
                allocations.note(leaf, allocations.read)
            # Raised here, as a capture's own allocation fails: this frame keeps the body's outputs in the traceback's
            # locals, as the real backend's does.
            if index in self.oom_captures:
                self.watched.append(weakref.ref(outputs))
                raise torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 240.00 MiB")
            if index in self.failing_captures:
                raise RuntimeError("operation not permitted when stream is capturing")
        except Exception as exc:  # noqa: BLE001 - mirrors the real backend
            error = exc
        finally:
            graph.kernels = RECORDED_KERNELS.pop()
        if error is not None:
            return graph, None, error, None
        if index in self.invalidated_captures:
            return (
                graph,
                None,
                None,
                RuntimeError("CUDA error: operation failed due to a previous error during capture"),
            )
        graph.keep(body, outputs)
        return graph, outputs, None, None

    def replay(self, graph: GraphStandIn) -> None:
        with torch.no_grad():
            for kernel in graph.kernels:
                kernel()
            fresh = graph.body()
        # An output its caller dropped (the recompute's forward output, read inside the graph) is written by no one.
        for target, value in zip(graph.targets(), _leaves(fresh), strict=True):
            if target is not None:
                target.data.copy_(value)
        self.replays += 1

    def pools(self) -> dict:
        """Every pool not returned whole, as the allocator's snapshot reads it: reserved, and how many storages its
        captures allocated are alive (a storage only a reference cycle holds counts, as its block stays allocated)."""
        return {pool: (1, sum(ref() is not None for ref in held.values())) for pool, held in self.allocated.items()}

    def returned(self) -> set:
        """The pools captured into that a release returned whole."""
        return set(self.uses) - set(self.allocated)

    def release(self) -> None:
        self.releases += 1
        self.live_at_release.append(sum(ref() is not None for ref in self.watched))
        live = {}
        for pool in [pool for pool in self.allocated if self.uses.get(pool) == 0]:
            self.dropped_pool_releases[pool] += 1
            held = sum(ref() is not None for ref in self.allocated[pool].values())
            if held:
                live[pool] = held
            else:
                # None of its storages is alive: this release returns the pool whole.
                del self.allocated[pool]
        if live:
            self.live_blocks_released.append(live)
            if self.strict:
                raise LiveBlocksReleased(
                    f"a release emptied pools whose graphs are all gone while they held live storages: {live}"
                )

    def random_position(self) -> bytes:
        """The CPU generator's state, the CPU's stand-in for the CUDA generator's offset: any draw changes it."""
        return bytes(torch.get_rng_state().numpy())
