"""A stand-in for ``inkling2_first_pass_graphs``' CUDA graph backend, for CPU tests of its bookkeeping: a capture runs
the body once, a replay runs it again and writes the results into the captured outputs without moving their version
counters, as a graph's kernels do, after the work a test registered in ``RECORDED_KERNELS`` during the capture. It
keeps the caching allocator's pool rule and fails chosen captures."""

import weakref

import torch

# Work a capture records besides its body's outputs, rerun at each replay: a test's stand-in for a kernel a graph would
# replay into the same buffer (a block mask rebuilt in place). Appended to while a capture runs.
RECORDED_KERNELS: list[list] = []


def _leaves(value) -> list[torch.Tensor]:
    if isinstance(value, torch.Tensor):
        return [value]
    if isinstance(value, (list, tuple)):
        return [leaf for item in value for leaf in _leaves(item)]
    return []


class GraphStandIn:
    def __init__(self):
        self.body = None
        self.outputs = None
        self.kernels: list = []


class FakeGraphBackend:
    """Captures counted from 0: ``oom_captures`` fail out of memory and ``failing_captures`` with a capture error, each
    after the body ran; ``invalidated_captures`` end with the error ``capture_end`` raises for a capture CUDA
    invalidated. A capture into a pool whose every graph is gone raises as ``capture_begin`` does. ``watched`` holds
    weak references whose liveness each release records in ``live_at_release``."""

    def __init__(self, *, oom_captures=(), failing_captures=(), invalidated_captures=()):
        self.oom_captures = set(oom_captures)
        self.failing_captures = set(failing_captures)
        self.invalidated_captures = set(invalidated_captures)
        self.pools = 0
        self.captures = 0
        self.replays = 0
        self.releases = 0
        self.uses: dict = {}
        self.watched: list = []
        self.live_at_release: list[int] = []

    def new_pool(self):
        self.pools += 1
        return ("pool", self.pools)

    def _graph(self, pool) -> GraphStandIn:
        graph = GraphStandIn()
        self.uses[pool] = self.uses.get(pool, 0) + 1
        weakref.finalize(graph, self._drop_use, pool)
        return graph

    def _drop_use(self, pool) -> None:
        self.uses[pool] -= 1

    def capture(self, body, pool):
        if self.uses.get(pool) == 0:
            raise RuntimeError('it->second->use_count > 0 INTERNAL ASSERT FAILED at "CUDACachingAllocator.cpp"')
        index = self.captures
        self.captures += 1
        graph = self._graph(pool)
        outputs = error = None
        RECORDED_KERNELS.append([])
        try:
            outputs = body()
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
        graph.body, graph.outputs = body, outputs
        return graph, outputs, None, None

    def replay(self, graph: GraphStandIn) -> None:
        with torch.no_grad():
            for kernel in graph.kernels:
                kernel()
            fresh = graph.body()
        for target, value in zip(_leaves(graph.outputs), _leaves(fresh), strict=True):
            target.data.copy_(value)
        self.replays += 1

    def release(self) -> None:
        self.releases += 1
        self.live_at_release.append(sum(ref() is not None for ref in self.watched))

    def random_position(self) -> bytes:
        """The CPU generator's state, the CPU's stand-in for the CUDA generator's offset: any draw changes it."""
        return bytes(torch.get_rng_state().numpy())
