#!/usr/bin/env python
"""The garbage-collector freeze around training: one collect and freeze at the end of a ``train()``'s first optimizer
step and nothing more, given back at its end or when it raises; nothing where the knob is off, the collector is
disabled or someone else froze; its place in the scripts' roster; and, in child processes, full collections that walk
only what training allocated after the freeze, a forked loader worker, and each process freezing its own heap."""

import dataclasses
import gc
import json
import os
import subprocess
import sys
import textwrap
import weakref
from types import SimpleNamespace
from unittest import mock

import pytest
import torch
from transformers import TrainerState

import halo.entrypoints.script as script_entry
from halo.callbacks import garbage_collection
from halo.callbacks.garbage_collection import GarbageCollectionFreezeCallback
from halo.configs.script_arguments import CommonScriptArguments
from halo.distributed.parallelism_config import ParallelismConfig
from halo.entrypoints.script import ScriptContext, configure_balancing_and_build_callbacks, run_trainer
from tests.common.repo import REPO_ROOT

KNOB = "HALO_GC_FREEZE"
# CPython 3.12 parks its immortal objects in the frozen set at every full collection: what this process held frozen
# when the callback's module was imported, before any test froze or unfroze.
IMMORTAL = garbage_collection._FROZEN_AT_IMPORT


@pytest.fixture
def counted(monkeypatch):
    """The collector's collect and freeze calls, counted; whatever a test leaves frozen is given back."""
    calls = {"collect": 0, "freeze": 0}
    collect, freeze = gc.collect, gc.freeze

    def counting_collect(*args):
        calls["collect"] += 1
        return collect(*args)

    def counting_freeze():
        calls["freeze"] += 1
        freeze()

    # CPython 3.12 starts with its own tuples frozen; given back, nothing in the test process is.
    gc.unfreeze()
    monkeypatch.setattr(gc, "collect", counting_collect)
    monkeypatch.setattr(gc, "freeze", counting_freeze)
    monkeypatch.delenv(KNOB, raising=False)
    try:
        yield calls
    finally:
        gc.unfreeze()
        gc.enable()


def _steps(callback, count: int) -> None:
    for _ in range(count):
        callback.on_step_end(None, None, None)


def test_the_first_step_end_freezes_once_and_the_train_end_gives_it_back(counted):
    """One collect and one freeze at the first optimizer step's end, none at the next ones, nothing frozen after the
    train end; a second ``train()`` on the same callback pairs its own. Red if it freezes before the first step ends,
    again later, or keeps the freeze past the train end."""
    callback = GarbageCollectionFreezeCallback()
    for _ in range(2):
        before = dict(counted)
        callback.on_train_begin(None, None, None)
        assert gc.get_freeze_count() == 0
        _steps(callback, 1)
        frozen = gc.get_freeze_count()
        assert frozen > 0 and counted["collect"] == before["collect"] + 1 and counted["freeze"] == before["freeze"] + 1
        _steps(callback, 3)
        assert counted["collect"] == before["collect"] + 1 and counted["freeze"] == before["freeze"] + 1
        callback.on_train_end(None, None, None)
        assert gc.get_freeze_count() == 0


def test_a_freeze_a_raise_left_behind_is_given_back_when_the_next_train_begins(counted):
    """A ``train()`` raised after its freeze with no runner around it; the next ``train()`` on the callback gives that
    freeze back as it begins, then freezes and gives back its own. Red if a raised run's freeze outlives the next
    run's begin."""
    callback = GarbageCollectionFreezeCallback()
    callback.on_train_begin(None, None, None)
    _steps(callback, 1)
    assert gc.get_freeze_count() > 0
    callback.on_train_begin(None, None, None)
    assert gc.get_freeze_count() <= IMMORTAL
    _steps(callback, 1)
    assert gc.get_freeze_count() > IMMORTAL
    callback.on_train_end(None, None, None)
    assert gc.get_freeze_count() == 0


class _Cycle:
    """An object in a reference cycle of its own, which refcounting never frees."""

    def __init__(self):
        self.self = self


def test_a_freeze_a_raise_left_behind_goes_with_its_cycles_before_the_next_train(counted):
    """A ``train()`` raised after its freeze, then its objects died in a cycle (as ``auto_find_batch_size``'s retry
    collects with the freeze still in place): the next ``train()``'s begin gives the freeze back and collects, so the
    cycle is gone before its first step. Red if the retry starts with the failed run's cycles still held."""
    callback = GarbageCollectionFreezeCallback()
    held = [_Cycle()]
    dead = weakref.ref(held[0])
    callback.on_train_begin(None, None, None)
    _steps(callback, 1)
    held.clear()
    gc.collect()
    assert dead() is not None, "premise: the frozen cycle outlives a collection while frozen"
    callback.on_train_begin(None, None, None)
    assert dead() is None and gc.get_freeze_count() <= IMMORTAL
    callback.on_train_end(None, None, None)


def test_frozen_objects_freed_during_training_do_not_keep_the_freeze(counted):
    """Frozen objects refcounting frees during training shrink the frozen count below the count right after the
    freeze: the train end still gives the freeze back. Red if any change of the count, not only growth, keeps it."""
    callback = GarbageCollectionFreezeCallback()
    callback.on_train_begin(None, None, None)
    doomed = [[index] for index in range(10_000)]
    _steps(callback, 1)
    frozen = gc.get_freeze_count()
    doomed.clear()
    assert gc.get_freeze_count() < frozen, "premise: the freed objects left the frozen set"
    callback.on_train_end(None, None, None)
    assert gc.get_freeze_count() == 0


@pytest.mark.parametrize("setting", ["knob off", "collector disabled", "someone froze first"])
def test_where_the_freeze_would_not_be_its_own_it_does_nothing(counted, monkeypatch, setting):
    """The knob off, the collector disabled, or objects already frozen at the first step's end: no collect, no freeze,
    and the train end gives back nothing (a freeze made before stays). Red if it collects or freezes there, or its
    unfreeze undoes the earlier freeze."""
    if setting == "knob off":
        monkeypatch.setenv(KNOB, "0")
    elif setting == "collector disabled":
        gc.disable()
    else:
        gc.freeze()
    earlier = gc.get_freeze_count()
    calls = dict(counted)
    callback = GarbageCollectionFreezeCallback()
    callback.on_train_begin(None, None, None)
    _steps(callback, 3)
    callback.on_train_end(None, None, None)
    assert counted == calls and gc.get_freeze_count() == earlier


def test_a_freeze_added_during_training_is_left_in_place(counted, caplog):
    """Someone freezes more objects after the callback did: the train end leaves every frozen object frozen and warns,
    since one ``gc.unfreeze()`` would give back both. Red if it unfreezes theirs."""
    callback = GarbageCollectionFreezeCallback()
    callback.on_train_begin(None, None, None)
    _steps(callback, 1)
    frozen = gc.get_freeze_count()
    kept = [[index] for index in range(1_000)]
    gc.freeze()
    caplog.set_level("WARNING", logger=garbage_collection.__name__)
    callback.on_train_end(None, None, None)
    assert gc.get_freeze_count() >= frozen + len(kept) and "leaves every frozen object frozen" in caplog.text


class _RaisingTrainer:
    """A trainer whose ``train()`` drives its callbacks through two optimizer steps, then raises."""

    def __init__(self):
        self.callback_handler = SimpleNamespace(callbacks=[GarbageCollectionFreezeCallback()])
        self.state = TrainerState(max_steps=4)
        self.model = torch.nn.Module()
        self.frozen_while_training = 0

    def train(self, resume_from_checkpoint=None):
        (callback,) = self.callback_handler.callbacks
        callback.on_train_begin(None, self.state, None)
        _steps(callback, 2)
        self.frozen_while_training = gc.get_freeze_count()
        raise RuntimeError("out of memory")

    def cleanup_ep(self):
        raise AssertionError("cleanup after a raise")


def test_a_raise_out_of_training_gives_the_freeze_back(counted):
    """``trainer.train()`` raises after the freeze, so ``on_train_end`` never runs: the script runner gives the freeze
    back before the error leaves it. Red if a process that goes on after a failed run keeps the run's objects
    frozen."""
    trainer = _RaisingTrainer()
    context = SimpleNamespace(
        parallelism_config=SimpleNamespace(
            has_ep_group=False,
            is_cp_mode=False,
            is_tp_mode=False,
            is_expert_tp_mode=False,
            is_pp_mode=False,
            data_parallel_size=1,
        ),
        mode_suffix="ddp",
        resume_checkpoint=None,
    )
    with pytest.raises(RuntimeError, match="out of memory"):
        run_trainer(trainer, context, method_name="SFT")
    assert trainer.frozen_while_training > 0 and gc.get_freeze_count() == 0


_DEFAULTS = CommonScriptArguments()


@pytest.mark.parametrize(
    ("args", "roster"),
    [
        (_DEFAULTS, ["run", "freeze"]),
        (dataclasses.replace(_DEFAULTS, gradient_checkpointing_plan="auto"), ["run", "freeze", "plan"]),
    ],
    ids=["default arguments (plan off)", "plan auto"],
)
def test_the_scripts_roster_builder_carries_it(args, roster):
    """``configure_balancing_and_build_callbacks``, which every training script builds its roster with, carries one
    freeze callback after the run's callbacks and before the checkpointing plan, with the default arguments (the plan
    off) as with the plan on. Red if the default roster lacks it."""
    context = ScriptContext(
        parallelism_config=ParallelismConfig(),
        local_rank=0,
        resume_checkpoint=None,
        model_source="model",
        trainer_cls=SimpleNamespace(POLICY_GRADIENT_LOSS=False, SYNCS_TO_EXTERNAL_GENERATOR=False),
    )
    with (
        mock.patch.object(script_entry, "configure_moe_balancing", return_value="none"),
        mock.patch.object(script_entry, "build_run_callbacks", side_effect=lambda *_args, **_kwargs: ["run"]),
        mock.patch.object(script_entry, "build_gradient_checkpointing_plan_callback", return_value="plan"),
    ):
        callbacks = configure_balancing_and_build_callbacks(args, "config", "model", context)
    named = ["freeze" if isinstance(callback, GarbageCollectionFreezeCallback) else callback for callback in callbacks]
    assert named == roster


# A process like a training run's: the imports and a startup heap, then twelve optimizer steps, each holding objects
# the collector tracks (lists) long enough for it to promote them to its oldest generation, and dropping them at the
# step's end. Prints, per full collection, the step it ran in, how many objects it walked (those outside the frozen
# set) and its seconds, and the frozen count before training, during it and after it.
_TRAINING_PROCESS = textwrap.dedent(
    """
    import gc, json, sys, time
    from halo.callbacks.garbage_collection import GarbageCollectionFreezeCallback

    heap = [[index] for index in range(200_000)]
    full, step, before = [], {"index": 0}, gc.get_freeze_count()

    def watch(phase, info):
        if info["generation"] == 2 and phase == "start":
            full.append([step["index"], len(gc.get_objects()), time.perf_counter()])
        elif info["generation"] == 2:
            full[-1][2] = time.perf_counter() - full[-1][2]

    gc.collect()
    callback = GarbageCollectionFreezeCallback()
    callback.on_train_begin(None, None, None)
    gc.callbacks.append(watch)
    alive_at_first_step_end = None
    for index in range(1, 13):
        step["index"] = index
        held = [[[index] for _ in range(1_000)] for _ in range(50)]
        del held
        if index == 1:
            alive_at_first_step_end = len(gc.get_objects()) + gc.get_freeze_count()
        callback.on_step_end(None, None, None)
        if index == 1:
            frozen = gc.get_freeze_count()
    callback.on_train_end(None, None, None)
    gc.callbacks.remove(watch)
    print(json.dumps({"full": full, "alive": alive_at_first_step_end, "before": before, "frozen": frozen,
                      "after": gc.get_freeze_count()}))
    """
)

# A loader worker forked after the freeze inherits the frozen set and serves its rows; the parent gives its own back.
_FORKED_LOADER = textwrap.dedent(
    """
    import gc, json
    import torch
    from halo.callbacks.garbage_collection import GarbageCollectionFreezeCallback

    class Rows(torch.utils.data.Dataset):
        def __len__(self):
            return 8

        def __getitem__(self, index):
            return index, gc.get_freeze_count()

    callback = GarbageCollectionFreezeCallback()
    callback.on_train_begin(None, None, None)
    callback.on_step_end(None, None, None)
    frozen = gc.get_freeze_count()
    loader = torch.utils.data.DataLoader(Rows(), batch_size=4, num_workers=1, multiprocessing_context="fork")
    rows, seen = [], set()
    for indices, counts in loader:
        rows += indices.tolist()
        seen |= set(counts.tolist())
    callback.on_train_end(None, None, None)
    print(json.dumps({"frozen": frozen, "rows": rows, "seen": sorted(seen), "after": gc.get_freeze_count()}))
    """
)


def _start(program: str, *, knob: str) -> subprocess.Popen:
    env = {"PATH": os.environ["PATH"], "PYTHONPATH": str(REPO_ROOT), KNOB: knob}
    return subprocess.Popen([sys.executable, "-c", program], env=env, cwd=REPO_ROOT, stdout=subprocess.PIPE, text=True)


def _result(process: subprocess.Popen) -> dict:
    out, _ = process.communicate(timeout=600)
    assert process.returncode == 0, out
    return json.loads(out.strip().splitlines()[-1])


def test_after_the_freeze_full_collections_walk_only_what_training_allocated_since():
    """Three training processes at once, two with the freeze and one without: without it, a full collection in the
    later steps walks every object alive at the first step's end; with it, every one walks under a quarter of them,
    each process froze its own heap and gave it back, and the parent froze nothing. Counted in objects walked, not
    seconds. Red if the freeze misses the startup heap or a process's freeze reaches another."""
    processes = [_start(_TRAINING_PROCESS, knob=knob) for knob in ("1", "1", "0")]
    *frozen_runs, open_run = (_result(process) for process in processes)
    later = [walked for index, walked, _ in open_run["full"] if index >= 2]
    assert later and max(later) >= open_run["alive"], open_run["full"]
    assert open_run["frozen"] == open_run["after"] == open_run["before"]
    for run in frozen_runs:
        walks = [walked for index, walked, _ in run["full"] if index >= 2]
        assert run["frozen"] >= 0.9 * run["alive"] and run["after"] == 0, run
        assert walks and max(walks) < run["alive"] / 4, run["full"]
    assert gc.get_freeze_count() == 0


def test_a_loader_worker_forked_after_the_freeze_serves_its_rows():
    """A fork worker started after the freeze inherits the frozen set (its rows report about the parent's count) and
    serves every row; the parent's train end gives its own freeze back. Red if the freeze breaks a forked loader."""
    result = _result(_start(_FORKED_LOADER, knob="1"))
    assert result["frozen"] > 0 and sorted(result["rows"]) == list(range(8))
    # A frozen object the worker's own references release leaves the worker's frozen set.
    assert min(result["seen"]) > 0.9 * result["frozen"] and result["after"] == 0


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
