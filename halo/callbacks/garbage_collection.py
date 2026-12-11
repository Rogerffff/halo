"""Python's cyclic garbage collector during training: what a run holds once its first optimizer step has ended (the
libraries, the model, the optimizer, the compiled kernels) is collected once and frozen out of every later
collection, so a full collection later in training walks only what training allocated since. Training's end,
or a raise out of it, gives the objects back."""

import gc
import logging
import time

from transformers import TrainerCallback

from halo.env import env_flag
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

_FLAG = "HALO_GC_FREEZE"
# What was frozen before any training: CPython 3.12 parks its immortal objects there at every full collection (a few
# hundred tuples from startup; none on 3.11 or 3.13). More at a first step's end means the caller or a library froze
# objects since.
_FROZEN_AT_IMPORT = gc.get_freeze_count()


class GarbageCollectionFreezeCallback(TrainerCallback):
    """Per process, no collective. At the end of a ``train()``'s first optimizer step, ``gc.collect()`` then
    ``gc.freeze()``; at its end, or from :meth:`unfreeze` where training raised past it, ``gc.unfreeze()``. Each
    ``train()`` freezes once and gives back what it froze.

    It leaves the collector alone for a ``train()`` where ``HALO_GC_FREEZE`` is off (read at that first step's end),
    the collector is disabled, or more objects are frozen then than when this module was imported (frozen since by
    the caller or a library). ``gc.unfreeze()`` gives back the whole frozen set, so the unfreeze also returns whatever
    was frozen before the import, the caller's own freeze included. It gives back nothing where the frozen count right
    after its freeze has since grown (another ``gc.freeze()``, net of frozen objects freed).

    A frozen object refcounting releases is freed as before; one that later dies in a reference cycle waits for the
    unfreeze."""

    def __init__(self):
        self._first_step_pending = False
        # The frozen object count right after this callback's freeze; None while it holds none.
        self._frozen: int | None = None

    def on_train_begin(self, args, state, control, **kwargs):
        # A train() that raised without its caller giving the freeze back (auto_find_batch_size's retry, after its
        # own collection ran with the freeze in place): what it froze and left in cycles goes before this one starts.
        if self.unfreeze() and gc.isenabled():
            gc.collect()
        self._first_step_pending = True

    def on_step_end(self, args, state, control, **kwargs):
        if not self._first_step_pending:
            return
        self._first_step_pending = False
        if not env_flag(_FLAG, True) or not gc.isenabled():
            return
        if gc.get_freeze_count() > _FROZEN_AT_IMPORT:
            if is_global_main_process():
                logger.info(
                    "GarbageCollectionFreezeCallback leaves the garbage collector alone for this run: objects were "
                    "frozen after its module was imported, and a gc.unfreeze() at training's end would give them back."
                )
            return
        started = time.perf_counter()
        collected = gc.collect()
        gc.freeze()
        self._frozen = gc.get_freeze_count()
        if is_global_main_process():
            logger.info(
                f"GarbageCollectionFreezeCallback froze {self._frozen} objects out of the garbage collector after the "
                f"first optimizer step ({collected} collected, {time.perf_counter() - started:.2f} s); {_FLAG}=0 "
                "turns this off."
            )

    def on_train_end(self, args, state, control, **kwargs):
        self.unfreeze()

    def unfreeze(self) -> bool:
        """Give back this callback's freeze where it holds one and the frozen count has not grown past the count
        right after it; whether it gave one back. Idempotent."""
        frozen, self._frozen = self._frozen, None
        if frozen is None:
            return False
        if gc.get_freeze_count() > frozen:
            if is_global_main_process():
                logger.warning(
                    "Something froze more objects out of the garbage collector during training; "
                    "GarbageCollectionFreezeCallback leaves every frozen object frozen, as one gc.unfreeze() would "
                    "give back both freezes."
                )
            return False
        gc.unfreeze()
        return True
