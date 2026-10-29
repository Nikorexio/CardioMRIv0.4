"""Interruptible, resumable training: checkpoints that cost (almost) nothing.

Requirements this module is built to
------------------------------------
1. **Stop at any moment** -- Ctrl+C, closing the terminal job, or dropping a
   ``STOP`` file next to the run -- without losing more than a bounded amount of
   work and without leaving a half-written file behind.
2. **Resume by re-running the same command.**  No flags to remember; whatever
   is finished is skipped, whatever was in progress continues from its last
   snapshot.
3. **Do not slow training down.**  The step loop never touches the disk:

   * a snapshot is taken only at an epoch boundary, and only when a wall-clock
     interval has elapsed (default 120 s), so the cost does not scale with the
     number of epochs;
   * taking it means copying ~25 MB of weights and optimiser moments to host
     memory (milliseconds); writing it to disk happens on a background thread;
   * every file is written to a temporary name and renamed into place
     (``os.replace`` is atomic on the same volume), so a crash mid-write leaves
     the previous snapshot intact.

Why epoch boundaries and not "right now"
----------------------------------------
Ctrl+C is not allowed to kill the process mid-step.  A SIGINT handler only sets
a flag; the loop sees it at the end of the current epoch, saves, and exits
cleanly.  An epoch here is 1-4 s, so "graceful" stops are practically immediate.
A second Ctrl+C restores the default handler, as users expect.

What a resumed run is, exactly
------------------------------
The snapshot carries model, optimiser, LR scheduler, gradient scaler, the
batch-order and augmentation generators (host) and the noise generator
(device).  With ``strict_determinism: true`` a resumed run is bit-identical to
an uninterrupted one.  In performance mode (cuDNN autotuning, TF32) it is the
same computation up to the non-associativity those modes already introduce
between two *uninterrupted* runs.
"""
from __future__ import annotations

import json
import os
import signal
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import torch


class StopRequested(Exception):
    """Raised at an epoch boundary after a snapshot, when a stop was requested."""


# --------------------------------------------------------------------------- #
# atomic, asynchronous writes
# --------------------------------------------------------------------------- #

def _to_host(value: Any) -> Any:
    """Detach and copy every tensor in a nested structure to host memory."""
    if isinstance(value, torch.Tensor):
        return value.detach().to("cpu", copy=True)
    if isinstance(value, dict):
        return {k: _to_host(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_to_host(v) for v in value)
    return value


def atomic_save(obj: Any, path: str | Path) -> None:
    """``torch.save`` to a temporary name, then an atomic rename into place."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    torch.save(obj, temporary)
    os.replace(temporary, path)


def atomic_write_json(obj: Any, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str),
                         encoding="utf-8")
    os.replace(temporary, path)


class AsyncWriter:
    """One background writer; at most one write in flight.

    A new write waits for the previous one, so snapshots can never be written
    out of order and memory never holds more than two snapshots.
    """

    def __init__(self) -> None:
        self._thread: threading.Thread | None = None
        self._error: BaseException | None = None

    def submit(self, obj: Any, path: str | Path) -> None:
        self.flush()

        def work() -> None:
            try:
                atomic_save(obj, path)
            except BaseException as error:  # surfaced on the next flush
                self._error = error

        self._thread = threading.Thread(target=work, name="checkpoint-writer", daemon=False)
        self._thread.start()

    def flush(self) -> None:
        if self._thread is not None:
            self._thread.join()
            self._thread = None
        if self._error is not None:
            error, self._error = self._error, None
            raise RuntimeError(f"checkpoint write failed: {error}") from error


# --------------------------------------------------------------------------- #
# stop requests
# --------------------------------------------------------------------------- #

class StopController:
    """Turns Ctrl+C and a ``STOP`` file into a flag the loop polls at epoch ends."""

    def __init__(self, stop_file: str | Path | None = None) -> None:
        self.stop_file = Path(stop_file) if stop_file else None
        self._flag = threading.Event()
        self._installed: list[tuple[int, Any]] = []

    def install(self) -> "StopController":
        for name in ("SIGINT", "SIGBREAK", "SIGTERM"):
            number = getattr(signal, name, None)
            if number is None:
                continue
            try:
                previous = signal.signal(number, self._handle)
                self._installed.append((number, previous))
            except (ValueError, OSError):  # not in the main thread / unsupported
                pass
        return self

    def uninstall(self) -> None:
        for number, previous in self._installed:
            try:
                signal.signal(number, previous)
            except (ValueError, OSError):
                pass
        self._installed.clear()

    def _handle(self, number, frame) -> None:  # noqa: ARG002 - signal signature
        if self._flag.is_set():
            # second request: give the user their default behaviour back
            self.uninstall()
            raise KeyboardInterrupt
        self._flag.set()
        print("\n[stop requested] finishing the current epoch, saving, then exiting "
              "(press Ctrl+C again to abort immediately)", flush=True)

    def requested(self) -> bool:
        if self._flag.is_set():
            return True
        if self.stop_file is not None and self.stop_file.exists():
            self._flag.set()
            return True
        return False


# --------------------------------------------------------------------------- #
# per-stage checkpoints
# --------------------------------------------------------------------------- #

@dataclass
class StageCheckpointer:
    """Snapshots of one training stage (one network) of one fold."""

    directory: Path
    stage: str
    stop: StopController
    writer: AsyncWriter
    interval_seconds: float = 120.0
    _last_save: float = field(default_factory=time.monotonic)

    @property
    def progress_path(self) -> Path:
        return self.directory / f"{self.stage}.progress.pt"

    @property
    def final_path(self) -> Path:
        return self.directory / f"{self.stage}.final.pt"

    def completed(self) -> dict | None:
        """Final state of a finished stage, or ``None``."""
        if self.final_path.exists():
            return torch.load(self.final_path, map_location="cpu", weights_only=False)
        return None

    def load(self) -> dict | None:
        """Mid-stage snapshot, or ``None`` if the stage has not started."""
        if self.progress_path.exists():
            return torch.load(self.progress_path, map_location="cpu", weights_only=False)
        return None

    def epoch_end(self, epoch: int, total: int, snapshot: Callable[[], dict]) -> None:
        """Called by the loop after every epoch; cheap unless it is time to save."""
        stop = self.stop.requested()
        due = (time.monotonic() - self._last_save) >= self.interval_seconds
        if epoch >= total:
            # last epoch: the final state is written synchronously by `finish`
            return
        if due or stop:
            self.writer.submit(_to_host(snapshot()), self.progress_path)
            self._last_save = time.monotonic()
        if stop:
            self.writer.flush()
            raise StopRequested(f"stopped after epoch {epoch}/{total} of stage '{self.stage}'")

    def finish(self, state: dict) -> None:
        """Write the final state and drop the in-progress snapshot."""
        self.writer.flush()
        atomic_save(_to_host(state), self.final_path)
        if self.progress_path.exists():
            self.progress_path.unlink()


def generator_states(batch: torch.Generator, augment: torch.Generator,
                     noise: torch.Generator) -> dict:
    return {"batch": batch.get_state(), "augment": augment.get_state(),
            "noise": noise.get_state()}


def restore_generators(states: dict, batch: torch.Generator, augment: torch.Generator,
                       noise: torch.Generator) -> None:
    batch.set_state(states["batch"])
    augment.set_state(states["augment"])
    noise.set_state(states["noise"].to(torch.uint8) if states["noise"].dtype != torch.uint8
                    else states["noise"])
