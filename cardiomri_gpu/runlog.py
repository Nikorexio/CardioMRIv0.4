"""Non-blocking run logging.

The training thread never waits on the disk.  Records are put on an in-memory
queue (``logging.handlers.QueueHandler``) and a listener thread writes them out.
Two sinks:

* ``run.log``       -- human-readable, one line per epoch / event;
* ``events.jsonl``  -- the same events as JSON objects, for scripts and plots.

The loop emits one record per *epoch*, never per step, and the values in it are
already host-side floats (the loss is read back once per epoch anyway), so
logging adds no device synchronisation.
"""
from __future__ import annotations

import json
import logging
import logging.handlers
import queue
import time
from pathlib import Path
from typing import Any


class _JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {"time": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(record.created)),
                   "level": record.levelname, "message": record.getMessage()}
        extra = getattr(record, "event", None)
        if isinstance(extra, dict):
            payload.update(extra)
        return json.dumps(payload, ensure_ascii=False, default=str)


class RunLogger:
    """Queue-backed logger with a human and a JSON sink."""

    def __init__(self, directory: str | Path, name: str = "cardiomri", echo: bool = True) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        self._queue: queue.Queue = queue.Queue(-1)
        text = logging.FileHandler(directory / "run.log", encoding="utf-8")
        text.setFormatter(logging.Formatter("%(asctime)s %(message)s", "%Y-%m-%d %H:%M:%S"))
        structured = logging.FileHandler(directory / "events.jsonl", encoding="utf-8")
        structured.setFormatter(_JsonFormatter())
        handlers: list[logging.Handler] = [text, structured]
        if echo:
            console = logging.StreamHandler()
            console.setFormatter(logging.Formatter("%(message)s"))
            handlers.append(console)
        self._listener = logging.handlers.QueueListener(self._queue, *handlers,
                                                        respect_handler_level=False)
        self._listener.start()
        self._logger = logging.getLogger(f"{name}.{id(self)}")
        self._logger.setLevel(logging.INFO)
        self._logger.propagate = False
        self._logger.addHandler(logging.handlers.QueueHandler(self._queue))

    def event(self, message: str, **fields: Any) -> None:
        """Enqueue one record; returns immediately."""
        self._logger.info(message, extra={"event": fields})

    def close(self) -> None:
        self._listener.stop()
