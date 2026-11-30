# SPDX-License-Identifier: MIT
# Maintained by AirDream group, Institute for AI Industry Research (AIR), Tsinghua University.
"""Bounded node-local JSON-lines telemetry for data-path diagnostics."""

from __future__ import annotations

import json
import threading
import time
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING

from .. import generator_tag
from .staging import scratch_path

if TYPE_CHECKING:
    from typing_extensions import Self

__all__ = ["JsonlTelemetry"]


class JsonlTelemetry:
    """Append small JSON events to a new scratch file, dropping events beyond ``max_bytes``.

    ``emit`` matches the event-sink signature used by the stager, the rate
    controller and the checkpoint publisher.
    """

    def __init__(self, path: str | Path, *, max_bytes: int = 4 * 1024 * 1024) -> None:
        if max_bytes < 1:
            raise ValueError("max_bytes must be positive")
        self._stream = scratch_path(path).open("xb")
        self._max_bytes = max_bytes
        self._bytes = 0
        self._dropped = 0
        self._counts: Counter[str] = Counter()
        self._lock = threading.Lock()

    def emit(self, event: str, **fields: object) -> None:
        """Record one event with a monotonic timestamp."""
        row = json.dumps(
            {"monotonic_s": time.monotonic(), "event": event, **fields},
            separators=(",", ":"), allow_nan=False, default=str,
        ).encode() + b"\n"
        with self._lock:
            self._counts[event] += 1
            if self._bytes + len(row) > self._max_bytes:
                self._dropped += 1
                return
            self._stream.write(row)
            self._stream.flush()
            self._bytes += len(row)

    def summary(self) -> dict[str, object]:
        """Return event counts, bytes written and dropped events, with the generator tag."""
        with self._lock:
            return {
                "generator": generator_tag(),
                "event_counts": dict(self._counts),
                "bytes": self._bytes,
                "dropped_events": self._dropped,
            }

    def close(self) -> None:
        with self._lock:
            self._stream.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()
