# SPDX-License-Identifier: MIT
# Maintained by AirDream group, Institute for AI Industry Research (AIR), Tsinghua University.
"""Control messages between the node supervisor and its workers, and small control files.

Each worker holds one end of a ``socketpair`` (passed with ``pass_fds``) and exchanges JSON
lines with the supervisor: ``ready``, ``first_update``, ``save``/``saved`` (checkpoint
boundaries), ``metrics`` and ``completed`` from the worker; ``committed`` from the supervisor.
Control files on Ceph (attempt receipts) are written atomically and stay small.
"""

from __future__ import annotations

import json
import os
import socket
import threading
import time
from collections import deque
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .. import generator_tag

__all__ = ["ControlChannel", "read_json", "wait_json", "write_json"]

MAX_MESSAGE_BYTES = 4 * 1024 * 1024


class ControlChannel:
    """JSON lines over a connected stream socket; ``send`` is thread-safe."""

    def __init__(self, sock: socket.socket) -> None:
        self.sock = sock
        self._send_lock = threading.Lock()
        self._buffer = b""
        self._pending: deque[dict] = deque()
        self.closed = False

    @classmethod
    def from_fd(cls, fd: int) -> ControlChannel:
        """Adopt an inherited socket descriptor."""
        return cls(socket.socket(fileno=fd))

    def fileno(self) -> int:
        return self.sock.fileno()

    def send(self, event: str, **fields: Any) -> None:
        """Send one message."""
        payload = json.dumps({"event": event, **fields}, separators=(",", ":"), allow_nan=False, default=str)
        data = payload.encode() + b"\n"
        if len(data) > MAX_MESSAGE_BYTES:
            raise ValueError("control message exceeds its bound")
        with self._send_lock:
            self.sock.sendall(data)

    def _split(self) -> None:
        while b"\n" in self._buffer:
            line, self._buffer = self._buffer.split(b"\n", 1)
            if line:
                self._pending.append(json.loads(line))

    def read_available(self) -> list[dict]:
        """Read what is ready without blocking (call when the socket is readable); [] at EOF."""
        try:
            chunk = self.sock.recv(1 << 20, socket.MSG_DONTWAIT)
        except BlockingIOError:
            chunk = None
        if chunk == b"":
            self.closed = True
        elif chunk:
            self._buffer += chunk
            if len(self._buffer) > MAX_MESSAGE_BYTES:
                raise ValueError("control message exceeds its bound")
            self._split()
        messages = list(self._pending)
        self._pending.clear()
        return messages

    def receive(self, timeout: float | None = None) -> dict:
        """Block for the next message; raise ``EOFError`` if the peer closed."""
        while not self._pending:
            self.sock.settimeout(timeout)
            try:
                chunk = self.sock.recv(1 << 20)
            finally:
                self.sock.settimeout(None)
            if not chunk:
                self.closed = True
                raise EOFError("the control peer closed the channel")
            self._buffer += chunk
            self._split()
        return self._pending.popleft()

    def wait_for(self, predicate: Callable[[dict], bool], timeout: float | None = None,
                 keep: deque | None = None) -> dict:
        """Receive until ``predicate(message)``; other messages go to ``keep`` (or are dropped)."""
        deadline = None if timeout is None else time.monotonic() + timeout
        while True:
            remaining = None if deadline is None else max(0.0, deadline - time.monotonic())
            message = self.receive(remaining)
            if predicate(message):
                return message
            if keep is not None:
                keep.append(message)

    def close(self) -> None:
        self.closed = True
        self.sock.close()


def write_json(path: str | Path, value: Any, *, generator: bool = True) -> None:
    """Write a small JSON document atomically (temporary sibling, fsync, rename)."""
    path = Path(path)
    document = {"generator": generator_tag(), **value} if generator and isinstance(value, dict) else value
    temporary = path.with_name(f".{path.name}.{os.getpid()}.partial")
    with temporary.open("x") as stream:
        json.dump(document, stream, sort_keys=True, allow_nan=False, default=str)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def read_json(path: str | Path, *, max_bytes: int = 1 << 20) -> Any:
    """Read a bounded JSON control file."""
    with Path(path).open("rb") as stream:
        data = stream.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise ValueError(f"control file exceeds {max_bytes} bytes: {path}")
    return json.loads(data)


def wait_json(path: str | Path, timeout: float, *, poll_s: float = 0.25,
              check: Callable[[], None] | None = None) -> Any:
    """Wait for a control file (polling at ``poll_s``) and return its document."""
    path = Path(path)
    deadline = time.monotonic() + timeout
    while not path.is_file():
        if check is not None:
            check()
        if time.monotonic() >= deadline:
            raise TimeoutError(f"timed out waiting for {path.name}")
        time.sleep(poll_s)
    return read_json(path)
