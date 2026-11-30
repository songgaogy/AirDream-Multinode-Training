# SPDX-License-Identifier: MIT
# Maintained by AirDream group, Institute for AI Industry Research (AIR), Tsinghua University.
"""A stop update agreed between node supervisors over TCP and read by trainers from shared memory.

Trainers call :meth:`StopState.claim` before an update's first collective; the
training loop never runs a stop collective. On a stop request the designated
supervisor prepares every node (freezing claims), takes the highest admitted
update plus one as the exclusive boundary and commits it everywhere.
"""

from __future__ import annotations

import fcntl
import hmac
import json
import mmap
import os
import socket
import socketserver
import threading
import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from struct import Struct
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from typing_extensions import Self

__all__ = ["StopServer", "StopState", "agree_stop"]

_STOP = Struct("=qqq")  # highest admitted update, exclusive stop update, prepare flag
Address = tuple[str, int]


class StopState:
    """Share one node's stop decision through a small mmap on job-local storage."""

    def __init__(self, path: str | Path, *, create: bool = False) -> None:
        self._lock = threading.Lock()
        flags = os.O_RDWR | (os.O_CREAT | os.O_EXCL if create else 0)
        self._fd = os.open(path, flags, 0o600)
        try:
            if create:
                os.ftruncate(self._fd, _STOP.size)
            self._memory = mmap.mmap(self._fd, _STOP.size)
            if create:
                _STOP.pack_into(self._memory, 0, -1, -1, 0)
        except BaseException:
            os.close(self._fd)
            raise

    @contextmanager
    def _locked(self) -> Iterator[None]:
        with self._lock:
            fcntl.flock(self._fd, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(self._fd, fcntl.LOCK_UN)

    def claim(self, update: int, *, timeout: float = 30) -> bool:
        """Admit ``update`` or return False once the exclusive boundary is reached.

        Call before starting an update's first collective, including lookahead
        host-count reductions. While supervisors prepare, no trainer can advance.
        """
        deadline = time.monotonic() + timeout
        while True:
            with self._locked():
                highest, boundary, preparing = _STOP.unpack_from(self._memory)
                if not preparing:
                    if boundary >= 0 and update >= boundary:
                        return False
                    if update > highest:
                        _STOP.pack_into(self._memory, 0, update, boundary, 0)
                    return True
            if time.monotonic() >= deadline:
                raise TimeoutError("supervisors did not publish the stop update")
            time.sleep(0.005)

    @property
    def stop_update(self) -> int | None:
        """The agreed exclusive stop update, or None while training continues."""
        with self._locked():
            _, boundary, _ = _STOP.unpack_from(self._memory)
        return boundary if boundary >= 0 else None

    def _prepare(self) -> tuple[int, int]:
        with self._locked():
            highest, boundary, preparing = _STOP.unpack_from(self._memory)
            if preparing:
                raise RuntimeError("stop agreement is already in progress")
            if boundary < 0:
                _STOP.pack_into(self._memory, 0, highest, boundary, 1)
            return highest, boundary

    def _commit(self, target: int) -> None:
        with self._locked():
            highest, boundary, preparing = _STOP.unpack_from(self._memory)
            if not preparing or boundary >= 0 or target <= highest:
                raise ValueError("invalid supervisor stop boundary")
            _STOP.pack_into(self._memory, 0, highest, target, 0)

    def _abort(self) -> None:
        with self._locked():
            highest, boundary, _ = _STOP.unpack_from(self._memory)
            _STOP.pack_into(self._memory, 0, highest, boundary, 0)

    def close(self) -> None:
        self._memory.close()
        os.close(self._fd)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


class _StopServer(socketserver.TCPServer):
    allow_reuse_address = True
    state: StopState
    token: str


class _StopRequest(socketserver.StreamRequestHandler):
    server: _StopServer

    def handle(self) -> None:
        self.connection.settimeout(10)
        try:
            request = json.loads(self.rfile.readline(1024))
            if not hmac.compare_digest(self.server.token, request["token"]):
                raise ValueError("invalid stop token")
            state = self.server.state
            action = request["action"]
            if action == "prepare":
                result: object = state._prepare()
            elif action == "commit":
                state._commit(int(request["update"]))
                result = None
            elif action == "abort":
                state._abort()
                result = None
            else:
                raise ValueError("unknown supervisor stop action")
            response: dict[str, object] = {"result": result}
        except (KeyError, TypeError, ValueError, RuntimeError, OSError):
            response = {"error": "invalid supervisor stop request"}
        self.wfile.write(json.dumps(response).encode() + b"\n")


class StopServer:
    """Serve one node's :class:`StopState` on the supervisor's own (bond1) IPv4 endpoint."""

    def __init__(self, address: Address, state: StopState, token: str) -> None:
        if not token:
            raise ValueError("stop server requires a launch-private token")
        self._server = _StopServer(address, _StopRequest)
        self._server.state = state
        self._server.token = token
        self.address: Address = self._server.server_address[:2]
        self._thread = threading.Thread(target=self._server.serve_forever, name="stop-supervisor", daemon=True)
        self._thread.start()

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


def _exchange(address: Address, token: str, action: str, update: int | None = None) -> object:
    message = {"token": token, "action": action, "update": update}
    with socket.create_connection(tuple(address), timeout=10) as connection, \
            connection.makefile("rb") as source:
        connection.sendall(json.dumps(message).encode() + b"\n")
        response = json.loads(source.readline(1024))
    if "error" in response:
        raise RuntimeError(response["error"])
    return response["result"]


def agree_stop(addresses: Sequence[Address], token: str) -> int:
    """Have the designated supervisor publish one exclusive stop update on every node."""
    endpoints = tuple(tuple(address) for address in addresses)
    if not endpoints or len(set(endpoints)) != len(endpoints):
        raise ValueError("provide one stop server endpoint per node")
    prepared: list[Address] = []
    progress: list[int] = []
    boundaries: list[int] = []
    try:
        for address in endpoints:
            highest, boundary = _exchange(address, token, "prepare")  # type: ignore[misc]
            if boundary < 0:
                prepared.append(address)
            progress.append(highest)
            boundaries.append(boundary)
        if len(set(boundaries)) != 1:
            raise RuntimeError("supervisors report inconsistent stop updates")
    except BaseException:
        for address in prepared:
            _exchange(address, token, "abort")
        raise
    if boundaries[0] >= 0:
        return boundaries[0]
    target = max(progress) + 1
    for address in prepared:
        _exchange(address, token, "commit", target)
    return target
