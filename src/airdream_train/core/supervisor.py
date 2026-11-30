# SPDX-License-Identifier: MIT
# Maintained by AirDream group, Institute for AI Industry Research (AIR), Tsinghua University.
"""Linux CPU affinity within the Slurm grant and fail-fast supervision of child process groups."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

__all__ = ["ChildCommand", "cpu_grant", "pin_cpus", "supervise"]


def cpu_grant(cpus: Sequence[int]) -> tuple[int, ...]:
    """Validate an affinity list against the caller's current CPU grant and return it."""
    selected = tuple(cpus)
    if not selected or len(set(selected)) != len(selected):
        raise ValueError("CPU affinity must contain distinct CPUs")
    if not set(selected).issubset(os.sched_getaffinity(0)):
        raise ValueError("CPU affinity includes a CPU outside the current grant")
    return selected


def pin_cpus(cpus: Sequence[int]) -> None:
    """Pin the calling thread (and threads it creates later) to CPUs within the grant."""
    os.sched_setaffinity(0, cpu_grant(cpus))


@dataclass(frozen=True)
class ChildCommand:
    """A command started in its own session and pinned before ``exec``.

    ``usr1_ready_path`` opts into SIGUSR1 forwarding: the child writes this
    marker after installing its own handler.
    """

    name: str
    argv: tuple[str, ...]
    cpus: tuple[int, ...]
    usr1_ready_path: Path | None = None
    env: tuple[tuple[str, str], ...] | None = None
    pass_fds: tuple[int, ...] = ()

    def launch(self) -> subprocess.Popen:
        """Start the child through a pinning trampoline in a new session."""
        if not self.argv:
            raise ValueError("child command is empty")
        affinity = ",".join(map(str, cpu_grant(self.cpus)))
        return subprocess.Popen(
            [sys.executable, "-m", __name__, "--pinned-child", affinity, *self.argv],
            start_new_session=True, env=None if self.env is None else dict(self.env),
            pass_fds=self.pass_fds,
        )


def _signal_group(process: subprocess.Popen, signum: int) -> bool:
    try:
        os.killpg(process.pid, signum)
    except ProcessLookupError:
        return False
    return True


def _stop_groups(processes: Sequence[subprocess.Popen], grace_seconds: float) -> None:
    active = [process for process in processes if _signal_group(process, signal.SIGTERM)]
    deadline = time.monotonic() + grace_seconds
    while active and time.monotonic() < deadline:
        time.sleep(0.01)
        for process in active:
            process.poll()
        active = [process for process in active if _signal_group(process, 0)]
    for process in active:
        _signal_group(process, signal.SIGKILL)
    for process in processes:
        process.wait()


def supervise(
    commands: Sequence[ChildCommand],
    *,
    stop_flag: threading.Event | None = None,
    emit: Callable[..., None] | None = None,
    poll_seconds: float = 0.02,
    grace_seconds: float = 2.0,
) -> int:
    """Run child groups from the main thread with SIGUSR1 drain and SIGTERM shutdown.

    Commands may start their own workers, which stay in that command's process
    group. The first direct child that exits nonzero tears down every group and
    its status is returned. SIGTERM returns ``128 + SIGTERM`` after teardown.
    SIGUSR1 sets ``stop_flag`` and is forwarded to children that opted in.
    """
    if not commands or poll_seconds <= 0 or grace_seconds < 0:
        raise ValueError("require children, a positive poll interval and nonnegative grace")
    stop_flag = stop_flag if stop_flag is not None else threading.Event()
    terminate = False

    def request_stop(signum: int, _frame: object) -> None:
        nonlocal terminate
        if signum == signal.SIGTERM:
            terminate = True
        stop_flag.set()

    old_usr1 = signal.signal(signal.SIGUSR1, request_stop)
    old_term = signal.signal(signal.SIGTERM, request_stop)
    processes: list[tuple[ChildCommand, subprocess.Popen]] = []
    stop_reported = False
    forwarded: set[int] = set()
    try:
        for command in commands:
            processes.append((command, command.launch()))
        while True:
            if terminate:
                return 128 + signal.SIGTERM
            successful = 0
            for command, process in processes:
                status = process.poll()
                if status is None:
                    continue
                if status != 0:
                    if emit:
                        emit("child_failed", child=command.name, status=status)
                    return status if status > 0 else 128 - status
                successful += 1
            if successful == len(processes):
                return 0
            if stop_flag.is_set():
                if emit and not stop_reported:
                    emit("stop_requested", signal="SIGUSR1")
                stop_reported = True
                for command, process in processes:
                    path = command.usr1_ready_path
                    if (path is not None and process.pid not in forwarded
                            and process.poll() is None and path.is_file()):
                        process.send_signal(signal.SIGUSR1)
                        forwarded.add(process.pid)
            time.sleep(poll_seconds)
    finally:
        try:
            _stop_groups([process for _, process in processes], grace_seconds)
        finally:
            signal.signal(signal.SIGUSR1, old_usr1)
            signal.signal(signal.SIGTERM, old_term)


def _main(argv: Sequence[str]) -> None:
    if len(argv) < 3 or argv[0] != "--pinned-child":
        raise SystemExit("expected --pinned-child CPUS COMMAND [ARG ...]")
    pin_cpus(tuple(map(int, argv[1].split(","))))
    os.execvp(argv[2], list(argv[2:]))


if __name__ == "__main__":
    _main(sys.argv[1:])
