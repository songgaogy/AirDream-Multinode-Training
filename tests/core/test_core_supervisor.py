# SPDX-License-Identifier: MIT
# Maintained by AirDream group, Institute for AI Industry Research (AIR), Tsinghua University.
"""Process-level SIGUSR1 forwarding and fail-fast teardown on the current CPU grant."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from fixtures.harness import child_env


def _wait_path(path: Path, process: subprocess.Popen) -> None:
    deadline = time.monotonic() + 10
    while not path.is_file():
        assert process.poll() is None
        assert time.monotonic() < deadline, path
        time.sleep(0.01)


def _reap(process: subprocess.Popen) -> None:
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(5)


def test_sigusr1_sets_stop_flag_and_forwards_to_child(tmp_path):
    child = """
import os
import signal
import sys
import time
from pathlib import Path

Path(sys.argv[3]).touch()
time.sleep(0.2)
stopped = False
def on_stop(*_):
    global stopped
    stopped = True
signal.signal(signal.SIGUSR1, on_stop)
Path(sys.argv[1]).write_text(",".join(map(str, os.sched_getaffinity(0))))
while not stopped:
    time.sleep(0.01)
Path(sys.argv[2]).touch()
"""
    supervisor = """
import os
import sys
import threading
from pathlib import Path
from airdream_train.core.supervisor import ChildCommand, supervise

stop = threading.Event()
cpu = min(os.sched_getaffinity(0))
child = ChildCommand("reader", (sys.executable, "-c", *sys.argv[1:5]), (cpu,), Path(sys.argv[2]))
status = supervise([child], stop_flag=stop)
if stop.is_set():
    Path(sys.argv[5]).touch()
raise SystemExit(status)
"""
    ready, drained, spawned, flag = (
        tmp_path / name for name in ("ready", "drained", "spawned", "flag")
    )
    process = subprocess.Popen(
        [sys.executable, "-c", supervisor, child, str(ready), str(drained), str(spawned), str(flag)],
        env=child_env(),
    )
    try:
        _wait_path(spawned, process)
        process.send_signal(signal.SIGUSR1)
        assert process.wait(10) == 0
        assert ready.read_text() == str(min(os.sched_getaffinity(0)))
        assert drained.exists() and flag.exists()
    finally:
        _reap(process)


def test_one_child_failure_terminates_other_child_and_grandchild(tmp_path):
    sibling = """
import signal
import subprocess
import sys
import time
from pathlib import Path

signal.signal(signal.SIGTERM, signal.SIG_IGN)
child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
Path(sys.argv[1]).write_text(f"{child.pid}\\n")
Path(sys.argv[2]).touch()
time.sleep(30)
"""
    fail = """
import sys
import time
from pathlib import Path
deadline = time.monotonic() + 8
while not Path(sys.argv[1]).exists() and time.monotonic() < deadline:
    time.sleep(0.01)
raise SystemExit(17)
"""
    supervisor = """
import os
import sys
from airdream_train.core.supervisor import ChildCommand, supervise

cpu = (min(os.sched_getaffinity(0)),)
sibling = ChildCommand("sibling", (sys.executable, "-c", *sys.argv[1:4]), cpu)
fail = ChildCommand("failing", (sys.executable, "-c", *sys.argv[4:6]), cpu)
raise SystemExit(supervise([sibling, fail], grace_seconds=0.15))
"""
    pid_file = tmp_path / "grandchild"
    ready = tmp_path / "ready"
    process = subprocess.Popen(
        [
            sys.executable,
            "-c",
            supervisor,
            sibling,
            str(pid_file),
            str(ready),
            fail,
            str(ready),
        ],
        env=child_env(),
    )
    try:
        assert process.wait(10) == 17
        grandchild = int(pid_file.read_text().strip())
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline:
            try:
                state = Path(f"/proc/{grandchild}/stat").read_text().rsplit(")", 1)[1].split()[0]
            except FileNotFoundError:
                break
            if state in {"Z", "X"}:
                break
            time.sleep(0.01)
        else:
            raise AssertionError(f"grandchild {grandchild} is still running")
    finally:
        _reap(process)
