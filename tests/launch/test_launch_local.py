# SPDX-License-Identifier: MIT
# Maintained by AirDream group, Institute for AI Industry Research (AIR), Tsinghua University.
"""``airdream-train local`` end to end on both backends (CPU): production code path on one node.

Each run stages shards from a stand-in archive root, runs the node supervisor with the producer,
two CPU devices and the checkpoint publisher, and publishes a committed generation plus the node
output archive.
"""

from __future__ import annotations

import os
import signal
from pathlib import Path

import pytest
from _launch_helpers import Cli, Live, completed, inputs, make_run

from airdream_train.config import RunConfig
from airdream_train.launch.local import latest_manifest
from airdream_train.launch.status import verify_attempt

pytestmark = pytest.mark.parametrize("backend", ["torch", "jax"])


def _setup(tmp_path: Path, backend: str, shards: Path, **kwargs) -> Cli:
    pytest.importorskip(backend)
    make_run(tmp_path / "run", backend, shards, **kwargs)
    return Cli(tmp_path / "run")


def _fingerprints(root: Path, attempt: str) -> list[str]:
    return [row["fingerprint"] for row in completed(root, attempt)]


def test_local_run_checkpoints_and_publishes(tmp_path, short, shards, backend):
    cli = _setup(tmp_path, backend, shards)
    root = short
    result = cli.local(root, "--attempt-id", "a")
    assert result.returncode == 0, result.stdout + result.stderr
    attempt = root / "ceph" / "attempts" / "a"
    assert (attempt / "SUCCESS").read_text() == "job_id=a\nexit_code=0\n"
    assert "exit_code=0" in (attempt / "job-status.txt").read_text()
    status = verify_attempt(attempt)
    assert status.ok, status["problems"]
    assert status["generation"] == 12
    config = RunConfig.load(tmp_path / "run" / "run.toml")
    assert latest_manifest(root / "ceph", config.run.name).name.endswith("12.json")
    traced = inputs(root, "a")                                             # loans run ahead of the last step
    assert {(update, device) for update in range(1, 13) for device in (0, 1)} <= set(traced)
    assert cli.run("status", str(attempt)).returncode == 0


def test_resume_equals_an_uninterrupted_run_bitwise(tmp_path, short, shards, backend):
    cli = _setup(tmp_path, backend, shards)
    whole, split = short / "w", short / "s"
    assert cli.local(whole, "--attempt-id", "a").returncode == 0
    first = cli.local(split, "--attempt-id", "b1", "--updates", "6")
    assert first.returncode == 0, first.stdout + first.stderr
    second = cli.local(split, "--attempt-id", "b2", "--updates", "12", "--resume", "latest")
    assert second.returncode == 0, second.stdout + second.stderr
    assert verify_attempt(split / "ceph" / "attempts" / "b2").ok
    reference, resumed = inputs(whole, "a"), inputs(split, "b2")
    updates = {update for update, _ in resumed}
    assert min(updates) == 7 and set(range(7, 13)) <= updates
    for key, digests in resumed.items():
        assert reference[key] == digests, key                            # next sample IDs and inputs
    head = {key: value for key, value in inputs(split, "b1").items() if key[0] <= 6}
    assert len(head) == 12 and all(reference[key] == value for key, value in head.items())
    assert _fingerprints(whole, "a") == _fingerprints(split, "b2")
    assert all(_fingerprints(whole, "a"))


def test_usr1_drains_to_a_committed_generation_and_exits_zero(tmp_path, short, shards, backend):
    cli = _setup(tmp_path, backend, shards, updates=100_000, every=4)
    root = short
    live = Live(cli.popen("local", "--root", str(root), "--attempt-id", "a"))
    live.wait_line("committed generation 4")
    live.process.send_signal(signal.SIGUSR1)
    assert live.finish() == 0, live.output
    attempt = root / "ceph" / "attempts" / "a"
    status = verify_attempt(attempt)
    assert status.ok, status["problems"]
    generation = status["generation"]
    assert 4 <= generation < 100_000
    assert f"committed generation {generation}" in live.output
    assert (attempt / "SUCCESS").is_file()
    assert [row["last_update"] for row in completed(root, "a")] == [generation] * len(completed(root, "a"))


def _worker_pids(work: Path) -> list[int]:
    pids = []
    for entry in Path("/proc").iterdir():
        if entry.name.isdigit():
            try:
                command = (entry / "cmdline").read_bytes().decode(errors="replace")
            except OSError:
                continue
            if "airdream_train.launch.worker" in command and str(work) in command:
                pids.append(int(entry.name))
    return pids


def test_a_killed_worker_makes_the_supervisor_fail(tmp_path, short, shards, backend):
    cli = _setup(tmp_path, backend, shards, updates=100_000, every=1000)
    root = short
    live = Live(cli.popen("local", "--root", str(root), "--attempt-id", "a"))
    live.wait_line("first update 1 done")
    pids = _worker_pids(root / "work-a")
    assert pids, live.output
    os.kill(pids[0], signal.SIGKILL)
    assert live.finish(timeout=120) != 0
    attempt = root / "ceph" / "attempts" / "a"
    assert not (attempt / "SUCCESS").exists()
    assert "exit_code=0" not in (attempt / "job-status.txt").read_text()
    assert not verify_attempt(attempt).ok
