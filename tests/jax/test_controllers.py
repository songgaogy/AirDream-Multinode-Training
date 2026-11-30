# SPDX-License-Identifier: MIT
# Maintained by AirDream group, Institute for AI Industry Research (AIR), Tsinghua University.
"""Two CPU controllers on loopback: hybrid mesh, executable agreement, replica-0 writer, resume."""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("jax")

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parents[1] / "src"


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def _controllers(work: Path, mode: str) -> list[dict]:
    environment = {key: value for key, value in os.environ.items() if not key.startswith(("JAX_", "XLA_"))}
    environment.update({"JAX_PLATFORMS": "cpu", "XLA_FLAGS": "--xla_force_host_platform_device_count=4",
                        "PYTHONPATH": os.pathsep.join([str(SOURCE), str(HERE)])})
    port = str(_free_port())
    children = [subprocess.Popen([sys.executable, str(HERE / "controller_child.py"), str(rank), port, str(work), mode],
                                 env=environment, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                for rank in range(2)]
    results = []
    try:
        for child in children:
            out, err = child.communicate(timeout=600)
            assert child.returncode == 0, err[-4000:]
            results.append(json.loads(out.strip().splitlines()[-1]))
    finally:
        for child in children:
            if child.poll() is None:
                child.kill()
    return results


def test_two_controllers_train_checkpoint_and_resume(tmp_path: Path) -> None:
    first, second = _controllers(tmp_path, "train")
    for rank, result in enumerate((first, second)):
        topology = result["topology"]
        assert topology["process_count"] == 2 and topology["process_index"] == rank
        assert topology["mesh_processes"] == [[0] * 4, [1] * 4]
        assert result["agreement"]["hosts_agreed"] == 2 and result["agreement"]["cache_mirror"]["entries"] >= 4
        assert result["restored"]["update"] == 1 and result["index"]["slot"] == rank
        assert result["resumed"] == result["continued"]
    # Replicas stay bitwise identical across controllers, and the HSDP replica 0 lives on node 0.
    assert first["continued"] == second["continued"]
    for name in ("update", "loss", "valid_targets", "committed", "optimizer_step", "rows"):
        assert first["metrics"][name] == second["metrics"][name], name
    assert first["metrics"]["optimizer_step"] == 3 and first["metrics"]["committed"]
    assert all(leaf["shards"] for leaf in first["index"]["leaves"])
    assert not any(leaf["shards"] for leaf in second["index"]["leaves"])
    assert sorted(path.name for path in (tmp_path / "generation").iterdir()) == ["slot-0", "slot-1"]


def test_executable_mismatch_fails_before_the_first_collective(tmp_path: Path) -> None:
    results = _controllers(tmp_path, "mismatch")
    assert all("identity mismatch" in result.get("rejected", "") for result in results)
