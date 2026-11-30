# SPDX-License-Identifier: MIT
# Maintained by AirDream group, Institute for AI Industry Research (AIR), Tsinghua University.
"""The TAR samples example end to end (make_shards -> index -> plan -> local) and the custom format skeleton."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from _launch_helpers import Cli

from airdream_train.launch.status import verify_attempt

EXAMPLES = Path(__file__).resolve().parents[2] / "examples"


def test_tarsamples_example_runs_end_to_end_through_local(tmp_path, short):
    pytest.importorskip("torch")
    run = tmp_path / "run"
    shutil.copytree(EXAMPLES / "tarsamples_torch", run)
    cli = Cli(run)
    prepared = subprocess.run([sys.executable, "make_shards.py", "--samples", "256", "--shard-bytes", "200000"],
                              cwd=run, env=cli.environment, capture_output=True, text=True, check=False)
    assert prepared.returncode == 0, prepared.stdout + prepared.stderr
    assert len(list((run / "shards").rglob("*.tar"))) >= 2
    plan = cli.run("plan")
    assert plan.returncode == 0, plan.stdout
    assert "Rule check passed" in plan.stdout and "packs" in plan.stdout
    result = cli.local(short, "--attempt-id", "t", "--updates", "6", "--checkpoint-every", "3")
    assert result.returncode == 0, result.stdout + result.stderr
    status = verify_attempt(short / "ceph" / "attempts" / "t")
    assert status.ok, status["problems"]
    assert status["generation"] == 6


def test_custom_format_skeleton_is_a_pack_format(monkeypatch):
    import tomllib

    from airdream_train.datasets import get_format

    monkeypatch.syspath_prepend(str(EXAMPLES / "custom_format"))
    snippet = tomllib.loads((EXAMPLES / "custom_format" / "run.toml").read_text())
    fmt = get_format(snippet["data"]["format"], snippet["data"]["options"])
    assert fmt.name == "my-format" and fmt.schema().names == ("x",) and fmt.schema().fields[0].shape == (16,)
