# SPDX-License-Identifier: MIT
# Maintained by AirDream group, Institute for AI Industry Research (AIR), Tsinghua University.
"""The AirDream presets end to end through ``airdream-train local`` on LeRobot fixture packs (CPU).

Packs from ``tests/fixtures/lerobot.py`` sit in a temporary directory standing in for the Ceph
archive root; the examples' own ``train.py`` trains on two CPU devices with HSDP. A first
attempt checkpoints, a second resumes from its committed manifest, and both must agree bitwise
(sample IDs, inputs and parameters) with an uninterrupted control run.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

TESTS = Path(__file__).resolve().parents[1]
if str(TESTS) not in sys.path:
    sys.path.insert(0, str(TESTS))

REPO = TESTS.parent
DATASETS = {"abc_130k_train": 2, "galaxea_open_world_train": 1, "fastumi_100k_single_arm_train": 1}


@pytest.fixture(scope="module")
def lerobot_archive(tmp_path_factory) -> tuple[Path, list]:
    pytest.importorskip("av")
    pytest.importorskip("pyarrow")
    from fixtures.lerobot import write_lerobot_pack

    from airdream_train.datasets.airdream import SOURCES

    root = tmp_path_factory.mktemp("ceph-archive")
    packs = [write_lerobot_pack(root, name, SOURCES[name], pack_number=number, episodes=2, frames=40)
             for name, count in DATASETS.items() for number in range(count)]
    return root, packs


def _toml(value: object) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return repr(value)
    if isinstance(value, str):
        return json.dumps(value)
    if isinstance(value, dict):
        return "{ " + ", ".join(f"{key} = {_toml(item)}" for key, item in value.items()) + " }"
    raise TypeError(type(value))


def _run_dir(directory: Path, backend: str, archive: tuple[Path, list]) -> Path:
    from airdream_train.config import RunConfig
    from airdream_train.core.index import PackSegments, RunIndex, Segment
    from airdream_train.launch.package import save_index

    root, packs = archive
    model = {"profile": "policy", "width": 32, "depth": 1, "heads": 4}
    if backend == "jax":
        model["compute_dtype"] = "float32"
    tables = {
        "run": {"name": f"airdream-{backend}-e2e", "backend": backend, "entry": "train.py:build_training", "seed": 7},
        "slurm": {"nodes": 1, "gpus_per_node": 2, "exclusive": False, "cpus_per_task": 16, "mem": "64G",
                  "tmp": "96G", "time": "00:15:00"},
        "data": {"format": "airdream", "archive_root": str(root), "window": 2, "lookahead": 1, "streams": 1,
                 "chunk": 2, "units": 2, "ring_depth": 4},
        "data.options": {"profile": {"height": 24, "width": 32}},
        "train": {"parallel": "hsdp", "microbatch": 4, "accumulation": 2, "updates": 4, "checkpoint_every": 2,
                  "trace": True},
        "checkpoint": {"destination": "/data/$USER/airdream-train-e2e"},
        "model": model,
    }
    directory.mkdir(parents=True)
    shutil.copyfile(REPO / "examples" / f"airdream_{backend}" / "train.py", directory / "train.py")
    text = "\n".join(f"[{table}]\n" + "".join(f"{key} = {_toml(value)}\n" for key, value in values.items())
                     for table, values in tables.items())
    (directory / "run.toml").write_text(text)
    config = RunConfig.load(directory / "run.toml")
    rows = [PackSegments(pack.record, [Segment(episode, 0, pack.frames) for episode in range(pack.episodes)])
            for pack in packs]
    save_index(config, RunIndex.build(rows, chunk=config.data.chunk))
    return directory


def _local(run: Path, *args: str) -> subprocess.CompletedProcess:
    environment = dict(os.environ)
    paths = [str(REPO / "src"), *filter(None, environment.get("PYTHONPATH", "").split(os.pathsep))]
    environment["PYTHONPATH"] = os.pathsep.join(dict.fromkeys(paths))
    for name in ("XLA_FLAGS", "JAX_PLATFORMS"):
        environment.pop(name, None)
    return subprocess.run([sys.executable, "-m", "airdream_train.launch.cli", "local", *args], cwd=run,
                          env=environment, capture_output=True, text=True, timeout=600, check=False)


def _output(root: Path, attempt: str) -> Path:
    return root / f"work-{attempt}" / "output"


def _traces(root: Path, attempt: str) -> dict[tuple[int, int], tuple[str, str]]:
    rows = {}
    for path in sorted(_output(root, attempt).glob("inputs-rank-*.jsonl")):
        for line in path.read_text().splitlines():
            row = json.loads(line)
            rows[row["update"], row["device"]] = (row["sample_ids_sha256"], row["inputs_sha256"])
    return rows


def _fingerprints(root: Path, attempt: str) -> list[str]:
    return [row["fingerprint"] for row in json.loads((_output(root, attempt) / "run.json").read_text())["completed"]]


@pytest.fixture
def short():
    """Short local roots: multiprocessing's AF_UNIX socket paths below the work tree are bounded."""
    root = Path(tempfile.mkdtemp(prefix="ad-"))
    yield root
    shutil.rmtree(root, ignore_errors=True)


@pytest.mark.parametrize("backend", ["torch", "jax"])
def test_airdream_preset_resumes_bitwise_from_a_committed_manifest(tmp_path, short, lerobot_archive, backend):
    pytest.importorskip(backend)
    from airdream_train.launch.status import verify_attempt

    run = _run_dir(tmp_path / "run", backend, lerobot_archive)
    split, whole = short / "s", short / "w"
    first = _local(run, "--root", str(split), "--attempt-id", "a1")
    assert first.returncode == 0, first.stdout + first.stderr
    assert verify_attempt(split / "ceph" / "attempts" / "a1").ok
    second = _local(run, "--root", str(split), "--attempt-id", "a2", "--resume", "latest", "--updates", "6")
    assert second.returncode == 0, second.stdout + second.stderr
    control = _local(run, "--root", str(whole), "--attempt-id", "c", "--updates", "6")
    assert control.returncode == 0, control.stdout + control.stderr

    resumed = verify_attempt(split / "ceph" / "attempts" / "a2")
    assert resumed.ok, resumed["problems"]
    assert resumed["generation"] == 6 and resumed["runs"][0]["first_update"] == 5
    packs = json.loads((_output(split, "a2") / "producer.json").read_text())["snapshot"]["staging"]
    assert packs["bytes_transferred"] > 0                       # staged from the stand-in archive root
    reference, after = _traces(whole, "c"), _traces(split, "a2")
    assert {update for update, _ in after} >= {5, 6} and min(update for update, _ in after) == 5
    for key in [(update, device) for update in (5, 6) for device in (0, 1)]:
        assert after[key] == reference[key], key                # next sample IDs and input values
    before = _traces(split, "a1")
    assert all(before[(update, device)] == reference[(update, device)] for update in range(1, 5) for device in (0, 1))
    assert _fingerprints(split, "a2") == _fingerprints(whole, "c")  # parameters and optimizer state
