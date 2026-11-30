# SPDX-License-Identifier: MIT
# Maintained by AirDream group, Institute for AI Industry Research (AIR), Tsinghua University.
"""Run directories, the ``airdream-train`` subprocess and result readers for the launch tests (CPU only)."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

from airdream_train.config import RunConfig
from airdream_train.datasets.tarsamples import write_shards
from airdream_train.launch.package import build_run_index

__all__ = ["SCHEMA", "TEMPLATE", "Cli", "Live", "completed", "inputs", "make_run", "write_toy_shards"]

SRC = Path(__file__).resolve().parents[2] / "src"
ENTRIES = Path(__file__).resolve().parent / "entries"
SCHEMA = {"fields": [{"name": "x", "shape": [16], "dtype": "float32", "fill": 0},
                     {"name": "y", "shape": [4], "dtype": "float32", "fill": 0}]}
TEMPLATE = """
[run]
name = "launch-test"
backend = "{backend}"
entry = "train.py:build_training"

[slurm]
nodes = 1
gpus_per_node = 1
exclusive = false
cpus_per_task = 32
mem = "64G"
tmp = "100G"
time = "01:00:00"

[data]
format = "tarsamples"
archive_root = "/data/$USER/launch-test/shards"
chunk = 2
window = 2
lookahead = 2
streams = 1
ring_depth = 4

[data.index]
local_root = "data/shards"

[data.options.schema]
fields = [
  {{ name = "x", shape = [16], dtype = "float32" }},
  {{ name = "y", shape = [4], dtype = "float32" }},
]

[train]
parallel = "ddp"
microbatch = 4
accumulation = 2
updates = {updates}
checkpoint_every = {every}
trace = true

[checkpoint]
destination = "/data/$USER/launch-test/run"
keep = 2
"""


def write_toy_shards(root: Path, samples: int = 192, shard_bytes: int = 120_000) -> list[Path]:
    """Deterministic toy regression shards (x, y) below ``root``."""
    rng = np.random.default_rng(5)
    weights = rng.standard_normal((16, 4)).astype(np.float32)

    def generate():
        for _ in range(samples):
            x = rng.standard_normal(16).astype(np.float32)
            yield {"x": x, "y": (x @ weights).astype(np.float32)}

    return write_shards(generate(), root, SCHEMA, shard_bytes)


def make_run(root: Path, backend: str, shards: Path, *, updates: int = 12, every: int = 6) -> RunConfig:
    """A run directory (entry, run.toml, shard mirror, run index) for ``backend`` below ``root``."""
    root.mkdir(parents=True)
    shutil.copy(ENTRIES / f"{backend}_linear.py", root / "train.py")
    shutil.copytree(shards, root / "data" / "shards")
    (root / "run.toml").write_text(TEMPLATE.format(backend=backend, updates=updates, every=every))
    config = RunConfig.load(root / "run.toml")
    build_run_index(config)
    return config


class Cli:
    """The ``airdream-train`` command as a subprocess pinned to this checkout."""

    def __init__(self, cwd: Path) -> None:
        self.cwd = cwd
        self.environment = dict(os.environ)
        paths = [str(SRC), *filter(None, self.environment.get("PYTHONPATH", "").split(os.pathsep))]
        self.environment["PYTHONPATH"] = os.pathsep.join(dict.fromkeys(paths))

    def popen(self, *args: str) -> subprocess.Popen:
        return subprocess.Popen([sys.executable, "-m", "airdream_train.launch.cli", *args], cwd=self.cwd,
                                env=self.environment, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)

    def run(self, *args: str, timeout: float = 240) -> subprocess.CompletedProcess:
        return subprocess.run([sys.executable, "-m", "airdream_train.launch.cli", *args], cwd=self.cwd,
                              env=self.environment, capture_output=True, text=True, timeout=timeout, check=False)

    def local(self, root: Path, *args: str) -> subprocess.CompletedProcess:
        """One ``local`` attempt with its stand-in Ceph and scratch below ``root``."""
        return self.run("local", "--root", str(root), *args)


class Live:
    """A running CLI process whose output is collected on a thread, with bounded waits."""

    def __init__(self, process: subprocess.Popen) -> None:
        self.process = process
        self.lines: list[str] = []
        self._reader = threading.Thread(target=self._read, daemon=True)
        self._reader.start()

    def _read(self) -> None:
        assert self.process.stdout is not None
        for line in self.process.stdout:
            self.lines.append(line)

    @property
    def output(self) -> str:
        return "".join(self.lines)

    def wait_line(self, text: str, timeout: float = 120) -> None:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if text in self.output:
                return
            if self.process.poll() is not None and text not in self.output:
                self._reader.join(5)
                raise AssertionError(f"exited {self.process.returncode} before {text!r}:\n{self.output}")
            time.sleep(0.02)
        self.process.kill()
        raise TimeoutError(f"{text!r} did not appear:\n{self.output}")

    def finish(self, timeout: float = 180) -> int:
        try:
            status = self.process.wait(timeout)
        except subprocess.TimeoutExpired:
            self.process.kill()
            raise
        self._reader.join(10)
        return status


def completed(root: Path, attempt: str) -> list[dict]:
    """The per-rank completion records (fingerprint, last update) of a local attempt below ``root``."""
    work = root / f"work-{attempt}"
    return json.loads((work / "output" / "run.json").read_text())["completed"]


def inputs(root: Path, attempt: str) -> dict[tuple[int, int], tuple[str, str]]:
    """``(update, device) -> (sample-ID digest, input digest)`` recorded by ``[train] trace``."""
    work = root / f"work-{attempt}"
    rows = {}
    for path in sorted((work / "output").glob("inputs-rank-*.jsonl")):
        for line in path.read_text().splitlines():
            row = json.loads(line)
            rows[(row["update"], row["device"])] = (row["sample_ids_sha256"], row["inputs_sha256"])
    return rows
