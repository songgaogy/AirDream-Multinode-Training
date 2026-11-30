# SPDX-License-Identifier: MIT
# Maintained by AirDream group, Institute for AI Industry Research (AIR), Tsinghua University.
"""``airdream-train local``: one node on gpu01's CPUs for smoke tests, with the production code path.

The run uses the same node supervisor, stager, producer, rings, workers, checkpoint publisher
and node output archive as a Slurm attempt. Differences: one node, ``--devices`` CPU devices
(PyTorch: gloo ranks; JAX: host-platform devices), a temporary scratch directory, a local
archive root (a mirror of the Ceph archive root) and a local directory standing in for the
Ceph project. The attempt directory receives ``SUCCESS`` and ``job-status.txt`` like a batch job.
"""

from __future__ import annotations

import os
import secrets
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

from ..config import ConfigError, RunConfig
from ..core.digest import sha256_file
from ..core.index import assign_packs
from .control import read_json, write_json
from .node import TOKEN_ENV
from .package import build_code_tree, build_run_index, build_spec, load_index, pack_statistics

__all__ = ["LocalRun", "latest_manifest", "prepare_local", "run_local"]

LOCAL_SCRATCH_LIMIT = 64 * 1024**3
MAX_WORK_PATH = 72
"""Longest ``<work>/tmp`` path that still leaves room for a multiprocessing socket (107 bytes)."""


@dataclass(frozen=True)
class LocalRun:
    """Paths and the node command of one prepared local attempt."""

    work: Path
    ceph: Path
    attempt: Path
    attempt_id: str
    command: tuple[str, ...]
    environment: dict[str, str]


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def latest_manifest(destination: Path, run_id: str) -> Path | None:
    """The newest committed generation manifest of a run below a (local or Ceph) destination."""
    directory = destination / "runs" / run_id / "manifests"
    names = sorted(directory.glob("generation-*.json")) if directory.is_dir() else []
    return names[-1] if names else None


def prepare_local(
    config: RunConfig, *, devices: int = 2, root: Path | None = None, work: Path | None = None,
    ceph: Path | None = None, archive_root: Path | None = None, attempt_id: str | None = None,
    resume: str | None = None, updates: int | None = None, checkpoint_every: int | None = None,
) -> LocalRun:
    """Stage the code tree, index and run specification of a local attempt; return its command."""
    if devices < 1:
        raise ConfigError("--devices must be positive")
    if not config.index_path.is_file():
        build_run_index(config)
    index = load_index(config)
    root = (root or Path(tempfile.mkdtemp(prefix="airdream-local-"))).absolute()
    root.mkdir(parents=True, exist_ok=True)
    root = root.resolve()
    ceph = (ceph or root / "ceph").absolute()
    ceph.mkdir(parents=True, exist_ok=True)
    ceph = ceph.resolve()
    if archive_root is None:
        if config.data.index.local_root is not None:
            archive_root = config.path(config.data.index.local_root)
        elif not config.archive_root.is_relative_to("/data"):
            archive_root = config.archive_root
        else:
            raise ConfigError("local runs stage from a local mirror: set [data.index] local_root or pass --archive-root")
    archive_root = archive_root.resolve(strict=True)
    if archive_root.is_relative_to("/data") or ceph.is_relative_to("/data"):
        raise ConfigError("local runs use local directories for the archive root and the Ceph stand-in")
    attempt_id = attempt_id or f"local-{secrets.token_hex(4)}"
    work = (work or root / f"work-{attempt_id}").absolute()
    work = work.parent.resolve() / work.name
    if len(str(work / "tmp")) > MAX_WORK_PATH:
        raise ConfigError(f"the local work path is too long for the AF_UNIX sockets of multiprocessing "
                          f"({len(str(work / 'tmp'))} > {MAX_WORK_PATH} characters); use a shorter --root")
    if work.exists():
        raise FileExistsError(f"the local work directory must be new: {work}")
    for name in ("tmp", "cache", "output"):
        (work / name).mkdir(parents=True)
    assignment = assign_packs(index, 1, config.run.seed)
    code_bytes = build_code_tree(config, work / "code", index=index, assignment=assignment)
    statistics = pack_statistics(index)
    scratch = min(shutil.disk_usage(root).free // 2, LOCAL_SCRATCH_LIMIT)
    data = config.data_budget(statistics["p95_bytes"])
    budgets = {"cpus_per_node": len(os.sched_getaffinity(0)),
               "memory_bytes": os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES"),
               "scratch_bytes": scratch, "pack_bytes": data, "checkpoint_bytes": scratch - data - code_bytes}
    if budgets["checkpoint_bytes"] <= 0:
        raise ConfigError("not enough local disk for the data budget")
    spec = build_spec(config, index=index, assignment=assignment, archives={}, budgets=budgets, nodes=1,
                      gpus_per_node=devices, archive_root=archive_root, destination=ceph)
    spec_sha = spec.write(work / "run-spec.json")
    attempt = ceph / "attempts" / attempt_id
    attempt.mkdir(parents=True)
    command = [sys.executable, "-u", "-m", "airdream_train.launch.node", "--work", str(work), "--attempt",
               str(attempt), "--spec-sha256", spec_sha, "--coordinator", "127.0.0.1", "--port", str(_free_port()),
               "--local-devices", str(devices), "--attempt-id", attempt_id]
    if resume is not None:
        manifest = latest_manifest(ceph, config.run.name) if resume == "latest" else Path(resume).resolve()
        if manifest is None or not manifest.is_file():
            raise ConfigError(f"no committed manifest to resume from ({resume})")
        command += ["--resume", str(manifest), "--resume-sha256", sha256_file(manifest)]
    if updates is not None:
        command += ["--updates", str(updates)]
    if checkpoint_every is not None:
        command += ["--checkpoint-every", str(checkpoint_every)]
    environment = dict(os.environ)
    for name in [name for name in environment if name.startswith("SLURM_")]:
        environment.pop(name)
    paths = [str(work / "code" / "lib"), str(work / "code")]
    environment.update(
        PYTHONPATH=os.pathsep.join(paths), TMPDIR=str(work / "tmp"), XDG_CACHE_HOME=str(work / "cache"),
        PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
        JAX_PLATFORMS="cpu", CUDA_VISIBLE_DEVICES="", **{TOKEN_ENV: secrets.token_hex(32)})
    return LocalRun(work, ceph, attempt, attempt_id, tuple(command), environment)


def run_local(run: LocalRun) -> int:
    """Run the node supervisor, forwarding SIGUSR1/SIGTERM/SIGINT; mark the attempt like a batch job."""
    process = subprocess.Popen(run.command, env=run.environment, cwd=run.work / "code")

    def forward(signum: int, _frame: object) -> None:
        process.send_signal(signal.SIGTERM if signum == signal.SIGINT else signum)

    previous = {signum: signal.signal(signum, forward) for signum in (signal.SIGUSR1, signal.SIGTERM, signal.SIGINT)}
    try:
        status = process.wait()
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler)
    status = status if status >= 0 else 128 - status
    receipts = sorted(run.attempt.glob("node-*.ready"))
    if status == 0 and len(receipts) == 1:
        (run.attempt / "SUCCESS").write_text(f"job_id={run.attempt_id}\nexit_code=0\n")
    (run.attempt / "job-status.txt").write_text(f"job_id={run.attempt_id}\nexit_code={status}\nnodes=1\n")
    write_json(run.attempt / "local.json", {"work": str(run.work), "status": status})
    return status


def summary(run: LocalRun) -> dict:
    """The committed generation and per-rank completion records of a finished local attempt."""
    output = run.work / "output"
    result: dict = {"attempt": str(run.attempt), "work": str(run.work)}
    if (output / "run.json").is_file():
        result["run"] = read_json(output / "run.json")
    return result
