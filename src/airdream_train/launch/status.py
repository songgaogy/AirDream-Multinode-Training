# SPDX-License-Identifier: MIT
# Maintained by AirDream group, Institute for AI Industry Research (AIR), Tsinghua University.
"""``airdream-train status``: verify that an attempt completed and committed its final generation.

Success requires ``SUCCESS`` and ``job-status.txt`` naming the job with ``exit_code=0``, every
node's output archive matching its ready receipt and holding ``job-status.txt`` with
``exit_code=0``, every node reporting the same committed generation, that manifest matching
its SHA-256 and naming this attempt and the final update, every object present at its pinned
size (``verify_objects`` also re-reads and hashes them at the per-node Ceph cap), and Slurm's
``COMPLETED 0:0`` while sacct (or the controller, via scontrol) still has the record.
"""

from __future__ import annotations

import hashlib
import io
import json
import re
import subprocess
import tarfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

from ..core.rates import RateController

__all__ = ["AttemptStatus", "verify_attempt"]


class AttemptStatus(dict):
    """Verification result: ``ok`` plus the checked facts and every problem found."""

    @property
    def ok(self) -> bool:
        return not self["problems"]


def _sha256(path: Path, pacer: RateController | None = None) -> str:
    digest = hashlib.sha256()
    with path.open("rb", buffering=0) as stream:
        while block := stream.read(16 << 20):
            if pacer is not None:
                pacer.acquire(len(block), operation="status_readback")
            digest.update(block)
    return digest.hexdigest()


def _members(archive: Path, names: set[str]) -> dict[str, bytes]:
    """Extract small members of a node output archive into memory."""
    with subprocess.Popen(["zstd", "-q", "-d", "-c", "--", str(archive)], stdout=subprocess.PIPE) as zstd:
        assert zstd.stdout is not None
        found: dict[str, bytes] = {}
        with tarfile.open(fileobj=zstd.stdout, mode="r|") as tar:
            for member in tar:
                name = member.name.removeprefix("./")
                if name in names and member.isfile() and member.size <= 4 << 20:
                    source = tar.extractfile(member)
                    assert source is not None
                    found[name] = source.read()
        while zstd.stdout.read(1 << 20):
            pass
    return found


def _slurm_record(job: str, runner: Callable[..., Any] = subprocess.run) -> str | None:
    """``"STATE|EXIT"`` from sacct, or from the controller (scontrol) when accounting is disabled."""
    try:
        result = runner(["sacct", "-j", job, "-X", "-n", "-P", "-o", "State,ExitCode"], capture_output=True,
                        text=True, timeout=30)
        lines = [line.strip() for line in result.stdout.splitlines() if line.strip() and "|" in line]
        if result.returncode == 0 and lines:
            return lines[0]
    except (OSError, subprocess.TimeoutExpired):
        pass
    try:
        result = runner(["scontrol", "show", "job", "-o", job], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired):
        return None
    state = re.search(r"\bJobState=(\S+)", result.stdout)
    code = re.search(r"\bExitCode=(\S+)", result.stdout)
    return f"{state[1]}|{code[1]}" if result.returncode == 0 and state and code else None


def verify_attempt(attempt: Path, *, verify_objects: bool = False, sacct: bool = True) -> AttemptStatus:
    """Check one attempt directory (Slurm or local); never raises for a failed attempt."""
    attempt = Path(attempt).absolute()
    job = attempt.name
    problems: list[str] = []
    status = AttemptStatus(attempt=str(attempt), job_id=job, problems=problems)

    def expect(condition: bool, message: str) -> bool:
        if not condition:
            problems.append(message)
        return condition

    success = attempt / "SUCCESS"
    expect(success.is_file() and success.read_text() == f"job_id={job}\nexit_code=0\n",
           "SUCCESS is missing or does not name this job with exit_code=0")
    job_status = attempt / "job-status.txt"
    if expect(job_status.is_file(), "job-status.txt is missing"):
        fields = dict(line.split("=", 1) for line in job_status.read_text().splitlines() if "=" in line)
        expect(fields.get("job_id") == job and fields.get("exit_code") == "0",
               f"job-status.txt records job {fields.get('job_id')} exit_code {fields.get('exit_code')}")
    receipts = sorted(attempt.glob("node-*.ready"), key=lambda path: int(path.stem.split("-", 1)[1]))
    expect(bool(receipts), "no node output receipts")
    pins: list[dict] = []
    runs: list[dict] = []
    for slot, receipt in enumerate(receipts):
        parts = receipt.read_text().split()
        if not expect(len(parts) == 4 and parts[:2] == [job, str(slot)] and re.fullmatch(r"[0-9a-f]{64}", parts[3])
                      is not None, f"node {slot} receipt is malformed or names another job"):
            continue
        archive = attempt / f"node-{slot}.tar.zst"
        if not expect(archive.is_file() and archive.stat().st_size == int(parts[2])
                      and _sha256(archive) == parts[3], f"node {slot} output archive differs from its receipt"):
            continue
        members = _members(archive, {"job-status.txt", "run.json", "committed-checkpoint.json"})
        expect(members.get("job-status.txt", b"").decode() == f"job_id={job}\nnode_rank={slot}\nexit_code=0\n",
               f"node {slot} job-status.txt does not record exit_code=0")
        if expect("run.json" in members and "committed-checkpoint.json" in members,
                  f"node {slot} archive lacks run.json or committed-checkpoint.json"):
            runs.append(json.loads(members["run.json"]))
            pins.append(json.loads(members["committed-checkpoint.json"]))
    status["nodes"] = len(receipts)
    if pins and expect(all(pin == pins[0] for pin in pins), "nodes report different committed generations"):
        pin = pins[0]
        status["manifest"] = {"path": pin["path"], "sha256": pin["sha256"], "generation": pin["generation"]}
        manifest_path = Path(pin["path"])
        if expect(manifest_path.is_file(), f"committed manifest is missing: {manifest_path}"):
            data = manifest_path.read_bytes()
            if expect(hashlib.sha256(data).hexdigest() == pin["sha256"], "committed manifest SHA-256 differs"):
                manifest = json.loads(data)
                expect(manifest["attempt_id"] == job, "the committed manifest names another attempt")
                expect(manifest["expected_slots"] == list(range(len(receipts))),
                       "the committed manifest does not cover every node")
                expect(all(run["last_update"] == manifest["generation"] for run in runs),
                       "the committed generation is not every node's final update")
                status["generation"] = manifest["generation"]
                root = manifest_path.parents[3]
                pacer = RateController(1, None, bounded_node_cap_bps=500_000_000, capacity_source="status readback")
                for item in manifest["objects"]:
                    path = root / item["relative_path"]
                    sized = expect(path.is_file() and path.stat().st_size == item["size"],
                                   f"checkpoint object of slot {item['slot']} is missing or has another size")
                    if sized and verify_objects:
                        expect(_sha256(path, pacer) == item["sha256"],
                               f"checkpoint object of slot {item['slot']} has another SHA-256")
    if sacct and job.isdigit():
        record = _slurm_record(job)
        status["slurm"] = record
        if record is not None:
            expect(record == "COMPLETED|0:0", f"Slurm records {record}")
    status["runs"] = [{key: run.get(key) for key in ("slot", "first_update", "last_update", "stop_update")}
                      for run in runs]
    return status


def format_status(status: AttemptStatus) -> str:
    """Printable report."""
    out = io.StringIO()
    out.write(f"attempt {status['attempt']}\n")
    for run in status.get("runs", []):
        stop = run["stop_update"]
        suffix = "" if stop is None else f" (agreed stop at {stop})"
        out.write(f"  node {run['slot']}: updates {run['first_update']}..{run['last_update']}{suffix}\n")
    if "manifest" in status:
        manifest = status["manifest"]
        out.write(f"  committed generation {manifest['generation']}: {manifest['path']}\n"
                  f"  sha256 {manifest['sha256']}\n")
    if status.get("slurm"):
        out.write(f"  Slurm {status['slurm']}\n")
    if status.ok:
        out.write("  OK: SUCCESS, job-status.txt exit_code=0, node archives and manifest verified\n")
    else:
        for problem in status["problems"]:
            out.write(f"  PROBLEM: {problem}\n")
    return out.getvalue()
