# SPDX-License-Identifier: MIT
"""Integration with the single-node Slurm archive broker."""

from __future__ import annotations

import json
import re
import stat
import subprocess
from pathlib import Path

from ..config import ConfigError, RunConfig
from ..core.checkpoint import CheckpointPublisher
from ..core.digest import canonical_json
from ..core.index import assign_packs
from ..core.spec import RunSpec
from ..core.staging import PackStager
from .package import load_index, resume_key

LAB_STAGE = "/usr/local/bin/lab-stage"
MAX_MANIFEST_BYTES = 1 << 20
MAX_MANIFEST_INPUTS = 4096


def _entry(source: Path, target: str, sha256: str, size: int | None = None, *, planned: bool = False) -> dict:
    source = source.absolute()
    if not source.is_relative_to("/data"):
        raise ConfigError(f"managed source must be on Ceph storage: {source}")
    try:
        info = source.lstat()
    except FileNotFoundError:
        if planned and size is not None:
            return {"source": str(source), "target": target, "size": size, "sha256": sha256}
        raise ConfigError(f"managed input does not exist: {source}") from None
    if not stat.S_ISREG(info.st_mode):
        raise ConfigError(f"managed input must be a regular file: {source}")
    if size is not None and info.st_size != size:
        raise ConfigError(f"managed input differs from its pinned size: {source}")
    return {"source": str(source), "target": target, "size": info.st_size, "sha256": sha256}


def stage_manifest(
    config: RunConfig, package: Path, package_source: Path, receipt: dict, environment: str,
    resume: tuple[str, str] | None, output: Path, *, dry_run: bool = False,
) -> None:
    """Pin package, assigned packs and the chosen checkpoint before submission."""
    from .local import latest_manifest

    if receipt.get("managed_single_node") != 1:
        raise ConfigError("build and publish this single-node package with the current airdream-train")
    spec_info = package_source / "run-spec.json"
    size = spec_info.stat().st_size
    if not 0 < size <= 65_536:
        raise ConfigError("run specification exceeds the managed control-file bound")
    spec = RunSpec.load(spec_info, receipt["run_spec_sha256"])
    if (spec.run_id != config.run.name
            or spec.data["placement"] != {"nodes": 1, "gpus_per_node": config.slurm.gpus_per_node}
            or spec.data["checkpoint_destination"] != str(config.destination)):
        raise ConfigError("the single-node package does not match this run, GPU count or checkpoint destination")
    budgets = spec.data["budgets"]
    if (config.slurm.cpus_per_task < budgets["cpus_per_node"]
            or config.memory_budget_bytes < budgets["memory_bytes"]
            or config.scratch_budget_bytes < budgets["scratch_bytes"]):
        raise ConfigError("the Slurm request is smaller than the packaged CPU, memory or scratch budget")
    index = load_index(config)
    if index.digest != spec.data["index_sha256"]:
        raise ConfigError("use the local run index that was used to build the package")
    assignment = assign_packs(index, 1, spec.data["sampler"]["seed"])
    if assignment.digest != spec.data["assignment_sha256"]:
        raise ConfigError("the local assignment differs from the packaged run specification")
    inputs = [_entry(package / "run-spec.json", "airdream/run-spec.json", spec.digest, size,
                     planned=dry_run)]
    archive_sizes = receipt["archives"]
    for name, source in (("environment.tar.zst", Path(environment)), ("code.tar.zst", package / "code.tar.zst")):
        inputs.append(_entry(source, f"airdream/{name}", spec.data["archives"][name], archive_sizes[name]["bytes"],
                             planned=dry_run))
    archive_root = Path(spec.data["data"]["archive_root"])
    for pack_id in assignment.slots[0]:
        pack = index.pack(pack_id)
        target = f"airdream/packs/{PackStager.pack_filename(pack.pack_id)}"
        inputs.append(_entry(archive_root / pack.relative_path, target, pack.sha256, pack.size,
                             planned=dry_run))

    latest = None
    if resume is not None:
        path, digest = Path(resume[0]).absolute(), resume[1]
        manifest = CheckpointPublisher.read_committed_manifest(
            config.destination, path, expected_sha256=digest, max_bytes=1 << 20)
        if (manifest["run_id"] != config.run.name or manifest["expected_slots"] != [0]
                or manifest["config"].get("resume_key") != resume_key(spec)):
            raise ConfigError("the checkpoint pins a different run, dataset or placement")
        if latest_manifest(config.destination, config.run.name) != path:
            raise ConfigError("resume from the newest committed generation")
        relative = path.relative_to(config.destination)
        latest = str(path.relative_to(config.destination / "runs" / config.run.name))
        inputs.append(_entry(path, f"airdream/published/{relative}", digest))
        for row in manifest["objects"]:
            inputs.append(_entry(config.destination / row["relative_path"],
                                 f"airdream/published/{row['relative_path']}", row["sha256"], row["size"],
                                 planned=dry_run))
    elif not dry_run and latest_manifest(config.destination, config.run.name) is not None:
        raise ConfigError("the run already has a committed generation; resume or choose a new run name")

    document = {"version": 1, "inputs": inputs,
                "checkpoint_guard": {"root": "checkpoint", "latest": latest},
                "rate_bps": min(config.ceph.node_cap_bps, config.ceph.job_cap_bps, int(min(spec.caps))),
                "publish_roots": {"attempt": str(config.destination / "attempts/%j"),
                                  "checkpoint": str(config.destination / "runs" / config.run.name)}}
    data = canonical_json(document) + b"\n"
    if len(inputs) > MAX_MANIFEST_INPUTS or len(data) > MAX_MANIFEST_BYTES:
        raise ConfigError("the single-node stage manifest exceeds the Slurm broker's input count or size bound")
    with output.open("xb") as stream:
        stream.write(data)


def publish(source: Path, root: str, destination: str, *, control: bool = False,
            sha256: str | None = None) -> dict:
    """Submit a closed scratch object and wait for its checked publication receipt."""
    command = [LAB_STAGE, "publish", root, str(source), destination]
    if control:
        command += ["--kind", "control"]
    if sha256 is not None:
        command += ["--sha256", sha256]
    result = subprocess.run(command, stdout=subprocess.PIPE, text=True, check=True)
    receipt = json.loads(result.stdout)
    digest = receipt.get("sha256")
    if (type(receipt.get("size")) is not int or receipt["size"] != source.stat().st_size
            or not isinstance(digest, str) or re.fullmatch(r"[a-f0-9]{64}", digest) is None
            or (sha256 is not None and digest != sha256)):
        raise RuntimeError("broker receipt differs from the completed local object")
    return receipt
