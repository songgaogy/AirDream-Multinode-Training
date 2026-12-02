# SPDX-License-Identifier: MIT
# Maintained by AirDream group, Institute for AI Industry Research (AIR), Tsinghua University.
"""Run index, code tree, archives, run specification and package publication.

A package version holds ``code.tar.zst`` (the run directory's sources, ``run.toml``, the run
index and assignment under ``.airdream/`` and the library under ``lib/``), the environment
archive (or a reference to an owned one already on Ceph), ``run-spec.json`` and
``package.json``. Archives are deterministic ``tar --sort=name | zstd``. Everything is built on
gpu01 local storage and published to ``<destination>/packages/<version>`` through a temporary
sibling and an atomic rename, after a Ceph quota reservation.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
from collections.abc import Iterator, Mapping
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .. import generator_tag
from ..config import CACHE_BYTES, OUTPUT_BYTES, ConfigError, RunConfig, format_bytes, scratch_plan
from ..core.digest import canonical_json, require_sha256, sha256_file
from ..core.index import Assignment, RunIndex, assign_packs
from ..core.rates import RateController
from ..core.spec import RunSpec
from .control import read_json, write_json

__all__ = [
    "ARCHIVES",
    "CODE_DIR",
    "INDEX_DIR",
    "ArchiveInfo",
    "build_code_tree",
    "build_run_index",
    "build_spec",
    "compress_directory",
    "load_index",
    "make_package",
    "pack_statistics",
    "publish_package",
    "resume_key",
    "save_index",
    "scan_archive",
]

INDEX_DIR = ".airdream"
INDEX_FILE = "run-index.rpi"
ASSIGNMENT_FILE = "assignment.json"
CODE_DIR = "code"
ARCHIVES = ("environment.tar.zst", "code.tar.zst")
_CODE_SUFFIXES = frozenset({".py", ".toml", ".json", ".yaml", ".yml", ".txt", ".md", ".cfg", ".ini"})
_SKIP_DIRS = frozenset({"__pycache__", "build", "dist", "outputs", "wheelhouse"})
_CODE_LIMIT_BYTES = 512 * 1024**2
_DIST_INFO = re.compile(r"site-packages/(?P<name>[A-Za-z0-9_.]+)-(?P<version>[^-/]+)\.dist-info/METADATA$")
_KEY_PACKAGES = frozenset({"torch", "jax", "jaxlib", "jax_cuda12_plugin", "jax_cuda12_pjrt", "numpy", "av", "pyarrow",
                           "nvidia_nccl_cu12", "airdream_train"})
_RESUME_FIELDS = ("version", "run_id", "backend", "entry_point", "parallel", "placement", "data",
                  "index_sha256", "assignment_sha256", "sampler", "update", "checkpoint_destination")


# ------------------------------------------------------------------------------ the run index


def _receipt_path(index_path: Path) -> Path:
    return index_path.with_name(index_path.name + ".json")


def pack_statistics(index: RunIndex) -> dict[str, int]:
    """Pack count, total, p95 and maximum pack bytes, sample and unit counts."""
    sizes = np.sort(np.asarray([pack.size for pack in index.packs], dtype=np.int64))
    p95 = int(sizes[max(0, math.ceil(0.95 * len(sizes)) - 1)])
    return {"packs": len(sizes), "total_bytes": int(sizes.sum()), "p95_bytes": p95, "max_bytes": int(sizes[-1]),
            "samples": sum(pack.sample_count for pack in index.packs),
            "units": sum(pack.unit_count for pack in index.packs), "chunk": index.chunk}


def save_index(config: RunConfig, index: RunIndex) -> dict[str, Any]:
    """Write ``index`` to ``[data.index] path`` with its receipt and the assignment for ``[slurm] nodes``."""
    path = config.index_path
    path.parent.mkdir(parents=True, exist_ok=True)
    if index.chunk != config.data.chunk:
        raise ConfigError(f"the index chunk {index.chunk} differs from [data] chunk {config.data.chunk}")
    digest = index.write(path)
    assignment = assign_packs(index, config.slurm.nodes, config.run.seed)
    receipt = {"index_sha256": digest, "format": config.data.format, "statistics": pack_statistics(index),
               "assignment": assignment.to_dict(), "assignment_sha256": assignment.digest}
    write_json(_receipt_path(path), receipt)
    return receipt


def load_index(config: RunConfig) -> RunIndex:
    """Load the run index at ``[data.index] path``, verified against its receipt."""
    path = config.index_path
    receipt = _receipt_path(path)
    if not path.is_file() or not receipt.is_file():
        raise ConfigError(f"no run index at {path}; run `airdream-train index` first")
    return RunIndex.load(path, read_json(receipt)["index_sha256"])


def _import(reference: str, root: Path) -> Any:
    module_name, _, attribute = reference.partition(":")
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    return getattr(importlib.import_module(module_name), attribute)


def build_run_index(config: RunConfig) -> dict[str, Any]:
    """Build the run index of ``[data]`` and save it with its receipt; return the receipt."""
    spec, data = config.data.index, config.data
    if spec.builder is not None:
        builder = _import(spec.builder, config.root)
        path = config.index_path
        path.parent.mkdir(parents=True, exist_ok=True)
        table = {key: getattr(spec, key) for key in ("path", "catalogs", "split", "packs_per_source",
                                                     "local_root", "source")}
        digest = require_sha256(builder(path, chunk=data.chunk, index=table, data=dict(data.options),
                                        run_dir=config.root))
        return save_index(config, RunIndex.load(path, digest))
    if data.format == "tarsamples":
        from ..datasets.tarsamples import build_tar_index

        if spec.local_root is None:
            raise ConfigError("[data.index] local_root (a local mirror of archive_root) is required for tarsamples")
        root = config.path(spec.local_root)
        shards = sorted(root.rglob("*.tar"))
        if not shards:
            raise ConfigError(f"no .tar shards below {root}")
        if spec.source == "{dir}":
            def source(relative: str) -> str:
                return relative.split("/", 1)[0] if "/" in relative else "default"
        else:
            source = spec.source  # type: ignore[assignment]
        schema = data.options.get("schema")
        index = build_tar_index(shards, root, source=source, schema=schema, chunk=data.chunk)
        return save_index(config, index)
    if data.format == "airdream":
        from ..datasets.airdream import AirDreamSnapshot, build_airdream_index, select_packs

        if not spec.catalogs:
            raise ConfigError("[data.index] catalogs (local manifest.json and its sha256) are required for airdream")
        snapshots = [AirDreamSnapshot(config.path(row["manifest"]), row["sha256"]) for row in spec.catalogs]
        packs = select_packs(snapshots, spec.packs_per_source, split=spec.split) if spec.packs_per_source else None
        path = config.index_path
        path.parent.mkdir(parents=True, exist_ok=True)
        digest = build_airdream_index(path, snapshots, split=spec.split, chunk=data.chunk, packs=packs)
        return save_index(config, RunIndex.load(path, digest))
    raise ConfigError(f"format {data.format!r} needs [data.index] builder = 'module:function'")


# ------------------------------------------------------------------------------- spec helpers


def resume_key(spec: RunSpec | Mapping) -> str:
    """Digest of the fields a resumed attempt must share with the committed generation.

    Archives, budgets, Ceph caps and the generator may change between packages of one run
    (for example to extend ``updates``); data, sampler, geometry and placement may not.
    """
    data = spec.data if isinstance(spec, RunSpec) else spec
    document = json.loads(canonical_json({key: _plain(data[key]) for key in _RESUME_FIELDS}))
    return hashlib.sha256(canonical_json(document)).hexdigest()


def _plain(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, tuple | list):
        return [_plain(item) for item in value]
    return value


def build_spec(
    config: RunConfig, *, index: RunIndex, assignment: Assignment, archives: Mapping[str, str],
    budgets: Mapping[str, int], nodes: int | None = None, gpus_per_node: int | None = None,
    archive_root: Path | None = None, destination: Path | None = None,
) -> RunSpec:
    """The run specification of ``config`` (``nodes``/``gpus_per_node``/paths override for local runs)."""
    nodes = config.slurm.nodes if nodes is None else nodes
    gpus = config.slurm.gpus_per_node if gpus_per_node is None else gpus_per_node
    if len(assignment.slots) != nodes:
        raise ConfigError(f"the assignment has {len(assignment.slots)} slots for {nodes} nodes")
    shares = None if config.data.source_shares is None else dict(config.data.source_shares)
    return RunSpec({
        "version": 1, "generator": generator_tag(), "run_id": config.run.name, "backend": config.run.backend,
        "entry_point": config.run.entry_point, "parallel": config.train.parallel,
        "placement": {"nodes": nodes, "gpus_per_node": gpus},
        "budgets": dict(budgets),
        "data": {"format": config.data.format, "options": dict(config.data.options),
                 "archive_root": str(archive_root or config.archive_root)},
        "index_sha256": index.digest, "assignment_sha256": assignment.digest, "archives": dict(archives),
        "sampler": {"seed": config.run.seed, "W": config.data.window, "L": config.data.lookahead,
                    "S": config.data.streams, "C": config.data.chunk, "units": config.units * gpus,
                    "source_shares": shares},
        "update": {"accumulation": config.train.accumulation, "microbatch": config.train.microbatch},
        "ceph": {"designed_read_capacity_bps": None, "capacity_source": config.ceph.capacity_source,
                 "quiet_p95_ms": config.ceph.quiet_p95_ms, "job_cap_override_bps": config.ceph.job_cap_bps},
        "checkpoint_destination": str(destination or config.destination),
    })


# --------------------------------------------------------------------------------- code tree


def _code_files(config: RunConfig) -> Iterator[Path]:
    excluded = set()
    if config.data.index.local_root is not None:
        excluded.add(config.path(config.data.index.local_root).resolve())
    for parent, directories, files in os.walk(config.root):
        here = Path(parent)
        directories[:] = sorted(name for name in directories
                                if not name.startswith(".") and name not in _SKIP_DIRS
                                and (here / name).resolve() not in excluded and not (here / name).is_symlink())
        for name in sorted(files):
            path = here / name
            if path.suffix in _CODE_SUFFIXES and not name.startswith(".") and path.is_file() and not path.is_symlink():
                yield path


def _library_files() -> Iterator[tuple[Path, Path]]:
    package = Path(__file__).resolve().parents[1]
    for path in sorted(package.rglob("*")):
        relative = path.relative_to(package)
        if "__pycache__" in relative.parts or not path.is_file():
            continue
        if path.suffix in {".py", ".sbatch", ".toml", ".md", ".json"} or "templates" in relative.parts:
            yield path, Path("lib") / "airdream_train" / relative


def build_code_tree(config: RunConfig, target: Path, *, index: RunIndex, assignment: Assignment) -> int:
    """Populate ``target`` with the run's sources, index, assignment and library; return its bytes."""
    target.mkdir(parents=True, exist_ok=False)
    total = 0
    for path in _code_files(config):
        destination = target / path.relative_to(config.root)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, destination)
        total += destination.stat().st_size
    if config.source is not None and config.source.parent == config.root and not (target / "run.toml").exists():
        shutil.copyfile(config.source, target / "run.toml")
    for source, relative in _library_files():
        destination = target / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)
        total += destination.stat().st_size
    metadata = target / INDEX_DIR
    metadata.mkdir(exist_ok=True)
    if index.write(metadata / INDEX_FILE) != index.digest:
        raise RuntimeError("index digest changed while copying")
    (metadata / ASSIGNMENT_FILE).write_bytes(canonical_json(assignment.to_dict()))
    total += (metadata / INDEX_FILE).stat().st_size + (metadata / ASSIGNMENT_FILE).stat().st_size
    if total > _CODE_LIMIT_BYTES:
        raise ConfigError(f"the code tree is {format_bytes(total)}; keep data out of the run directory")
    return total


def load_code_inputs(code: Path, spec: RunSpec) -> tuple[RunIndex, Assignment]:
    """Load the staged index and assignment and verify them against the run specification."""
    index = RunIndex.load(code / INDEX_DIR / INDEX_FILE, spec.data["index_sha256"])
    assignment = Assignment.from_dict(read_json(code / INDEX_DIR / ASSIGNMENT_FILE, max_bytes=256 << 20),
                                      spec.data["assignment_sha256"])
    return index, assignment


# ----------------------------------------------------------------------------------- archives


@dataclass(frozen=True)
class ArchiveInfo:
    """One compressed archive: digest, compressed and expanded bytes."""

    path: Path
    sha256: str
    size: int
    expanded_bytes: int
    python: str | None = None
    packages: Mapping[str, str] | None = None


def compress_directory(source: Path, archive: Path, *, threads: int = 4, level: int = 3) -> None:
    """Deterministic ``tar --sort=name --mtime=@0 --owner=0 --group=0 | zstd`` of a directory's contents."""
    with subprocess.Popen(
        ["tar", "--sort=name", "--mtime=@0", "--numeric-owner", "--owner=0", "--group=0", "-C", str(source),
         "-cf", "-", "."], stdout=subprocess.PIPE,
    ) as tar:
        assert tar.stdout is not None
        try:
            zstd = subprocess.run(["zstd", "-q", f"-T{threads}", f"-{level}", "-o", str(archive)], stdin=tar.stdout,
                                  check=False)
        finally:
            tar.stdout.close()
        if tar.wait() or zstd.returncode:
            raise RuntimeError(f"cannot archive {source}")


def scan_archive(path: str | Path, *, rate_bps: int = 500_000_000) -> ArchiveInfo:
    """Hash a ``.tar.zst`` and list it in one paced read; reject unsafe members.

    Reads at most ``rate_bps`` (Ceph sources on gpu01 are read under the per-node cap).
    """
    path = Path(path)
    size = path.stat().st_size
    pacer = RateController(1, None, bounded_node_cap_bps=rate_bps, capacity_source="gpu01 package scan")
    digest = hashlib.sha256()
    failure: list[BaseException] = []
    with subprocess.Popen(["zstd", "-q", "-d", "-c"], stdin=subprocess.PIPE, stdout=subprocess.PIPE) as zstd:
        assert zstd.stdin is not None and zstd.stdout is not None

        def feed() -> None:
            try:
                with path.open("rb", buffering=0) as stream:
                    while block := stream.read(16 << 20):
                        pacer.acquire(len(block), operation="package_scan")
                        digest.update(block)
                        zstd.stdin.write(block)
            except BaseException as error:  # noqa: BLE001 - reported after the reader finishes
                failure.append(error)
            finally:
                zstd.stdin.close()

        writer = threading.Thread(target=feed, name="archive-scan")
        writer.start()
        expanded = 0
        python = None
        packages: dict[str, str] = {}
        try:
            with tarfile.open(fileobj=zstd.stdout, mode="r|") as archive:
                for member in archive:
                    name = member.name.removeprefix("./")
                    if name.startswith("/") or ".." in Path(name).parts:
                        raise ValueError(f"{path.name}: unsafe member {member.name}")
                    if member.isfile():
                        expanded += member.size
                    if (match := _DIST_INFO.search(name)) and match["name"].lower() in _KEY_PACKAGES:
                        packages[match["name"].lower()] = match["version"]
                    if python is None and name in ("bin/python", "python/bin/python3.12", "bin/python3"):
                        python = name
        finally:
            while zstd.stdout.read(1 << 20):
                pass
            writer.join()
        if zstd.wait():
            raise RuntimeError(f"cannot decompress {path}")
    if failure:
        raise failure[0]
    return ArchiveInfo(path, digest.hexdigest(), size, expanded, python, dict(sorted(packages.items())))


# ---------------------------------------------------------------------------------- packages


def make_package(
    config: RunConfig, output: Path, *, environment: Path | None = None, environment_prefix: Path | None = None,
    version: str | None = None,
) -> dict[str, Any]:
    """Build a local package (code archive, environment, spec, receipt) in ``output``; return the receipt."""
    problems = config.violations()
    if problems:
        raise ConfigError("the run violates cluster rules:\n  " + "\n  ".join(problems))
    if (environment is None) == (environment_prefix is None):
        raise ConfigError("supply exactly one of --environment ARCHIVE or --environment-prefix DIR")
    output = output.absolute()
    if output.is_relative_to("/data"):
        raise ConfigError("build packages on gpu01 local storage, then publish them")
    version = version or f"{config.run.name}-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}"
    index = load_index(config)
    assignment = assign_packs(index, config.slurm.nodes, config.run.seed)
    output.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory(prefix="code-", dir=output) as directory:
        tree = Path(directory) / CODE_DIR
        code_bytes = build_code_tree(config, tree, index=index, assignment=assignment)
        compress_directory(tree, output / "code.tar.zst", threads=2)
    code = scan_archive(output / "code.tar.zst")
    if environment_prefix is not None:
        compress_directory(environment_prefix.absolute(), output / "environment.tar.zst")
        environment = output / "environment.tar.zst"
    assert environment is not None
    environment = environment.absolute()
    env = scan_archive(environment)
    if env.python is None:
        raise ConfigError(f"{environment} has neither bin/python nor python/bin/python3.12 at its root")
    statistics = pack_statistics(index)
    plan = scratch_plan(config, p95_pack_bytes=statistics["p95_bytes"],
                        total_pack_bytes=statistics["total_bytes"], pack_count=statistics["packs"],
                        environment_bytes=env.size + env.expanded_bytes,
                        code_bytes=code.size + code_bytes)
    if not plan.fits:
        raise ConfigError("[slurm] tmp is too small:\n" + "\n".join(plan.lines()))
    budgets = {"cpus_per_node": config.slurm.cpus_per_task, "memory_bytes": config.memory_budget_bytes,
               "scratch_bytes": config.scratch_budget_bytes, "pack_bytes": plan.data_bytes,
               "checkpoint_bytes": plan.checkpoint_bytes}
    spec = build_spec(config, index=index, assignment=assignment, budgets=budgets,
                      archives={"environment.tar.zst": env.sha256, "code.tar.zst": code.sha256})
    spec_sha = spec.write(output / "run-spec.json")
    external = environment if not environment.is_relative_to(output) else None
    receipt = {
        "version": version, "run_id": config.run.name, "backend": config.run.backend,
        "run_spec_sha256": spec_sha, "resume_key": resume_key(spec),
        "archives": {
            "code.tar.zst": {"sha256": code.sha256, "bytes": code.size, "expanded_bytes": code_bytes},
            "environment.tar.zst": {"sha256": env.sha256, "bytes": env.size, "expanded_bytes": env.expanded_bytes,
                                    "python": env.python, "packages": env.packages,
                                    "path": str(external) if external else None},
        },
        "index_sha256": index.digest, "assignment_sha256": assignment.digest, "statistics": statistics,
        "scratch": {"data_bytes": plan.data_bytes, "checkpoint_bytes": plan.checkpoint_bytes,
                    "cache_bytes": CACHE_BYTES, "output_bytes": OUTPUT_BYTES},
        "destination": str(config.destination), "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    if config.slurm.nodes == 1:
        receipt["managed_single_node"] = 1
    write_json(output / "package.json", receipt)
    return read_json(output / "package.json")


def _copy_paced(source: Path, target: Path, pacer: RateController) -> str:
    digest = hashlib.sha256()
    with source.open("rb", buffering=0) as incoming, target.open("xb") as outgoing:
        while block := incoming.read(16 << 20):
            pacer.acquire(len(block), operation="package_publish")
            digest.update(block)
            outgoing.write(block)
        outgoing.flush()
        os.fsync(outgoing.fileno())
    return digest.hexdigest()


def publish_package(build: Path, destination: Path, *, rate_bps: int = 500_000_000) -> Path:
    """Copy a verified local package to ``<destination>/packages/<version>`` atomically.

    Copy the embedded environment or a local archive for a managed job into the package.
    An authorized archive already on Ceph is referenced from ``package.json``.
    """
    from ..core.quota import ceph_upload_reservation

    receipt = read_json(build / "package.json")
    version = receipt["version"]
    packages = destination / "packages"
    target = packages / version
    if target.exists():
        raise FileExistsError(target)
    sources = {name: build / name for name in ("code.tar.zst", "run-spec.json", "package.json")}
    environment = receipt["archives"]["environment.tar.zst"]
    external = Path(environment["path"]) if environment["path"] is not None else None
    copy_external = (receipt.get("managed_single_node") == 1 and external is not None
                     and not external.is_relative_to("/data"))
    if external is None or copy_external:
        sources["environment.tar.zst"] = external or build / "environment.tar.zst"
    expected = {"code.tar.zst": receipt["archives"]["code.tar.zst"]["sha256"],
                "environment.tar.zst": receipt["archives"]["environment.tar.zst"]["sha256"],
                "run-spec.json": receipt["run_spec_sha256"]}
    total = sum(source.stat().st_size for source in sources.values())
    packages.mkdir(parents=True, exist_ok=True)
    (destination / "logs").mkdir(exist_ok=True)
    (destination / "attempts").mkdir(exist_ok=True)
    pacer = RateController(1, None, bounded_node_cap_bps=rate_bps, capacity_source="gpu01 package publication")
    reserve = ceph_upload_reservation(destination, "package", 0) if destination.is_relative_to("/data") else None
    partial = Path(tempfile.mkdtemp(prefix=f".{version}.partial.", dir=packages))
    try:
        context = reserve(total) if reserve is not None else nullcontext()
        with context:
            for name, source in sources.items():
                if name == "package.json" and copy_external:
                    environment["path"] = None
                    write_json(partial / name, receipt)
                    continue
                digest = _copy_paced(source, partial / name, pacer)
                if name in expected and digest != expected[name]:
                    raise RuntimeError(f"{name} changed while publishing")
            fd = os.open(partial, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
            os.rename(partial, target)
    except BaseException:
        shutil.rmtree(partial, ignore_errors=True)
        raise
    return target


def verify_file(path: Path, expected_sha256: str) -> None:
    """Raise unless ``path`` hashes to ``expected_sha256``."""
    if sha256_file(path) != require_sha256(expected_sha256):
        raise ValueError(f"{path} does not match its SHA-256 pin")
