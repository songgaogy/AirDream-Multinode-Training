# SPDX-License-Identifier: MIT
# Maintained by AirDream group, Institute for AI Industry Research (AIR), Tsinghua University.
"""``RunConfig``: the user-facing ``run.toml``, its cluster-rule validation and derived values.

Tables (unknown keys are rejected, except inside ``[model]`` and ``[data.options]``)::

    [run]        name, backend ("torch" | "jax"), entry ("train.py:build_training"), seed
    [slurm]      nodes, gpus_per_node, exclusive, cpus_per_task, mem, tmp, time, signal_lead_s
    [data]       format ("airdream" | "tarsamples" | "pkg.mod:Class"), archive_root, window, lookahead,
                 streams, chunk, units, budget, ring_depth, source_shares
    [data.index] path, builder, catalogs, split, packs_per_source, local_root, source
    [data.options]  keyword arguments of the pack format
    [train]      parallel ("ddp" | "hsdp"), microbatch, accumulation, updates, checkpoint_every, trace
    [ceph]       node_cap_bps, job_cap_bps, quiet_p95_ms, capacity_source
    [checkpoint] destination (/data/$USER/...), keep
    [model]      free-form, passed to build_training(ctx) as ctx.options
    [torch]      airdream_train.torch.TorchOptions;  [jax] deterministic_ops, metrics_interval, input_timeout_s

Defaults are the frozen production values of the backends (3 x 8 A800, HSDP, 32 x 2 microbatches,
C = 4, W = 8, L = 9). :meth:`RunConfig.violations` lists every cluster-rule violation of a Slurm
request; the CLI refuses to package or submit while any remain. This module imports neither
torch nor JAX.
"""

from __future__ import annotations

import math
import os
import pwd
import re
import sys
from collections.abc import Mapping
from dataclasses import dataclass, field, fields, replace
from pathlib import Path, PurePosixPath
from typing import Any

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover - Python 3.10
    import tomli as tomllib

__all__ = [
    "BOOTSTRAP_MEMORY_BYTES",
    "CACHE_BYTES",
    "DEFAULT_SIGNAL_LEAD_S",
    "MAX_MEMORY_BYTES",
    "MAX_NODES",
    "MAX_TIME_S",
    "OUTPUT_BYTES",
    "PUBLISHED_JOB_CAP_BPS",
    "SCRATCH_RESERVE_BYTES",
    "CephSection",
    "CheckpointSection",
    "ConfigError",
    "DataSection",
    "IndexSection",
    "RunConfig",
    "RunSection",
    "ScratchPlan",
    "SlurmSection",
    "TrainSection",
    "account",
    "format_bytes",
    "parse_size",
    "parse_slurm_time",
    "scratch_plan",
]

PUBLISHED_JOB_CAP_BPS = 500_000_000
"""Aggregate Ceph cap per job (reads plus checkpoint uploads) published by the administrator."""
MAX_NODE_BPS = 500_000_000
MAX_MEMORY_BYTES = 740 * 1024**3
SINGLE_NODE_MAX_TIME_S = 3 * 24 * 3600
MAX_TIME_S = 10 * 24 * 3600
MAX_NODES = 6                       # gpu02-gpu07
FULL_NODE_GPUS, FULL_NODE_CPUS = 8, 152
DEFAULT_SIGNAL_LEAD_S = 357         # 2 x worst publication p95 + one update + KillWait + margin
BOOTSTRAP_MEMORY_BYTES = 4 * 1024**3
CACHE_BYTES = 2 * 1024**3           # compilation and library caches on scratch
OUTPUT_BYTES = 1 * 1024**3          # logs, telemetry and the node output archive
SCRATCH_RESERVE_BYTES = 1024**3     # below --tmp: Slurm metadata and bootstrap control files
PREPARATION_FACTOR = 1.10           # prepared arrays are 5-10% of pack bytes
PREPARATION_FLOOR_BYTES = 4 * 1024**2  # per-pack preparation allowance for small packs
HEADROOM = 0.05
DEFAULT_CAPACITY_SOURCE = "administrator-published job cap of 500 MB/s (AGENTS_SERVER.md, 2026-11-30)"
TORCH_OPTIONS = frozenset({
    "precision", "reshard_after_forward", "bucket_cap_mb", "gradient_as_bucket_view", "count_lead",
    "blocking_release", "input_fields", "input_timeout_s",
})
JAX_OPTIONS = frozenset({"deterministic_ops", "metrics_interval", "input_timeout_s"})
_IDENTIFIER = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
_ENTRY = re.compile(r"(?P<target>[A-Za-z_][\w./-]*?)(?:\.py)?:(?P<function>[A-Za-z_]\w*)")
_SIZE = re.compile(r"(?P<number>[0-9]+(?:\.[0-9]+)?)\s*(?P<unit>[KMGT]?)i?B?", re.IGNORECASE)
_UNITS = {"": 1024**2, "K": 1024, "M": 1024**2, "G": 1024**3, "T": 1024**4}


class ConfigError(ValueError):
    """``run.toml`` is malformed or inconsistent."""


def account() -> str:
    """The login name of this process's real user (never taken from the environment)."""
    return pwd.getpwuid(os.getuid()).pw_name


def parse_size(value: object, name: str, *, default_unit: str = "M") -> int:
    """Bytes of a Slurm-style size (``"720G"``, ``"96G"``, ``"500M"``; binary units).

    A bare integer string uses ``default_unit`` (Slurm's default is MiB); a TOML integer is bytes.
    """
    if type(value) is int:
        if value < 0:
            raise ConfigError(f"{name} must be nonnegative")
        return value
    if not isinstance(value, str) or (match := _SIZE.fullmatch(value.strip())) is None:
        raise ConfigError(f"{name} must be a size such as '64G', not {value!r}")
    unit = (match["unit"] or default_unit).upper()
    return int(float(match["number"]) * _UNITS[unit])


def format_bytes(value: float) -> str:
    """Human-readable binary size (``"96.0 GiB"``)."""
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if abs(value) < 1024 or unit == "TiB":
            return f"{value:.1f} {unit}" if unit != "B" else f"{int(value)} B"
        value /= 1024
    raise AssertionError("unreachable")


def parse_slurm_time(value: object, name: str = "time") -> int:
    """Seconds of a Slurm time limit (``M``, ``M:S``, ``H:M:S``, ``D-H``, ``D-H:M``, ``D-H:M:S``)."""
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"{name} must be a Slurm time such as '12:00:00' or '3-00:00:00'")
    text = value.strip()
    days = 0
    try:
        if "-" in text:
            head, _, text = text.partition("-")
            days = int(head)
            parts = [int(part) for part in text.split(":")]
            if not 1 <= len(parts) <= 3:
                raise ValueError
            hours, minutes, seconds = (parts + [0, 0])[:3]
        else:
            parts = [int(part) for part in text.split(":")]
            if len(parts) == 1:
                hours, minutes, seconds = 0, parts[0], 0
            elif len(parts) == 2:
                hours, minutes, seconds = 0, parts[0], parts[1]
            elif len(parts) == 3:
                hours, minutes, seconds = parts
            else:
                raise ValueError
    except ValueError:
        raise ConfigError(f"{name} {value!r} is not a Slurm time") from None
    if min(days, hours, minutes, seconds) < 0:
        raise ConfigError(f"{name} {value!r} is negative")
    return ((days * 24 + hours) * 60 + minutes) * 60 + seconds


def _table(data: Mapping, name: str, allowed: set[str] | frozenset[str]) -> dict:
    value = data.get(name, {})
    if not isinstance(value, Mapping):
        raise ConfigError(f"[{name}] must be a table")
    unknown = sorted(set(value) - set(allowed))
    if unknown:
        raise ConfigError(f"unknown keys in [{name}]: {', '.join(unknown)}")
    return dict(value)


def _int(value: object, name: str, minimum: int = 1, maximum: int | None = None) -> int:
    if type(value) is not int or value < minimum or (maximum is not None and value > maximum):
        bound = f" and <= {maximum}" if maximum is not None else ""
        raise ConfigError(f"{name} must be an integer >= {minimum}{bound}, not {value!r}")
    return value


def _number(value: object, name: str) -> float:
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
        raise ConfigError(f"{name} must be a positive number, not {value!r}")
    return float(value)


def _bool(value: object, name: str) -> bool:
    if type(value) is not bool:
        raise ConfigError(f"{name} must be true or false")
    return value


def _string(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"{name} must be a nonempty string")
    return value


def _expand(value: str) -> str:
    return value.replace("${USER}", account()).replace("$USER", account())


def _json_like(value: object, name: str) -> object:
    """TOML values that survive canonical JSON (no datetimes, no NaN or infinity)."""
    if isinstance(value, Mapping):
        return {str(key): _json_like(item, f"{name}.{key}") for key, item in value.items()}
    if isinstance(value, list):
        return [_json_like(item, f"{name}[]") for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        raise ConfigError(f"{name} must be finite (run specifications are canonical JSON)")
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise ConfigError(f"{name} has an unsupported TOML type {type(value).__name__}")


@dataclass(frozen=True)
class RunSection:
    """``[run]``: identity, backend and the user's entry point."""

    name: str
    backend: str = "torch"
    entry: str = "train.py:build_training"
    seed: int = 20261129

    @property
    def entry_module(self) -> str:
        """Importable module of the entry (``train.py`` -> ``train``)."""
        match = _ENTRY.fullmatch(self.entry)
        assert match is not None
        return match["target"].replace("/", ".")

    @property
    def entry_function(self) -> str:
        return self.entry.rsplit(":", 1)[1]

    @property
    def entry_point(self) -> str:
        """``module:function`` as recorded in the run specification."""
        return f"{self.entry_module}:{self.entry_function}"


@dataclass(frozen=True)
class SlurmSection:
    """``[slurm]``: the per-attempt allocation request."""

    nodes: int = 3
    gpus_per_node: int = 8
    exclusive: bool = True
    cpus_per_task: int = 152
    mem: str = "720G"
    tmp: str | None = None
    time: str | None = None
    signal_lead_s: int = DEFAULT_SIGNAL_LEAD_S

    @property
    def mem_bytes(self) -> int:
        return parse_size(self.mem, "[slurm] mem")

    @property
    def tmp_bytes(self) -> int:
        if self.tmp is None:
            raise ConfigError("[slurm] tmp is required: request local scratch explicitly (--tmp)")
        return parse_size(self.tmp, "[slurm] tmp")

    @property
    def time_s(self) -> int:
        if self.time is None:
            raise ConfigError("[slurm] time is required")
        return parse_slurm_time(self.time, "[slurm] time")


@dataclass(frozen=True)
class IndexSection:
    """``[data.index]``: where the run index lives and how ``airdream-train index`` builds it.

    ``builder = "module:function"`` replaces the format's own builder: it is called as
    ``builder(path, chunk=, index=<this table>, data=<[data.options]>, run_dir=)`` and returns the
    index SHA-256. AirDream reads ``catalogs`` (local catalog ``manifest`` + ``sha256``), ``split``
    and ``packs_per_source`` (0: every pack). TAR samples scan ``local_root``, a local mirror of
    ``archive_root``; ``source`` names the source, ``"{dir}"`` uses each shard's top directory.
    """

    path: str = "run-index.rpi"
    builder: str | None = None
    catalogs: tuple[Mapping[str, str], ...] = ()
    split: str = "train"
    packs_per_source: int = 0
    local_root: str | None = None
    source: str = "default"


@dataclass(frozen=True)
class DataSection:
    """``[data]``: pack format, archive root on Ceph and sampler geometry.

    ``units`` is the sampler units per device microbatch (``units * chunk == microbatch``).
    ``budget`` raises the scratch data budget above the design minimum
    ``(window + lookahead + streams) x (p95 pack size x 1.10 + 4 MiB)``.
    """

    format: str = "airdream"
    archive_root: str = ""
    index: IndexSection = field(default_factory=IndexSection)
    options: Mapping[str, Any] = field(default_factory=dict)
    window: int = 8
    lookahead: int = 9
    streams: int = 2
    chunk: int = 4
    units: int | None = None
    budget: int | None = None
    ring_depth: int = 8
    source_shares: Mapping[str, float] | None = None


@dataclass(frozen=True)
class TrainSection:
    """``[train]``: batch geometry and length; ``updates`` is the run's last optimizer update.

    ``trace = true`` records per-update sample-ID and input digests and the final state
    fingerprint on every rank (reproducibility checks; costs host time).
    """

    parallel: str = "hsdp"
    microbatch: int = 32
    accumulation: int = 2
    updates: int = 0
    checkpoint_every: int = 500
    trace: bool = False


@dataclass(frozen=True)
class CephSection:
    """``[ceph]``: Ceph rate caps shared by pack staging and checkpoint uploads."""

    node_cap_bps: int = MAX_NODE_BPS
    job_cap_bps: int = PUBLISHED_JOB_CAP_BPS
    quiet_p95_ms: float = 26.88
    capacity_source: str = DEFAULT_CAPACITY_SOURCE


@dataclass(frozen=True)
class CheckpointSection:
    """``[checkpoint]``: the owned Ceph project directory and the committed generations to keep.

    ``destination`` holds ``packages/``, ``attempts/<job>/``, ``logs/`` and ``runs/<name>/``
    (generation objects and manifests).
    """

    destination: str = ""
    keep: int = 2


@dataclass(frozen=True)
class RunConfig:
    """A parsed and checked ``run.toml``."""

    run: RunSection
    slurm: SlurmSection
    data: DataSection
    train: TrainSection
    ceph: CephSection
    checkpoint: CheckpointSection
    model: Mapping[str, Any]
    torch: Mapping[str, Any]
    jax: Mapping[str, Any]
    root: Path
    source: Path | None = None

    # -------------------------------------------------------------------- loading

    @classmethod
    def load(cls, path: str | Path) -> RunConfig:
        """Parse ``run.toml``; the run directory is its parent."""
        path = Path(path).absolute()
        try:
            data = tomllib.loads(path.read_text())
        except tomllib.TOMLDecodeError as error:
            raise ConfigError(f"{path}: {error}") from error
        return cls.from_dict(data, root=path.parent, source=path)

    @classmethod
    def from_dict(cls, data: Mapping, *, root: str | Path, source: Path | None = None) -> RunConfig:
        """Build a configuration from parsed TOML; ``root`` resolves relative paths."""
        unknown = sorted(set(data) - {"run", "slurm", "data", "train", "ceph", "checkpoint", "model",
                                      "torch", "jax"})
        if unknown:
            raise ConfigError(f"unknown tables: {', '.join(unknown)}")
        run = _table(data, "run", {item.name for item in fields(RunSection)})
        slurm = _table(data, "slurm", {item.name for item in fields(SlurmSection)})
        data_table = _table(data, "data", {item.name for item in fields(DataSection)})
        train = _table(data, "train", {item.name for item in fields(TrainSection)})
        ceph = _table(data, "ceph", {item.name for item in fields(CephSection)})
        checkpoint = _table(data, "checkpoint", {item.name for item in fields(CheckpointSection)})
        index = data_table.pop("index", {})
        if not isinstance(index, Mapping):
            raise ConfigError("[data.index] must be a table")
        index = _table({"data.index": index}, "data.index", {item.name for item in fields(IndexSection)})
        model = data.get("model", {})
        if not isinstance(model, Mapping):
            raise ConfigError("[model] must be a table")
        torch_table = _table(data, "torch", TORCH_OPTIONS)
        jax_table = _table(data, "jax", JAX_OPTIONS)
        if "name" not in run:
            raise ConfigError("[run] name is required")
        if "catalogs" in index:
            catalogs = index["catalogs"]
            if not isinstance(catalogs, list) or any(not isinstance(row, Mapping) for row in catalogs):
                raise ConfigError("[data.index] catalogs must be a list of {manifest, sha256} tables")
            index["catalogs"] = tuple(dict(row) for row in catalogs)
        for key in ("options", "source_shares"):
            if key in data_table and data_table[key] is not None:
                if not isinstance(data_table[key], Mapping):
                    raise ConfigError(f"[data] {key} must be a table")
                data_table[key] = _json_like(dict(data_table[key]), f"[data] {key}")
        if "budget" in data_table:
            data_table["budget"] = parse_size(data_table["budget"], "[data] budget", default_unit="M")
        config = cls(
            run=RunSection(**run), slurm=SlurmSection(**slurm),
            data=DataSection(index=IndexSection(**index), **data_table), train=TrainSection(**train),
            ceph=CephSection(**ceph), checkpoint=CheckpointSection(**checkpoint),
            model=_json_like(dict(model), "[model]"), torch=dict(torch_table), jax=dict(jax_table),
            root=Path(root).absolute(), source=source,
        )
        config.check()
        return config

    def with_updates(self, updates: int | None = None, checkpoint_every: int | None = None) -> RunConfig:
        """A copy with a different run length or checkpoint cadence (CLI overrides)."""
        train = replace(self.train, updates=updates if updates is not None else self.train.updates,
                        checkpoint_every=checkpoint_every if checkpoint_every is not None
                        else self.train.checkpoint_every)
        result = replace(self, train=train)
        result.check()
        return result

    # ----------------------------------------------------------------- validation

    def check(self) -> None:
        """Schema and consistency checks that apply to every run, including ``local``."""
        run, data, train = self.run, self.data, self.train
        if not isinstance(run.name, str) or _IDENTIFIER.fullmatch(run.name) is None or len(run.name) > 100:
            raise ConfigError("[run] name must match [A-Za-z0-9][A-Za-z0-9._-]* (at most 100 characters)")
        if run.backend not in ("torch", "jax"):
            raise ConfigError("[run] backend must be 'torch' or 'jax'")
        if not isinstance(run.entry, str) or _ENTRY.fullmatch(run.entry) is None:
            raise ConfigError("[run] entry must be 'file.py:function' or 'module:function'")
        _int(run.seed, "[run] seed", minimum=0)
        slurm = self.slurm
        _int(slurm.nodes, "[slurm] nodes")
        _int(slurm.gpus_per_node, "[slurm] gpus_per_node")
        _int(slurm.cpus_per_task, "[slurm] cpus_per_task")
        _bool(slurm.exclusive, "[slurm] exclusive")
        _int(slurm.signal_lead_s, "[slurm] signal_lead_s")
        parse_size(slurm.mem, "[slurm] mem")
        if slurm.tmp is not None:
            parse_size(slurm.tmp, "[slurm] tmp")
        if slurm.time is not None:
            parse_slurm_time(slurm.time, "[slurm] time")
        _string(data.format, "[data] format")
        _string(data.archive_root, "[data] archive_root")
        if not self.archive_root.is_absolute():
            raise ConfigError("[data] archive_root must be an absolute path")
        for name, minimum in (("window", 1), ("lookahead", 0), ("streams", 1), ("chunk", 1), ("ring_depth", 2)):
            _int(getattr(data, name), f"[data] {name}", minimum=minimum)
        if data.units is not None:
            _int(data.units, "[data] units")
        if data.source_shares is not None and (
            not data.source_shares or any(type(v) not in (int, float) or v <= 0 for v in data.source_shares.values())
        ):
            raise ConfigError("[data] source_shares must map sources to positive weights")
        index = data.index
        _string(index.path, "[data.index] path")
        if index.builder is not None and (
            not isinstance(index.builder, str) or re.fullmatch(r"[A-Za-z_][\w.]*:[A-Za-z_]\w*", index.builder) is None
        ):
            raise ConfigError("[data.index] builder must be 'module:function'")
        if index.split not in ("train", "validation"):
            raise ConfigError("[data.index] split must be 'train' or 'validation'")
        _int(index.packs_per_source, "[data.index] packs_per_source", minimum=0)
        for row in index.catalogs:
            if set(row) != {"manifest", "sha256"}:
                raise ConfigError("[data.index] catalogs entries need exactly manifest and sha256")
        if train.parallel not in ("ddp", "hsdp"):
            raise ConfigError("[train] parallel must be 'ddp' or 'hsdp'")
        _int(train.microbatch, "[train] microbatch")
        _int(train.accumulation, "[train] accumulation")
        _int(train.updates, "[train] updates (the run's last optimizer update)")
        _int(train.checkpoint_every, "[train] checkpoint_every")
        _bool(train.trace, "[train] trace")
        if train.microbatch % data.chunk:
            raise ConfigError(f"[train] microbatch {train.microbatch} is not a multiple of [data] chunk {data.chunk}")
        if self.units * data.chunk != train.microbatch:
            raise ConfigError("[data] units x chunk must equal [train] microbatch")
        ceph = self.ceph
        _int(ceph.node_cap_bps, "[ceph] node_cap_bps")
        _int(ceph.job_cap_bps, "[ceph] job_cap_bps")
        _number(ceph.quiet_p95_ms, "[ceph] quiet_p95_ms")
        _string(ceph.capacity_source, "[ceph] capacity_source")
        _string(self.checkpoint.destination, "[checkpoint] destination")
        if not self.destination.is_absolute():
            raise ConfigError("[checkpoint] destination must be an absolute path")
        _int(self.checkpoint.keep, "[checkpoint] keep")
        if self.run.backend == "torch":
            lead = self.torch.get("count_lead", 2)
            if type(lead) is not int or lead < 1:
                raise ConfigError("[torch] count_lead must be an integer >= 1")
            if data.ring_depth <= lead + 1:
                raise ConfigError(f"[data] ring_depth must exceed [torch] count_lead + 1 = {lead + 1}")
        else:
            if "deterministic_ops" in self.jax:
                _bool(self.jax["deterministic_ops"], "[jax] deterministic_ops")
            if "metrics_interval" in self.jax:
                _int(self.jax["metrics_interval"], "[jax] metrics_interval")
        timeout = (self.torch if self.run.backend == "torch" else self.jax).get("input_timeout_s")
        if timeout is not None:
            _number(timeout, "input_timeout_s")

    def violations(self) -> list[str]:
        """Cluster-rule violations of the Slurm request (empty when the run may be submitted)."""
        problems: list[str] = []
        slurm = self.slurm
        if slurm.nodes > MAX_NODES:
            problems.append(f"[slurm] nodes {slurm.nodes} exceeds the {MAX_NODES} train nodes (gpu02-gpu07)")
        if slurm.gpus_per_node > FULL_NODE_GPUS:
            problems.append(f"[slurm] gpus_per_node must be at most {FULL_NODE_GPUS}")
        if slurm.cpus_per_task > FULL_NODE_CPUS:
            problems.append(f"[slurm] cpus_per_task must be at most {FULL_NODE_CPUS}")
        memory = slurm.mem_bytes
        if memory == 0:
            problems.append("[slurm] mem must never be 0 (--mem=0 reserves all node memory)")
        elif memory > MAX_MEMORY_BYTES:
            problems.append(f"[slurm] mem {slurm.mem} exceeds the 740G maximum")
        elif memory <= BOOTSTRAP_MEMORY_BYTES:
            problems.append(f"[slurm] mem must exceed the {format_bytes(BOOTSTRAP_MEMORY_BYTES)} bootstrap step")
        if slurm.tmp is None:
            problems.append("[slurm] tmp is required: request local scratch explicitly (--tmp)")
        elif slurm.tmp_bytes <= 0:
            problems.append("[slurm] tmp must be positive")
        if slurm.time is None:
            problems.append("[slurm] time is required")
        else:
            seconds = slurm.time_s
            limit = SINGLE_NODE_MAX_TIME_S if slurm.nodes == 1 else MAX_TIME_S
            if seconds <= 0 or seconds > limit:
                problems.append(f"[slurm] time {slurm.time} must be positive and at most {limit // 86400} days")
            elif slurm.signal_lead_s >= seconds:
                problems.append("[slurm] signal_lead_s must be shorter than the time limit")
        if slurm.exclusive and (slurm.gpus_per_node != FULL_NODE_GPUS or slurm.cpus_per_task != FULL_NODE_CPUS):
            problems.append("exclusive production placement uses whole nodes: gpus_per_node = 8 and "
                            "cpus_per_task = 152")
        if not slurm.exclusive and slurm.gpus_per_node == FULL_NODE_GPUS and slurm.cpus_per_task == FULL_NODE_CPUS:
            problems.append("a whole-node request must set exclusive = true")
        ceph = self.ceph
        if ceph.node_cap_bps > MAX_NODE_BPS:
            problems.append("[ceph] node_cap_bps exceeds the 500 MB/s per-node limit")
        if ceph.job_cap_bps > PUBLISHED_JOB_CAP_BPS:
            problems.append(f"[ceph] job_cap_bps exceeds the administrator-published {PUBLISHED_JOB_CAP_BPS} B/s; "
                            "only the administrator may raise it")
        if ceph.job_cap_bps < slurm.nodes:
            problems.append("[ceph] job_cap_bps must provide at least one byte per second per node")
        user_root = PurePosixPath("/data") / account()
        destination = PurePosixPath(self.destination)
        if not destination.is_relative_to(user_root) or destination == user_root or ".." in destination.parts:
            problems.append(f"[checkpoint] destination must be an owned project directory below {user_root}/")
        archive = PurePosixPath(self.archive_root)
        if not archive.is_relative_to("/data") or ".." in archive.parts:
            problems.append("[data] archive_root must be on Ceph (/data/...) so every node can stage from it")
        return problems

    # -------------------------------------------------------------- derived values

    @property
    def units(self) -> int:
        """Sampler units per device microbatch."""
        return self.data.units if self.data.units is not None else self.train.microbatch // self.data.chunk

    @property
    def archive_root(self) -> Path:
        """``[data] archive_root`` with ``$USER`` expanded."""
        return Path(_expand(self.data.archive_root))

    @property
    def destination(self) -> Path:
        """``[checkpoint] destination`` with ``$USER`` expanded."""
        return Path(_expand(self.checkpoint.destination))

    def path(self, value: str | os.PathLike[str]) -> Path:
        """Resolve a run-directory-relative path."""
        candidate = Path(_expand(str(value)))
        return candidate if candidate.is_absolute() else self.root / candidate

    @property
    def index_path(self) -> Path:
        return self.path(self.data.index.path)

    @property
    def backend_options(self) -> dict[str, Any]:
        """The ``[torch]`` or ``[jax]`` table of the selected backend."""
        return dict(self.torch if self.run.backend == "torch" else self.jax)

    @property
    def scratch_budget_bytes(self) -> int:
        """Pinned scratch budget per node: ``--tmp`` minus Slurm metadata and bootstrap control files."""
        return self.slurm.tmp_bytes - SCRATCH_RESERVE_BYTES

    @property
    def memory_budget_bytes(self) -> int:
        """Training step memory per node: the grant minus the bootstrap step."""
        return self.slurm.mem_bytes - BOOTSTRAP_MEMORY_BYTES

    def data_budget(self, p95_pack_bytes: int, *, total_pack_bytes: int = 0, pack_count: int = 0) -> int:
        """Scratch ledger bytes for packs and their preparation files."""
        data = self.data
        packs = data.window + data.lookahead + data.streams
        minimum = math.ceil(packs * (p95_pack_bytes * PREPARATION_FACTOR + PREPARATION_FLOOR_BYTES))
        if self.slurm.nodes == 1:
            # A single-node allocation must stage every pack before training.
            preloaded = math.ceil(total_pack_bytes * PREPARATION_FACTOR) + pack_count * PREPARATION_FLOOR_BYTES
            minimum = max(minimum, preloaded)
        return max(minimum, data.budget or 0)

    def sbatch_directives(self) -> list[str]:
        """``#SBATCH`` lines of the rendered batch script (signal without ``B:``)."""
        slurm = self.slurm
        lines = [
            f"--job-name={self.run.name}",
            "--partition=train",
            f"--nodes={slurm.nodes}",
            "--ntasks-per-node=1",
            f"--gres=gpu:{slurm.gpus_per_node}",
            f"--cpus-per-task={slurm.cpus_per_task}",
            f"--mem={slurm.mem}",
            f"--tmp={slurm.tmp}",
            f"--time={slurm.time}",
            f"--signal=USR1@{slurm.signal_lead_s}",
        ]
        if slurm.exclusive:
            lines.append("--exclusive")
        if slurm.nodes == 1:
            lines += ["--ntasks=1", "--no-requeue", "--export=ALL", "--chdir=/",
                      "--output=/scratch/jobs/%j/slurm.out", "--error=/scratch/jobs/%j/slurm.err"]
        else:
            logs = self.destination / "logs"
            lines += ["--no-requeue", "--export=NONE", "--chdir=/", f"--output={logs}/%j.out", f"--error={logs}/%j.err"]
        return [f"#SBATCH {line}" for line in lines]


@dataclass(frozen=True)
class ScratchPlan:
    """Peak scratch use per node: ``env + code + data + checkpoint + caches + 5% headroom <= --tmp``."""

    tmp_bytes: int
    environment_bytes: int
    code_bytes: int
    data_bytes: int
    cache_bytes: int
    output_bytes: int
    headroom_bytes: int
    checkpoint_bytes: int
    estimated: bool

    @property
    def fits(self) -> bool:
        return self.checkpoint_bytes > 0

    def lines(self) -> list[str]:
        """Printable breakdown."""
        note = " (environment estimated; `package` measures it)" if self.estimated else ""
        rows = [("environment (archive + expanded)", self.environment_bytes),
                ("code and index (archive + expanded)", self.code_bytes),
                ("data budget (packs + preparation)", self.data_bytes),
                ("caches", self.cache_bytes), ("outputs", self.output_bytes),
                ("headroom (5%)", self.headroom_bytes),
                ("checkpoint space (remainder)", self.checkpoint_bytes)]
        width = max(len(name) for name, _ in rows)
        return [f"  {name:<{width}}  {format_bytes(value):>12}" for name, value in rows] + [
            f"  {'--tmp':<{width}}  {format_bytes(self.tmp_bytes):>12}{note}"]


def scratch_plan(config: RunConfig, *, p95_pack_bytes: int, environment_bytes: int | None = None,
                 code_bytes: int = 0, total_pack_bytes: int = 0, pack_count: int = 0) -> ScratchPlan:
    """Split ``--tmp`` by the design formula; ``environment_bytes`` counts archive plus expansion."""
    estimated = environment_bytes is None
    environment = 24 * 1024**3 if environment_bytes is None else environment_bytes
    tmp = config.slurm.tmp_bytes
    data = config.data_budget(p95_pack_bytes, total_pack_bytes=total_pack_bytes, pack_count=pack_count)
    headroom = math.ceil(tmp * HEADROOM)
    checkpoint = tmp - environment - code_bytes - data - CACHE_BYTES - OUTPUT_BYTES - headroom
    return ScratchPlan(tmp, environment, code_bytes, data, CACHE_BYTES, OUTPUT_BYTES, headroom, checkpoint, estimated)
