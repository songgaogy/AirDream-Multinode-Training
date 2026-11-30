# SPDX-License-Identifier: MIT
# Maintained by AirDream group, Institute for AI Industry Research (AIR), Tsinghua University.
"""Versioned, digest-pinned run specification and allocation-attempt identity.

A run specification is canonical JSON with exactly these fields::

    version                 1
    generator               airdream_train.generator_tag() of the writer
    run_id                  identifier [A-Za-z0-9][A-Za-z0-9._-]*
    backend                 "torch" | "jax"
    entry_point             "module:function" returning the user's training objects
    parallel                "ddp" | "hsdp"
    placement               {nodes, gpus_per_node}
    budgets                 {cpus_per_node, memory_bytes, scratch_bytes, pack_bytes, checkpoint_bytes}
    data                    {format, options, archive_root}
    index_sha256, assignment_sha256
    archives                {name: sha256} of other staged archives (may be empty)
    sampler                 {seed, W, L, S, C, units, source_shares}
    update                  {accumulation, microbatch}
    ceph                    {designed_read_capacity_bps, capacity_source, quiet_p95_ms[, job_cap_override_bps]}
    checkpoint_destination  durable checkpoint root

``units`` is the node batch in sampler units; ``microbatch`` the samples per
device and microbatch (``units / gpus_per_node * C``); ``accumulation`` the
microbatches per optimizer update. ``pack_bytes`` is the scratch ledger budget
for packs and their preparation files.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import re
from collections.abc import Mapping
from fractions import Fraction
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from .. import generator_tag
from .digest import canonical_json, require_sha256
from .index import Assignment, RunIndex
from .rates import rate_caps

if TYPE_CHECKING:
    from .sampler import Cursor, Sampler

__all__ = ["RUN_SPEC_VERSION", "RunAttempt", "RunSpec"]

RUN_SPEC_VERSION = 1
_FIELDS = {
    "version", "generator", "run_id", "backend", "entry_point", "parallel", "placement", "budgets",
    "data", "index_sha256", "assignment_sha256", "archives", "sampler", "update", "ceph",
    "checkpoint_destination",
}
_IDENTIFIER = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
_ENTRY_POINT = re.compile(r"[A-Za-z_][\w.]*:[A-Za-z_]\w*")


def _identifier(value: object, name: str) -> None:
    if not isinstance(value, str) or _IDENTIFIER.fullmatch(value) is None:
        raise ValueError(f"invalid {name}")


def _integer(value: object, name: str, minimum: int = 1) -> None:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


def _exact_fields(value: object, names: set[str], label: str) -> None:
    if not isinstance(value, Mapping) or value.keys() != names:
        raise ValueError(f"{label} requires fields {', '.join(sorted(names))}")


def _freeze(value: Any) -> Any:
    if isinstance(value, dict):
        return MappingProxyType({key: _freeze(item) for key, item in value.items()})
    if isinstance(value, list):
        return tuple(_freeze(item) for item in value)
    return value


def _thaw(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _thaw(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_thaw(item) for item in value]
    return value


class RunSpec:
    """An immutable run configuration whose digest is independent of JSON formatting.

    A missing ``generator`` is filled with the current tag when a spec is built
    from a mapping; a loaded file must already be canonical and complete.
    """

    def __init__(self, configuration: Mapping) -> None:
        document = _thaw(configuration)
        document.setdefault("generator", generator_tag())
        self._raw = canonical_json(document)
        data = json.loads(self._raw)
        _exact_fields(data, _FIELDS, "run specification")
        if type(data["version"]) is not int or data["version"] != RUN_SPEC_VERSION:
            raise ValueError("unsupported run specification version")
        if not isinstance(data["generator"], str) or not data["generator"]:
            raise ValueError("run specification lacks its generator")
        _identifier(data["run_id"], "run ID")
        if data["backend"] not in {"torch", "jax"}:
            raise ValueError("backend must be torch or jax")
        if not isinstance(data["entry_point"], str) or _ENTRY_POINT.fullmatch(data["entry_point"]) is None:
            raise ValueError("entry point must be module:function")
        if data["parallel"] not in {"ddp", "hsdp"}:
            raise ValueError("parallel mode must be ddp or hsdp")

        placement = data["placement"]
        _exact_fields(placement, {"nodes", "gpus_per_node"}, "placement")
        _integer(placement["nodes"], "nodes")
        _integer(placement["gpus_per_node"], "GPUs per node")

        budgets = data["budgets"]
        _exact_fields(budgets, {"cpus_per_node", "memory_bytes", "scratch_bytes", "pack_bytes",
                                "checkpoint_bytes"}, "budgets")
        for name, value in budgets.items():
            _integer(value, name)
        if budgets["pack_bytes"] + budgets["checkpoint_bytes"] > budgets["scratch_bytes"]:
            raise ValueError("pack and checkpoint budgets exceed the scratch budget")

        data_section = data["data"]
        _exact_fields(data_section, {"format", "options", "archive_root"}, "data")
        if not isinstance(data_section["format"], str) or not data_section["format"]:
            raise ValueError("data format name is required")
        if not isinstance(data_section["options"], dict):
            raise TypeError("data format options must be an object")
        root = data_section["archive_root"]
        if not isinstance(root, str) or not root.startswith("/") or "\x00" in root:
            raise ValueError("the archive root must be an absolute path")

        require_sha256(data["index_sha256"])
        require_sha256(data["assignment_sha256"])
        archives = data["archives"]
        if not isinstance(archives, dict):
            raise TypeError("archives must map names to SHA-256 digests")
        for name, digest in archives.items():
            if not name:
                raise ValueError("invalid archive name")
            require_sha256(digest)

        sampler = data["sampler"]
        _exact_fields(sampler, {"seed", "W", "L", "S", "C", "units", "source_shares"}, "sampler")
        for key in ("seed", "W", "L", "S", "C", "units"):
            _integer(sampler[key], key, minimum=0 if key in {"seed", "L"} else 1)
        shares = sampler["source_shares"]
        if shares is not None and (
            not isinstance(shares, dict) or not shares
            or any(not source or Fraction(str(weight)) <= 0 for source, weight in shares.items())
        ):
            raise ValueError("explicit source shares must be positive")
        update = data["update"]
        _exact_fields(update, {"accumulation", "microbatch"}, "update")
        for key, value in update.items():
            _integer(value, key)
        units, devices = sampler["units"], placement["gpus_per_node"]
        if units % devices:
            raise ValueError("sampler units must split evenly between the GPUs of a node")
        if update["microbatch"] != units // devices * sampler["C"]:
            raise ValueError("microbatch must equal units / gpus_per_node * C")

        ceph = data["ceph"]
        names = {"designed_read_capacity_bps", "capacity_source", "quiet_p95_ms"}
        if isinstance(ceph, dict) and "job_cap_override_bps" in ceph:
            names.add("job_cap_override_bps")
        _exact_fields(ceph, names, "ceph")
        rate_caps(placement["nodes"], ceph["designed_read_capacity_bps"],
                  job_cap_override_bps=ceph.get("job_cap_override_bps"))
        if not isinstance(ceph["capacity_source"], str) or not ceph["capacity_source"].strip():
            raise ValueError("the Ceph capacity source is required")
        quiet = ceph["quiet_p95_ms"]
        if type(quiet) not in {float, int} or not math.isfinite(quiet) or quiet <= 0:
            raise ValueError("quiet p95 must be positive")
        destination = data["checkpoint_destination"]
        if not isinstance(destination, str) or not destination or "\x00" in destination:
            raise ValueError("the checkpoint destination is required")
        self._data = _freeze(data)

    @property
    def digest(self) -> str:
        """SHA-256 of the canonical encoding."""
        return hashlib.sha256(self._raw).hexdigest()

    @property
    def data(self) -> Mapping:
        """Read-only view of the specification."""
        return self._data

    @property
    def run_id(self) -> str:
        return self._data["run_id"]

    @property
    def caps(self) -> tuple[float, float]:
        """(job, node) Ceph ceilings in bytes per second."""
        ceph = self.data["ceph"]
        return rate_caps(self.data["placement"]["nodes"], ceph["designed_read_capacity_bps"],
                         job_cap_override_bps=ceph.get("job_cap_override_bps"))

    def to_dict(self) -> dict:
        """Return a mutable copy of the specification."""
        return json.loads(self._raw)

    def to_bytes(self) -> bytes:
        """Return the canonical encoding."""
        return self._raw

    def write(self, path: str | Path) -> str:
        """Write the canonical encoding and return its SHA-256."""
        Path(path).write_bytes(self._raw)
        return self.digest

    @classmethod
    def load(cls, path: str | Path, expected_sha256: str) -> RunSpec:
        """Load a canonical specification and verify it against its pinned digest."""
        require_sha256(expected_sha256)
        blob = Path(path).read_bytes()
        if not hmac.compare_digest(hashlib.sha256(blob).hexdigest(), expected_sha256):
            raise ValueError("run specification digest mismatch")
        spec = cls(json.loads(blob))
        if spec._raw != blob:
            raise ValueError("run specification is not canonical JSON")
        return spec

    def sampler(self, index: RunIndex, assignment: Assignment, slot: int, *,
                cursor: Cursor | None = None) -> Sampler:
        """Build the pinned sampler of one node slot."""
        from .sampler import Sampler

        if index.digest != self.data["index_sha256"]:
            raise ValueError("run specification pins a different index")
        if assignment.digest != self.data["assignment_sha256"]:
            raise ValueError("run specification pins a different assignment")
        if len(assignment.slots) != self.data["placement"]["nodes"]:
            raise ValueError("assignment and node counts differ")
        settings = self.data["sampler"]
        shares = settings["source_shares"]
        return Sampler(
            index, assignment, slot=slot, seed=settings["seed"], window=settings["W"],
            lookahead=settings["L"], batch_units=settings["units"],
            batches_per_update=self.data["update"]["accumulation"], chunk=settings["C"],
            source_shares=None if shares is None else dict(shares), cursor=cursor,
        )


class RunAttempt:
    """Identify one allocation attempt without changing the pinned run digest."""

    def __init__(self, spec: RunSpec, attempt_id: str) -> None:
        _identifier(attempt_id, "attempt ID")
        self.run_id = spec.run_id
        self.attempt_id = attempt_id
        self.run_spec_sha256 = spec.digest

    @classmethod
    def create(cls, spec: RunSpec) -> RunAttempt:
        """Create an attempt with a random identifier."""
        return cls(spec, uuid4().hex)
