# SPDX-License-Identifier: MIT
# Maintained by AirDream group, Institute for AI Industry Research (AIR), Tsinghua University.
"""The AirDream pack format: LeRobot v3 TAR packs decoded into the robot sample schema."""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path

import numpy as np

from ...core.index import PackRecord
from ...core.sampler import Unit
from ...core.staging import scratch_path
from ...pipeline.format import Reserve
from ...pipeline.schema import SampleSchema
from .decoder import ContinuousDecoder, DecoderCache
from .planner import PreparedPlanner
from .prepare import PreparedPack, prepare_lerobot_pack
from .profile import DEFAULT_PROFILE, SOURCES, RobotProfile, SourceProfile

__all__ = ["LeRobotFormat", "LeRobotReader"]

_DECODERS: DecoderCache | None = None


def _decoders() -> DecoderCache:
    global _DECODERS
    if _DECODERS is None:
        _DECODERS = DecoderCache()
    return _DECODERS


class LeRobotReader:
    """Reader of one prepared LeRobot pack; holds the TAR descriptor while the pack is leased."""

    def __init__(self, planner: PreparedPlanner, pack: PackRecord, tar_path: Path, prepared_dir: Path) -> None:
        self.pack = pack
        self.planner = planner
        self.prepared = PreparedPack(prepared_dir, tar_path, pack.sha256)
        self._fd = os.open(scratch_path(tar_path), os.O_RDONLY | os.O_NOFOLLOW)
        self._decoder = ContinuousDecoder(_decoders())

    def valid_targets(self, unit: Unit) -> int:
        """Valid action cells of the unit."""
        return self.planner.valid_targets(unit, self.prepared)

    def decode(self, unit: Unit, out: Mapping[str, np.ndarray]) -> dict[str, int]:
        """Plan and decode one unit into pre-filled rows."""
        plan = self.planner.plan_unit(unit, self.prepared)
        return self._decoder.decode_unit(plan, self.prepared, out, self._fd)

    def close(self) -> None:
        """Close the TAR descriptor, the memory maps and this pack's cached decoders."""
        if self._fd >= 0:
            os.close(self._fd)
            self._fd = -1
        self.prepared.close()
        self._decoder.cache.evict(self.pack.sha256)


class LeRobotFormat:
    """:class:`~airdream_train.pipeline.format.PackFormat` for AirDream LeRobot v3 packs.

    ``profile`` overrides fields of :data:`DEFAULT_PROFILE`; ``sources`` adds or
    replaces :data:`SOURCES` entries keyed by the run index's pack source. Both
    accept plain mappings so they can come from ``run.toml``.
    """

    name = "airdream"

    def __init__(self, profile: RobotProfile | Mapping | None = None,
                 sources: Mapping[str, SourceProfile | Mapping] | None = None) -> None:
        if profile is None:
            self.profile = DEFAULT_PROFILE
        elif isinstance(profile, RobotProfile):
            self.profile = profile
        else:
            self.profile = RobotProfile(**{**DEFAULT_PROFILE.to_dict(), **dict(profile)})
        self.sources = dict(SOURCES)
        for key, value in (sources or {}).items():
            self.sources[key] = value if isinstance(value, SourceProfile) else SourceProfile.from_dict(value)
        self._schema = self.profile.schema()

    def __getstate__(self) -> dict:
        return {"profile": self.profile, "sources": self.sources}

    def __setstate__(self, state: dict) -> None:
        self.profile = state["profile"]
        self.sources = state["sources"]
        self._schema = self.profile.schema()

    def schema(self) -> SampleSchema:
        return self._schema

    def source(self, name: str) -> SourceProfile:
        """The contract of one source; raise for an unknown source."""
        try:
            return self.sources[name]
        except KeyError:
            raise ValueError(f"no source profile for {name!r}; pass it in the format's sources option") from None

    def prepare(self, pack: PackRecord, tar_path: Path, out_dir: Path, reserve: Reserve) -> None:
        """Read the pack's metadata and sample tables once and write its prepared arrays."""
        prepare_lerobot_pack(pack, tar_path, self.source(pack.source), out_dir, reserve,
                             output_dim=self.profile.state_dim)

    def open(self, pack: PackRecord, tar_path: Path, prepared_dir: Path) -> LeRobotReader:
        return LeRobotReader(PreparedPlanner(self.profile), pack, tar_path, prepared_dir)
