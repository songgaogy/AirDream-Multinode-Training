# SPDX-License-Identifier: MIT
# Maintained by AirDream group, Institute for AI Industry Research (AIR), Tsinghua University.
"""Toy pack formats for producer tests: a custom multi-segment format and a delaying wrapper.

``ToyFormat`` packs hold one member ``segment-<id>.bin`` per segment with
``int32`` rows of three values. Preparation records member offsets in a JSON
table. A sample's ``value`` is its stored row, ``tag`` is ``segment * 1000 +
sample`` and ``weight`` a float derived from both; the valid-target count of a
unit is twice its sample count, so loss normalization is visibly host-known.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import random
import tarfile
import time
from collections.abc import Mapping
from pathlib import Path

import numpy as np

from airdream_train.core.index import PackRecord, PackSegments, RunIndex, Segment
from airdream_train.core.members import Member, MemberTable, pread_member
from airdream_train.core.sampler import Unit
from airdream_train.pipeline.format import PackFormat, PackReader, Reserve
from airdream_train.pipeline.schema import Field, SampleSchema

__all__ = ["DelayedFormat", "ToyFormat", "toy_values", "write_toy_packs"]

TOY_SCHEMA = SampleSchema((
    Field("value", (3,), "int32", -1),
    Field("tag", (), "int64", -7),
    Field("weight", (2,), "float32", float("nan")),
))


def toy_values(pack_number: int, segment_id: int, length: int) -> np.ndarray:
    """Stored rows of one toy segment."""
    base = np.arange(length * 3, dtype=np.int32).reshape(length, 3)
    return base + np.int32(pack_number * 100_000 + segment_id * 1_000)


def write_toy_packs(root: Path, layout: Mapping[str, list[list[int]]], *, chunk: int = 1,
                    start: int = 1, stride: int = 2) -> tuple[RunIndex, list[PackRecord]]:
    """Write packs ``<source>-<n>.tar`` whose segments have the given lengths; return the index.

    Each segment's eligible samples are ``start, start + stride, ...`` within its rows.
    """
    rows = []
    number = 0
    for source, packs in layout.items():
        for ordinal, lengths in enumerate(packs):
            pack_id = f"{source}-{ordinal:02d}"
            path = root / f"{pack_id}.tar"
            with tarfile.open(path, "w", format=tarfile.USTAR_FORMAT) as archive:
                for segment_id, length in enumerate(lengths):
                    payload = toy_values(number, segment_id, length).tobytes()
                    info = tarfile.TarInfo(f"segment-{segment_id}.bin")
                    info.size = len(payload)
                    archive.addfile(info, io.BytesIO(payload))
            record = PackRecord(pack_id, path.name, path.stat().st_size,
                                hashlib.sha256(path.read_bytes()).hexdigest(), source)
            segments = [Segment(segment_id, start, (length - start + stride - 1) // stride, stride)
                        for segment_id, length in enumerate(lengths) if length > start]
            rows.append(PackSegments(record, segments))
            number += 1
    index = RunIndex.build(rows, chunk=chunk)
    return index, list(index.packs)


class _ToyReader:
    def __init__(self, pack: PackRecord, tar_path: Path, prepared_dir: Path) -> None:
        table = json.loads((prepared_dir / "members.json").read_bytes())
        if table["sha256"] != pack.sha256:
            raise ValueError("toy preparation belongs to a different pack")
        self.members = {int(key): Member(pack.pack_id, *value) for key, value in table["members"].items()}
        self.fd = os.open(tar_path, os.O_RDONLY)

    def valid_targets(self, unit: Unit) -> int:
        return 2 * unit.count

    def decode(self, unit: Unit, out: Mapping[str, np.ndarray]) -> dict[str, int]:
        member = self.members[unit.segment_id]
        for row, sample in enumerate(unit.samples()):
            pread_member(self.fd, member, memoryview(out["value"][row]), sample * 12)
            out["tag"][row] = unit.segment_id * 1000 + sample
            out["weight"][row] = (sample / 4, unit.segment_id + 0.25)
        return {"toy_samples": unit.count}

    def close(self) -> None:
        if self.fd >= 0:
            os.close(self.fd)
            self.fd = -1


class ToyFormat:
    """A custom :class:`PackFormat` over multi-segment toy packs."""

    name = "toy"

    def schema(self) -> SampleSchema:
        return TOY_SCHEMA

    def prepare(self, pack: PackRecord, tar_path: Path, out_dir: Path, reserve: Reserve) -> None:
        members = MemberTable.from_tar(tar_path, pack.pack_id)
        table = {
            "sha256": pack.sha256,
            "members": {member.member_path.removeprefix("segment-").removesuffix(".bin"):
                        [member.member_path, member.offset_data, member.size] for member in members},
        }
        encoded = json.dumps(table).encode()
        reserve(len(encoded) + 4096)
        (out_dir / "members.json").write_bytes(encoded)

    def open(self, pack: PackRecord, tar_path: Path, prepared_dir: Path) -> PackReader:
        return _ToyReader(pack, tar_path, prepared_dir)


class _DelayedReader:
    def __init__(self, inner: PackReader, seed: int, maximum_s: float) -> None:
        self.inner = inner
        self.seed = seed
        self.maximum_s = maximum_s

    def valid_targets(self, unit: Unit) -> int:
        return self.inner.valid_targets(unit)

    def decode(self, unit: Unit, out: Mapping[str, np.ndarray]) -> object:
        key = f"{self.seed}:{unit.pack_id}:{unit.segment_id}:{unit.start}:{unit.pass_index}:{os.getpid()}"
        time.sleep(random.Random(key).uniform(0, self.maximum_s))
        return self.inner.decode(unit, out)

    def close(self) -> None:
        self.inner.close()


class DelayedFormat:
    """Wrap a format so every decode sleeps a seeded random time (worker-timing perturbation)."""

    def __init__(self, inner: PackFormat, seed: int, maximum_s: float = 0.004) -> None:
        self.inner = inner
        self.seed = seed
        self.maximum_s = maximum_s
        self.name = f"delayed-{inner.name}"

    def schema(self) -> SampleSchema:
        return self.inner.schema()

    def prepare(self, pack: PackRecord, tar_path: Path, out_dir: Path, reserve: Reserve) -> None:
        self.inner.prepare(pack, tar_path, out_dir, reserve)

    def open(self, pack: PackRecord, tar_path: Path, prepared_dir: Path) -> PackReader:
        return _DelayedReader(self.inner.open(pack, tar_path, prepared_dir), self.seed, self.maximum_s)
