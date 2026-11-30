# SPDX-License-Identifier: MIT
# Maintained by AirDream group, Institute for AI Industry Research (AIR), Tsinghua University.
"""Compact, digest-pinned run index of packs and their segment ranges, and pack assignment.

File layout: an 8-byte magic, one fixed-size record per segment, the canonical
JSON metadata (packs, chunk, exclusions, generator) and an 8-byte metadata
length. The file's SHA-256 is the index digest. Samples are never listed one by
one: each segment contributes one range and prefix sums map a unit to a segment.
"""

from __future__ import annotations

import hashlib
import heapq
import io
import json
import os
import struct
import tempfile
from collections import defaultdict
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path, PurePosixPath
from typing import BinaryIO

import numpy as np

from .. import generator_tag
from .digest import canonical_json, require_sha256, verify_stream
from .staging import scratch_path

__all__ = [
    "SEGMENT_DTYPE",
    "Assignment",
    "PackRecord",
    "PackSegments",
    "RunIndex",
    "Segment",
    "assign_packs",
    "build_index",
]

MAGIC = b"ADI\x01\r\n\x1a\n"
FOOTER = struct.Struct("<Q")
INDEX_VERSION = 1
UINT64_MAX = (1 << 64) - 1
MAX_LOOKUP_HINTS = 4_000_000
SEGMENT_DTYPE = np.dtype([
    ("segment_id", "<u8"),
    ("start", "<u8"),
    ("count", "<u8"),
    ("stride", "<u4"),
    ("member_start", "<u8"),
    ("member_count", "<u4"),
    ("unit_end", "<u8"),
])


def _unsigned(value: object, name: str, *, minimum: int = 0, maximum: int = UINT64_MAX) -> None:
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError(f"{name} must be an integer in [{minimum}, {maximum}]")


@dataclass(frozen=True, slots=True)
class Segment:
    """``count`` eligible samples ``start, start + stride, ...`` of segment ``segment_id``.

    ``member_start`` and ``member_count`` index the pack's member table when a
    format needs it. Segment IDs are unique within their pack.
    """

    segment_id: int
    start: int
    count: int
    stride: int = 1
    member_start: int = 0
    member_count: int = 0


@dataclass(frozen=True, slots=True)
class PackRecord:
    """One pack row. ``relative_path`` is relative to the authorized archive root."""

    pack_id: str
    relative_path: str
    size: int
    sha256: str
    source: str
    segment_start: int = 0
    segment_count: int = 0
    sample_count: int = 0
    unit_count: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.pack_id, str) or not self.pack_id.strip() or "\x00" in self.pack_id:
            raise ValueError("pack ID must be a nonempty string")
        if not isinstance(self.source, str) or not self.source.strip():
            raise ValueError("source must be a nonempty string")
        if not isinstance(self.relative_path, str):
            raise TypeError("pack path must be a string")
        path = PurePosixPath(self.relative_path)
        if (path == PurePosixPath(".") or path.is_absolute() or ".." in path.parts
                or "\x00" in self.relative_path):
            raise ValueError("pack path must be relative to the authorized archive root")
        _unsigned(self.size, "pack size", minimum=1)
        require_sha256(self.sha256)
        for name in ("segment_start", "segment_count", "sample_count", "unit_count"):
            _unsigned(getattr(self, name), name)


@dataclass(frozen=True, slots=True)
class PackSegments:
    """Input row for the index builders: a pack and its eligible segments in order."""

    pack: PackRecord
    segments: Iterable[Segment] = field(default_factory=tuple)


def _exclusions(ids: Iterable[str]) -> frozenset[str]:
    if isinstance(ids, str):
        raise TypeError("excluded pack IDs must be a collection of strings")
    values = tuple(ids)
    if any(not isinstance(value, str) or not value.strip() for value in values):
        raise ValueError("invalid excluded pack ID")
    exclusions = frozenset(values)
    if len(exclusions) != len(values):
        raise ValueError("duplicate excluded pack ID")
    return exclusions


def _segment_rows(segments: Iterable[Segment], chunk: int, totals: list[int]) -> Iterator[tuple]:
    seen: set[int] = set()
    for segment in segments:
        _unsigned(segment.segment_id, "segment ID")
        if segment.segment_id in seen:
            raise ValueError(f"duplicate segment ID in pack: {segment.segment_id}")
        seen.add(segment.segment_id)
        _unsigned(segment.start, "sample start")
        _unsigned(segment.count, "sample count", minimum=1)
        _unsigned(segment.stride, "sample stride", minimum=1, maximum=(1 << 32) - 1)
        _unsigned(segment.member_start, "first member row")
        _unsigned(segment.member_count, "member row count", maximum=(1 << 32) - 1)
        if segment.start + (segment.count - 1) * segment.stride > UINT64_MAX:
            raise ValueError(f"sample range exceeds uint64 for segment {segment.segment_id}")
        if segment.member_start + segment.member_count > UINT64_MAX:
            raise ValueError(f"member range exceeds uint64 for segment {segment.segment_id}")
        totals[0] += segment.count
        totals[1] += (segment.count + chunk - 1) // chunk
        if totals[0] > UINT64_MAX or totals[1] >= (1 << 63):
            raise ValueError(f"pack cardinality exceeds index limits at segment {segment.segment_id}")
        yield (
            segment.segment_id, segment.start, segment.count, segment.stride,
            segment.member_start, segment.member_count, totals[1],
        )


def _write_index(
    stream: BinaryIO, packs: Iterable[PackSegments], chunk: int, exclude: Iterable[str],
) -> str:
    _unsigned(chunk, "chunk", minimum=1, maximum=(1 << 32) - 1)
    exclusions = _exclusions(exclude)
    digest = hashlib.sha256()
    records = []
    seen: set[str] = set()
    segment_start = 0
    stream.write(MAGIC)
    digest.update(MAGIC)
    for row in packs:
        pack = row.pack
        if pack.pack_id in exclusions:
            raise ValueError(f"excluded pack supplied to the index builder: {pack.pack_id}")
        if pack.pack_id in seen:
            raise ValueError(f"duplicate pack ID: {pack.pack_id}")
        seen.add(pack.pack_id)
        totals = [0, 0]
        table = np.fromiter(_segment_rows(row.segments, chunk, totals), dtype=SEGMENT_DTYPE)
        if not len(table):
            continue
        pack = replace(pack, segment_start=segment_start, segment_count=len(table),
                       sample_count=totals[0], unit_count=totals[1])
        records.append(asdict(pack))
        segment_start += len(table)
        block = memoryview(table).cast("B")
        stream.write(block)
        digest.update(block)
    if not records:
        raise ValueError("run index has no eligible packs")
    metadata_fields: dict[str, object] = {
        "chunk": chunk, "generator": generator_tag(), "packs": records, "version": INDEX_VERSION,
    }
    if exclusions:
        metadata_fields["excluded_pack_ids"] = sorted(exclusions)
    metadata = canonical_json(metadata_fields)
    footer = FOOTER.pack(len(metadata))
    stream.write(metadata)
    stream.write(footer)
    digest.update(metadata)
    digest.update(footer)
    return digest.hexdigest()


def build_index(
    path: str | Path, packs: Iterable[PackSegments], *, chunk: int = 1, exclude: Iterable[str] = (),
) -> str:
    """Stream an index to ``path`` with bounded memory and return its SHA-256.

    ``packs`` come in catalog order after eligibility rules were applied. Packs
    without eligible segments are omitted. ``exclude`` records pack IDs that the
    catalog withheld on purpose; they are also never assigned.
    """
    target = scratch_path(path)
    with tempfile.NamedTemporaryFile(dir=target.parent, prefix=f".{target.name}.", delete=False) as temp:
        partial = Path(temp.name)
        try:
            digest = _write_index(temp, packs, chunk, exclude)
            temp.flush()
            os.fsync(temp.fileno())
            temp.close()
            os.replace(partial, target)
        finally:
            partial.unlink(missing_ok=True)
    return digest


class RunIndex:
    """Packs plus a flat, read-only segment table, pinned by the digest of its encoding."""

    def __init__(self, payload: bytes | memoryview, metadata: bytes, digest: str) -> None:
        data = json.loads(metadata)
        if not isinstance(data, dict) or data.get("version") != INDEX_VERSION:
            raise ValueError("unsupported run index version")
        if not isinstance(data.get("generator"), str) or not data["generator"]:
            raise ValueError("run index lacks its generator")
        chunk = data["chunk"]
        _unsigned(chunk, "chunk", minimum=1, maximum=(1 << 32) - 1)
        exclusions = _exclusions(data.get("excluded_pack_ids", ()))
        packs = [PackRecord(**row) for row in data["packs"]]
        if len(payload) % SEGMENT_DTYPE.itemsize:
            raise ValueError("invalid run index segment table")
        segments = np.frombuffer(payload, dtype=SEGMENT_DTYPE).copy()
        if not packs:
            raise ValueError("incomplete run index")
        offset = 0
        pack_ids: set[str] = set()
        for pack in packs:
            if (pack.pack_id in pack_ids or pack.pack_id in exclusions
                    or pack.segment_start != offset or not pack.segment_count):
                raise ValueError(f"invalid pack row: {pack.pack_id}")
            pack_ids.add(pack.pack_id)
            offset += pack.segment_count
            if offset > len(segments) or int(segments["unit_end"][offset - 1]) != pack.unit_count:
                raise ValueError(f"invalid segment range for pack {pack.pack_id}")
            rows = segments[pack.segment_start:offset]
            if int(rows["count"].sum()) != pack.sample_count:
                raise ValueError(f"invalid sample count for pack {pack.pack_id}")
        if offset != len(segments):
            raise ValueError("unassigned segment rows")
        if sum(pack.unit_count for pack in packs) > UINT64_MAX:
            raise ValueError("corpus unit count exceeds index limits")
        self._metadata = bytes(metadata)
        self.digest = digest
        self.generator: str = data["generator"]
        self.chunk: int = chunk
        self.packs: tuple[PackRecord, ...] = tuple(packs)
        self.segments = segments
        self.segments.flags.writeable = False
        self.excluded_pack_ids = exclusions
        self.pack_numbers = {pack.pack_id: number for number, pack in enumerate(self.packs)}
        self.unit_bases = np.empty(len(self.packs), dtype=np.uint64)
        self.unit_ends = np.empty(len(segments), dtype=np.uint64)
        base = 0
        for number, pack in enumerate(self.packs):
            selection = slice(pack.segment_start, pack.segment_start + pack.segment_count)
            self.unit_bases[number] = base
            np.add(segments["unit_end"][selection], np.uint64(base), out=self.unit_ends[selection])
            base += pack.unit_count
        bucket_width = (base + MAX_LOOKUP_HINTS - 1) // MAX_LOOKUP_HINTS
        self.unit_hint_shift = max(6, (bucket_width - 1).bit_length())
        bucket_count = ((base - 1) >> self.unit_hint_shift) + 1
        bucket_starts = np.arange(bucket_count, dtype=np.uint64) << np.uint64(self.unit_hint_shift)
        hint_dtype = np.uint32 if len(segments) <= 1 << 32 else np.uint64
        self.unit_hints = self.unit_ends.searchsorted(bucket_starts, side="right").astype(hint_dtype)
        for array in (self.unit_bases, self.unit_ends, self.unit_hints):
            array.flags.writeable = False

    @classmethod
    def _parse(cls, blob: bytes, digest: str) -> RunIndex:
        if len(blob) < len(MAGIC) + FOOTER.size or not blob.startswith(MAGIC):
            raise ValueError("unsupported run index version")
        metadata_size, = FOOTER.unpack_from(blob, len(blob) - FOOTER.size)
        metadata_start = len(blob) - FOOTER.size - metadata_size
        if metadata_start < len(MAGIC):
            raise ValueError("invalid index metadata offset")
        view = memoryview(blob)
        return cls(view[len(MAGIC):metadata_start], bytes(view[metadata_start:len(blob) - FOOTER.size]), digest)

    @classmethod
    def build(cls, packs: Iterable[PackSegments], *, chunk: int = 1, exclude: Iterable[str] = ()) -> RunIndex:
        """Build an index in memory; :meth:`write` stores the identical, digest-pinned bytes."""
        buffer = io.BytesIO()
        digest = _write_index(buffer, packs, chunk, exclude)
        return cls._parse(buffer.getvalue(), digest)

    @classmethod
    def load(cls, path: str | Path, expected_sha256: str) -> RunIndex:
        """Load and verify an index file against its pinned digest."""
        require_sha256(expected_sha256)
        with scratch_path(path).open("rb") as stream:
            verify_stream(stream, expected_sha256, "run index")
            blob = stream.read()
        return cls._parse(blob, expected_sha256)

    def to_bytes(self) -> bytes:
        """Return the exact encoding whose SHA-256 is :attr:`digest`."""
        body = MAGIC + memoryview(self.segments).cast("B").tobytes() + self._metadata
        return body + FOOTER.pack(len(self._metadata))

    def write(self, path: str | Path) -> str:
        """Atomically write the encoding to a local path and return its SHA-256."""
        target = scratch_path(path)
        blob = self.to_bytes()
        if hashlib.sha256(blob).hexdigest() != self.digest:
            raise RuntimeError("run index encoding changed in memory")
        with tempfile.NamedTemporaryFile(dir=target.parent, prefix=f".{target.name}.", delete=False) as temp:
            partial = Path(temp.name)
            try:
                temp.write(blob)
                temp.flush()
                os.fsync(temp.fileno())
                temp.close()
                os.replace(partial, target)
            finally:
                partial.unlink(missing_ok=True)
        return self.digest

    def pack(self, pack_id: str) -> PackRecord:
        """Return a pack row by ID."""
        return self.packs[self.pack_numbers[pack_id]]

    def pack_segments(self, pack_id: str) -> np.ndarray:
        """Return the segment rows of one pack (a read-only view)."""
        pack = self.pack(pack_id)
        return self.segments[pack.segment_start:pack.segment_start + pack.segment_count]

    def resolve_units(
        self, pack_numbers: np.ndarray, units: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Map per-pack unit offsets to (segment rows, first sample, sample count)."""
        global_units = self.unit_bases[pack_numbers] + units
        chunk = np.uint64(self.chunk)
        # Every coarse bucket stores its first segment. Most ranges cover a
        # bucket or overlap only its next segment, so search short ranges exactly.
        rows = self.unit_hints[global_units >> np.uint64(self.unit_hint_shift)].astype(np.intp)
        rows += global_units >= self.unit_ends[rows]
        unresolved = global_units >= self.unit_ends[rows]
        if unresolved.any():
            rows[unresolved] = self.unit_ends.searchsorted(global_units[unresolved], side="right")
        previous_ends = self.unit_ends[np.maximum(rows - 1, 0)]
        local_offsets = (global_units - np.where(rows == 0, np.uint64(0), previous_ends)) * chunk
        segments = self.segments[rows]
        first = segments["start"] + local_offsets * segments["stride"].astype(np.uint64)
        counts = np.minimum(chunk, segments["count"] - local_offsets)
        return rows, first, counts


@dataclass(frozen=True, slots=True)
class Assignment:
    """Disjoint pack IDs per logical node slot, pinned to one index digest and seed."""

    index_sha256: str
    seed: int
    slots: tuple[tuple[str, ...], ...]
    excluded_pack_ids: tuple[str, ...]
    generator: str = field(default_factory=generator_tag)

    def __post_init__(self) -> None:
        require_sha256(self.index_sha256)
        _unsigned(self.seed, "assignment seed")
        if not isinstance(self.generator, str) or not self.generator:
            raise ValueError("assignment lacks its generator")
        if not self.slots or any(not slot for slot in self.slots):
            raise ValueError("every logical slot needs at least one pack")
        ids = [pack_id for slot in self.slots for pack_id in slot]
        if any(not isinstance(pack_id, str) or not pack_id for pack_id in ids):
            raise ValueError("invalid assigned pack ID")
        if len(set(ids)) != len(ids) or set(ids).intersection(_exclusions(self.excluded_pack_ids)):
            raise ValueError("pack assignment is not disjoint")

    def to_dict(self) -> dict:
        """Return the JSON document whose canonical encoding defines :attr:`digest`."""
        return {
            "version": 1, "generator": self.generator, "index_sha256": self.index_sha256,
            "seed": self.seed, "slots": [list(slot) for slot in self.slots],
            "excluded_pack_ids": list(self.excluded_pack_ids),
        }

    @property
    def digest(self) -> str:
        """SHA-256 of the canonical JSON document."""
        return hashlib.sha256(canonical_json(self.to_dict())).hexdigest()

    @classmethod
    def from_dict(cls, data: Mapping, expected_sha256: str) -> Assignment:
        """Rebuild an assignment and verify it against its pinned digest."""
        require_sha256(expected_sha256)
        if data.get("version") != 1:
            raise ValueError("unsupported assignment version")
        assignment = cls(
            data["index_sha256"], data["seed"], tuple(tuple(slot) for slot in data["slots"]),
            tuple(data["excluded_pack_ids"]), data["generator"],
        )
        if assignment.digest != expected_sha256:
            raise ValueError("assignment digest mismatch")
        return assignment


def assign_packs(index: RunIndex, slots: int, seed: int, exclude: Iterable[str] = ()) -> Assignment:
    """Deal packs to ``slots`` logical nodes with stratified longest-processing-time balancing.

    Within each source, packs are dealt largest first (by eligible units) to the
    slot with the least units of that source, breaking ties by total units and
    slot number. The seed orders packs of equal size. ``exclude`` withholds packs
    in addition to the exclusions recorded in the index.
    """
    _unsigned(slots, "slots", minimum=1)
    _unsigned(seed, "assignment seed")
    requested = _exclusions(exclude)
    if requested.difference(index.pack_numbers, index.excluded_pack_ids):
        raise ValueError("excluded pack is absent from the index")
    exclusions = set(requested.union(index.excluded_pack_ids))
    sources: dict[str, list[PackRecord]] = defaultdict(list)
    for pack in index.packs:
        if pack.pack_id not in exclusions:
            sources[pack.source].append(pack)

    def tie(pack: PackRecord) -> bytes:
        return hashlib.sha256(canonical_json([seed, pack.pack_id])).digest()

    assigned: list[list[str]] = [[] for _ in range(slots)]
    total = [0] * slots
    for source in sorted(sources):
        loads = [(0, total[slot], slot) for slot in range(slots)]
        heapq.heapify(loads)
        for pack in sorted(sources[source], key=lambda pack: (-pack.unit_count, tie(pack))):
            load, _, slot = heapq.heappop(loads)
            assigned[slot].append(pack.pack_id)
            total[slot] += pack.unit_count
            heapq.heappush(loads, (load + pack.unit_count, total[slot], slot))
    return Assignment(index.digest, seed, tuple(tuple(slot) for slot in assigned), tuple(sorted(exclusions)))
