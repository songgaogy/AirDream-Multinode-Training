# SPDX-License-Identifier: MIT
# Maintained by AirDream group, Institute for AI Industry Research (AIR), Tsinghua University.
"""Deterministic node-local sampler: source streams, a bounded pack window and committed cursors.

Each slot keeps one stream per source with its own pass counter and a seeded
permutation of the slot's packs. The window holds ``W`` packs; a batch draws
packs in proportion to their remaining units, then each chosen pack's next unit
from its own seeded permutation. Output depends only on the seed, the slot and
the batch index, never on staging timing.
"""

from __future__ import annotations

import hashlib
from collections import defaultdict
from collections.abc import Iterator, Mapping
from dataclasses import asdict, dataclass
from fractions import Fraction

import numpy as np

from .digest import canonical_json
from .index import Assignment, RunIndex

__all__ = ["BatchPlan", "Cursor", "PackVisit", "Sampler", "SourcePosition", "Unit", "WindowPosition"]


def _seed(*parts: object) -> int:
    return int.from_bytes(hashlib.sha256(canonical_json(parts)).digest()[:16], "little")


def _rng(*parts: object) -> np.random.Generator:
    return np.random.Generator(np.random.PCG64(_seed(*parts)))


@dataclass(frozen=True, slots=True)
class PackVisit:
    """One pass of a source stream through one pack; leases are counted per visit."""

    pack_id: str
    source: str
    pass_index: int


@dataclass(frozen=True, slots=True)
class Unit:
    """``count`` consecutive samples ``start, start + stride, ...`` of one segment (the sampler's draw)."""

    pack_id: str
    source: str
    pass_index: int
    segment_id: int
    start: int
    count: int
    stride: int
    member_start: int
    member_count: int

    def samples(self) -> range:
        """Sample indexes of this unit within its segment."""
        return range(self.start, self.start + self.count * self.stride, self.stride)


@dataclass(frozen=True, slots=True)
class BatchPlan:
    """Resolved units of one node microbatch, as read-only column arrays."""

    batch_index: int
    index: RunIndex
    pack_numbers: np.ndarray
    pass_indices: np.ndarray
    segment_rows: np.ndarray
    starts: np.ndarray
    counts: np.ndarray

    def __post_init__(self) -> None:
        for column in (self.pack_numbers, self.pass_indices, self.segment_rows, self.starts, self.counts):
            column.flags.writeable = False

    def __len__(self) -> int:
        return len(self.pack_numbers)

    def __iter__(self) -> Iterator[Unit]:
        for pack_number, pass_index, segment_row, first, count in zip(
            self.pack_numbers, self.pass_indices, self.segment_rows, self.starts, self.counts,
        ):
            pack = self.index.packs[pack_number]
            row = self.index.segments[segment_row]
            yield Unit(
                pack.pack_id, pack.source, int(pass_index), int(row["segment_id"]), int(first), int(count),
                int(row["stride"]), int(row["member_start"]), int(row["member_count"]),
            )

    @property
    def pack_ids(self) -> tuple[str, ...]:
        """Distinct pack IDs referenced by this plan, in index order."""
        return tuple(self.index.packs[number].pack_id for number in np.unique(self.pack_numbers))

    def device_slice(self, local_device: int, device_count: int) -> BatchPlan:
        """Return the contiguous slice of units for one local device."""
        if device_count < 1 or not 0 <= local_device < device_count or len(self) % device_count:
            raise ValueError("the batch must split evenly into the requested device slices")
        count = len(self) // device_count
        selection = slice(local_device * count, (local_device + 1) * count)
        return BatchPlan(
            self.batch_index, self.index, self.pack_numbers[selection], self.pass_indices[selection],
            self.segment_rows[selection], self.starts[selection], self.counts[selection],
        )


@dataclass(frozen=True, slots=True)
class SourcePosition:
    """A source stream's pass counter, next pack in its permutation and units entered so far."""

    source: str
    pass_index: int
    next_pack: int
    units_entered: int


@dataclass(frozen=True, slots=True)
class WindowPosition:
    """A window pack visit and the next position in its unit permutation."""

    pack_id: str
    source: str
    pass_index: int
    next_unit: int


@dataclass(frozen=True, slots=True)
class Cursor:
    """The sampler state at a committed optimizer update (a few KB of JSON)."""

    configuration_sha256: str
    batch_index: int
    committed_updates: int
    sources: tuple[SourcePosition, ...]
    window: tuple[WindowPosition, ...]

    def to_dict(self) -> dict:
        """Return a JSON-compatible document."""
        return {
            "version": 1, "configuration_sha256": self.configuration_sha256,
            "batch_index": self.batch_index, "committed_updates": self.committed_updates,
            "sources": [asdict(source) for source in self.sources],
            "window": [asdict(pack) for pack in self.window],
        }

    @classmethod
    def from_dict(cls, data: Mapping) -> Cursor:
        """Rebuild a cursor from :meth:`to_dict` output; the sampler validates it on restore."""
        if data.get("version") != 1:
            raise ValueError("unsupported sampler cursor version")
        return cls(
            data["configuration_sha256"], data["batch_index"], data["committed_updates"],
            tuple(SourcePosition(**row) for row in data["sources"]),
            tuple(WindowPosition(**row) for row in data["window"]),
        )


@dataclass(slots=True)
class _WindowPack:
    pack_number: int
    visit: PackVisit
    permutation: np.ndarray
    next_unit: int = 0

    @property
    def remaining(self) -> int:
        return len(self.permutation) - self.next_unit


class Sampler:
    """Plan batches speculatively and acknowledge each optimizer update in order.

    A plan's batch index is zero-based. A committed cursor names the next plan
    to produce. Unit order and pack entry use independent keyed RNG streams.
    ``chunk`` (C) must equal the run index's chunk when given.
    """

    def __init__(
        self, index: RunIndex, assignment: Assignment, *, slot: int, seed: int,
        window: int = 32, lookahead: int = 4, batch_units: int = 32, batches_per_update: int = 1,
        chunk: int | None = None, source_shares: Mapping[str, int | float | str] | None = None,
        cursor: Cursor | None = None,
    ) -> None:
        if assignment.index_sha256 != index.digest:
            raise ValueError("assignment pins a different run index")
        if chunk is not None and chunk != index.chunk:
            raise ValueError(f"chunk {chunk} differs from the run index chunk {index.chunk}")
        for name, value, minimum in (
            ("slot", slot, 0), ("seed", seed, 0), ("window", window, 1), ("lookahead", lookahead, 0),
            ("batch_units", batch_units, 1), ("batches_per_update", batches_per_update, 1),
        ):
            if type(value) is not int or value < minimum:
                raise ValueError(f"invalid {name}")
        if slot >= len(assignment.slots):
            raise ValueError("logical slot is absent from the assignment")
        self.index = index
        self.slot = slot
        self.seed = seed
        self.chunk = index.chunk
        self.window_size = window
        self.lookahead = lookahead
        self.batch_units = batch_units
        self.batches_per_update = batches_per_update

        by_source: dict[str, list[str]] = defaultdict(list)
        for pack_id in assignment.slots[slot]:
            by_source[index.pack(pack_id).source].append(pack_id)
        self._by_source = {source: tuple(sorted(ids)) for source, ids in sorted(by_source.items())}
        if source_shares is None:
            weights = {
                source: Fraction(sum(index.pack(pack_id).unit_count for pack_id in ids))
                for source, ids in self._by_source.items()
            }
        else:
            known_sources = {index.pack(pack_id).source for ids in assignment.slots for pack_id in ids}
            if set(source_shares) != known_sources:
                raise ValueError("explicit source shares must cover the assigned sources")
            parsed = {source: Fraction(str(weight)) for source, weight in source_shares.items()}
            if any(weight <= 0 for weight in parsed.values()):
                raise ValueError("source shares must be positive")
            weights = {source: parsed[source] for source in self._by_source}

        total_weight = sum(weights.values())
        self.source_shares = {source: weight / total_weight for source, weight in weights.items()}
        self.configuration_sha256 = hashlib.sha256(canonical_json({
            "version": 1, "assignment": assignment.digest, "slot": slot, "seed": seed,
            "window": window, "lookahead": lookahead, "batch_units": batch_units,
            "batches_per_update": batches_per_update,
            "source_shares": {source: str(weight) for source, weight in self.source_shares.items()},
        })).hexdigest()
        self._positions = {source: SourcePosition(source, 0, 0, 0) for source in self._by_source}
        self._orders: dict[str, tuple[int, tuple[str, ...]]] = {}
        self._window: list[_WindowPack] = []
        self._pending: dict[int, Cursor] = {}
        self._batch_index = 0
        self._batch_rng = _rng(seed, "batch", slot)
        self._batch_rng_origin = self._batch_rng.bit_generator.state
        if cursor is None:
            for _ in range(self.window_size):
                self._window.append(self._window_pack(self._enter(self._positions, self._orders)))
            self._committed = self._snapshot(0)
        else:
            self._restore(cursor)

    @classmethod
    def restore(cls, index: RunIndex, assignment: Assignment, *, cursor: Cursor, **settings: object) -> Sampler:
        """Construct a sampler at a committed cursor with the same settings."""
        return cls(index, assignment, cursor=cursor, **settings)  # type: ignore[arg-type]

    def _source_order(self, source: str, pass_index: int, cache: dict) -> tuple[str, ...]:
        previous = cache.get(source)
        if previous is None or previous[0] != pass_index:
            packs = self._by_source[source]
            shuffled = _rng(self.seed, "source", self.slot, source, pass_index).permutation(len(packs))
            previous = (pass_index, tuple(packs[number] for number in shuffled))
            cache[source] = previous
        return previous[1]

    def _enter(self, positions: dict, cache: dict) -> PackVisit:
        source = min(positions, key=lambda key: (positions[key].units_entered / self.source_shares[key], key))
        position = positions[source]
        order = self._source_order(source, position.pass_index, cache)
        pack_id = order[position.next_pack]
        next_pack = position.next_pack + 1
        next_pass = position.pass_index
        if next_pack == len(order):
            next_pass += 1
            next_pack = 0
        positions[source] = SourcePosition(
            source, next_pass, next_pack, position.units_entered + self.index.pack(pack_id).unit_count,
        )
        return PackVisit(pack_id, source, position.pass_index)

    def _window_pack(self, visit: PackVisit, next_unit: int = 0) -> _WindowPack:
        number = self.index.pack_numbers[visit.pack_id]
        count = self.index.packs[number].unit_count
        if type(next_unit) is not int or not 0 <= next_unit < count:
            raise ValueError(f"invalid unit position in {visit.pack_id}")
        dtype = np.uint32 if count <= (1 << 32) else np.uint64
        units = np.arange(count, dtype=dtype)
        _rng(self.seed, "units", self.slot, visit.source, visit.pass_index, visit.pack_id).shuffle(units)
        return _WindowPack(number, visit, units, next_unit)

    @property
    def pack_ids(self) -> tuple[str, ...]:
        """Pack IDs assigned to this slot, grouped by source."""
        return tuple(pack_id for ids in self._by_source.values() for pack_id in ids)

    def window_refs(self) -> tuple[PackVisit, ...]:
        """Current window visits in window order."""
        return tuple(item.visit for item in self._window)

    def window_remaining_units(self) -> tuple[tuple[PackVisit, int], ...]:
        """Current window visits with their remaining unit counts."""
        return tuple((item.visit, item.remaining) for item in self._window)

    def stage_order(self) -> tuple[PackVisit, ...]:
        """Window visits followed by the next ``lookahead`` visits in entry order."""
        positions = self._positions.copy()
        cache = self._orders.copy()
        return self.window_refs() + tuple(self._enter(positions, cache) for _ in range(self.lookahead))

    @property
    def committed_cursor(self) -> Cursor:
        """The cursor of the last acknowledged update."""
        return self._committed

    def _snapshot(self, updates: int) -> Cursor:
        return Cursor(
            self.configuration_sha256, self._batch_index, updates, tuple(self._positions.values()),
            tuple(WindowPosition(item.visit.pack_id, item.visit.source, item.visit.pass_index, item.next_unit)
                  for item in self._window),
        )

    def _restore(self, cursor: Cursor) -> None:
        if cursor.configuration_sha256 != self.configuration_sha256:
            raise ValueError("cursor configuration mismatch")
        if (type(cursor.committed_updates) is not int or cursor.committed_updates < 0
                or type(cursor.batch_index) is not int
                or cursor.batch_index != cursor.committed_updates * self.batches_per_update):
            raise ValueError("cursor is not at a committed update boundary")
        if tuple(row.source for row in cursor.sources) != tuple(self._by_source):
            raise ValueError("cursor source set mismatch")
        for row in cursor.sources:
            source_packs = self._by_source[row.source]
            if (
                any(type(value) is not int or value < 0
                    for value in (row.pass_index, row.next_pack, row.units_entered))
                or row.next_pack >= len(source_packs)
            ):
                raise ValueError(f"invalid source position: {row.source}")
            order = self._source_order(row.source, row.pass_index, self._orders)
            pass_units = sum(self.index.pack(pack).unit_count for pack in source_packs)
            entered = pass_units * row.pass_index + sum(
                self.index.pack(pack).unit_count for pack in order[:row.next_pack]
            )
            if row.units_entered != entered:
                raise ValueError(f"cursor entered units disagree with pass position: {row.source}")
            self._positions[row.source] = row
        if len(cursor.window) != self.window_size:
            raise ValueError("cursor window size mismatch")
        seen: set[PackVisit] = set()
        units_in_window = 0
        for row in cursor.window:
            visit = PackVisit(row.pack_id, row.source, row.pass_index)
            source_position = self._positions.get(row.source)
            if (
                source_position is None or row.pack_id not in self._by_source[row.source]
                or type(row.pass_index) is not int or not 0 <= row.pass_index <= source_position.pass_index
                or visit in seen
            ):
                raise ValueError(f"invalid cursor pack visit: {visit}")
            if row.pass_index == source_position.pass_index:
                order = self._source_order(row.source, row.pass_index, self._orders)
                if row.pack_id not in order[:source_position.next_pack]:
                    raise ValueError(f"cursor pack has not entered its pass: {visit}")
            seen.add(visit)
            item = self._window_pack(visit, row.next_unit)
            units_in_window += item.remaining
            self._window.append(item)
        consumed = sum(row.units_entered for row in cursor.sources) - units_in_window
        if consumed != cursor.batch_index * self.batch_units:
            raise ValueError("cursor batch index disagrees with units consumed")
        self._batch_index = cursor.batch_index
        self._committed = cursor

    def plan_batch(self) -> BatchPlan:
        """Choose packs in proportion to their remaining units and resolve their next units."""
        if self._batch_index >= 1 << 64:
            raise OverflowError("the sampler exhausted its batch counter")
        rng = self._batch_rng
        rng.bit_generator.state = self._batch_rng_origin
        # Give each batch its own 2**64-step segment of the PCG64 sequence.
        rng.bit_generator.advance(self._batch_index << 64)
        pack_ids = np.empty(self.batch_units, dtype=np.uint32)
        pass_ids = np.empty(self.batch_units, dtype=np.uint64)
        units = np.empty(self.batch_units, dtype=np.uint64)
        offset = 0
        while offset < self.batch_units:
            remaining = np.array([item.remaining for item in self._window], dtype=np.int64)
            count = min(self.batch_units - offset, int(remaining.sum()))
            counts = rng.multivariate_hypergeometric(remaining, count)
            choices = np.repeat(np.arange(len(self._window), dtype=np.intp), counts)
            rng.shuffle(choices)
            exhausted = np.flatnonzero(remaining == counts)
            refill = None
            if exhausted.size:
                # A weighted draw without replacement matches the window until
                # the first exhaustion, at which point its replacement can compete.
                count, refill = min(
                    (int(np.flatnonzero(choices == label)[-1]) + 1, int(label))
                    for label in exhausted
                )
                choices = choices[:count]
                counts = np.bincount(choices, minlength=len(self._window))
            pack_numbers = np.fromiter((item.pack_number for item in self._window), dtype=np.uint32)
            pass_indices = np.fromiter((item.visit.pass_index for item in self._window), dtype=np.uint64)
            pack_ids[offset:offset + count] = pack_numbers[choices]
            pass_ids[offset:offset + count] = pass_indices[choices]
            order = offset + np.argsort(choices, kind="stable")
            start = 0
            for label, take in enumerate(counts):
                if not take:
                    continue
                item = self._window[label]
                stop = start + take
                positions = order[start:stop]
                new_position = item.next_unit + int(take)
                units[positions] = item.permutation[item.next_unit:new_position]
                item.next_unit = new_position
                start = stop
            if refill is not None:
                self._window.pop(refill)
                self._window.append(self._window_pack(self._enter(self._positions, self._orders)))
            offset += count
        segment_rows, first_samples, sample_counts = self.index.resolve_units(pack_ids, units)
        plan = BatchPlan(
            self._batch_index, self.index, pack_ids, pass_ids, segment_rows, first_samples, sample_counts,
        )
        self._batch_index += 1
        if self._batch_index % self.batches_per_update == 0:
            updates = self._batch_index // self.batches_per_update
            self._pending[updates] = self._snapshot(updates)
        return plan

    def commit_update(self, update: int | None = None) -> Cursor:
        """Acknowledge the next optimizer update, excluding later speculative plans."""
        expected = self._committed.committed_updates + 1
        if update is not None and (type(update) is not int or update != expected):
            raise ValueError(f"expected optimizer update {expected}")
        if expected not in self._pending:
            raise ValueError(f"optimizer update {expected} has incomplete batch plans")
        self._committed = self._pending.pop(expected)
        return self._committed
