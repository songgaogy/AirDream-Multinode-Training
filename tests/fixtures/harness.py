# SPDX-License-Identifier: MIT
# Maintained by AirDream group, Institute for AI Industry Research (AIR), Tsinghua University.
"""Build node producers on the test CPU grant and compare their loans with an in-process reference.

The reference replays the same sampler and decodes every unit with readers of
the same format opened in this process, so producer ordering, placement,
padding, masks and cursors are checked bitwise under any worker timing.
"""

from __future__ import annotations

import os
import shutil
import tempfile
from collections.abc import Callable, Mapping
from contextlib import ExitStack
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pytest

from airdream_train.core.index import Assignment, PackRecord, RunIndex, assign_packs
from airdream_train.core.rates import RateController
from airdream_train.core.sampler import Cursor, Sampler
from airdream_train.core.staging import PackStager
from airdream_train.pipeline.format import PackFormat, PackReader
from airdream_train.pipeline.producer import DomainPlacement, NodeProducer
from airdream_train.pipeline.ring import DeviceEndpoint, DeviceRingFormat

__all__ = ["Geometry", "Reference", "child_env", "compare_loans", "granted_cpus", "make_producer", "placement"]

SRC = Path(__file__).resolve().parents[2] / "src"


def child_env() -> dict[str, str]:
    """Environment for subprocesses that import the package from this checkout."""
    environment = dict(os.environ)
    paths = [str(SRC), *filter(None, environment.get("PYTHONPATH", "").split(os.pathsep))]
    environment["PYTHONPATH"] = os.pathsep.join(dict.fromkeys(paths))
    return environment


def granted_cpus(count: int = 4) -> tuple[int, ...]:
    cpus = tuple(sorted(os.sched_getaffinity(0)))[:count]
    if len(cpus) < count:
        pytest.skip(f"{count} granted CPUs are required")
    return cpus


def placement(devices: int = 2) -> tuple[tuple[DomainPlacement, ...], tuple[int, ...], tuple[int, ...]]:
    """Two NUMA-like domains (one device each) on four CPUs, plus planner and preparation CPUs."""
    cpus = granted_cpus()
    if devices == 1:
        domains = (DomainPlacement(0, (0,), (cpus[0],), ((cpus[2],), (cpus[3],))),)
    else:
        domains = (
            DomainPlacement(0, (0,), (cpus[0],), ((cpus[2],),)),
            DomainPlacement(1, tuple(range(1, devices)), (cpus[1],), ((cpus[3],),)),
        )
    return domains, (cpus[0],), (cpus[1],)


@dataclass
class Geometry:
    """Sampler and ring settings shared by a producer and its reference."""

    seed: int = 473
    window: int = 4
    lookahead: int = 4
    batch_units: int = 4
    accumulation: int = 2
    devices: int = 2
    ring_depth: int = 3
    plan_microbatches: int = 32
    source_shares: Mapping[str, int] | None = None
    slot: int = 0
    assignment_seed: int = 11
    extra: dict = field(default_factory=dict)

    def sampler(self, index: RunIndex, assignment: Assignment, cursor: Cursor | None = None) -> Sampler:
        return Sampler(index, assignment, slot=self.slot, seed=self.seed, window=self.window,
                       lookahead=self.lookahead, batch_units=self.batch_units,
                       batches_per_update=self.accumulation, source_shares=self.source_shares, cursor=cursor)

    def ring(self, fmt: PackFormat, index: RunIndex) -> DeviceRingFormat:
        units = self.batch_units // self.devices
        return DeviceRingFormat(fmt.schema(), self.accumulation, units, units * index.chunk)


def make_producer(
    fmt: PackFormat, index: RunIndex, archive_root: Path, scratch: Path, geometry: Geometry, *,
    cursor: Cursor | None = None, budget: int | None = None, slots: int = 1, **options: object,
) -> NodeProducer:
    """A producer over ``index`` staging from ``archive_root`` into a fresh scratch directory."""
    assignment = assign_packs(index, slots, geometry.assignment_seed)
    sampler = geometry.sampler(index, assignment, cursor)
    domains, planner, prep = placement(geometry.devices)
    total = sum(pack.size for pack in index.packs)
    stager = PackStager(archive_root, scratch, budget or 6 * total + (1 << 20),
                        RateController(1, 20_000_000_000), worker_cpus=planner)
    return NodeProducer(sampler, index.packs, stager, fmt, geometry.ring(fmt, index), domains,
                        planner_cpus=planner, prep_cpus=prep, ring_depth=geometry.ring_depth,
                        plan_microbatches=geometry.plan_microbatches, **options)


class Reference:
    """In-process decode of the same sampler plans with readers of the same format."""

    def __init__(self, fmt: PackFormat, index: RunIndex, archive_root: Path, geometry: Geometry, work: Path,
                 *, slots: int = 1) -> None:
        self.fmt = fmt
        self.index = index
        self.archive_root = archive_root
        self.geometry = geometry
        self.assignment = assign_packs(index, slots, geometry.assignment_seed)
        work.mkdir(parents=True, exist_ok=True)
        self._directory = Path(tempfile.mkdtemp(prefix="reference-", dir=work))
        self._readers: dict[str, PackReader] = {}

    def reader(self, pack: PackRecord) -> PackReader:
        if pack.pack_id not in self._readers:
            prepared = self._directory / pack.sha256
            prepared.mkdir()
            tar = self.archive_root / pack.relative_path
            self.fmt.prepare(pack, tar, prepared, lambda size: None)
            self._readers[pack.pack_id] = self.fmt.open(pack, tar, prepared)
        return self._readers[pack.pack_id]

    def updates(self, cursor: Cursor, count: int) -> tuple[list[list[dict]], Cursor]:
        """Per update and device: sample IDs, arrays, sample counts and valid targets; and the final cursor."""
        geometry = self.geometry
        sampler = geometry.sampler(self.index, self.assignment, cursor)
        units = geometry.batch_units // geometry.devices
        schema = self.fmt.schema()
        result = []
        for _ in range(count):
            devices = [{"ids": [], "arrays": schema.empty(geometry.accumulation, units * self.index.chunk),
                        "counts": [], "targets": 0} for _ in range(geometry.devices)]
            for micro in range(geometry.accumulation):
                plan = sampler.plan_batch()
                for device, expected in enumerate(devices):
                    ids, start = [], 0
                    for unit in plan.device_slice(device, geometry.devices):
                        reader = self.reader(self.index.pack(unit.pack_id))
                        rows = {name: array[micro, start:start + unit.count]
                                for name, array in expected["arrays"].items()}
                        reader.decode(unit, rows)
                        expected["targets"] += reader.valid_targets(unit)
                        ids.extend((unit.pack_id, unit.segment_id, sample, unit.pass_index)
                                   for sample in unit.samples())
                        start += unit.count
                    expected["ids"].append(tuple(ids))
                    expected["counts"].append(start)
            result.append(devices)
            sampler.commit_update()
        return result, sampler.committed_cursor

    def close(self) -> None:
        for reader in self._readers.values():
            reader.close()
        self._readers.clear()
        shutil.rmtree(self._directory, ignore_errors=True)


def _bitwise(left: np.ndarray, right: np.ndarray) -> bool:
    return left.shape == right.shape and left.dtype == right.dtype and np.array_equal(
        np.ascontiguousarray(left).view(np.uint8), np.ascontiguousarray(right).view(np.uint8))


def compare_loans(producer: NodeProducer, reference: Reference, updates: int, *,
                  via_endpoint: bool = True, inspect: Callable[[object], None] | None = None) -> list:
    """Consume ``updates`` from every device, assert bitwise equality and commit; return the sample IDs."""
    expected, cursor = reference.updates(producer.cursor, updates)
    captured = []
    with ExitStack() as stack:
        consumers = [stack.enter_context(producer.consumer(0))]
        for device in range(1, reference.geometry.devices):
            if via_endpoint:
                # Exercise the representation used by worker subprocesses.
                endpoint = DeviceEndpoint.from_dict(producer.endpoint(device).to_dict())
                consumers.append(stack.enter_context(endpoint.attach(producer.pack_ids)))
            else:
                consumers.append(stack.enter_context(producer.consumer(device)))
        for step in expected:
            for consumer, device in zip(consumers, step, strict=True):
                try:
                    loan = consumer.acquire(timeout=30)
                except RuntimeError:
                    producer.check_health()
                    raise
                assert loan.sample_ids == tuple(device["ids"])
                assert loan.anchor_counts == tuple(device["counts"])
                assert loan.valid_targets == device["targets"]
                for name, array in device["arrays"].items():
                    assert loan.arrays[name].flags.c_contiguous
                    assert _bitwise(loan.arrays[name], array), name
                if inspect is not None:
                    inspect(loan)
                captured.append(loan.sample_ids)
                loan.release()
            producer.commit_update()
    assert producer.cursor == cursor
    return captured
