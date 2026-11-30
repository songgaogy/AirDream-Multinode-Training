# SPDX-License-Identifier: MIT
# Maintained by AirDream group, Institute for AI Industry Research (AIR), Tsinghua University.
"""A small-scale index and sampler check that runs in seconds (the full geometry is a benchmark)."""

from __future__ import annotations

import time

from airdream_train.core.index import PackRecord, PackSegments, RunIndex, Segment, assign_packs, build_index
from airdream_train.core.sampler import Sampler

PACKS = 2_000
SEGMENTS_PER_PACK = 50
SAMPLES_PER_SEGMENT = 200
SOURCES = ("abc", "fastumi", "galaxea", "molmoact2")


def _rows():
    for pack in range(PACKS):
        base = pack * SEGMENTS_PER_PACK
        yield PackSegments(
            PackRecord(f"pack-{pack:05d}", f"scale/pack-{pack:05d}.tar", 4096, "0" * 64, SOURCES[pack % 4]),
            (Segment(local, 0, SAMPLES_PER_SEGMENT, 1, (base + local) * 3, 3) for local in range(SEGMENTS_PER_PACK)),
        )


def test_hundred_thousand_segments_index_and_plan_with_refills_quickly(tmp_path):
    started = time.perf_counter()
    path = tmp_path / "scale.index"
    digest = build_index(path, _rows(), chunk=4)
    index = RunIndex.load(path, digest)
    assert len(index.segments) == PACKS * SEGMENTS_PER_PACK
    assert sum(pack.sample_count for pack in index.packs) == PACKS * SEGMENTS_PER_PACK * SAMPLES_PER_SEGMENT
    assignment = assign_packs(index, 3, 17)
    assert {len(slot) for slot in assignment.slots} <= {666, 667, 668}
    sampler = Sampler(index, assignment, slot=1, seed=827, window=32, batch_units=4096, chunk=4)
    first_window = sampler.window_refs()
    units = 0
    for _ in range(60):
        plan = sampler.plan_batch()
        sampler.commit_update()
        units += len(plan)
        assert (plan.counts == 4).all()
    assert sampler.window_refs() != first_window
    assert units == 60 * 4096
    assert time.perf_counter() - started < 60
