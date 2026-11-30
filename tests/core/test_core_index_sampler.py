# SPDX-License-Identifier: MIT
# Maintained by AirDream group, Institute for AI Industry Research (AIR), Tsinghua University.
"""Run index, pack assignment, deterministic sampler, cursors and the run specification."""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict

import numpy as np
import pytest

import airdream_train
from airdream_train.core.index import (
    Assignment,
    PackRecord,
    PackSegments,
    RunIndex,
    Segment,
    assign_packs,
    build_index,
)
from airdream_train.core.rates import rate_caps
from airdream_train.core.sampler import Cursor, Sampler
from airdream_train.core.spec import RunAttempt, RunSpec


def make_index(tmp_path, sources, *, chunk=1):
    rows = []
    expected = {}
    next_segment = 0
    for source, pack_lengths in sources.items():
        for pack_index, lengths in enumerate(pack_lengths):
            pack_id = f"{source}/{pack_index}"
            pack = PackRecord(pack_id, pack_id + ".tar", 1024, hashlib.sha256(pack_id.encode()).hexdigest(), source)
            segments = []
            for length in lengths:
                segment = Segment(next_segment, 3, length, 2, next_segment * 3, 3)
                segments.append(segment)
                expected[pack_id, segment.segment_id] = set(range(3, 3 + 2 * length, 2))
                next_segment += 1
            rows.append(PackSegments(pack, segments))
    path = tmp_path / "index.bin"
    digest = build_index(path, rows, chunk=chunk)
    return RunIndex.load(path, digest), expected


def test_index_round_trips_in_memory_and_on_disk(tmp_path):
    index, _ = make_index(tmp_path, {"alpha": [[13, 16], [27]], "beta": [[12]]}, chunk=4)
    assert index.chunk == 4 and index.generator == airdream_train.generator_tag()
    assert [(pack.sample_count, pack.unit_count) for pack in index.packs] == [(29, 8), (27, 7), (12, 3)]
    rows = [PackSegments(pack, [Segment(int(row["segment_id"]), int(row["start"]), int(row["count"]),
                                        int(row["stride"]), int(row["member_start"]), int(row["member_count"]))
                                for row in index.pack_segments(pack.pack_id)])
            for pack in index.packs]
    memory = RunIndex.build(rows, chunk=4)
    assert memory.digest == index.digest and memory.to_bytes() == (tmp_path / "index.bin").read_bytes()
    copy = tmp_path / "copy.bin"
    assert memory.write(copy) == index.digest
    assert RunIndex.load(copy, index.digest).packs == index.packs
    with pytest.raises(ValueError, match="digest mismatch"):
        RunIndex.load(copy, "0" * 64)
    with pytest.raises(ValueError, match="duplicate segment ID"):
        RunIndex.build([PackSegments(index.packs[0], [Segment(1, 0, 2), Segment(1, 5, 2)])])
    with pytest.raises(ValueError, match="no eligible packs"):
        RunIndex.build([PackSegments(index.packs[0], [])])


def test_pack_windows_cover_every_sample_once_per_source_pass(tmp_path):
    index, ranges = make_index(tmp_path, {
        "alpha": [[13, 16], [27], [1, 8], [4, 1, 2]],
        "beta": [[12], [5, 2], [4, 4], [7]],
    }, chunk=4)
    assignment = assign_packs(index, 1, 0)
    sampler = Sampler(index, assignment, slot=0, seed=362, window=4, batch_units=15, chunk=4)
    observed: dict = defaultdict(Counter)
    all_expected: dict = defaultdict(set)
    for (pack_id, segment_id), samples in ranges.items():
        for sample in samples:
            all_expected[index.pack(pack_id).source].add((pack_id, segment_id, sample))
    for _ in range(26):
        for unit in sampler.plan_batch():
            assert 1 <= unit.count <= index.chunk
            assert set(unit.samples()) <= ranges[unit.pack_id, unit.segment_id]
            assert (unit.member_start, unit.member_count) == (unit.segment_id * 3, 3)
            for sample in unit.samples():
                observed[unit.source, unit.pass_index][unit.pack_id, unit.segment_id, sample] += 1
        sampler.commit_update()
    for source, samples in all_expected.items():
        for pass_index in range(3):
            assert observed[source, pass_index] == Counter(samples)
    with pytest.raises(ValueError, match="differs from the run index chunk"):
        Sampler(index, assignment, slot=0, seed=1, chunk=2)


def test_lpt_slots_are_disjoint_and_the_seed_breaks_ties(tmp_path):
    index, _ = make_index(tmp_path, {"alpha": [[100], [90], [50], [11]], "beta": [[24], [15], [7], [6]]})
    assignment = assign_packs(index, 2, 5)
    assert Assignment.from_dict(json.loads(json.dumps(assignment.to_dict())), assignment.digest) == assignment
    assert assignment.slots[0] == ("alpha/0", "alpha/3", "beta/0")
    assert assignment.slots[1] == ("alpha/1", "alpha/2", "beta/1", "beta/2", "beta/3")
    assert assignment.generator == airdream_train.generator_tag()
    seen = []
    for slot in range(2):
        sampler = Sampler(index, assignment, slot=slot, seed=541, window=4, batch_units=10)
        samples = set()
        for _ in range(30):
            batch = sampler.plan_batch()
            assert list(batch.device_slice(0, 2)) + list(batch.device_slice(1, 2)) == list(batch)
            for unit in batch:
                samples.update((unit.pack_id, unit.segment_id, sample) for sample in unit.samples())
            sampler.commit_update()
        assert len(samples) == sum(index.pack(pack).sample_count for pack in assignment.slots[slot])
        seen.append(samples)
    assert not seen[0] & seen[1]

    equal, _ = make_index(tmp_path, {"same": [[10]] * 8})
    orders = {assign_packs(equal, 2, seed).slots for seed in range(8)}
    assert len(orders) > 1
    assert assign_packs(equal, 2, 3) == assign_packs(equal, 2, 3)


def test_exclusions_are_recorded_and_never_assigned(tmp_path):
    bad = PackRecord("abc/pack-000062", "abc/bad.tar", 100, "0" * 64, "ABC")
    valid = PackRecord("valid", "abc/valid.tar", 100, "1" * 64, "ABC")
    other = PackRecord("other", "abc/other.tar", 100, "2" * 64, "ABC")
    with pytest.raises(ValueError, match="excluded pack supplied"):
        RunIndex.build([PackSegments(bad, [Segment(0, 0, 7)])], exclude=[bad.pack_id])
    index = RunIndex.build([PackSegments(valid, [Segment(1, 0, 10)]), PackSegments(other, [Segment(1, 0, 3)])],
                           exclude=[bad.pack_id])
    assert index.excluded_pack_ids == {bad.pack_id}
    assignment = assign_packs(index, 1, 0, exclude=["other"])
    assert assignment.slots == (("valid",),)
    assert assignment.excluded_pack_ids == (bad.pack_id, "other")
    with pytest.raises(ValueError, match="absent from the index"):
        assign_packs(index, 1, 0, exclude=["missing"])


def test_source_passes_resume_from_the_committed_optimizer_update(tmp_path):
    index, _ = make_index(tmp_path, {"a": [[2], [5]], "b": [[19], [12], [9], [37]]})
    assignment = assign_packs(index, 1, 0)
    settings = {"slot": 0, "seed": 230, "window": 4, "lookahead": 4, "batch_units": 11,
                "batches_per_update": 2, "source_shares": {"a": 80, "b": 20}}
    sampler = Sampler(index, assignment, **settings)
    with pytest.raises(ValueError, match="incomplete batch plans"):
        sampler.commit_update()
    for _ in range(6):
        sampler.plan_batch()
    with pytest.raises(ValueError, match="expected optimizer update 1"):
        sampler.commit_update(2)
    first = sampler.commit_update(1)
    cursor = sampler.commit_update(2)
    assert (first.batch_index, cursor.batch_index) == (2, 4)
    assert len({row.pass_index for row in cursor.sources}) > 1
    serialized = json.loads(json.dumps(cursor.to_dict()))
    assert len(json.dumps(serialized)) < 4096
    resumed = Sampler.restore(index, assignment, cursor=Cursor.from_dict(serialized), **settings)
    uninterrupted = Sampler(index, assignment, **settings)
    for _ in range(cursor.batch_index):
        uninterrupted.plan_batch()
    assert resumed.window_refs() == uninterrupted.window_refs()
    assert resumed.stage_order() == uninterrupted.stage_order()
    for _ in range(24):
        assert list(resumed.plan_batch()) == list(uninterrupted.plan_batch())
        assert resumed.stage_order() == uninterrupted.stage_order()
    with pytest.raises(ValueError, match="update boundary"):
        Sampler.restore(index, assignment, cursor=Cursor.from_dict({**serialized, "batch_index": 3}), **settings)
    with pytest.raises(ValueError, match="configuration mismatch"):
        Sampler.restore(index, assignment, cursor=cursor, **{**settings, "seed": 231})


def test_weighted_units_entered_over_exactly_1000_pack_entries(tmp_path):
    index, _ = make_index(tmp_path, {"a": [[4], [7], [5], [6]], "b": [[1], [2], [3]], "c": [[7], [11], [2], [3], [4]]})
    counts = {"a": 4, "b": 3, "c": 5}
    targets = {"a": .55, "b": .31, "c": .14}
    sampler = Sampler(index, assign_packs(index, 1, 0), slot=0, seed=1937, window=4, batch_units=1,
                      source_shares=targets)
    cursor = sampler.committed_cursor
    while sum(row.pass_index * counts[row.source] + row.next_pack for row in cursor.sources) < 1000:
        before = sampler.stage_order()
        sampler.plan_batch()
        cursor = sampler.commit_update()
        assert set(sampler.window_refs()) - set(before) == set()
    total_units = sum(row.units_entered for row in cursor.sources)
    for row in cursor.sources:
        share = row.units_entered / total_units
        assert abs(share - targets[row.source]) / targets[row.source] < .01


def test_plans_depend_only_on_seed_slot_and_batch_index(tmp_path):
    index, _ = make_index(tmp_path, {"a": [[40], [33]], "b": [[25], [61]]}, chunk=2)
    assignment = assign_packs(index, 1, 0)

    def plans(seed):
        sampler = Sampler(index, assignment, slot=0, seed=seed, window=2, batch_units=7)
        return [np.stack([plan.pack_numbers.astype(np.int64), plan.starts.astype(np.int64)])
                for plan in (sampler.plan_batch() for _ in range(12))]

    assert all(np.array_equal(a, b) for a, b in zip(plans(5), plans(5), strict=True))
    assert not all(np.array_equal(a, b) for a, b in zip(plans(5), plans(6), strict=True))


def _spec_document(tmp_path, index, assignment):
    return {
        "version": 1, "run_id": "cpu-fixture", "backend": "torch", "entry_point": "example.model:build_training",
        "parallel": "hsdp", "placement": {"nodes": 2, "gpus_per_node": 8},
        "budgets": {"cpus_per_node": 152, "memory_bytes": 700 << 30, "scratch_bytes": 1 << 40,
                    "pack_bytes": 800 << 30, "checkpoint_bytes": 100 << 30},
        "data": {"format": "airdream", "options": {"profile": {"action_horizon": 16}},
                 "archive_root": "/data/project/archives"},
        "index_sha256": index.digest, "assignment_sha256": assignment.digest, "archives": {"env.tar.zst": "1" * 64},
        "sampler": {"seed": 47, "W": 4, "L": 4, "S": 2, "C": 2, "units": 16, "source_shares": None},
        "update": {"accumulation": 2, "microbatch": 4},
        "ceph": {"designed_read_capacity_bps": 2_000_000_000, "capacity_source": "synthetic test capacity",
                 "quiet_p95_ms": 26.88},
        "checkpoint_destination": str(tmp_path / "checkpoint"),
    }


def test_run_spec_pins_geometry_assignment_and_index(tmp_path):
    index, _ = make_index(tmp_path, {"alpha": [[10], [7]], "beta": [[8]]}, chunk=2)
    assignment = assign_packs(index, 2, 0)
    document = _spec_document(tmp_path, index, assignment)
    spec_path = tmp_path / "run-spec.json"
    digest = RunSpec(document).write(spec_path)
    spec = RunSpec.load(spec_path, digest)
    assert spec.data["generator"] == airdream_train.generator_tag()
    assert spec.caps == (660_000_000, 330_000_000)
    assert rate_caps(4, 12_000_000_000) == (2_000_000_000, 500_000_000)
    assert RunAttempt(spec, "attempt-a").run_spec_sha256 == RunAttempt(spec, "attempt-b").run_spec_sha256
    sampler = spec.sampler(index, assignment, 0)
    assert (sampler.batch_units, sampler.batches_per_update, sampler.chunk) == (16, 2, 2)
    with pytest.raises(ValueError, match="different assignment"):
        spec.sampler(index, Assignment(index.digest, 0, assignment.slots[::-1], ()), 0)
    with pytest.raises(ValueError, match="digest mismatch"):
        RunSpec.load(spec_path, "0" * 64)
    spec_path.write_bytes(json.dumps(spec.to_dict(), indent=1).encode())
    with pytest.raises(ValueError, match="canonical"):
        RunSpec.load(spec_path, hashlib.sha256(spec_path.read_bytes()).hexdigest())
    for change, message in (
        ({"update": {"accumulation": 2, "microbatch": 3}}, "microbatch must equal"),
        ({"budgets": {**document["budgets"], "pack_bytes": 2 << 40}}, "exceed the scratch budget"),
        ({"backend": "reference"}, "backend"),
        ({"parallel": "fsdp"}, "parallel"),
        ({"entry_point": "no colon"}, "entry point"),
        ({"extra": 1}, "requires fields"),
    ):
        with pytest.raises(ValueError, match=message):
            RunSpec({**document, **change})
    document["ceph"] = {"designed_read_capacity_bps": None, "job_cap_override_bps": 500_000_000,
                        "capacity_source": "explicit fixture cap", "quiet_p95_ms": 26.88}
    assert RunSpec(document).caps == (500_000_000, 250_000_000)
