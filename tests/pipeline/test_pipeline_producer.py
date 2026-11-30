# SPDX-License-Identifier: MIT
# Maintained by AirDream group, Institute for AI Industry Research (AIR), Tsinghua University.
"""NodeProducer on CPU: determinism under worker delays, resume, rolling input, leases and fail-fast."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import pytest
from fixtures.formats import DelayedFormat, ToyFormat, write_toy_packs
from fixtures.harness import Geometry, Reference, child_env, compare_loans, make_producer

from airdream_train.core.rates import RateController
from airdream_train.core.staging import DataBudgetExceeded, PackStager
from airdream_train.pipeline.producer import NodeProducerError

LAYOUT = {
    "alpha": [[13, 9], [17], [8, 8, 5], [21]],
    "beta": [[11], [6, 14], [19], [9, 9]],
}
SHARES = {"alpha": 3, "beta": 1}


def _packs(root: Path, chunk: int = 1):
    archive = root / "archive"
    archive.mkdir(parents=True, exist_ok=True)
    index, _ = write_toy_packs(archive, LAYOUT, chunk=chunk)
    return index, archive


def _geometry(**changes) -> Geometry:
    return Geometry(source_shares=SHARES, **changes)


def test_worker_delays_padding_poison_and_restart_are_bitwise_deterministic(tmp_path):
    index, archive = _packs(tmp_path, chunk=2)
    geometry = _geometry()
    reference = Reference(ToyFormat(), index, archive, geometry, tmp_path / "reference")
    try:
        producer = make_producer(DelayedFormat(ToyFormat(), seed=2), index, archive, tmp_path / "first",
                                 geometry, poison_released=True)
        with producer:
            left = compare_loans(producer, reference, 5)
            checkpoint = producer.cursor
            right = compare_loans(producer, reference, 6)
            snapshot = producer.snapshot(residency=True)
            assert snapshot["window_page_cache"]["resident_bytes"] > 0
            assert snapshot["plan_depth"] == 16
            assert snapshot["decode"]["toy_samples"] > 0
        producer = make_producer(DelayedFormat(ToyFormat(), seed=9), index, archive, tmp_path / "restart",
                                 geometry, cursor=checkpoint, poison_released=True)
        with producer:
            assert compare_loans(producer, reference, 6) == right
        producer = make_producer(DelayedFormat(ToyFormat(), seed=19), index, archive, tmp_path / "repeat", geometry)
        with producer:
            assert compare_loans(producer, reference, 11, via_endpoint=False) == left + right
    finally:
        reference.close()


@pytest.mark.parametrize("chunk", [1, 3])
def test_chunked_units_match_the_reference_and_resume(tmp_path, chunk):
    index, archive = _packs(tmp_path, chunk=chunk)
    geometry = _geometry(batch_units=6)
    reference = Reference(ToyFormat(), index, archive, geometry, tmp_path / "reference")
    try:
        with make_producer(ToyFormat(), index, archive, tmp_path / "first", geometry) as producer:
            assert producer.endpoint(0).format.units == 3
            assert producer.endpoint(0).format.microbatch == 3 * chunk
            compare_loans(producer, reference, 2)
            saved = producer.cursor
            uninterrupted = compare_loans(producer, reference, 2)
        with make_producer(DelayedFormat(ToyFormat(), seed=5), index, archive, tmp_path / "resumed", geometry,
                           cursor=saved) as producer:
            assert compare_loans(producer, reference, 2) == uninterrupted
    finally:
        reference.close()


def test_padding_rows_hold_each_field_fill(tmp_path):
    index, archive = _packs(tmp_path, chunk=4)
    geometry = _geometry(batch_units=2, accumulation=1)
    with make_producer(ToyFormat(), index, archive, tmp_path / "scratch", geometry) as producer:
        seen_padding = False
        with producer.consumer(0) as consumer, producer.consumer(1) as other:
            for _ in range(12):
                loans = [consumer.acquire(timeout=30), other.acquire(timeout=30)]
                for loan in loans:
                    count = loan.anchor_counts[0]
                    if count < 4:
                        seen_padding = True
                        assert np.all(loan.arrays["value"][0, count:] == -1)
                        assert np.all(loan.arrays["tag"][0, count:] == -7)
                        assert np.all(np.isnan(loan.arrays["weight"][0, count:]))
                    assert loan.valid_targets == 2 * count
                    loan.release()
                producer.commit_update()
        assert seen_padding


def test_rolling_input_stops_reads_and_refills_without_changing_samples(tmp_path):
    index, archive = _packs(tmp_path)
    geometry = _geometry(window=2, lookahead=1, ring_depth=1, plan_microbatches=2)
    reference = Reference(ToyFormat(), index, archive, geometry, tmp_path / "reference")
    try:
        with make_producer(ToyFormat(), index, archive, tmp_path / "scratch", geometry) as producer:
            producer.await_lookahead(timeout=30)
            producer.set_staging_enabled(False)
            producer.await_staging_idle(timeout=30)
            starting = producer.stager.snapshot()["bytes_transferred"]
            assert 0 < starting < sum(pack.size for pack in index.packs)
            compare_loans(producer, reference, 1)
            assert producer.stager.snapshot()["bytes_transferred"] == starting
            producer.set_staging_enabled(True)
            compare_loans(producer, reference, 9)
            producer.await_lookahead(timeout=30)
            assert producer.stager.snapshot()["bytes_transferred"] > starting
    finally:
        reference.close()


def test_lookahead_exhaustion_preserves_the_last_common_resume_boundary(tmp_path):
    index, archive = _packs(tmp_path)
    geometry = _geometry(window=2, lookahead=1, ring_depth=1, plan_microbatches=2)
    with make_producer(ToyFormat(), index, archive, tmp_path / "paused", geometry) as producer, \
            ExitStack() as readers:
        producer.await_lookahead(timeout=30)
        producer.set_staging_enabled(False)
        producer.await_staging_idle(timeout=30)
        stopped = producer.stager.snapshot()["bytes_transferred"]
        consumers = [readers.enter_context(producer.consumer(device)) for device in range(2)]
        for _ in range(40):
            loans = []
            try:
                for consumer in consumers:
                    loans.append(consumer.acquire(timeout=1.0))
            except TimeoutError:
                break
            finally:
                for loan in loans:
                    loan.release()
            producer.commit_update()
        else:
            pytest.fail("the paused producer outlasted its bounded window")
        assert producer.stager.snapshot()["bytes_transferred"] == stopped
        saved = producer.cursor
        assert 0 < saved.committed_updates < 40
    reference = Reference(ToyFormat(), index, archive, geometry, tmp_path / "reference")
    try:
        with make_producer(ToyFormat(), index, archive, tmp_path / "fresh", geometry, cursor=saved) as resumed:
            compare_loans(resumed, reference, 3)
            assert resumed.cursor.committed_updates == saved.committed_updates + 3
    finally:
        reference.close()


def test_duplicate_visits_stay_leased_and_prepared_files_count_in_the_ledger(tmp_path):
    index, archive = _packs(tmp_path)
    geometry = _geometry(window=12)
    with make_producer(ToyFormat(), index, archive, tmp_path / "duplicates", geometry) as producer:
        with producer.consumer(0) as consumer:
            loan = consumer.acquire(timeout=30)
            snapshot = producer.snapshot()
            assert snapshot["active_pack_visits"] > len(index.packs)
            assert snapshot["staging"]["active_leases"] >= len(index.packs)
            loan.release()
        assert snapshot["staging"]["peak_reserved_bytes"] > sum(pack.size for pack in index.packs)

    packs = index.packs
    with PackStager(archive, tmp_path / "tight", packs[0].size + packs[1].size,
                    RateController(1, 20_000_000_000)) as stager:
        stager.submit(packs[0]).result()
        with stager.pin(packs[0].pack_id), stager.pin(packs[0].pack_id):
            path = stager.reserve_prepared(packs[0].pack_id, 4096)
            path.mkdir()
            (path / "prepared.npy").write_bytes(b"x")
            stager.mark_exhausted(packs[0].pack_id)
            with pytest.raises(DataBudgetExceeded):
                stager.submit(packs[1])
            assert path.is_dir()
        stager.submit(packs[1]).result()
        assert not path.exists()


def _deleted_descriptors(pid: int) -> list[str]:
    names = []
    for entry in Path(f"/proc/{pid}/fd").iterdir():
        try:
            target = os.readlink(entry)
        except FileNotFoundError:
            continue
        if target.endswith("(deleted)") and ".tar" in target:
            names.append(target)
    return names


def test_workers_close_readers_before_leases_end_so_eviction_frees_space(tmp_path):
    index, archive = _packs(tmp_path)
    # Default shares: both sources finish their passes together, so 20 updates (160 units) revisit
    # every pack after the first pass (70 units), including those the ledger had to evict.
    geometry = Geometry(window=2, lookahead=1, ring_depth=2, plan_microbatches=2)
    largest = max(pack.size for pack in index.packs)
    reference = Reference(ToyFormat(), index, archive, geometry, tmp_path / "reference")
    try:
        with make_producer(ToyFormat(), index, archive, tmp_path / "evicting", geometry,
                           budget=6 * (largest + 4096 + 512)) as producer:
            compare_loans(producer, reference, 20)
            for pid in (*producer.worker_pids, os.getpid()):
                assert _deleted_descriptors(pid) == []
            staging = producer.stager.snapshot()
            assert staging["bytes_transferred"] > sum(pack.size for pack in index.packs)
            assert staging["peak_reserved_bytes"] <= staging["data_budget_bytes"]
    finally:
        reference.close()


def test_impossible_budget_reports_an_error(tmp_path):
    index, archive = _packs(tmp_path)
    producer = make_producer(ToyFormat(), index, archive, tmp_path / "budget", _geometry(), budget=1)
    with pytest.raises(NodeProducerError, match="cannot reserve"), producer, producer.consumer(0) as consumer, \
            pytest.raises(RuntimeError, match="stopped"):
        consumer.acquire(timeout=30)


def test_decode_worker_death_fails_the_producer(tmp_path):
    index, archive = _packs(tmp_path)
    producer = make_producer(ToyFormat(), index, archive, tmp_path / "fail-fast", _geometry())
    try:
        with producer.consumer(0) as consumer:
            consumer.acquire(timeout=30).release()
            os.kill(producer.worker_pids[0], signal.SIGKILL)
            with pytest.raises(RuntimeError, match="stopped"):
                while True:
                    consumer.acquire(timeout=30).release()
            with pytest.raises(NodeProducerError, match="exited"):
                producer.check_health()
    finally:
        producer.close()


def test_commit_waits_for_every_local_device(tmp_path):
    index, archive = _packs(tmp_path)
    with make_producer(ToyFormat(), index, archive, tmp_path / "commit", _geometry()) as producer, \
            producer.consumer(0) as first, producer.consumer(1) as second:
        first.acquire(timeout=30).release()
        with pytest.raises(ValueError, match="unconsumed device slots"):
            producer.commit_update()
        second.acquire(timeout=30).release()
        with pytest.raises(ValueError, match="expected optimizer update 1"):
            producer.commit_update(2)
        assert producer.commit_update(1).committed_updates == 1


def test_rank_subprocess_inherits_only_explicit_ring_descriptors(tmp_path):
    index, archive = _packs(tmp_path)
    with make_producer(ToyFormat(), index, archive, tmp_path / "fds", _geometry()) as producer:
        endpoint = producer.endpoint(0)
        script = (
            "import json, sys\n"
            "from airdream_train.pipeline.ring import DeviceEndpoint\n"
            "ring = DeviceEndpoint.from_dict(json.loads(sys.argv[1])).attach()\n"
            "loan = ring.acquire(30)\n"
            "assert loan.update == 1 and loan.valid_targets == 2 * sum(loan.anchor_counts)\n"
            "assert loan.arrays['value'].shape == (2, 2, 3) and ring.regions[0][1] > 0\n"
            "loan.release()\n"
            "ring.close()\n"
        )
        process = subprocess.run([sys.executable, "-c", script, json.dumps(endpoint.to_dict())],
                                 pass_fds=endpoint.fds, timeout=60, check=False, env=child_env())
        assert process.returncode == 0
