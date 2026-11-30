# SPDX-License-Identifier: MIT
# Maintained by AirDream group, Institute for AI Industry Research (AIR), Tsinghua University.
"""Pack staging, the scratch ledger, leases, retries, the Ceph pacer, member views and telemetry."""

from __future__ import annotations

import errno
import hashlib
import io
import json
import os
import tarfile
import threading
import time
from pathlib import Path

import pytest
from fixtures import H264

from airdream_train.core import staging as staging_module
from airdream_train.core.members import Member, MemberTable, MemberView
from airdream_train.core.rates import QUIET_P95_S, READ_BLOCK_BYTES, RateController
from airdream_train.core.staging import (
    DataBudgetExceeded,
    PackInput,
    PackStager,
    PackTransferError,
    StagingError,
    local_path,
    scratch_path,
)
from airdream_train.core.telemetry import JsonlTelemetry


class ManualClock:
    now = 0.0

    def __call__(self) -> float:
        return self.now

    def sleep(self, delay: float) -> None:
        self.now += delay


def make_pack(root: Path, name: str, payload: bytes = b"first member") -> tuple[PackInput, Member]:
    file = root / (name + ".tar")
    with tarfile.open(file, "w", format=tarfile.USTAR_FORMAT) as archive:
        for member_name, data in [("video.mp4", payload), ("sentinel.txt", b"next member")]:
            metadata = tarfile.TarInfo(member_name)
            metadata.size = len(data)
            archive.addfile(metadata, io.BytesIO(data))
    pack = PackInput(name, file.name, file.stat().st_size, hashlib.sha256(file.read_bytes()).hexdigest())
    with tarfile.open(file) as archive:
        item = archive.getmember("video.mp4")
        member = Member(name, item.name, item.offset_data, item.size)
    return pack, member


def hold_copies(monkeypatch, stager: PackStager, hook) -> None:
    """Run ``hook(pack, attempt)`` before every copy attempt of ``stager``."""
    copy_once = stager._copy_once
    attempts: dict[str, int] = {}

    def wrapped(entry):
        attempts[entry.pack.pack_id] = attempts.get(entry.pack.pack_id, 0) + 1
        hook(entry.pack, attempts[entry.pack.pack_id])
        return copy_once(entry)

    monkeypatch.setattr(stager, "_copy_once", wrapped)


def test_lease_protects_the_least_recently_exhausted_pack(tmp_path):
    a, b, c, d = [make_pack(tmp_path, name)[0] for name in "abcd"]
    with PackStager(tmp_path, tmp_path / "scratch", 2 * a.size, RateController(1, 3_000_000_000)) as stager:
        path_a = stager.submit(a).result(timeout=3)
        path_b = stager.submit(b).result(timeout=3)
        with stager.lease(a.pack_id) as leased:
            stager.mark_exhausted(a.pack_id)
            stager.mark_exhausted(b.pack_id)
            path_c = stager.submit(c).result(timeout=3)
            assert leased == path_a and path_a.exists()
            assert not path_b.exists() and path_c.exists()
        stager.mark_exhausted(c.pack_id)
        path_d = stager.submit(d).result(timeout=3)
        assert path_c.exists() and path_d.exists() and not path_a.exists()
        assert stager.snapshot()["reserved_bytes"] == 2 * a.size


def test_preload_blocks_new_reads_and_keeps_exhausted_packs(tmp_path):
    a, b, other = [make_pack(tmp_path, name)[0] for name in ("a", "b", "other")]
    with PackStager(tmp_path, tmp_path / "scratch", a.size + b.size, RateController(1, 3_000_000_000)) as stager:
        stager.preload([a, b])
        (tmp_path / a.relative_path).unlink()
        stager.mark_exhausted(a.pack_id)
        with stager.lease(b.pack_id), pytest.raises(DataBudgetExceeded):
            stager.reserve_prepared(b.pack_id, 1)
        assert stager.submit(a).result().is_file()
        with pytest.raises(StagingError, match="not staged before training"):
            stager.submit(other)


def test_ledger_reserves_inflight_bytes_and_refuses_without_side_effects(tmp_path, monkeypatch):
    first, second, third = [make_pack(tmp_path, name)[0] for name in ["first", "second", "third"]]
    held, release = threading.Event(), threading.Event()

    def hold(pack, attempt):
        if pack == second:
            held.set()
            assert release.wait(3)

    with PackStager(tmp_path, tmp_path / "scratch", 2 * first.size, RateController(1, 3_000_000_000)) as stager:
        hold_copies(monkeypatch, stager, hold)
        cached = stager.submit(first).result(timeout=3)
        stager.mark_exhausted(first.pack_id)
        future = stager.submit(second)
        try:
            assert held.wait(3)
            assert stager.snapshot()["reserved_bytes"] == 2 * first.size
            oversized = PackInput(third.pack_id, third.relative_path, 3 * first.size, third.sha256)
            with pytest.raises(DataBudgetExceeded, match="cannot reserve"):
                stager.submit(oversized)
            assert cached.exists() and stager.snapshot()["reserved_bytes"] == 2 * first.size
            # A cache hit reactivates the pack without opening the source.
            assert stager.submit(first).result(timeout=3) == cached
            with pytest.raises(DataBudgetExceeded):
                stager.submit(third)
        finally:
            release.set()
        assert future.result(timeout=3).is_file()


def test_two_copy_streams_by_default(tmp_path, monkeypatch):
    packs = [make_pack(tmp_path, name)[0] for name in ("a", "b", "c")]
    entered = [threading.Event() for _ in packs]
    released = threading.Event()

    def hold(pack, attempt):
        entered[packs.index(pack)].set()
        assert released.wait(3)

    with PackStager(tmp_path, tmp_path / "scratch", sum(pack.size for pack in packs),
                    RateController(1, 3_000_000_000)) as stager:
        hold_copies(monkeypatch, stager, hold)
        futures = [stager.submit(pack) for pack in packs]
        try:
            assert entered[0].wait(3) and entered[1].wait(3) and not entered[2].is_set()
            snapshot = stager.snapshot()
            assert snapshot["streams"] == snapshot["in_flight_packs"] == 2
            assert snapshot["queued_packs"] == 1
        finally:
            released.set()
        assert all(future.result(timeout=3).is_file() for future in futures)


def test_digest_mismatch_retries_once_then_aborts_without_a_ready_file(tmp_path, monkeypatch):
    pack, _ = make_pack(tmp_path, "bad")
    file = tmp_path / pack.relative_path
    contents = bytearray(file.read_bytes())
    contents[512] ^= 1
    file.write_bytes(contents)
    attempts = []
    with PackStager(tmp_path, tmp_path / "scratch", pack.size, RateController(1, 3_000_000_000),
                    node="fixture-node") as stager:
        hold_copies(monkeypatch, stager, lambda item, attempt: attempts.append((item.pack_id, attempt)))
        with pytest.raises(PackTransferError, match="fixture-node, pack 'bad': SHA-256 mismatch"):
            stager.submit(pack).result(timeout=3)
        assert attempts == [("bad", 1), ("bad", 2)]
        assert not tuple(stager.pack_dir.glob("*.tar")) and not tuple(stager.partial_dir.iterdir())
        assert stager.snapshot()["reserved_bytes"] == 0
        with pytest.raises(PackTransferError):
            stager.check_health()


def test_source_io_error_retries_and_halves_the_rate(tmp_path, monkeypatch):
    pack, _ = make_pack(tmp_path, "transient")
    events = []
    clock = ManualClock()

    def emit(event, **fields):
        events.append((event, fields))

    rate = RateController(1, 3_000_000_000, clock=clock, sleep=clock.sleep, emit=emit)
    with PackStager(tmp_path, tmp_path / "scratch", pack.size, rate, emit=emit) as stager:
        open_source = stager._open_source
        attempts = []

        def transient_failure(pack_input):
            attempts.append(pack_input.pack_id)
            if len(attempts) == 1:
                raise OSError(errno.EIO, "simulated source I/O error")
            return open_source(pack_input)

        monkeypatch.setattr(stager, "_open_source", transient_failure)
        path = stager.submit(pack).result(timeout=3)
        assert path.read_bytes() == (tmp_path / pack.relative_path).read_bytes()
        assert attempts == ["transient", "transient"]
        assert rate.rate == 250_000_000
        assert [fields["reason"] for event, fields in events if event == "rate_change"] == ["read_error"]
        assert [fields["attempts"] for event, fields in events if event == "pack_ready"] == [2]


def test_only_source_io_counts_as_an_active_archive_read(tmp_path, monkeypatch):
    pack, _ = make_pack(tmp_path, "paced")
    pacing, allow_read, reading, allow_completion = (threading.Event() for _ in range(4))

    def acquire(_size, **_kwargs):
        pacing.set()
        assert allow_read.wait(3)

    class HeldRead(io.FileIO):
        def read(self, size=-1):
            reading.set()
            assert allow_completion.wait(3)
            return super().read(size)

    rate = RateController(1, 3_000_000_000)
    monkeypatch.setattr(rate, "acquire", acquire)
    with PackStager(tmp_path, tmp_path / "scratch", pack.size, rate) as stager:
        monkeypatch.setattr(stager, "_open_source", lambda _pack: HeldRead(tmp_path / pack.relative_path))
        future = stager.submit(pack)
        try:
            assert pacing.wait(3)
            snapshot = stager.snapshot()
            assert snapshot["in_flight_packs"] == 1 and snapshot["active_source_reads"] == 0
            allow_read.set()
            assert reading.wait(3)
            snapshot = stager.snapshot()
            assert snapshot["active_source_reads"] == 1 and snapshot["bytes_transferred"] == 0
        finally:
            allow_read.set()
            allow_completion.set()
        future.result(timeout=3)
        snapshot = stager.snapshot()
        assert snapshot["active_source_reads"] == 0 and snapshot["bytes_transferred"] == pack.size


def test_capacity_limits_and_backoff_recovery():
    clock = ManualClock()
    events = []

    def emit(event, **fields):
        events.append((event, fields))

    rate = RateController(3, 3_000_000_000, capacity_source="synthetic local fixture",
                          clock=clock, sleep=clock.sleep, emit=emit)
    assert rate.job_cap == 990_000_000 and rate.node_cap == 330_000_000
    assert rate.quiet_p95_s == pytest.approx(0.02688)
    uncapped = RateController(3, 6_000_000_000)
    assert uncapped.job_cap == 1_500_000_000 and uncapped.node_cap == 500_000_000
    for sample in range(20):
        rate.observe_read(READ_BLOCK_BYTES, 3.1 * QUIET_P95_S if sample in (0, 1) else QUIET_P95_S)
    rate.observe_read(1024, 20.0)  # A short final read is outside the 16 MiB sample population.
    clock.sleep(30)
    assert rate.rate == 165_000_000
    for step in range(1, 6):
        rate.observe_read(READ_BLOCK_BYTES, QUIET_P95_S)
        clock.sleep(30)
        assert rate.rate == pytest.approx((0.5 + 0.1 * step) * rate.node_cap)
    changes = [fields for event, fields in events if event == "rate_change"]
    assert [item["reason"] for item in changes] == ["read_latency"] + ["recovery"] * 5
    assert [item["rate_bps"] for item in changes] == [165e6, 198e6, 231e6, 264e6, 297e6, 330e6]
    with pytest.raises(ValueError, match="administrator provenance"):
        RateController(2, None, job_cap_override_bps=400_000_000)


def test_copy_streams_share_one_pacer(tmp_path):
    payload = b"a" * 136_000
    first, second = (make_pack(tmp_path, name, payload)[0] for name in ["a", "b"])
    rate = RateController(3, 6_000_000, capacity_source="synthetic local fixture")
    with PackStager(tmp_path, tmp_path / "scratch", first.size + second.size, rate) as stager:
        start = time.monotonic()
        futures = [stager.submit(first), stager.submit(second)]
        assert all(future.result(timeout=3).is_file() for future in futures)
        assert time.monotonic() - start >= 0.98 * (first.size + second.size) / rate.node_cap
        assert stager.snapshot()["bytes_transferred"] == first.size + second.size


def test_member_views_are_seekable_bounded_and_reattachable(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    payload = b"0123456789abcdef"
    pack, member = make_pack(tmp_path, "video", payload)
    table_path = tmp_path / "pack_members.parquet"
    pq.write_table(pa.table({"size": [member.size], "offset_data": [member.offset_data],
                             "member_path": [member.member_path], "pack_id": [pack.pack_id]}), table_path)
    digest = hashlib.sha256(table_path.read_bytes()).hexdigest()
    table = MemberTable.from_parquet(table_path, pack_ids=[pack.pack_id], expected_sha256=digest)
    assert len(table) == 1 and table.get("video", "video.mp4") == member
    with pytest.raises(ValueError, match="digest mismatch"):
        MemberTable.from_parquet(table_path, expected_sha256="0" * 64)
    with PackStager(tmp_path, tmp_path / "scratch", pack.size, RateController(1, 3_000_000_000)) as stager:
        stager.submit(pack)
        with stager.lease(pack.pack_id) as path, path.open("rb") as archive:
            assert MemberTable.from_tar(path, pack.pack_id).get(pack.pack_id, "video.mp4") == member
            with MemberView(archive.fileno(), member) as view:
                assert view.read(8) == payload[:8] and archive.tell() == 0
                view.detach()
                assert view.tell() == 8
                with pytest.raises(ValueError, match="no attached TAR"):
                    view.read(1)
                view.attach(path)
                assert view.read(10**100) == payload[8:]
                assert view.read() == b""
                view.seek(-4, os.SEEK_END)
                assert view.read() == payload[-4:]
                with pytest.raises(ValueError, match="outside TAR member"):
                    view.seek(1, os.SEEK_END)
            with pytest.raises(ValueError, match="exceeds verified TAR bounds"):
                MemberView(path, Member(pack.pack_id, "bad.mp4", 512, pack.size))


def test_h264_fixture_members_scan_like_the_pinned_table():
    snapshot = json.loads((H264 / "snapshot.json").read_bytes())
    table = MemberTable.from_parquet(H264 / "pack_members.parquet", expected_sha256=snapshot["pack_members_sha256"])
    for pack in snapshot["packs"]:
        scanned = MemberTable.from_tar(H264 / pack["relative_path"], pack["pack_id"])
        assert list(scanned) == [table.get(pack["pack_id"], path) for path in scanned.paths(pack["pack_id"])]


def test_paths_reject_ceph_and_slurm_paths_outside_scratch(tmp_path, monkeypatch):
    # A stand-in for the Ceph mount, so the test never touches /data.
    monkeypatch.setattr(staging_module, "CEPH_ROOT", tmp_path / "ceph")
    with pytest.raises(ValueError, match="local storage"):
        local_path(tmp_path / "ceph" / "user" / "run")
    monkeypatch.setenv("SLURM_JOB_ID", "1")
    monkeypatch.setenv("LOCAL_SCRATCH", str(tmp_path / "scratch"))
    assert scratch_path(tmp_path / "scratch" / "x") == (tmp_path / "scratch" / "x").resolve()
    with pytest.raises(ValueError, match="LOCAL_SCRATCH"):
        scratch_path(tmp_path / "elsewhere")


def test_telemetry_is_bounded_and_counts_dropped_events(tmp_path):
    with JsonlTelemetry(tmp_path / "events.jsonl", max_bytes=200) as telemetry:
        for number in range(10):
            telemetry.emit("pack_ready", pack_id=f"pack-{number}", bytes=number)
        summary = telemetry.summary()
    assert summary["event_counts"] == {"pack_ready": 10}
    assert summary["dropped_events"] > 0 and summary["bytes"] <= 200
    assert summary["generator"].startswith("airdream-train ")
    rows = [json.loads(line) for line in (tmp_path / "events.jsonl").read_text().splitlines()]
    assert rows[0]["event"] == "pack_ready" and rows[0]["pack_id"] == "pack-0"
