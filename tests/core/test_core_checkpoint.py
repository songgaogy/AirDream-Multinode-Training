# SPDX-License-Identifier: MIT
# Maintained by AirDream group, Institute for AI Industry Research (AIR), Tsinghua University.
"""Checkpoint publication: verified uploads, atomic manifests, restore, quota refusal and shared pacing."""

from __future__ import annotations

import hashlib
import json
import shutil
import time
from contextlib import contextmanager

import pytest

import airdream_train
from airdream_train.core import checkpoint as checkpoint_module
from airdream_train.core import quota as quota_module
from airdream_train.core import staging as staging_module
from airdream_train.core.checkpoint import CheckpointError, CheckpointPublisher
from airdream_train.core.quota import ceph_upload_reservation
from airdream_train.core.rates import RateController

pytestmark = pytest.mark.skipif(shutil.which("zstd") is None or shutil.which("tar") is None,
                                reason="tar and zstd are required")


@pytest.fixture
def publisher(tmp_path):
    return CheckpointPublisher(tmp_path / "scratch", tmp_path / "durable", RateController(1, 3_000_000_000))


def checkpoint(tmp_path, slot):
    root = tmp_path / f"checkpoint-{slot}"
    root.mkdir()
    (root / "optimizer").mkdir()
    (root / "optimizer" / "state.bin").write_bytes(bytes(range(256)) * (slot + 1))
    cursor = {"slot": slot, "committed_update": 7, "next_ids": [["fixture", 1, 9 + slot]]}
    (root / "cursor.json").write_text(json.dumps(cursor))
    return root, cursor


def test_one_pacer_accounts_for_staging_and_checkpoint_traffic(tmp_path):
    rate = RateController(3, None, job_cap_override_bps=500_000_000, capacity_source="fixture", trace_grants=True)
    publication = CheckpointPublisher(tmp_path / "scratch", tmp_path / "target", rate)
    source, _ = checkpoint(tmp_path, 0)
    start = time.time()
    rate.acquire(100)
    item = publication.upload("trace", "first", 1, 0, source)
    receipt = rate.grant_receipt(start, time.time())
    assert receipt["bytes"] == {"stager_read": 100, "checkpoint_write": item.size, "checkpoint_read": item.size}
    assert receipt["node_cap_bps"] * 3 <= receipt["job_cap_bps"]
    assert receipt["peak_paced_bytes_s"] <= receipt["node_cap_bps"]


def test_verified_multi_slot_publication_and_restore(publisher, tmp_path):
    files, cursors = zip(*(checkpoint(tmp_path, slot) for slot in (0, 1)), strict=True)
    with publisher.publication("run"):
        with pytest.raises(CheckpointError, match="already has a pending publication"), \
                publisher.publication("run"):
            pytest.fail("a second publication was admitted")
        objects = [publisher.upload("run", "attempt-a", 7, slot, path) for slot, path in enumerate(files)]
        assert not tuple(publisher.destination.glob("runs/run/manifests/*.json"))
        for item in objects:
            uploaded = (publisher.destination / item.relative_path).read_bytes()
            assert len(uploaded) == item.size and hashlib.sha256(uploaded).hexdigest() == item.sha256
        manifest = publisher.commit("run", "attempt-a", 7, expected_slots=[0, 1], objects=objects,
                                    cursors=dict(enumerate(cursors)), config={"backend": "torch"})
    document = publisher.read_manifest(manifest)
    assert document["cursors"] == dict(zip(["0", "1"], cursors, strict=True))
    assert document["generator"] == airdream_train.generator_tag()
    assert publisher.latest_manifest("run") == manifest
    restored = publisher.restore(manifest, tmp_path / "fresh-scratch")
    for slot, source in enumerate(files):
        for relative in ("cursor.json", "optimizer/state.bin"):
            assert (restored / f"slot-{slot}" / relative).read_bytes() == (source / relative).read_bytes()
    only_slot = publisher.restore(manifest, tmp_path / "one-slot", slots=[1])
    assert [item.name for item in only_slot.iterdir()] == ["slot-1"]
    with pytest.raises(FileExistsError):
        publisher.upload("run", "attempt-a", 7, 0, files[0])
    with pytest.raises(FileExistsError):
        publisher.commit("run", "attempt-b", 7, expected_slots=[0, 1], objects=objects,
                         cursors=dict(enumerate(cursors)), config={})
    assert publisher.read_manifest(manifest)["attempt_id"] == "attempt-a"


@pytest.mark.parametrize("verify_on_commit", [False, True])
def test_partial_or_corrupt_generations_cannot_be_committed(publisher, tmp_path, verify_on_commit):
    source, cursor = checkpoint(tmp_path, 0)
    item = publisher.upload("run", "attempt-a", 7, 0, source, verify_on_commit=verify_on_commit)
    with pytest.raises(CheckpointError, match="one object for each expected slot"):
        publisher.commit("run", "attempt-a", 7, expected_slots=[0, 1], objects=[item],
                         cursors={0: cursor, 1: {}}, config={})
    with pytest.raises(CheckpointError, match="cursor for each expected slot"):
        publisher.commit("run", "attempt-a", 7, expected_slots=[0], objects=[item], cursors={}, config={})
    path = publisher.destination / item.relative_path
    corrupted = bytearray(path.read_bytes())
    corrupted[len(corrupted) // 2] ^= 1
    path.chmod(0o600)
    path.write_bytes(corrupted)
    with pytest.raises(CheckpointError, match="SHA-256 mismatch"):
        publisher.commit("run", "attempt-a", 7, expected_slots=[0], objects=[item], cursors={0: cursor}, config={})
    assert not tuple(publisher.destination.glob("runs/run/manifests/*.json"))

    valid = publisher.upload("run", "attempt-b", 7, 0, source)
    manifest = publisher.commit("run", "attempt-b", 7, expected_slots=[0], objects=[valid],
                                cursors={0: cursor}, config={})
    assert publisher.read_manifest(manifest)["attempt_id"] == "attempt-b"
    verified = publisher.destination / valid.relative_path
    verified.chmod(0o600)
    verified.write_bytes(b"truncated")
    restore_dir = tmp_path / "failed-restore"
    with pytest.raises(CheckpointError, match="size or type mismatch"):
        publisher.restore(manifest, restore_dir)
    assert not restore_dir.exists()


def test_quota_refusal_and_failed_readback_leave_no_eligible_objects(publisher, tmp_path, monkeypatch):
    source, _ = checkpoint(tmp_path, 0)
    reserved = []

    @contextmanager
    def refuse_quota(size):
        reserved.append(size)
        raise CheckpointError("fixture quota refused upload")
        yield

    denied = CheckpointPublisher(tmp_path / "scratch", tmp_path / "quota", publisher.rate,
                                 reserve_upload=refuse_quota)
    with pytest.raises(CheckpointError, match="quota refused"):
        denied.upload("run", "quota-denied", 7, 0, source)
    assert len(reserved) == 1 and reserved[0] > 0
    assert not tuple(denied.destination.rglob("*.tar.zst"))

    verify = publisher._verify

    def fail_readback(item, destination=None):
        path = publisher.destination / item.relative_path
        size = path.stat().st_size
        path.chmod(0o600)
        path.write_bytes(b"\0" * size)
        return verify(item, destination)

    monkeypatch.setattr(publisher, "_verify", fail_readback)
    with pytest.raises(CheckpointError, match="SHA-256 mismatch"):
        publisher.upload("run", "readback-failed", 7, 0, source)
    assert not tuple(publisher.destination.rglob("*.tar.zst"))
    assert not tuple(publisher.destination.rglob(".upload-*"))
    assert not tuple(publisher.destination.rglob("*.json"))


@pytest.mark.parametrize("verify_on_commit", [False, True])
def test_upload_verification_commit_and_restore_obey_the_same_rate(tmp_path, verify_on_commit):
    now = 0.0

    def clock():
        return now

    def sleep(delay):
        nonlocal now
        now += delay

    rate = RateController(3, 6_000_000, capacity_source="synthetic local fixture", clock=clock, sleep=sleep)
    publisher = CheckpointPublisher(tmp_path / "scratch", tmp_path / "durable", rate)
    source, cursor = checkpoint(tmp_path, 0)
    item = publisher.upload("run", "attempt", 7, 0, source, verify_on_commit=verify_on_commit)
    upload_bytes = item.size if verify_on_commit else 2 * item.size
    assert now == pytest.approx(upload_bytes / rate.node_cap)
    manifest = publisher.commit("run", "attempt", 7, expected_slots=[0], objects=[item],
                                cursors={0: cursor}, config={})
    manifest_bytes = manifest.stat().st_size
    assert now == pytest.approx((upload_bytes + item.size + manifest_bytes) / rate.node_cap)
    publisher.restore(manifest, tmp_path / "restore")
    assert now == pytest.approx((upload_bytes + 2 * item.size + manifest_bytes) / rate.node_cap)


def test_ceph_destinations_require_a_quota_reservation(tmp_path, monkeypatch):
    # A stand-in for the Ceph mount, so the test never touches /data.
    ceph = tmp_path / "ceph"
    for module in (checkpoint_module, quota_module, staging_module):
        monkeypatch.setattr(module, "CEPH_ROOT", ceph)
    with pytest.raises(ValueError, match="quota reservation"):
        CheckpointPublisher(tmp_path / "scratch", ceph / "user" / "run", RateController(1, 3_000_000_000))
    with pytest.raises(ValueError, match="authorized project path"):
        ceph_upload_reservation(tmp_path / "local", "attempt", 0)
    with pytest.raises(ValueError, match="attempt identifier"):
        ceph_upload_reservation(ceph / "user" / "project", "bad-id/", 0)
