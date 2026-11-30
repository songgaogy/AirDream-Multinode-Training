# SPDX-License-Identifier: MIT
# Maintained by AirDream group, Institute for AI Industry Research (AIR), Tsinghua University.
"""AirDream catalogs: published upload snapshots and normalized snapshots, without Ceph access."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import av
import pytest
from fixtures import AIRDREAM, H264
from fixtures.generate_airdream import (
    ABC_ADJACENT,
    ABC_DENIED,
    ABC_TRAIN,
    ABC_VAL,
    ABC_VALIDATION,
    FASTUMI_DUAL,
    FASTUMI_DUAL_PACK,
    FASTUMI_SINGLE,
    FASTUMI_SINGLE_PACK,
    GALAXEA,
    GALAXEA_TRAIN,
)
from pyarrow import parquet

from airdream_train.core.index import RunIndex, assign_packs
from airdream_train.core.members import MemberTable, MemberView
from airdream_train.core.rates import RateController
from airdream_train.core.sampler import Sampler
from airdream_train.core.staging import PackStager
from airdream_train.datasets.airdream import (
    ABC_DISCREPANT_PACK_IDS,
    AirDreamSnapshot,
    AnchorRange,
    NormalizedSnapshot,
    build_airdream_index,
    build_normalized_index,
    select_packs,
)

HEAD = "videos/observation.images.head/chunk-000/file-000.mp4"


def snapshots(root: Path = AIRDREAM) -> dict[str, AirDreamSnapshot]:
    hashes = json.loads((root / "snapshot_sha256.json").read_bytes())
    return {name: AirDreamSnapshot(root / name / "manifest.json", sha) for name, sha in hashes.items()}


def test_pins_resolve_exact_abc_exclusions_and_the_validation_split(tmp_path):
    pinned = snapshots()
    sources = tuple(pinned[name] for name in (ABC_TRAIN, ABC_VAL, GALAXEA))
    index_path = tmp_path / "train.index"
    eligible = []

    def ranges(row):
        eligible.append((row.episode_uid, row.pack_episode_index))
        return AnchorRange(1, 5, 2)

    digest = build_airdream_index(index_path, sources, chunk=3, eligibility=ranges)
    assert digest == build_airdream_index(index_path, reversed(sources), chunk=3,
                                          eligibility=lambda _: AnchorRange(1, 5, 2))
    index = RunIndex.load(index_path, digest)
    assert tuple(pack.pack_id for pack in index.packs) == (ABC_ADJACENT, GALAXEA_TRAIN)
    assert index.excluded_pack_ids == frozenset(ABC_DENIED) == ABC_DISCREPANT_PACK_IDS
    assignment = assign_packs(index, 1, 0)
    assert assignment.excluded_pack_ids == ABC_DENIED
    assert assignment.slots == ((ABC_ADJACENT, GALAXEA_TRAIN),)
    assert eligible == [(f"{source}/{episode_id:06d}", local)
                        for source in (ABC_TRAIN, GALAXEA) for local, episode_id in enumerate((9, 10))]
    sampler = Sampler(index, assignment, slot=0, seed=723, window=2, batch_units=16, chunk=3)
    recovered = set()
    for unit in sampler.plan_batch():
        recovered.add((unit.source, unit.segment_id, unit.member_start, unit.member_count))
        assert set(unit.samples()).issubset({1, 3, 5, 7, 9})
    assert recovered == {(source, local, 0, 3) for source in (ABC_TRAIN, GALAXEA) for local in (0, 1)}

    val = RunIndex.load(tmp_path / "val.index",
                        build_airdream_index(tmp_path / "val.index", sources, split="validation"))
    assert set(val.pack_numbers) == {ABC_VALIDATION}
    assert not val.excluded_pack_ids


def test_fastumi_namespaces_build_alongside_robot_snapshots(tmp_path):
    path = tmp_path / "mixed.index"
    index = RunIndex.load(path, build_airdream_index(path, snapshots().values()))
    assert tuple(index.pack_numbers) == (ABC_ADJACENT, FASTUMI_DUAL_PACK, FASTUMI_SINGLE_PACK, GALAXEA_TRAIN)
    assert assign_packs(index, 1, 0).excluded_pack_ids == ABC_DENIED
    for dataset, pack_id, member_count in ((FASTUMI_DUAL, FASTUMI_DUAL_PACK, 2),
                                           (FASTUMI_SINGLE, FASTUMI_SINGLE_PACK, 1)):
        pack = index.pack(pack_id)
        assert (pack.source, pack.relative_path, pack.sample_count) == (dataset, f"{pack_id}.tar", 24)
        rows = index.pack_segments(pack_id)
        assert rows["member_count"].tolist() == [member_count, member_count]
        assert rows["segment_id"].tolist() == [0, 1]


@pytest.mark.parametrize(("dataset", "pack_prefix"), [
    (FASTUMI_DUAL, f"umi/{FASTUMI_DUAL}_foreign"),
    (FASTUMI_DUAL, f"umi/{FASTUMI_SINGLE}"),
    (FASTUMI_DUAL, f"unknown/{FASTUMI_DUAL}"),
    (GALAXEA, f"umi/{GALAXEA}"),
])
def test_foreign_namespaces_or_dataset_prefixes_are_rejected(tmp_path, dataset, pack_prefix):
    pinned = snapshots()[dataset]
    catalog = tmp_path / "catalog"
    original = Path(pinned.manifest_path)
    shutil.copytree(original.parent, catalog)
    manifest = json.loads(original.read_bytes())
    pack_tail = manifest["artifacts"][0]["pack_id"].split("/", maxsplit=2)[2]
    manifest["artifacts"][0]["pack_id"] = f"{pack_prefix}/{pack_tail}"
    payload = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()
    path = catalog / "manifest.json"
    path.write_bytes(payload)
    index_path = tmp_path / "foreign.index"
    with pytest.raises(ValueError, match="duplicate or foreign AirDream artifact"):
        build_airdream_index(index_path, [AirDreamSnapshot(path, hashlib.sha256(payload).hexdigest())])
    assert not index_path.exists()


def test_member_spans_open_the_staged_h264_through_the_managed_path(tmp_path):
    snapshot = snapshots()[ABC_TRAIN]
    path = tmp_path / "run.index"
    index = RunIndex.load(path, build_airdream_index(path, [snapshot]))
    pack = index.pack(ABC_ADJACENT)
    manifest = json.loads(Path(snapshot.manifest_path).read_bytes())
    assert manifest["artifacts"][0]["tar_uri"].startswith("ssh://provenance.invalid/")
    assert pack.relative_path == f"{ABC_ADJACENT}.tar" != manifest["artifacts"][0]["tar_uri"]
    members_path = AIRDREAM / ABC_TRAIN / "pack_members.parquet"
    members_sha = manifest["metadata_files"][members_path.name]["sha256"]
    member_rows = parquet.read_table(members_path).to_pylist()
    for row in index.segments:
        start, count = int(row["member_start"]), int(row["member_count"])
        assert count == 3
        assert {member["pack_id"] for member in member_rows[start:start + count]} == {pack.pack_id}
    members = MemberTable.from_parquet(members_path, pack_ids=[pack.pack_id], expected_sha256=members_sha)
    rate = RateController(1, 60_000_000, capacity_source="synthetic AirDream fixture")
    with PackStager(AIRDREAM / "managed-archives", tmp_path / "scratch", pack.size, rate) as stager:
        staged = stager.submit(pack).result()
        assert hashlib.sha256(staged.read_bytes()).hexdigest() == pack.sha256
        with stager.lease(pack.pack_id) as leased:
            scanned = MemberTable.from_tar(leased, pack.pack_id)
            assert scanned.get(pack.pack_id, HEAD) == members.get(pack.pack_id, HEAD)
            with MemberView(leased, members.get(pack.pack_id, HEAD)) as view, av.open(view) as video:
                assert video.streams.video[0].codec_context.name == "h264"
                assert sum(1 for _ in video.decode(video=0)) == 24


@pytest.mark.parametrize("filename", [
    "datasets.parquet", "packs.parquet", "episodes.parquet",
    "pack_members.parquet", "task_groups.parquet", "dataset_stats.parquet",
])
def test_table_digests_are_checked_before_replacing_an_index(tmp_path, filename):
    pinned = snapshots()[ABC_TRAIN]
    path = tmp_path / "stable.index"
    digest = build_airdream_index(path, [pinned])
    corrupted = tmp_path / "catalog"
    shutil.copytree(Path(pinned.manifest_path).parent, corrupted)
    target = corrupted / filename
    payload = bytearray(target.read_bytes())
    payload[0] ^= 1
    target.write_bytes(payload)
    with pytest.raises(ValueError, match=f"{filename} digest mismatch"):
        build_airdream_index(path, [AirDreamSnapshot(corrupted / "manifest.json", pinned.manifest_sha256)])
    assert RunIndex.load(path, digest).pack(ABC_ADJACENT).sample_count == 24


def test_raw_manifest_with_hash_only_tables_and_a_canonical_newline(tmp_path):
    published = snapshots()[ABC_TRAIN]
    directory = tmp_path / "raw"
    shutil.copytree(Path(published.manifest_path).parent, directory)
    raw_path = directory / "manifest.json"
    manifest = json.loads(raw_path.read_bytes())
    del manifest["metadata_files"]
    raw_bytes = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode() + b"\n"
    raw_path.write_bytes(raw_bytes)
    raw = AirDreamSnapshot(raw_path, hashlib.sha256(raw_bytes).hexdigest())
    assert build_airdream_index(tmp_path / "raw.index", [raw]) == build_airdream_index(
        tmp_path / "published.index", [published])


def test_wrong_pins_and_out_of_bounds_eligibility_are_rejected(tmp_path):
    pinned = snapshots()[ABC_TRAIN]
    path = tmp_path / "stable.index"
    with pytest.raises(ValueError, match="AirDream manifest digest mismatch"):
        build_airdream_index(path, [AirDreamSnapshot(pinned.manifest_path, "0" * 64)])
    with pytest.raises(ValueError, match="eligible anchors exceed AirDream episode"):
        build_airdream_index(path, [pinned], eligibility=lambda _: AnchorRange(2, 7, 2))
    assert not path.exists()


def test_selection_picks_representative_packs_and_restricts_the_index(tmp_path):
    pinned = snapshots()
    selected = select_packs(pinned.values(), 1)
    assert selected == (ABC_ADJACENT, FASTUMI_DUAL_PACK, FASTUMI_SINGLE_PACK, GALAXEA_TRAIN)
    assert not set(selected) & ABC_DISCREPANT_PACK_IDS
    path = tmp_path / "selected.index"
    index = RunIndex.load(path, build_airdream_index(path, pinned.values(), packs=selected[1:3]))
    assert tuple(index.pack_numbers) == selected[1:3] and not index.excluded_pack_ids
    with pytest.raises(ValueError, match="excluded ABC pack"):
        build_airdream_index(path, pinned.values(), packs=[next(iter(ABC_DISCREPANT_PACK_IDS))])
    with pytest.raises(ValueError, match="does not declare video layouts"):
        select_packs([pinned[GALAXEA]], 1, video_layout="per_episode")
    with pytest.raises(ValueError, match="fewer than"):
        select_packs([pinned[GALAXEA]], 2)


def test_normalized_snapshot_of_the_h264_fixture(tmp_path):
    manifest = H264 / "snapshot.json"
    snapshot = NormalizedSnapshot(manifest, hashlib.sha256(manifest.read_bytes()).hexdigest(),
                                  H264 / "episodes.parquet")
    path = tmp_path / "h264.index"
    index = RunIndex.load(path, build_normalized_index(path, [snapshot], chunk=2))
    assert len(index.packs) == 8 and {pack.source for pack in index.packs} == {"alpha", "beta"}
    assert all(pack.sample_count == 24 and pack.unit_count == 12 for pack in index.packs)
    assert index.pack_segments("alpha-00")["start"].tolist() == [0, 100]


def test_normalized_snapshots_keep_demonstrations_on_one_split(tmp_path):
    import pyarrow as pa

    def snapshot(split, demo, count):
        pack = {"pack_id": split, "relative_path": split + ".tar", "size": 1024, "sha256": "0" * 64,
                "source": "ABC"}
        episodes = tmp_path / (split + ".parquet")
        parquet.write_table(pa.Table.from_pylist([
            {"pack_id": split, "demonstration_id": demo, "episode_id": 5, "anchor_start": 7,
             "anchor_count": count, "anchor_stride": 2, "member_start": 2, "member_count": 3},
            {"pack_id": split, "demonstration_id": demo, "episode_id": 6, "anchor_start": 0,
             "anchor_count": 0, "anchor_stride": 1, "member_start": 1, "member_count": 0},
        ]), episodes)
        manifest = tmp_path / (split + ".json")
        manifest.write_text(json.dumps({
            "version": 1, "encoding": "tar", "compression": None, "offset_domain": "decoded_tar",
            "split": split, "packs": [pack], "pack_members_sha256": "1" * 64,
            "episodes_sha256": hashlib.sha256(episodes.read_bytes()).hexdigest(),
        }), encoding="utf-8")
        return NormalizedSnapshot(manifest, hashlib.sha256(manifest.read_bytes()).hexdigest(), episodes)

    train = snapshot("train", "demonstration-a", 7)
    validation = snapshot("validation", "demonstration-b", 9)
    path = tmp_path / "run.index"
    index = RunIndex.load(path, build_normalized_index(path, [train, validation], chunk=4))
    assert len(index.segments) == 1
    assert [(pack.pack_id, pack.sample_count, pack.unit_count) for pack in index.packs] == [("train", 7, 2)]
    validation = snapshot("validation", "demonstration-a", 9)
    with pytest.raises(ValueError, match="demonstration crosses training and validation"):
        build_normalized_index(path, [train, validation])
    Path(train.episodes_path).write_bytes(b"corrupt Parquet")
    with pytest.raises(ValueError, match="normalized episode Parquet digest mismatch"):
        build_normalized_index(path, [train])
    assert RunIndex.load(path, index.digest).packs == index.packs
