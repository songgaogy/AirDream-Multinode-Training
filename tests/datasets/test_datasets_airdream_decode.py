# SPDX-License-Identifier: MIT
# Maintained by AirDream group, Institute for AI Industry Research (AIR), Tsinghua University.
"""AirDream MP4 sample tables, LeRobot preparation, planning and decoding against an independent reference."""

from __future__ import annotations

import io
import json
import tarfile
from dataclasses import replace
from fractions import Fraction

import av
import numpy as np
import pytest
from fixtures import H264
from fixtures.formats import DelayedFormat
from fixtures.harness import Geometry, Reference, compare_loans, make_producer
from fixtures.lerobot import reference_sample, write_lerobot_pack

from airdream_train.core.index import PackSegments, RunIndex, Segment
from airdream_train.core.members import Member, MemberTable, MemberView
from airdream_train.core.sampler import Unit
from airdream_train.datasets import get_format
from airdream_train.datasets.airdream import SOURCES, LeRobotFormat, RobotProfile, SourceProfile
from airdream_train.datasets.airdream.mp4 import MP4Timeline, UnsupportedMP4, demux_timeline, read_moov
from airdream_train.datasets.airdream.prepare import _lerobot_camera

SMALL = {"height": 24, "width": 32}
CASES = {
    "abc_130k_train": {"bframes": {"head": 2}, "missing": {"left_wrist": (17,)}},
    "galaxea_open_world_train": {"nan_state": (45, 3)},
    "fastumi_100k_dual_arm_train": {"nan_state": (5, 0)},
    "fastumi_100k_single_arm_train": {},
}


def test_default_profile_schema_keeps_todays_names_and_rates():
    schema = LeRobotFormat().schema()
    assert schema.names == ("frames", "observation_mask", "observation_ns", "state", "state_mask", "actions",
                            "action_mask")
    assert schema["frames"].shape == (3, 2, 224, 224, 3) and schema["frames"].dtype == "uint8"
    assert schema["observation_ns"].fill == -1 and schema["actions"].shape == (16, 34)
    profile = RobotProfile()
    offset = profile.history_offsets_ns[0]
    assert offset == -133_333_333
    for fps, frames_back in ((30, 4), (15, 2), (20, 3)):
        # The latest frame at or before anchor time + offset, within the maximum age.
        anchor_ns = 100 * 10**9 // fps
        requested = anchor_ns + offset
        previous = ((requested + 1) * fps - 1) // 10**9
        assert 100 - previous == frames_back
        assert requested - previous * 10**9 // fps <= profile.max_age_ns


def test_moov_tables_match_a_packet_demux_for_every_fixture_video():
    checked = 0
    for path in sorted(H264.glob("*.tar")):
        members = MemberTable.from_tar(path, path.stem)
        for member in members:
            if not member.member_path.endswith(".mp4"):
                continue
            with MemberView(path, member) as view:
                parsed = read_moov(view)
                demuxed = demux_timeline(view, "reference")
            np.testing.assert_array_equal(parsed.pts, demuxed.pts)
            np.testing.assert_array_equal(parsed.keys, demuxed.keys)
            assert parsed.time_base == demuxed.time_base and parsed.fallback is None
            assert 0 < parsed.moov_bytes_read < member.size
            checked += 1
    assert checked == 24


def test_fragmented_mp4_uses_the_preparation_only_fallback(tmp_path):
    output = io.BytesIO()
    with av.open(output, mode="w", format="mp4", options={"movflags": "frag_keyframe+empty_moov"}) as container:
        stream = container.add_stream("libx264", rate=20)
        stream.width, stream.height, stream.pix_fmt = 32, 32, "yuv420p"
        stream.options = {"g": "4", "bf": "0", "threads": "1", "scenecut": "0"}
        for index in range(12):
            frame = av.VideoFrame.from_ndarray(np.full((32, 32, 3), index, np.uint8), format="rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    contents = output.getvalue()
    path = tmp_path / "fragmented.tar"
    with tarfile.open(path, "w") as archive:
        info = tarfile.TarInfo("shared.mp4")
        info.size = len(contents)
        archive.addfile(info, io.BytesIO(contents))
    member = Member("pack", "shared.mp4", 512, len(contents))
    with MemberView(path, member) as view:
        with pytest.raises(UnsupportedMP4, match="fragmented") as error:
            read_moov(view)
        timeline = demux_timeline(view, str(error.value))
    assert timeline.fallback == "fragmented MP4"
    first = _lerobot_camera(member, timeline, 0, 0.3, 6, 20)
    second = _lerobot_camera(member, timeline, 0.3, 0.6, 6, 20)
    assert not first.pts_step and not second.pts_step
    assert first.pts[0] < second.pts[0]
    np.testing.assert_array_equal(first.times, second.times)


def test_shifted_and_missing_samples_keep_the_nominal_snap():
    member = Member("pack", "off-grid.mp4", 512, 4096)
    timeline = MP4Timeline(np.array([1, 501, 1501, 2001]), np.array([1]), Fraction(1, 10000), 2048)
    camera = _lerobot_camera(member, timeline, 0, 0.25, 5, 20)
    assert not camera.pts_step
    np.testing.assert_array_equal(camera.pts, [1, 501, 1501, 2001])
    np.testing.assert_array_equal(camera.times, [0, 50_000_000, 150_000_000, 200_000_000])


@pytest.fixture(scope="module")
def lerobot_packs(tmp_path_factory):
    root = tmp_path_factory.mktemp("lerobot")
    return root / "archive", {name: write_lerobot_pack(root / "archive", name, SOURCES[name], **options)
                              for name, options in CASES.items()}


def _bitwise(left: np.ndarray, right: np.ndarray) -> bool:
    return left.shape == right.shape and np.array_equal(left.view(np.uint8), right.view(np.uint8))


@pytest.mark.parametrize("name", list(CASES))
def test_every_anchor_matches_the_independent_reference(tmp_path, lerobot_packs, name):
    _, packs = lerobot_packs
    pack = packs[name]
    fmt = LeRobotFormat(profile=SMALL)
    prepared = tmp_path / "prepared"
    prepared.mkdir()
    reserved = []
    fmt.prepare(pack.record, pack.path, prepared, reserved.append)
    assert sum(reserved) >= sum(path.stat().st_size for path in prepared.iterdir())
    metadata = json.loads((prepared / "metadata.json").read_bytes())
    stats = metadata["stats"]
    assert stats["prep_packet_demuxes"] == 0 and stats["media_files"] == len(SOURCES[name].roles)
    if "missing" in CASES[name]:
        assert stats["fallback_episode_cameras"] == 1
    else:
        assert stats["fallback_episode_cameras"] == 0
    reader = fmt.open(pack.record, pack.path, prepared)
    references: dict = {}
    try:
        for episode in range(pack.episodes):
            # Chunked units with a stride, so masks, offsets and horizons are checked per row.
            for start, count, stride in ((0, 40, 1), (1, 13, 3)):
                unit = Unit(pack.record.pack_id, name, 0, episode, start, count, stride, 0, 0)
                out = fmt.schema().empty(count)
                stats = reader.decode(unit, out)
                assert stats["returned_frames"] == int(out["observation_mask"].sum())
                targets = 0
                for row, frame in enumerate(unit.samples()):
                    expected = reference_sample(references, pack, fmt.profile, episode, frame)
                    for key, value in expected.items():
                        assert _bitwise(out[key][row], value), (episode, frame, key)
                    targets += int(expected["action_mask"].sum())
                assert reader.valid_targets(unit) == targets
        with pytest.raises(ValueError, match="outside episode"):
            reader.decode(Unit(pack.record.pack_id, name, 0, 0, 39, 2, 1, 0, 0), fmt.schema().empty(2))
    finally:
        reader.close()


def test_masks_cover_missing_cameras_early_history_and_shifted_actions(tmp_path, lerobot_packs):
    _, packs = lerobot_packs
    fmt = LeRobotFormat(profile=SMALL)
    pack = packs["fastumi_100k_single_arm_train"]
    prepared = tmp_path / "prepared"
    prepared.mkdir()
    fmt.prepare(pack.record, pack.path, prepared, lambda size: None)
    reader = fmt.open(pack.record, pack.path, prepared)
    try:
        out = fmt.schema().empty(1)
        reader.decode(Unit(pack.record.pack_id, pack.record.source, 0, 1, 0, 1, 1, 0, 0), out)
    finally:
        reader.close()
    # Only the right wrist exists; the 133 ms history frame precedes the episode start.
    assert out["observation_mask"][0].tolist() == [[False, False], [False, False], [False, True]]
    assert out["observation_ns"][0].tolist() == [[-1, -1], [-1, -1], [-1, 0]]
    assert np.flatnonzero(out["state_mask"][0]).tolist() == list(range(24, 34))
    assert out["action_mask"][0].sum() == 16 * 10


def test_unknown_sources_and_custom_profiles(tmp_path, lerobot_packs):
    _, packs = lerobot_packs
    pack = packs["galaxea_open_world_train"]
    prepared = tmp_path / "prepared"
    prepared.mkdir()
    renamed = replace(pack.record, source="custom_source")
    with pytest.raises(ValueError, match="no source profile"):
        LeRobotFormat().prepare(renamed, pack.path, prepared, lambda size: None)
    custom = SOURCES["galaxea_open_world_train"].to_dict()
    fmt = get_format("airdream", {"profile": SMALL, "sources": {"custom_source": custom}})
    assert fmt.source("custom_source") == SourceProfile.from_dict(custom)
    fmt.prepare(renamed, pack.path, prepared, lambda size: None)
    assert (prepared / "metadata.json").is_file()


def test_lerobot_packs_through_the_node_producer(tmp_path, lerobot_packs):
    archive, packs = lerobot_packs
    rows = [PackSegments(pack.record, [Segment(episode, 0, pack.frames) for episode in range(pack.episodes)])
            for pack in packs.values()]
    index = RunIndex.build(rows, chunk=4)
    fmt = LeRobotFormat(profile=SMALL)
    geometry = Geometry(window=3, lookahead=1, batch_units=4, accumulation=2)
    reference = Reference(fmt, index, archive, geometry, tmp_path / "reference")
    try:
        with make_producer(DelayedFormat(fmt, seed=4, maximum_s=0.002), index, archive, tmp_path / "scratch",
                           geometry) as producer:
            compare_loans(producer, reference, 3)
            decode = producer.snapshot()["decode"]
            assert decode["returned_frames"] > 0 and decode["seeks"] > 0
    finally:
        reference.close()
