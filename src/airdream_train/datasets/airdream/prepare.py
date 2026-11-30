# SPDX-License-Identifier: MIT
# Maintained by AirDream group, Institute for AI Industry Research (AIR), Tsinghua University.
"""Prepare a verified LeRobot v3 pack once into memory-mappable arrays on scratch.

Preparation reads ``meta/info.json``, ``meta/episodes/*.parquet``, the data
Parquet files and each MP4's ``moov`` sample tables through member views. It
never reads media data or demuxes packets, except once for a file outside the
supported MP4 subset. It writes:

- an episode table (row start, length, fps) keyed by pack-local episode index,
- a per-episode camera table: member, frame offset ``round(from_timestamp x fps)``,
  PTS step and an arithmetic flag, plus the keyframe range,
- float32 state and actions with availability masks in the output column space,
- fallback timelines for camera spans that are off the nominal grid.
"""

from __future__ import annotations

import json
import math
import os
import struct
import tempfile
import time
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ... import generator_tag
from ...core.digest import canonical_json
from ...core.index import PackRecord
from ...core.members import Member, MemberTable, MemberView
from ...core.sampler import Unit
from ...core.staging import scratch_path
from ...pipeline.format import Reserve
from .mp4 import MP4Timeline, demux_timeline, read_moov
from .profile import NS, SourceProfile

__all__ = [
    "ACTION",
    "ARRAY_FILES",
    "CAMERA_DTYPE",
    "EPISODE_DTYPE",
    "PREPARED_FORMAT",
    "STATE",
    "PreparedPack",
    "prepare_lerobot_pack",
]

PREPARED_FORMAT = "airdream-lerobot-prepared/1"
STATE = "observation.state"
ACTION = "action"
VIDEO_FIELDS = ("chunk_index", "file_index", "from_timestamp", "to_timestamp")
EPISODE_FIELDS = ("episode_index", "length", "dataset_from_index", "dataset_to_index",
                  "data/chunk_index", "data/file_index")
DATA_FIELDS = ("episode_index", "index", "frame_index", STATE, ACTION)
EPISODE_DTYPE = np.dtype([
    ("id", "<u8"), ("row_start", "<i8"), ("length", "<i8"), ("fps", "<i8"), ("first_anchor", "<u8"),
])
CAMERA_DTYPE = np.dtype([
    ("member", "<i8"), ("member_offset", "<i8"), ("member_size", "<i8"), ("frame_offset", "<i8"),
    ("pts_step", "<i8"), ("is_arithmetic", "?"), ("keyframe_pts", "<i8"),
    ("keys_start", "<i8"), ("keys_count", "<i8"), ("timeline_start", "<i8"), ("timeline_count", "<i8"),
])
ARRAY_FILES = ("episodes", "cameras", "anchor_times", "keyframes", "camera_pts", "camera_times",
               "state", "state_mask", "actions", "action_mask", "action_counts")


@dataclass(frozen=True, slots=True)
class _Camera:
    member: Member
    keys: np.ndarray
    pts: np.ndarray
    times: np.ndarray
    frame_offset: int = 0
    pts_step: int = 0


class _Preparation:
    def __init__(self, pack: PackRecord, tar_path: Path, roles: tuple[str, ...]) -> None:
        if scratch_path(tar_path).stat().st_size != pack.size:
            raise ValueError(f"leased archive differs from the index: {pack.pack_id}")
        self.pack = pack
        self.started = time.perf_counter()
        self.roles = roles
        self.videos: dict[Member, MP4Timeline] = {}
        self.members: dict[Member, tuple[int, int]] = {}
        self.fallbacks: dict[str, str] = {}
        self.episodes: list[tuple] = []
        self.camera_rows: list[np.ndarray] = []
        self.keyframes: list[np.ndarray] = []
        self.camera_times: list[np.ndarray] = []
        self.camera_pts: list[np.ndarray] = []
        self.key_count = self.timeline_count = 0

    def timeline(self, member: Member, tar_fd: int) -> MP4Timeline:
        value = self.videos.get(member)
        if value is None:
            with MemberView(tar_fd, member) as view:
                try:
                    value = read_moov(view)
                except (ValueError, IndexError, struct.error, OverflowError) as error:
                    value = demux_timeline(view, str(error))
            self.videos[member] = value
        return value

    def add_episode(self, episode: tuple, cameras: Mapping[str, _Camera]) -> None:
        self.episodes.append(episode)
        rows = np.zeros(len(self.roles), dtype=CAMERA_DTYPE)
        rows["member"] = -1
        for role, camera in cameras.items():
            member = camera.member
            if not len(camera.keys) or camera.keys[0] > camera.pts[0]:
                raise ValueError(f"camera has no preceding sync sample: {member.pack_id}/{member.member_path}")
            if member not in self.members:
                self.members[member] = (len(self.members), self.key_count)
                self.keyframes.append(camera.keys)
                self.key_count += len(camera.keys)
            number, keys_start = self.members[member]
            arithmetic = bool(camera.pts_step)
            rows[self.roles.index(role)] = (
                number, member.offset_data, member.size, camera.frame_offset, camera.pts_step,
                arithmetic, camera.keys[np.searchsorted(camera.keys, camera.pts[0], side="right") - 1],
                keys_start, len(camera.keys), self.timeline_count, 0 if arithmetic else len(camera.pts),
            )
            if not arithmetic:
                self.camera_pts.append(camera.pts)
                self.camera_times.append(camera.times)
                self.timeline_count += len(camera.pts)
        self.camera_rows.append(rows)

    def write(self, path: Path, anchor_times: np.ndarray, state: np.ndarray, state_mask: np.ndarray,
              actions: np.ndarray, action_mask: np.ndarray, reserve: Reserve) -> dict:
        counts = np.empty(len(actions) + 1, dtype=np.int64)
        counts[0] = 0
        np.cumsum(action_mask.sum(axis=1), out=counts[1:])
        arrays = {
            "episodes": np.asarray(self.episodes, dtype=EPISODE_DTYPE),
            "cameras": np.asarray(self.camera_rows, dtype=CAMERA_DTYPE).reshape(len(self.episodes), len(self.roles)),
            "anchor_times": anchor_times,
            "keyframes": _concat(self.keyframes),
            "camera_pts": _concat(self.camera_pts),
            "camera_times": _concat(self.camera_times),
            "state": state, "state_mask": state_mask, "actions": actions, "action_mask": action_mask,
            "action_counts": counts,
        }
        stats = {
            "media_files": len(self.videos),
            "moov_bytes_read": sum(video.moov_bytes_read for video in self.videos.values()),
            "prep_packet_demuxes": sum(video.fallback is not None for video in self.videos.values()),
            "arithmetic_episode_cameras": int(arrays["cameras"]["is_arithmetic"].sum()),
            "fallback_episode_cameras": int(np.count_nonzero(arrays["cameras"]["timeline_count"])),
            "fallback_files": self.fallbacks,
        }
        metadata = {
            "format": PREPARED_FORMAT,
            "generator": generator_tag(),
            "pack_id": self.pack.pack_id,
            "pack_sha256": self.pack.sha256,
            "roles": list(self.roles),
            "members": [[member.member_path, member.offset_data, member.size] for member in self.members],
            "stats": stats,
        }
        # Include .npy headers, filesystem block rounding and the metadata file.
        budget = sum(array.nbytes + 8192 for array in arrays.values()) + len(canonical_json(metadata)) + 8192
        stats["reserved_bytes"] = budget
        reserve(budget)
        for name, array in arrays.items():
            np.save(path / f"{name}.npy", array, allow_pickle=False)
        stats["seconds"] = time.perf_counter() - self.started
        stats["bytes_written"] = sum(file.stat().st_size for file in path.iterdir())
        with tempfile.NamedTemporaryFile(dir=path, prefix=".metadata.", delete=False) as partial:
            partial.write(canonical_json(metadata) + b"\n")
        os.replace(partial.name, path / "metadata.json")
        return stats


def _concat(parts: list[np.ndarray]) -> np.ndarray:
    return np.concatenate(parts) if parts else np.empty(0, dtype=np.int64)


class PreparedPack:
    """Read-only memory-mapped arrays of a prepared pack, tied to its verified TAR."""

    def __init__(self, path: str | Path, tar_path: str | Path, sha256: str) -> None:
        self.path = scratch_path(path)
        self.tar_path = scratch_path(tar_path)
        self.sha256 = sha256
        metadata = json.loads((self.path / "metadata.json").read_bytes())
        self.pack_id: str = metadata["pack_id"]
        if metadata.get("format") != PREPARED_FORMAT or metadata.get("pack_sha256") != sha256:
            raise ValueError(f"preparation identity differs from the lease: {self.pack_id}")
        self.stats = metadata["stats"]
        self.role_indices = {role: i for i, role in enumerate(metadata["roles"])}
        self.members = tuple(Member(self.pack_id, *fields) for fields in metadata["members"])
        # The ndarray views keep their read-only memory maps alive as bases.
        self.arrays: dict[str, np.ndarray] = {
            key: np.asarray(np.load(self.path / f"{key}.npy", mmap_mode="r", allow_pickle=False))
            for key in ARRAY_FILES
        }
        self._episode_rows = {int(key): i for i, key in enumerate(self.arrays["episodes"]["id"])}

    def close(self) -> None:
        """Drop the memory maps."""
        self.arrays.clear()

    def __enter__(self) -> PreparedPack:  # noqa: PYI034 - concrete class used as a context manager
        return self

    def __exit__(self, *unused: object) -> None:
        self.close()

    def episode_info(self, unit: Unit) -> tuple[int, np.void, int]:
        """(episode row, episode record, first episode-local frame) of a unit; validates its range."""
        if unit.pack_id != self.pack_id or unit.count < 1 or unit.stride < 1:
            raise ValueError(f"invalid unit for prepared pack {self.pack_id}: {unit}")
        row = self._episode_rows.get(unit.segment_id)
        if row is None:
            raise ValueError(f"pack {self.pack_id} has no episode {unit.segment_id}")
        episode = self.arrays["episodes"][row]
        start = unit.start - int(episode["first_anchor"])
        if start < 0 or start + (unit.count - 1) * unit.stride >= episode["length"]:
            raise ValueError(f"unit falls outside episode {unit.segment_id} of pack {self.pack_id}")
        return row, episode, start

    def episode_offsets(self, unit: Unit) -> tuple[int, np.void, np.ndarray]:
        """Like :meth:`episode_info`, with the episode-local frame of every sample."""
        row, episode, start = self.episode_info(unit)
        return row, episode, np.arange(unit.count, dtype=np.int64) * unit.stride + start


def _lerobot_camera(
    member: Member, timeline: MP4Timeline, begin: float, end: float, length: int, fps: int,
) -> _Camera:
    if not math.isfinite(begin) or not math.isfinite(end) or begin < 0 or end <= begin:
        raise ValueError(f"invalid video timestamp interval: {member.member_path}")
    tick = float(timeline.time_base)
    tolerance = max(1e-6, tick * 1.01)
    if abs((end - begin) - length / fps) > tolerance:
        raise ValueError(f"video interval differs from episode length: {member.member_path}")
    # Snap only errors explainable by the codec time base.
    seconds = timeline.pts * tick - begin
    nearest = np.rint(seconds * fps).astype(np.int64)
    within = (nearest >= 0) & (nearest < length)
    selected = nearest[within]
    pts = timeline.pts[within]
    if not len(selected) or np.any(np.diff(selected) <= 0) or np.any(
        np.abs(seconds[within] - selected / fps) > tolerance
    ):
        raise ValueError(f"video has an invalid nominal episode timeline: {member.member_path}")
    frame_offset = round(begin * fps)
    grid_step = 1 / (timeline.time_base * fps)
    step = int(grid_step)
    arithmetic = timeline.fallback is None and grid_step.denominator == 1 and (
        len(selected) == length and np.array_equal(selected, np.arange(length, dtype=np.int64))
        and np.all(pts == (selected + frame_offset) * step)
    )
    return _Camera(member, timeline.keys, pts, selected * NS // fps, frame_offset, step if arithmetic else 0)


def _episode_locations(pack: PackRecord, tar_fd: int, members: MemberTable, source: SourceProfile) -> list[dict]:
    from pyarrow import parquet

    with MemberView(tar_fd, members.get(pack.pack_id, "meta/info.json")) as view:
        info = json.load(view)
    if info.get("codebase_version") != "v3.0" or info.get("fps") != source.fps:
        raise ValueError(f"unexpected LeRobot version or fps: {pack.pack_id}")
    width = len(source.published_mask)
    for name in (STATE, ACTION):
        feature = info["features"][name]
        valid = tuple(feature.get("valid_mask") or source.published_mask)
        if feature["shape"] != [width] or valid != source.published_mask:
            raise ValueError(f"feature contract differs from the source profile: {pack.pack_id}/{name}")
    columns = EPISODE_FIELDS + tuple(
        f"videos/observation.images.{role}/{field}" for role in source.roles for field in VIDEO_FIELDS
    )
    locations: dict[int, dict] = {}
    for path in members.paths(pack.pack_id):
        if path.startswith("meta/episodes/") and path.endswith(".parquet"):
            with MemberView(tar_fd, members.get(pack.pack_id, path)) as view, \
                    parquet.ParquetFile(view) as parquet_file:
                if not set(columns).issubset(parquet_file.schema_arrow.names):
                    raise ValueError(f"episode metadata lacks span or camera columns: {pack.pack_id}/{path}")
                for row in parquet_file.read(columns=list(columns), use_threads=False).to_pylist():
                    key = row["episode_index"]
                    if key in locations:
                        raise ValueError(f"duplicate pack-local episode: {pack.pack_id}/{key}")
                    locations[key] = row
    if sorted(locations) != list(range(len(locations))) or not locations:
        raise ValueError(f"pack-local episodes are not 0..n-1: {pack.pack_id}")
    return [locations[key] for key in range(len(locations))]


def _data_path(location: dict) -> str:
    return f'data/chunk-{location["data/chunk_index"]:03d}/file-{location["data/file_index"]:03d}.parquet'


def _lerobot_rows(column: object, width: int, enabled: np.ndarray) -> np.ndarray:
    raw = column.combine_chunks().flatten().to_numpy(zero_copy_only=False).astype(np.float32, copy=False)
    if raw.size != len(column) * width:
        raise ValueError(f"stored vector does not match the source dimension {width}")
    return raw.reshape(len(column), width)[:, enabled]


def prepare_lerobot_pack(
    pack: PackRecord, tar_path: str | Path, source: SourceProfile, out_dir: str | Path, reserve: Reserve, *,
    output_dim: int = 34, members: MemberTable | None = None,
) -> dict:
    """Prepare a verified LeRobot v3 TAR into ``out_dir``; return preparation statistics.

    Episodes are keyed by their pack-local ``episode_index``, which is the
    run index's segment ID for AirDream packs.
    """
    from pyarrow import parquet

    tar_path = scratch_path(tar_path)
    out_dir = scratch_path(out_dir)
    members = MemberTable.from_tar(tar_path, pack.pack_id) if members is None else members
    build = _Preparation(pack, tar_path, source.roles)
    width = len(source.published_mask)
    enabled = np.asarray(source.published_mask, dtype=bool)
    columns = np.asarray(source.output_columns)[enabled]
    if (output_dim < 1 or np.any(columns < 0) or np.any(columns >= output_dim)
            or len(np.unique(columns)) != len(columns)):
        raise ValueError(f"invalid state/action mapping for {pack.source}")
    with tar_path.open("rb") as archive:
        fd = archive.fileno()
        locations = _episode_locations(pack, fd, members, source)
        total = sum(int(location["length"]) for location in locations)
        state = np.zeros((total, output_dim), np.float32)
        actions = np.zeros_like(state)
        state_mask = np.zeros(state.shape, bool)
        action_mask = np.zeros(state.shape, bool)
        files: dict[str, list[tuple[int, int, int]]] = defaultdict(list)
        row_start = 0
        for key, location in enumerate(locations):
            length = int(location["length"])
            if length < 1 or (location["dataset_from_index"], location["dataset_to_index"]) != (
                row_start, row_start + length,
            ):
                raise ValueError(f"episode rows are not contiguous: {pack.pack_id}/{key}")
            cameras = {}
            for role in source.roles:
                prefix = f"videos/observation.images.{role}"
                chunk, file, begin, end = (location[f"{prefix}/{field}"] for field in VIDEO_FIELDS)
                if (chunk, file, begin, end) == (None, None, None, None):
                    continue
                if None in (chunk, file, begin, end):
                    raise ValueError(f"incomplete camera span: {pack.pack_id}/{key}/{role}")
                path = f"{prefix}/chunk-{chunk:03d}/file-{file:03d}.mp4"
                member = members.get(pack.pack_id, path)
                video = build.timeline(member, fd)
                try:
                    camera = _lerobot_camera(member, video, begin, end, length, source.fps)
                except ValueError:
                    if video.fallback is not None:
                        raise
                    with MemberView(fd, member) as view:
                        video = demux_timeline(view, "sample-table timestamps fail the nominal source checks")
                    build.videos[member] = video
                    camera = _lerobot_camera(member, video, begin, end, length, source.fps)
                if not camera.pts_step:
                    build.fallbacks[path] = video.fallback or "off-grid or incomplete episode timeline"
                cameras[role] = camera
            build.add_episode((key, row_start, length, source.fps, 0), cameras)
            files[_data_path(location)].append((row_start, length, key))
            row_start += length

        for path, spans in files.items():
            with MemberView(fd, members.get(pack.pack_id, path)) as view, parquet.ParquetFile(view) as parquet_file:
                if not set(DATA_FIELDS).issubset(parquet_file.schema_arrow.names):
                    raise ValueError(f"incomplete state/action data: {pack.pack_id}/{path}")
                table = parquet_file.read(columns=list(DATA_FIELDS), use_threads=False)
            first = int(table["index"][0].as_py()) if len(table) else 0
            state_rows = _lerobot_rows(table[STATE], width, enabled)
            action_rows = _lerobot_rows(table[ACTION], width, enabled)
            row_indices = table["index"].to_numpy()
            episode_indices = table["episode_index"].to_numpy()
            frame_indices = table["frame_index"].to_numpy()
            for start, length, key in spans:
                expected = np.arange(length, dtype=np.int64)
                rows = slice(start - first, start - first + length)
                if (start < first or start - first + length > len(table)
                        or not np.array_equal(frame_indices[rows], expected)
                        or not np.array_equal(row_indices[rows], start + expected)
                        or not np.all(episode_indices[rows] == key)):
                    raise ValueError(f"row identity differs from the episode table: {pack.pack_id}/{key}")
                target = slice(start, start + length)
                raw = state_rows[rows]
                finite = np.isfinite(raw)
                state[target, columns] = np.where(finite, raw, 0)
                state_mask[target, columns] = finite
                shift = source.action_row_shift
                raw = action_rows[start - first:start - first + length - shift]
                finite = np.isfinite(raw)
                target = slice(start + shift, start + length)
                actions[target, columns] = np.where(finite, raw, 0)
                action_mask[target, columns] = finite

    return build.write(out_dir, np.empty(0, np.int64), state, state_mask, actions, action_mask, reserve)
