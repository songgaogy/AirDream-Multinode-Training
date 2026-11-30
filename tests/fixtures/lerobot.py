# SPDX-License-Identifier: MIT
# Maintained by AirDream group, Institute for AI Industry Research (AIR), Tsinghua University.
"""Synthetic LeRobot v3 packs encoded at test time, and an independent per-sample reference.

Each camera file holds every episode of the pack back to back, preceded by
``camera`` leading frames (so ``from_timestamp`` differs per camera). Clips are
64x48 H.264 with a keyframe every 8 frames; B-frames and a missing frame (an
off-grid timeline) can be requested per camera. The reference decodes every
file sequentially with PyAV and reads Parquet with pyarrow, without using any
preparation, planning or decoding code of the package.
"""

from __future__ import annotations

import hashlib
import io
import json
import tarfile
from bisect import bisect_right
from collections.abc import Mapping
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path

import av
import numpy as np
import pyarrow as pa
from pyarrow import parquet

from airdream_train.core.index import PackRecord
from airdream_train.datasets.airdream.profile import NS, RobotProfile, SourceProfile

__all__ = ["ACTION", "STATE", "LeRobotPack", "reference_sample", "write_lerobot_pack"]

STATE = "observation.state"
ACTION = "action"
WIDTH, HEIGHT = 64, 48


def _parquet_bytes(table: pa.Table, *, row_group_size: int | None = None) -> bytes:
    payload = pa.BufferOutputStream()
    parquet.write_table(table, payload, row_group_size=row_group_size)
    return payload.getvalue().to_pybytes()


def _clip(fps: int, phase: int, frames: int, *, bframes: int, missing: frozenset[int]) -> bytes:
    output = io.BytesIO()
    with av.open(output, "w", format="mp4") as container:
        stream = container.add_stream("libx264", rate=fps)
        stream.width, stream.height, stream.pix_fmt = WIDTH, HEIGHT, "yuv420p"
        stream.options = {"g": "8", "bf": str(bframes), "threads": "1", "scenecut": "0"}
        pixels = np.indices((HEIGHT, WIDTH, 3), dtype=np.int64).sum(axis=0)
        for number in range(frames):
            if number in missing:
                continue
            frame = av.VideoFrame.from_ndarray(((pixels * 3 + number * phase) % 256).astype(np.uint8), format="rgb24")
            frame.pts = number
            frame.time_base = Fraction(1, fps)
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    return output.getvalue()


@dataclass(frozen=True)
class LeRobotPack:
    """A written pack, its record and what the reference needs to rebuild samples."""

    record: PackRecord
    path: Path
    source: SourceProfile
    episodes: int
    frames: int
    camera_paths: Mapping[str, str] = field(default_factory=dict)


def write_lerobot_pack(
    archive_root: Path, dataset: str, source: SourceProfile, *, pack_number: int = 0, episodes: int = 2,
    frames: int = 40, bframes: Mapping[str, int] | None = None, missing: Mapping[str, tuple[int, ...]] | None = None,
    nan_state: tuple[int, int] | None = None,
) -> LeRobotPack:
    """Write one pack below ``archive_root`` and return its record.

    ``missing[role]`` lists file-frame numbers to omit from that camera
    (making its timeline off-grid); ``nan_state`` = (row, stored dimension)
    stores a NaN so the state mask must clear that cell.
    """
    origin = "umi" if source.action_row_shift else "robot"
    pack_id = f"{origin}/{dataset}/fixture_robot/fixture_task/pack-{pack_number:06d}"
    tar_path = archive_root / f"{pack_id}.tar"
    tar_path.parent.mkdir(parents=True, exist_ok=True)
    width = len(source.published_mask)
    locations, rows = [], []
    for episode in range(episodes):
        location = {
            "episode_index": episode, "length": frames,
            "dataset_from_index": episode * frames, "dataset_to_index": (episode + 1) * frames,
            "data/chunk_index": 0, "data/file_index": 0,
        }
        for camera, role in enumerate(source.roles):
            prefix = f"videos/observation.images.{role}"
            location[f"{prefix}/chunk_index"] = location[f"{prefix}/file_index"] = 0
            location[f"{prefix}/from_timestamp"] = (episode * frames + camera) / source.fps
            location[f"{prefix}/to_timestamp"] = ((episode + 1) * frames + camera) / source.fps
        locations.append(location)
        for frame in range(frames):
            state = [float(pack_number * 1_000_000 + episode * 100_000 + frame * 100 + dim) for dim in range(width)]
            if nan_state == (episode * frames + frame, 0):
                state[0] = float("nan")
            rows.append({
                "episode_index": episode, "index": episode * frames + frame, "frame_index": frame,
                "timestamp": float(np.float32(frame / source.fps)),
                STATE: state,
                ACTION: [float(pack_number * 1_000_000 + episode * 100_000 + (frame + 1) * 100 + dim + 0.5)
                         for dim in range(width)],
            })
    info = {
        "codebase_version": "v3.0", "fps": source.fps,
        "features": {key: {"shape": [width], "valid_mask": list(source.published_mask)} for key in (STATE, ACTION)},
    }
    payloads = {
        "meta/info.json": json.dumps(info).encode(),
        "meta/episodes/chunk-000/file-000.parquet": _parquet_bytes(pa.Table.from_pylist(locations)),
        # Row groups deliberately straddle episode boundaries.
        "data/chunk-000/file-000.parquet": _parquet_bytes(pa.Table.from_pylist(rows), row_group_size=23),
    }
    camera_paths = {}
    for camera, role in enumerate(source.roles):
        path = f"videos/observation.images.{role}/chunk-000/file-000.mp4"
        payloads[path] = _clip(source.fps, 7 * (camera + 1) + pack_number, camera + episodes * frames,
                               bframes=(bframes or {}).get(role, 0),
                               missing=frozenset((missing or {}).get(role, ())))
        camera_paths[role] = path
    with tarfile.open(tar_path, "w", format=tarfile.USTAR_FORMAT) as archive:
        for path, payload in sorted(payloads.items()):
            info_row = tarfile.TarInfo(path)
            info_row.size = len(payload)
            info_row.mode = 0o644
            archive.addfile(info_row, io.BytesIO(payload))
    digest = hashlib.sha256(tar_path.read_bytes()).hexdigest()
    record = PackRecord(pack_id, f"{pack_id}.tar", tar_path.stat().st_size, digest, dataset)
    return LeRobotPack(record, tar_path, source, episodes, frames, camera_paths)


class _VideoReference:
    """Every frame of one camera file, decoded sequentially, keyed by presentation order."""

    def __init__(self, payload: bytes, profile: RobotProfile) -> None:
        with av.open(io.BytesIO(payload)) as container:
            stream = container.streams.video[0]
            self.time_base = stream.time_base
            self.frames = {}
            for image in container.decode(stream):
                rgb = image.reformat(width=profile.width, height=profile.height, format="rgb24").to_ndarray()
                self.frames[image.pts] = rgb
        self.pts = sorted(self.frames)


class _PackReference:
    def __init__(self, pack: LeRobotPack, profile: RobotProfile) -> None:
        self.pack = pack
        self.profile = profile
        with tarfile.open(pack.path, "r:") as archive:
            payloads = {info.name: archive.extractfile(info).read() for info in archive if info.isreg()}
        self.locations = parquet.read_table(
            pa.BufferReader(payloads["meta/episodes/chunk-000/file-000.parquet"])).to_pylist()
        data = parquet.read_table(pa.BufferReader(payloads["data/chunk-000/file-000.parquet"]))
        width = len(pack.source.published_mask)
        self.state = np.asarray(data[STATE].to_pylist(), dtype=np.float32).reshape(-1, width)
        self.actions = np.asarray(data[ACTION].to_pylist(), dtype=np.float32).reshape(-1, width)
        self.videos = {role: _VideoReference(payloads[path], profile) for role, path in pack.camera_paths.items()}

    def camera_times(self, role: str, episode: int) -> tuple[list[int], list[int], bool]:
        """(episode-local tick ns, pts) of the frames inside the episode, and whether it is on the grid."""
        location = self.locations[episode]
        fps, length = self.pack.source.fps, location["length"]
        begin = location[f"videos/observation.images.{role}/from_timestamp"]
        video = self.videos[role]
        ticks, pts = [], []
        for value in video.pts:
            seconds = float(value * video.time_base) - begin
            frame = round(seconds * fps)
            if 0 <= frame < length:
                ticks.append(frame * NS // fps)
                pts.append(value)
        return ticks, pts, len(ticks) == length


def reference_sample(references: dict, pack: LeRobotPack, profile: RobotProfile, episode: int,
                     frame: int) -> dict[str, np.ndarray]:
    """Rebuild one sample (anchor ``frame`` of ``episode``) independently of the package."""
    key = (pack.record.pack_id, profile)
    if key not in references:
        references[key] = _PackReference(pack, profile)
    reference = references[key]
    source = pack.source
    fps = source.fps
    location = reference.locations[episode]
    length, row_start = location["length"], location["dataset_from_index"]
    out = profile.schema().empty()
    enabled = np.asarray(source.published_mask, dtype=bool)
    columns = np.asarray(source.output_columns)[enabled]

    stored = reference.state[row_start + frame][enabled]
    finite = np.isfinite(stored)
    out["state"][columns] = np.where(finite, stored, 0)
    out["state_mask"][columns] = finite
    for ahead in range(profile.action_horizon):
        target = frame + ahead + 1
        if target >= length or target - source.action_row_shift < 0:
            continue
        stored = reference.actions[row_start + target - source.action_row_shift][enabled]
        finite = np.isfinite(stored)
        out["actions"][ahead, columns] = np.where(finite, stored, 0)
        out["action_mask"][ahead, columns] = finite

    timelines = {role: reference.camera_times(role, episode) for role in source.roles}
    off_grid = not all(on_grid for _, _, on_grid in timelines.values())
    anchor_ns = frame * NS // fps
    for history, offset in enumerate(profile.history_offsets_ns):
        requested = anchor_ns + offset
        chosen = {}
        for camera, role in enumerate(profile.camera_roles):
            if role not in timelines or requested < 0:
                continue
            ticks, pts, _ = timelines[role]
            index = bisect_right(ticks, requested) - 1
            if index >= 0 and requested - ticks[index] <= profile.max_age_ns:
                chosen[camera] = (ticks[index], pts[index], role)
        newest = max((tick for tick, _, _ in chosen.values()), default=0)
        for camera, (tick, value, role) in chosen.items():
            if off_grid and newest - tick > profile.max_camera_skew_ns:
                continue
            out["observation_mask"][camera, history] = True
            out["observation_ns"][camera, history] = tick
            out["frames"][camera, history] = reference.videos[role].frames[value]
    return out
