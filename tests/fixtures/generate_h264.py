# SPDX-License-Identifier: MIT
# Maintained by AirDream group, Institute for AI Industry Research (AIR), Tsinghua University.
"""Regenerate ``h264/``: a deterministic two-source normalized snapshot of TARs with H.264 video.

Each TAR holds three 48x32 H.264 clips (keyframe every 4 frames, no B-frames)
and two episode JSON members; ``snapshot.json``, ``episodes.parquet`` and
``pack_members.parquet`` form a version-1 normalized snapshot. Requires
``ffmpeg`` and ``ffprobe``. Usage: ``python generate_h264.py --output DIR``.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import subprocess
import tarfile
import tempfile
from pathlib import Path

from pyarrow import Table, parquet

__all__ = ["EPISODE_FRAMES", "ROLES", "generate"]

ROLES = ("head", "left_wrist", "right_wrist")
EPISODE_FRAMES = 12


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _clip(path: Path, hue_degrees: int) -> tuple[tuple[int, ...], tuple[int, ...]]:
    subprocess.run(
        [
            "ffmpeg", "-hide_banner", "-loglevel", "error",
            "-f", "lavfi", "-i", f"testsrc2=size=48x32:rate=10,hue=h={hue_degrees}",
            "-frames:v", str(2 * EPISODE_FRAMES), "-an", "-c:v", "libx264",
            "-threads", "1", "-filter_threads", "1", "-pix_fmt", "yuv420p",
            "-x264-params", "asm=0:keyint=4:min-keyint=4:scenecut=0:bframes=0:open-gop=0",
            "-movflags", "+faststart", "-map_metadata", "-1", "-fflags", "+bitexact",
            str(path),
        ],
        check=True,
    )
    result = subprocess.run(
        [
            "ffprobe", "-v", "error", "-show_entries", "frame=pts,key_frame:stream=codec_name",
            "-select_streams", "v:0", "-of", "json", str(path),
        ],
        check=True,
        capture_output=True,
    )
    media = json.loads(result.stdout)
    if media["streams"][0]["codec_name"] != "h264" or len(media["frames"]) != 2 * EPISODE_FRAMES:
        raise ValueError("fixture encoder did not produce the intended H.264 track")
    pts = tuple(int(row["pts"]) for row in media["frames"])
    keyframes = tuple(int(row["pts"]) for row in media["frames"] if row["key_frame"])
    return pts, keyframes


def _add_member(archive: tarfile.TarFile, name: str, payload: bytes) -> None:
    member = tarfile.TarInfo(name)
    member.size = len(payload)
    member.mtime = 0
    member.mode = 0o644
    archive.addfile(member, io.BytesIO(payload))


def _episode(timelines, serial: int, position: int) -> dict:
    observation_clock = tuple(i * 100_000_000 for i in range(EPISODE_FRAMES))
    cameras = {}
    for role, (name, pts, keyframes) in timelines.items():
        if role == "right_wrist" and position == 1 and serial % 2 == 0:
            continue
        lo = position * EPISODE_FRAMES + (role == "left_wrist" and position == 1)
        hi = (position + 1) * EPISODE_FRAMES
        skew = -70_000_000 if role == "right_wrist" and serial % 2 == 0 else 0
        cameras[role] = {
            "member_path": name,
            "video_pts": pts[lo:hi],
            "times_ns": [time + skew for time in observation_clock[: hi - lo]],
            "keyframe_pts": keyframes,
        }
    episode_id = serial * 2 + position
    return {
        "version": 1,
        "episode_id": episode_id,
        "first_anchor": position * 100,
        "times_ns": observation_clock,
        "cameras": cameras,
        "states": [[episode_id, i, i / 10 if i % 2 else None] for i in range(EPISODE_FRAMES)],
        "actions": [[episode_id + i / 10, i] for i in range(EPISODE_FRAMES)],
    }


def _pack(
    output: Path, work: Path, source: str, ordinal: int, serial: int,
    members: list[dict], episode_rows: list[dict],
) -> dict:
    pack_id = f"{source}-{ordinal:02d}"
    tar_path = output / f"{pack_id}.tar"
    timelines = {}
    member_start = len(members)
    with tarfile.open(tar_path, mode="w", format=tarfile.USTAR_FORMAT) as archive:
        for camera, role in enumerate(ROLES):
            clip = work / f"{pack_id}-{role}.mp4"
            pts, keyframes = _clip(clip, 21 * serial + 9 * camera)
            name = f"videos/{role}.mp4"
            _add_member(archive, name, clip.read_bytes())
            timelines[role] = (name, pts, keyframes)
        for position in range(2):
            episode = _episode(timelines, serial, position)
            episode_id = episode["episode_id"]
            encoded = json.dumps(episode, sort_keys=True, separators=(",", ":")).encode()
            _add_member(archive, f"episodes/{episode_id}.json", encoded)
            episode_rows.append({
                "pack_id": pack_id,
                "demonstration_id": f"{source}-{episode_id}",
                "episode_id": episode_id,
                "anchor_start": episode["first_anchor"],
                "anchor_count": len(episode["times_ns"]),
                "anchor_stride": 1,
                "member_start": member_start,
                "member_count": len(ROLES) + 2,
            })
    with tarfile.open(tar_path, "r:") as archive:
        for member in archive:
            members.append(
                {
                    "pack_id": pack_id,
                    "member_path": member.name,
                    "offset_data": member.offset_data,
                    "size": member.size,
                }
            )

    return {
        "pack_id": pack_id,
        "source": source,
        "relative_path": tar_path.name,
        "size": tar_path.stat().st_size,
        "sha256": _sha(tar_path),
    }


def generate(output: Path) -> None:
    output.mkdir(parents=True)
    member_rows: list[dict] = []
    episode_rows: list[dict] = []
    with tempfile.TemporaryDirectory(dir=output) as temporary:
        work = Path(temporary)
        packs = [
            _pack(output, work, source, ordinal, serial, member_rows, episode_rows)
            for serial, (source, ordinal) in enumerate(
                (source, ordinal) for source in ("alpha", "beta") for ordinal in range(4)
            )
        ]
    parquet_path = output / "pack_members.parquet"
    parquet.write_table(Table.from_pylist(member_rows), parquet_path, compression="none")
    episodes_path = output / "episodes.parquet"
    parquet.write_table(Table.from_pylist(episode_rows), episodes_path, compression="none")
    snapshot = {
        "version": 1,
        "encoding": "tar",
        "compression": None,
        "offset_domain": "decoded_tar",
        "split": "train",
        "pack_members_sha256": _sha(parquet_path),
        "episodes_sha256": _sha(episodes_path),
        "action_convention": "Synthetic absolute position targets in arbitrary fixture units",
        "coordinate_frame": "fixture_world",
        "source_action_units": {"alpha": "fixture_position", "beta": "fixture_position"},
        "packs": packs,
    }
    (output / "snapshot.json").write_text(
        json.dumps(snapshot, sort_keys=True, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="Path to a new fixture directory")
    generate(parser.parse_args().output)
