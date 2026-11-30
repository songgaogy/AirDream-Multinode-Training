# SPDX-License-Identifier: MIT
# Maintained by AirDream group, Institute for AI Industry Research (AIR), Tsinghua University.
"""Regenerate ``airdream/``: a small digest-pinned fixture in the AirDream upload catalog format.

Pack TARs reuse the H.264 clips of ``h264/alpha-00.tar`` under LeRobot member
paths. Usage: ``python generate_airdream.py --output DIR``.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import tarfile
import tempfile
from pathlib import Path

from pyarrow import Table, parquet

__all__ = [
    "ABC_ADJACENT", "ABC_DENIED", "ABC_TRAIN", "ABC_VAL", "ABC_VALIDATION", "FASTUMI_DUAL",
    "FASTUMI_DUAL_PACK", "FASTUMI_SINGLE", "FASTUMI_SINGLE_PACK", "GALAXEA", "GALAXEA_TRAIN", "generate",
]

ABC_TRAIN = "abc_130k_train"
ABC_VAL = "abc_130k_val"
GALAXEA = "galaxea_open_world_train"
FASTUMI_DUAL = "fastumi_100k_dual_arm_train"
FASTUMI_SINGLE = "fastumi_100k_single_arm_train"
ABC_DENIED = (
    "robot/abc_130k_train/yam_bimanual/insert/pack-000062",
    "robot/abc_130k_train/yam_bimanual/pick_place/pack-000033",
    "robot/abc_130k_train/yam_bimanual/tool_use/pack-000008",
)
ABC_ADJACENT = "robot/abc_130k_train/yam_bimanual/insert/pack-000061"
ABC_VALIDATION = "robot/abc_130k_val/yam_bimanual/insert/pack-000062"
GALAXEA_TRAIN = "robot/galaxea_open_world_train/r1lite/pick_place/pack-000033"
FASTUMI_DUAL_PACK = f"umi/{FASTUMI_DUAL}/fastumi_umi_gripper/fixture/pack-000000"
FASTUMI_SINGLE_PACK = f"umi/{FASTUMI_SINGLE}/fastumi_umi_gripper/fixture/pack-000000"
DEFAULT_VIDEO_TAR = Path(__file__).resolve().parent / "h264/alpha-00.tar"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _tar(path: Path, video_tar: Path, roles: tuple[str, ...]) -> list[dict]:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(video_tar, "r:") as reference, \
            tarfile.open(path, "w", format=tarfile.USTAR_FORMAT) as output:
        for role in roles:
            payload = reference.extractfile(f"videos/{role}.mp4").read()
            member = tarfile.TarInfo(f"videos/observation.images.{role}/chunk-000/file-000.mp4")
            member.size = len(payload)
            member.mode = 0o644
            output.addfile(member, io.BytesIO(payload))
    with tarfile.open(path, "r:") as archive:
        return [
            {"member_path": member.name, "offset_data": member.offset_data, "size": member.size}
            for member in archive
        ]


def _snapshot(
    output: Path, video_tar: Path, dataset: str, split: str, pack_ids: tuple[str, ...],
    *, archive_root: Path, roles: tuple[str, ...],
) -> tuple[Path, str]:
    source_id = hashlib.sha256(dataset.encode()).hexdigest()
    tables = {name: [] for name in (
        "datasets", "packs", "pack_members", "episodes", "task_groups", "dataset_stats",
    )}
    artifacts = []
    for position, pack_id in enumerate(pack_ids):
        relative = f"{pack_id}.tar"
        archive = archive_root / relative
        tables["pack_members"].extend(
            {"pack_id": pack_id, **row} for row in _tar(archive, video_tar, roles)
        )
        # Deliberately unusable producer URI. Only the managed relative
        # pack path can open a fixture archive.
        uri = f"ssh://provenance.invalid/unavailable/{relative}"
        tar_identity = {"tar_uri": uri, "tar_sha256": _sha(archive), "tar_size": archive.stat().st_size}
        artifacts.append(
            {"pack_id": pack_id, "dataset_name": dataset, "source_id": source_id, **tar_identity,
             "object_size": tar_identity["tar_size"], "object_sha256": tar_identity["tar_sha256"],
             "encoding": "tar", "compression": None, "offset_domain": "decoded_tar",
             "member_index": "pack_members.parquet", "pack_json_sha256": "a" * 64,
             "dir_manifest_sha256": "b" * 64}
        )
        tables["packs"].append({
            "pack_id": pack_id, "dataset_name": dataset, "split": split, "pack_relpath": pack_id,
            "num_episodes": 1 if pack_id in ABC_DENIED else 2,
            "num_frames": 12 if pack_id in ABC_DENIED else 24,
            **tar_identity,
        })
        for local_index in range(2):
            episode_id = position * 2 + local_index + 9
            tables["episodes"].append({
                "pack_id": pack_id, "episode_uid": f"{dataset}/{episode_id:06d}",
                "pack_episode_index": local_index, "source_split": "test" if split == "val" else split,
                "source_episode_index": episode_id, "length_frames": 12, "fps": 10,
            })

    # The producer episode table does not promise grouping in artifact order.
    tables["episodes"] = tables["episodes"][1::2] + tables["episodes"][::2]
    totals = {"num_packs": len(pack_ids)}
    for count in ("num_episodes", "num_frames"):
        totals[count] = sum(row[count] for row in tables["packs"])
    tables["datasets"].append({"dataset_name": dataset, "split": split, **totals})
    tables["task_groups"].append(
        {"task_text": "synthetic", "task_group": "fixture", "mapping_version": "1"}
    )
    tables["dataset_stats"].append(
        {"dataset_name": dataset, "feature": "action", "dim_index": 0, "count": totals["num_frames"],
         "mean": 0.0, "std": 0.0, "min": 0.0, "max": 0.0,
         **{key: 0.0 for key in ("q01", "q10", "q50", "q90", "q99")}}
    )
    metadata = output / dataset
    metadata.mkdir(parents=True, exist_ok=True)
    files = {}
    for name, rows in tables.items():
        path = metadata / f"{name}.parquet"
        parquet.write_table(Table.from_pylist(rows), path, compression="none")
        files[path.name] = {"size": path.stat().st_size, "sha256": _sha(path)}
    manifest = {
        "format": "upload-dataset-manifest/v1", "dataset_name": dataset, "source_id": source_id,
        **totals, "artifacts": artifacts, "metadata_files": files,
        "tables": {Path(name).stem: info["sha256"] for name, info in files.items()},
        "object_bytes": sum(row["object_size"] for row in artifacts),
    }
    path = metadata / "manifest.json"
    path.write_bytes(json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode())
    return path, _sha(path)


def generate(output: Path, video_tar: Path = DEFAULT_VIDEO_TAR) -> dict[str, str]:
    pins = {}
    archive_root = output / "managed-archives"
    roles = ("head", "left_wrist", "right_wrist")
    for dataset, split, ids in (
        (ABC_TRAIN, "train", (ABC_ADJACENT, *ABC_DENIED)),
        (ABC_VAL, "val", (ABC_VALIDATION,)),
        (GALAXEA, "train", (GALAXEA_TRAIN,)),
    ):
        _, pins[dataset] = _snapshot(
            output, video_tar, dataset, split, ids, archive_root=archive_root, roles=roles,
        )
    # FastUMI tests consume the catalog only. Derive consistent member offsets
    # and digests from temporary TARs without retaining additional payloads.
    with tempfile.TemporaryDirectory(dir=output) as temporary:
        for dataset, pack_id, roles in (
            (FASTUMI_DUAL, FASTUMI_DUAL_PACK, ("left_wrist", "right_wrist")),
            (FASTUMI_SINGLE, FASTUMI_SINGLE_PACK, ("right_wrist",)),
        ):
            _, pins[dataset] = _snapshot(
                output, video_tar, dataset, "train", (pack_id,), archive_root=Path(temporary), roles=roles,
            )
    (output / "snapshot_sha256.json").write_text(json.dumps(pins, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return pins


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    generate(args.output)
