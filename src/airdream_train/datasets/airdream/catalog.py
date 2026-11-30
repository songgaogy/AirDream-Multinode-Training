# SPDX-License-Identifier: MIT
# Maintained by AirDream group, Institute for AI Industry Research (AIR), Tsinghua University.
"""Build run indexes from pinned AirDream catalogs without opening any training TAR.

Two catalog layouts are supported:

- the published upload catalog (``upload-dataset-manifest/v1``: ``manifest.json``
  plus ``datasets``, ``packs``, ``pack_members``, ``episodes``, ``task_groups``
  and ``dataset_stats`` Parquet tables), via :func:`build_airdream_index`;
- a normalized snapshot (version-1 decoded-TAR manifest plus a normalized
  episode Parquet with demonstration IDs), via :func:`build_normalized_index`.

Every table is verified against its pinned SHA-256 before use. Segment IDs of
AirDream indexes are pack-local episode indexes, the key the LeRobot pack
preparation uses. Three ABC packs with known catalog discrepancies are excluded
and recorded in the index until they are reconciled.
"""

from __future__ import annotations

import json
import os
import re
import statistics
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from itertools import groupby, pairwise
from pathlib import Path
from typing import BinaryIO

from ...core.digest import canonical_json, require_sha256, verify_stream
from ...core.index import PackRecord, PackSegments, Segment, build_index
from ...core.members import Member
from ...core.staging import relative_member_path, scratch_path

__all__ = [
    "ABC_DISCREPANT_PACK_IDS",
    "AirDreamEpisode",
    "AirDreamSnapshot",
    "AnchorRange",
    "NormalizedSnapshot",
    "build_airdream_index",
    "build_normalized_index",
    "select_packs",
]

ABC_DISCREPANT_PACK_IDS = frozenset(
    f"robot/abc_130k_train/yam_bimanual/{name}"
    for name in ("insert/pack-000062", "pick_place/pack-000033", "tool_use/pack-000008")
)
_FORMAT = "upload-dataset-manifest/v1"
_SPLITS = {"train": "train", "val": "validation"}
_UMI_DATASETS = frozenset({"fastumi_100k_dual_arm_train", "fastumi_100k_single_arm_train"})
_MEMBER_COLUMNS = ("pack_id", "member_path", "offset_data", "size")
_EPISODE_COLUMNS = (
    "pack_id", "episode_uid", "pack_episode_index", "source_split", "source_episode_index", "length_frames", "fps",
)
_COUNT_COLUMNS = ("num_episodes", "num_frames")
_UNUSED_TABLES = ("task_groups", "dataset_stats")
UINT64_MAX = (1 << 64) - 1


def _unsigned(value: object, name: str, *, minimum: int = 0) -> None:
    if type(value) is not int or not minimum <= value <= UINT64_MAX:
        raise ValueError(f"{name} must be an integer in [{minimum}, {UINT64_MAX}]")


@dataclass(frozen=True, slots=True)
class AirDreamSnapshot:
    """A published dataset snapshot: local ``manifest.json`` path and its pinned SHA-256."""

    manifest_path: str | Path
    manifest_sha256: str


@dataclass(frozen=True, slots=True)
class AirDreamEpisode:
    """One catalog episode as seen by an eligibility rule.

    ``episode_id`` is the numeric suffix of the producer UID
    (``<dataset>/<six or more digits>``); ``pack_episode_index`` is the segment ID.
    """

    pack_id: str
    episode_uid: str
    episode_id: int
    pack_episode_index: int
    source_split: str | None
    source_episode_index: int | None
    length_frames: int
    fps: int


@dataclass(frozen=True, slots=True)
class AnchorRange:
    """Eligible anchors ``start, start + stride, ...`` of one episode (``count`` of them)."""

    start: int
    count: int
    stride: int = 1


@dataclass(frozen=True, slots=True)
class _Catalog:
    path: Path
    manifest: dict
    dataset: str
    split: str

    @contextmanager
    def open_table(self, table_name: str) -> Iterator[BinaryIO]:
        name = table_name + ".parquet"
        hashes = self.manifest.get("tables", {})
        if not isinstance(hashes, dict):
            raise TypeError("AirDream manifest table hashes must be an object")
        expected = hashes.get(table_name)
        size = None
        if "metadata_files" in self.manifest:
            metadata = self.manifest["metadata_files"]
            entry = metadata.get(name) if isinstance(metadata, dict) else None
            if not isinstance(entry, dict):
                raise ValueError(f"AirDream manifest lacks the {name} size and digest")
            if table_name in hashes and expected != entry.get("sha256"):
                raise ValueError(f"AirDream manifest contains conflicting {name} digests")
            expected, size = entry.get("sha256"), entry.get("size")
            _unsigned(size, f"{name} size", minimum=1)
        require_sha256(expected)
        path = scratch_path(self.path.parent / name)
        if path.parent != self.path.parent:
            raise ValueError(f"AirDream metadata is outside the local snapshot directory: {name}")
        with path.open("rb") as stream:
            if size is not None and os.fstat(stream.fileno()).st_size != size:
                raise ValueError(f"AirDream {name} size mismatch")
            verify_stream(stream, expected, f"AirDream {name}")
            yield stream

    def rows(self, table_name: str, columns: tuple[str, ...]) -> Iterator[dict]:
        from pyarrow import parquet

        with self.open_table(table_name) as stream, parquet.ParquetFile(stream) as table:
            if any(column not in table.schema_arrow.names for column in columns):
                raise ValueError(f"AirDream {table_name}.parquet is missing required columns")
            for batch in table.iter_batches(batch_size=32_768, columns=list(columns)):
                values = batch.to_pydict()
                for row in zip(*(values[column] for column in columns), strict=True):
                    yield dict(zip(columns, row, strict=True))

    def has_column(self, table_name: str, column: str) -> bool:
        from pyarrow import parquet

        with self.open_table(table_name) as stream, parquet.ParquetFile(stream) as table:
            return column in table.schema_arrow.names


def _catalog(snapshot: AirDreamSnapshot) -> _Catalog:
    path = scratch_path(snapshot.manifest_path)
    with path.open("rb") as stream:
        verify_stream(stream, snapshot.manifest_sha256, "AirDream manifest")
        manifest_bytes = stream.read()
    manifest = json.loads(manifest_bytes)
    if not isinstance(manifest, dict) or manifest.get("format") != _FORMAT:
        raise ValueError(f"expected {_FORMAT}")
    canonical = canonical_json(manifest)
    if manifest_bytes not in (canonical, canonical + b"\n"):
        raise ValueError("AirDream manifest is not canonical JSON")
    dataset = manifest.get("dataset_name")
    if not isinstance(dataset, str) or re.fullmatch(r"[a-z0-9_]+", dataset) is None:
        raise ValueError("invalid AirDream dataset name")
    source_id = manifest.get("source_id")
    if not isinstance(source_id, str) or not source_id:
        raise ValueError("invalid AirDream source ID")
    catalog = _Catalog(path, manifest, dataset, "")
    datasets = list(catalog.rows("datasets", ("dataset_name", "split", "num_packs", *_COUNT_COLUMNS)))
    if len(datasets) != 1 or datasets[0]["dataset_name"] != dataset:
        raise ValueError("AirDream manifest and dataset table identities differ")
    row = datasets[0]
    if row["split"] not in _SPLITS:
        raise ValueError("AirDream dataset split must be train or val")
    for key in ("num_packs", *_COUNT_COLUMNS):
        _unsigned(row[key], f"dataset {key}", minimum=1)
        if manifest.get(key) != row[key]:
            raise ValueError(f"AirDream manifest and dataset table differ in {key}")
    return _Catalog(path, manifest, dataset, row["split"])


def _pack_table(catalog: _Catalog) -> tuple[dict[str, PackRecord], dict[str, tuple[int, int]]]:
    manifest = catalog.manifest
    records: dict[str, PackRecord] = {}
    prefixes = {("robot", catalog.dataset)}
    if catalog.dataset in _UMI_DATASETS:
        prefixes.add(("umi", catalog.dataset))
    artifacts = manifest.get("artifacts")
    if not isinstance(artifacts, list) or len(artifacts) != manifest["num_packs"]:
        raise ValueError("AirDream manifest artifact count differs from its dataset table")
    for artifact in artifacts:
        pack_id = artifact["pack_id"]
        relative = relative_member_path(pack_id)
        if (
            pack_id in records or str(relative) != pack_id
            or len(relative.parts) < 3 or relative.parts[:2] not in prefixes
            or artifact.get("dataset_name") != catalog.dataset
            or artifact.get("source_id") != manifest["source_id"]
        ):
            raise ValueError(f"duplicate or foreign AirDream artifact: {pack_id}")
        if (
            artifact.get("encoding") != "tar" or "compression" not in artifact
            or artifact["compression"] is not None or artifact.get("offset_domain") != "decoded_tar"
            or artifact.get("member_index") != "pack_members.parquet"
        ):
            raise ValueError(f"expected decoded uncompressed TAR offsets for {pack_id}")
        size, digest = artifact["tar_size"], artifact["tar_sha256"]
        _unsigned(size, "TAR size", minimum=1024)
        if size % 512 or artifact.get("object_size") != size or artifact.get("object_sha256") != digest:
            raise ValueError(f"uncompressed AirDream object and TAR identities differ: {pack_id}")
        # tar_uri and pack_relpath describe producer provenance. Resolve the
        # managed mount from the published logical identity alone.
        records[pack_id] = PackRecord(pack_id, f"{pack_id}.tar", size, digest, catalog.dataset)
    expected_counts: dict[str, tuple[int, int]] = {}
    columns = ("pack_id", "dataset_name", "split", "tar_size", "tar_sha256", *_COUNT_COLUMNS)
    for row in catalog.rows("packs", columns):
        pack_id = row["pack_id"]
        if pack_id in expected_counts or pack_id not in records:
            raise ValueError(f"duplicate or foreign AirDream pack row: {pack_id}")
        pack = records[pack_id]
        if (row["dataset_name"], row["split"], row["tar_size"], row["tar_sha256"]) != (
            catalog.dataset, catalog.split, pack.size, pack.sha256,
        ):
            raise ValueError(f"AirDream manifest and pack table identities differ: {pack_id}")
        for key in _COUNT_COLUMNS:
            _unsigned(row[key], f"pack {key}", minimum=1)
        expected_counts[pack_id] = (row["num_episodes"], row["num_frames"])
    if records.keys() != expected_counts.keys():
        raise ValueError("AirDream manifest and pack table membership differs")
    episodes, frames = map(sum, zip(*expected_counts.values(), strict=True))
    if (episodes, frames) != (manifest["num_episodes"], manifest["num_frames"]):
        raise ValueError("AirDream pack total counts differ from the manifest")
    return records, expected_counts


def _member_spans(catalog: _Catalog, packs: Mapping[str, PackRecord]) -> dict[str, tuple[int, int]]:
    """Validate one pack's members at a time and record snapshot-local row spans."""
    spans: dict[str, tuple[int, int]] = {}
    current = None
    start = 0
    index = -1
    intervals: list[tuple[int, int]] = []
    names: set[str] = set()

    def finish(pack_id: str, end: int) -> None:
        intervals.sort()
        if any(left[1] > right[0] for left, right in pairwise(intervals)):
            raise ValueError(f"overlapping AirDream member offsets: {pack_id}")
        spans[pack_id] = (start, end - start)

    for index, row in enumerate(catalog.rows("pack_members", _MEMBER_COLUMNS)):
        member = Member(**row)
        if member.pack_id not in packs:
            raise ValueError(f"foreign AirDream member pack: {member.pack_id}")
        if member.pack_id != current:
            if current is not None:
                finish(current, index)
            if member.pack_id in spans:
                raise ValueError(f"AirDream member rows are not contiguous: {member.pack_id}")
            current, start = member.pack_id, index
            intervals.clear()
            names.clear()
        padded_end = member.offset_data + ((member.size + 511) // 512) * 512
        if padded_end > packs[current].size - 1024 or member.member_path in names:
            raise ValueError(f"duplicate or out-of-bounds AirDream member: {member.member_path}")
        intervals.append((member.offset_data - 512, padded_end))
        names.add(member.member_path)
    if current is not None:
        finish(current, index + 1)
    if spans.keys() != packs.keys():
        raise ValueError("AirDream member table omits packs")
    return spans


def _episode_row(row: dict, catalog: _Catalog) -> AirDreamEpisode:
    uid = row["episode_uid"]
    prefix, _, suffix = uid.rpartition("/") if isinstance(uid, str) else ("", "", "")
    if prefix != catalog.dataset or re.fullmatch(r"[0-9]{6,20}", suffix) is None:
        raise ValueError(f"invalid AirDream episode UID: {uid!r}")
    episode_id = int(suffix)
    _unsigned(episode_id, "dataset-global episode index")
    if suffix != f"{episode_id:06d}":
        raise ValueError(f"invalid AirDream episode UID: {uid!r}")
    _unsigned(row["pack_episode_index"], "pack episode index")
    source_index = row["source_episode_index"]
    if source_index is not None:
        _unsigned(source_index, "source episode index")
    _unsigned(row["length_frames"], "episode length", minimum=1)
    _unsigned(row["fps"], "episode fps", minimum=1)
    return AirDreamEpisode(
        row["pack_id"], uid, episode_id, row["pack_episode_index"], row["source_split"], source_index,
        row["length_frames"], row["fps"],
    )


def _pack_segments(
    rows: Iterable[AirDreamEpisode], span: tuple[int, int],
    eligibility: Callable[[AirDreamEpisode], AnchorRange | None] | None,
) -> Iterator[Segment]:
    for row in rows:
        selected = AnchorRange(0, row.length_frames) if eligibility is None else eligibility(row)
        if selected is None:
            continue
        _unsigned(selected.start, "anchor start")
        _unsigned(selected.count, "anchor count", minimum=1)
        _unsigned(selected.stride, "anchor stride", minimum=1)
        if selected.start + (selected.count - 1) * selected.stride >= row.length_frames:
            raise ValueError(f"eligible anchors exceed AirDream episode {row.episode_uid}")
        yield Segment(row.pack_episode_index, selected.start, selected.count, selected.stride, *span)


def _normalize_split(split: str) -> str:
    split = _SPLITS.get(split, split)
    if split not in _SPLITS.values():
        raise ValueError("split must be train or validation")
    return split


def build_airdream_index(
    path: str | Path,
    snapshots: Iterable[AirDreamSnapshot],
    *,
    split: str = "train",
    chunk: int = 1,
    eligibility: Callable[[AirDreamEpisode], AnchorRange | None] | None = None,
    packs: Collection[str] | None = None,
) -> str:
    """Build an index from local, pinned published catalogs and return its SHA-256.

    Use one snapshot per dataset. By default every frame of every episode in
    the split is an anchor; ``eligibility`` narrows an episode to one strided
    range or omits it by returning None. ``packs`` restricts the index to a
    selection (see :func:`select_packs`). Each segment's member span refers to
    its snapshot's ``pack_members.parquet`` rows for the whole pack.
    """
    split = _normalize_split(split)
    catalogs = [_catalog(snapshot) for snapshot in snapshots]
    if len({catalog.dataset for catalog in catalogs}) != len(catalogs):
        raise ValueError("select at most one AirDream snapshot per dataset")
    selection = None if packs is None else set(packs)
    selected_catalogs = []
    excluded: set[str] = set()
    found: set[str] = set()
    for catalog in sorted(catalogs, key=lambda row: row.dataset):
        for table_name in _UNUSED_TABLES:
            with catalog.open_table(table_name):
                pass
        if _SPLITS[catalog.split] == split:
            records, counts = _pack_table(catalog)
            excluded.update(ABC_DISCREPANT_PACK_IDS.intersection(records))
            found.update(records)
            selected_catalogs.append((catalog, records, counts))
        else:
            for table_name in ("packs", "episodes", "pack_members"):
                with catalog.open_table(table_name):
                    pass
    if selection is not None:
        if selection - found:
            raise ValueError(f"selected packs are absent from the catalogs: {sorted(selection - found)[:3]}")
        if selection & excluded:
            raise ValueError("a selection cannot include an excluded ABC pack")
        excluded &= selection

    def pack_rows() -> Iterator[PackSegments]:
        for catalog, records, counts in selected_catalogs:
            spans = _member_spans(catalog, records)
            episodes: dict[str, list[AirDreamEpisode]] = {
                pack_id: [] for pack_id in records
                if pack_id not in excluded and (selection is None or pack_id in selection)
            }
            seen: set[int] = set()
            for row in catalog.rows("episodes", _EPISODE_COLUMNS):
                pack_id = row["pack_id"]
                if pack_id not in records:
                    raise ValueError(f"AirDream episode references an unknown pack: {pack_id}")
                episode = _episode_row(row, catalog)
                if episode.episode_id in seen:
                    raise ValueError(f"duplicate AirDream episode UID: {episode.episode_uid}")
                seen.add(episode.episode_id)
                if pack_id in episodes:
                    episodes[pack_id].append(episode)
            for pack_id in sorted(episodes):
                rows = sorted(episodes[pack_id], key=lambda row: row.pack_episode_index)
                if (
                    (len(rows), sum(row.length_frames for row in rows)) != counts[pack_id]
                    or any(index != row.pack_episode_index for index, row in enumerate(rows))
                ):
                    raise ValueError(f"AirDream pack and episode rows differ: {pack_id}")
                yield PackSegments(records[pack_id], _pack_segments(rows, spans[pack_id], eligibility))

    return build_index(path, pack_rows(), chunk=chunk, exclude=excluded)


def select_packs(
    snapshots: Iterable[AirDreamSnapshot], per_source: int, *, split: str = "train",
    video_layout: str | None = None,
) -> tuple[str, ...]:
    """Pick ``per_source`` representative packs per dataset, nearest the median TAR size first.

    Known-discrepant ABC packs are never selected. ``video_layout`` (for
    example ``"per_episode"``) keeps only packs whose catalog row declares that
    layout. The result feeds :func:`build_airdream_index` (``packs=``).
    """
    _unsigned(per_source, "packs per source", minimum=1)
    split = _normalize_split(split)
    chosen: list[str] = []
    for catalog in sorted((_catalog(snapshot) for snapshot in snapshots), key=lambda row: row.dataset):
        if _SPLITS[catalog.split] != split:
            continue
        records, _ = _pack_table(catalog)
        candidates = [pack for pack in records.values() if pack.pack_id not in ABC_DISCREPANT_PACK_IDS]
        if video_layout is not None:
            if not catalog.has_column("packs", "video_layout"):
                raise ValueError(f"the {catalog.dataset} packs table does not declare video layouts")
            layouts = {row["pack_id"]: row["video_layout"]
                       for row in catalog.rows("packs", ("pack_id", "video_layout"))}
            candidates = [pack for pack in candidates if layouts.get(pack.pack_id) == video_layout]
        if len(candidates) < per_source:
            raise ValueError(f"{catalog.dataset} has {len(candidates)} eligible packs, fewer than {per_source}")
        median = statistics.median(pack.size for pack in candidates)
        ranked = sorted(candidates, key=lambda pack: (abs(pack.size - median), pack.pack_id))
        chosen.extend(sorted(pack.pack_id for pack in ranked[:per_source]))
    return tuple(chosen)


@dataclass(frozen=True, slots=True)
class NormalizedSnapshot:
    """A pinned decoded-TAR snapshot manifest and its local normalized episode Parquet."""

    manifest_path: str | Path
    manifest_sha256: str
    episodes_path: str | Path


_NORMALIZED_COLUMNS = (
    "pack_id", "demonstration_id", "episode_id", "anchor_start", "anchor_count",
    "anchor_stride", "member_start", "member_count",
)


def _normalized_manifest(tables: NormalizedSnapshot) -> dict:
    with scratch_path(tables.manifest_path).open("rb") as source:
        verify_stream(source, tables.manifest_sha256, "snapshot manifest")
        manifest = json.load(source)
    if (
        type(manifest.get("version")) is not int or manifest["version"] != 1
        or manifest.get("encoding") != "tar" or manifest.get("compression", "") is not None
        or manifest.get("offset_domain") != "decoded_tar"
        or manifest.get("split") not in {"train", "validation"}
    ):
        raise ValueError("expected a version-1 training or validation decoded-TAR manifest")
    require_sha256(manifest["episodes_sha256"])
    require_sha256(manifest["pack_members_sha256"])
    return manifest


def _normalized_groups(episodes_path: str | Path, expected_sha256: str) -> Iterator[tuple[str, Iterator[tuple]]]:
    from pyarrow import parquet

    with scratch_path(episodes_path).open("rb") as stream:
        verify_stream(stream, expected_sha256, "normalized episode Parquet")
        with parquet.ParquetFile(stream) as table:
            if not set(_NORMALIZED_COLUMNS).issubset(table.schema_arrow.names):
                raise ValueError("normalized episode Parquet is missing required fields")

            def rows() -> Iterator[tuple]:
                for batch in table.iter_batches(batch_size=32_768, columns=list(_NORMALIZED_COLUMNS)):
                    columns = batch.to_pydict()
                    yield from zip(*(columns[name] for name in _NORMALIZED_COLUMNS), strict=True)

            yield from groupby(rows(), key=lambda row: row[0])


def build_normalized_index(
    path: str | Path, snapshots: Iterable[NormalizedSnapshot], *, split: str = "train", chunk: int = 1,
) -> str:
    """Build an index from normalized snapshots and return its SHA-256.

    The producer computed eligibility ranges and recorded each demonstration's
    split. Episode rows must be grouped in manifest pack order. When both
    splits are supplied, demonstrations are verified to be disjoint between
    them before the index is published.
    """
    if split not in {"train", "validation"}:
        raise ValueError("split must be train or validation")
    manifests = [(tables, _normalized_manifest(tables)) for tables in snapshots]
    cross_split = len({manifest["split"] for _, manifest in manifests}) > 1
    demonstration_splits: dict[tuple[str, str], str] = {}

    def segment_ranges(rows: Iterable[tuple], source: str, snapshot_split: str) -> Iterator[Segment]:
        for _, demo, episode_id, start, count, stride, member_start, member_count in rows:
            if not isinstance(demo, str) or not demo:
                raise ValueError("each episode needs a stable demonstration ID")
            if cross_split:
                other = demonstration_splits.setdefault((source, demo), snapshot_split)
                if other != snapshot_split:
                    raise ValueError(f"demonstration crosses training and validation: {source}/{demo}")
            _unsigned(count, "anchor count")
            if count:
                yield Segment(episode_id, start, count, stride, member_start, member_count)

    def pack_rows() -> Iterator[PackSegments]:
        for tables, manifest in manifests:
            snapshot_split = manifest["split"]
            groups = _normalized_groups(tables.episodes_path, manifest["episodes_sha256"])
            try:
                current = next(groups, None)
                seen_pack_ids: set[str] = set()
                for row in manifest["packs"]:
                    pack = PackRecord(*(row[name] for name in ("pack_id", "relative_path", "size", "sha256",
                                                               "source")))
                    if pack.pack_id in seen_pack_ids:
                        raise ValueError(f"duplicate snapshot pack ID: {pack.pack_id}")
                    seen_pack_ids.add(pack.pack_id)
                    if current is None or current[0] != pack.pack_id:
                        continue
                    segments = segment_ranges(current[1], pack.source, snapshot_split)
                    if snapshot_split == split:
                        yield PackSegments(pack, segments)
                    else:
                        for _ in segments:
                            pass
                    current = next(groups, None)
                if current is not None:
                    raise ValueError(f"episode table pack is absent from manifest order: {current[0]}")
            finally:
                groups.close()

    return build_index(path, pack_rows(), chunk=chunk)
