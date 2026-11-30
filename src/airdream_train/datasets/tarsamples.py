# SPDX-License-Identifier: MIT
# Maintained by AirDream group, Institute for AI Industry Research (AIR), Tsinghua University.
"""Generic TAR sample shards (Level 2a): write fixed-shape samples, index the shards, decode by offset.

A shard is an uncompressed USTAR file of members ``<key>.<field>.npy`` (one
``.npy`` per field and sample, keys increasing in file order). The run index
holds one segment per shard whose samples are the shard's keys in order.
Preparation reads only member headers and ``.npy`` headers and stores the
absolute payload offset of every (sample, field); decoding then reads each
payload straight into its ring row with ``preadv``.
"""

from __future__ import annotations

import io
import json
import os
import re
import tarfile
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from pathlib import Path

import numpy as np

from .. import generator_tag
from ..core.digest import sha256_file
from ..core.index import PackRecord, PackSegments, RunIndex, Segment
from ..core.members import Member, pread_member
from ..core.sampler import Unit
from ..core.staging import local_path, scratch_path
from ..pipeline.format import Reserve
from ..pipeline.schema import SampleSchema

__all__ = [
    "DEFAULT_TARGET_BYTES",
    "TarSampleFormat",
    "TarSampleReader",
    "build_tar_index",
    "tar_segments",
    "write_shards",
]

DEFAULT_TARGET_BYTES = 3_000_000_000
_MEMBER = re.compile(r"(?P<key>[^/]+)\.(?P<field>[A-Za-z_][A-Za-z0-9_]*)\.npy")
_PREPARED_FORMAT = "airdream-tarsamples/1"


def _schema(value: SampleSchema | Mapping) -> SampleSchema:
    return value if isinstance(value, SampleSchema) else SampleSchema.from_dict(value)


def _npy_payload(array: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    np.lib.format.write_array(buffer, array, version=(1, 0), allow_pickle=False)
    return buffer.getvalue()


def _sample_arrays(sample: Mapping[str, np.ndarray], schema: SampleSchema, number: int) -> list[np.ndarray]:
    if set(sample) != set(schema.names):
        raise ValueError(f"sample {number} has fields {sorted(sample)}, expected {sorted(schema.names)}")
    arrays = []
    for item in schema:
        value = np.asarray(sample[item.name])
        if value.shape != item.shape:
            raise ValueError(f"sample {number} field {item.name} has shape {value.shape}, expected {item.shape}")
        if value.dtype != item.np_dtype:
            if not np.can_cast(value.dtype, item.np_dtype, casting="safe"):
                raise ValueError(f"sample {number} field {item.name} is {value.dtype}, expected {item.dtype}")
            value = value.astype(item.np_dtype)
        arrays.append(np.asarray(value, order="C"))
    return arrays


def _tar_member_bytes(payload_size: int) -> int:
    return 512 + (payload_size + 511) // 512 * 512


def write_shards(
    samples: Iterable[Mapping[str, np.ndarray]], out_dir: str | Path, schema: SampleSchema | Mapping,
    target_bytes: int = DEFAULT_TARGET_BYTES, *, prefix: str = "shard",
) -> list[Path]:
    """Write samples into TAR shards of about ``target_bytes`` each and return their paths.

    Shards are written on local storage (never on ``/data``) and named
    ``<prefix>-000000.tar``, ...; copy them to the archive root on Ceph
    unchanged. Keys are the global sample numbers, zero-padded to 12 digits.
    Members are deterministic (mtime 0, mode 0644, numeric owner 0).
    """
    schema = _schema(schema)
    if type(target_bytes) is not int or target_bytes < 1:
        raise ValueError("target_bytes must be a positive integer")
    if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", prefix) is None:
        raise ValueError(f"invalid shard prefix: {prefix!r}")
    directory = local_path(out_dir)
    directory.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    archive: tarfile.TarFile | None = None
    partial: Path | None = None
    size = 0
    count = 0

    def finish() -> None:
        nonlocal archive, partial
        assert archive is not None and partial is not None
        archive.close()
        target = directory / partial.name.removeprefix(".").removesuffix(".partial")
        with partial.open("rb") as stream:
            os.fsync(stream.fileno())
        if target.exists():
            raise FileExistsError(target)
        os.rename(partial, target)
        paths.append(target)
        archive = partial = None

    try:
        for number, sample in enumerate(samples):
            payloads = [_npy_payload(array) for array in _sample_arrays(sample, schema, number)]
            sample_bytes = sum(_tar_member_bytes(len(payload)) for payload in payloads)
            if archive is not None and count and size + sample_bytes + 1024 > target_bytes:
                finish()
            if archive is None:
                name = f"{prefix}-{len(paths):06d}.tar"
                if (directory / name).exists():
                    raise FileExistsError(directory / name)
                partial = directory / f".{name}.partial"
                # The archive stays open across samples; finish() and the handler close it.
                archive = tarfile.open(partial, mode="x", format=tarfile.USTAR_FORMAT)  # noqa: SIM115
                size = count = 0
            key = f"{number:012d}"
            for item, payload in zip(schema, payloads, strict=True):
                info = tarfile.TarInfo(f"{key}.{item.name}.npy")
                info.size = len(payload)
                info.mtime = 0
                info.mode = 0o644
                info.uid = info.gid = 0
                info.uname = info.gname = ""
                archive.addfile(info, io.BytesIO(payload))
            size += sample_bytes
            count += 1
        if archive is not None:
            finish()
    except BaseException:
        if archive is not None:
            archive.close()
        if partial is not None:
            partial.unlink(missing_ok=True)
        raise
    if not paths:
        raise ValueError("no samples were written")
    return paths


def _scan(path: Path, pack_id: str, schema: SampleSchema | None) -> tuple[list[str], list[list[Member]]]:
    """Return keys in file order and, per key, members in schema order."""
    keys: list[str] = []
    rows: list[dict[str, Member]] = []
    with tarfile.open(path, mode="r:") as archive:
        for info in archive:
            if info.isdir():
                continue
            match = _MEMBER.fullmatch(info.name)
            if not info.isreg() or match is None:
                raise ValueError(f"pack {pack_id!r} has an unexpected member: {info.name}")
            key, name = match["key"], match["field"]
            if not keys or keys[-1] != key:
                if keys and key <= keys[-1]:
                    raise ValueError(f"pack {pack_id!r} keys are not increasing at {info.name}")
                keys.append(key)
                rows.append({})
            if name in rows[-1]:
                raise ValueError(f"pack {pack_id!r} repeats member {info.name}")
            rows[-1][name] = Member(pack_id, info.name, info.offset_data, info.size)
    if not keys:
        raise ValueError(f"pack {pack_id!r} holds no samples")
    names = sorted(rows[0]) if schema is None else list(schema.names)
    ordered = []
    for key, row in zip(keys, rows, strict=True):
        if set(row) != set(names):
            raise ValueError(f"pack {pack_id!r} sample {key} has fields {sorted(row)}, expected {sorted(names)}")
        ordered.append([row[name] for name in names])
    return keys, ordered


def tar_segments(
    shard_paths: Sequence[str | Path], archive_root: str | Path, *,
    source: str | Callable[[str], str] = "default", schema: SampleSchema | Mapping | None = None,
) -> Iterator[PackSegments]:
    """Yield one :class:`PackSegments` (a single segment) per shard, hashing each shard with SHA-256.

    Shards must lie inside ``archive_root``, a local mirror of the Ceph archive
    root; the pack ID is the relative path without ``.tar``.
    """
    root = local_path(archive_root)
    checked = None if schema is None else _schema(schema)
    for shard in shard_paths:
        path = local_path(shard)
        if not path.is_relative_to(root) or path.suffix != ".tar":
            raise ValueError(f"shard must be a .tar file inside the archive root: {path}")
        relative = path.relative_to(root).as_posix()
        pack_id = relative.removesuffix(".tar")
        keys, _ = _scan(path, pack_id, checked)
        name = source(relative) if callable(source) else source
        pack = PackRecord(pack_id, relative, path.stat().st_size, sha256_file(path), name)
        yield PackSegments(pack, (Segment(0, 0, len(keys)),))


def build_tar_index(
    shard_paths: Sequence[str | Path], archive_root: str | Path, *,
    source: str | Callable[[str], str] = "default", schema: SampleSchema | Mapping | None = None,
    chunk: int = 1,
) -> RunIndex:
    """Build an in-memory run index over TAR shards; write it with :meth:`RunIndex.write`.

    ``source`` names the source of every shard, or maps a shard's relative path
    to its source. ``chunk`` > 1 groups consecutive samples of a shard into one unit.
    """
    return RunIndex.build(tar_segments(shard_paths, archive_root, source=source, schema=schema), chunk=chunk)


def _npy_data_offset(fd: int, member: Member, expected: np.dtype, shape: tuple[int, ...]) -> int:
    head = bytearray(min(member.size, 4096))
    pread_member(fd, member, head)
    stream = io.BytesIO(bytes(head))
    version = np.lib.format.read_magic(stream)
    if version == (1, 0):
        header_shape, fortran, dtype = np.lib.format.read_array_header_1_0(stream)
    elif version == (2, 0):
        header_shape, fortran, dtype = np.lib.format.read_array_header_2_0(stream)
    else:
        raise ValueError(f"unsupported .npy version {version} in {member.member_path}")
    if tuple(header_shape) != shape or fortran or dtype != expected:
        raise ValueError(f"{member.member_path} holds {dtype}{tuple(header_shape)}, expected {expected}{shape}")
    offset = stream.tell()
    if member.size != offset + int(np.prod(shape, dtype=np.int64)) * expected.itemsize:
        raise ValueError(f"{member.member_path} payload size differs from its header")
    return member.offset_data + offset


class TarSampleReader:
    """Decode units of one prepared shard by reading payloads at their recorded offsets."""

    def __init__(self, schema: SampleSchema, pack: PackRecord, tar_path: Path, prepared_dir: Path) -> None:
        self.schema = schema
        self.pack = pack
        metadata = json.loads((prepared_dir / "metadata.json").read_bytes())
        if (metadata.get("format") != _PREPARED_FORMAT or metadata.get("pack_sha256") != pack.sha256
                or metadata.get("fields") != list(schema.names)):
            raise ValueError(f"prepared shard does not match pack {pack.pack_id}")
        self._offsets = np.load(prepared_dir / "offsets.npy", mmap_mode="r", allow_pickle=False)
        self._sizes = tuple(item.sample_bytes for item in schema)
        self._fd = os.open(scratch_path(tar_path), os.O_RDONLY | os.O_NOFOLLOW)

    def valid_targets(self, unit: Unit) -> int:
        """Every sample counts once."""
        return unit.count

    def decode(self, unit: Unit, out: Mapping[str, np.ndarray]) -> None:
        """Read each (sample, field) payload into its row."""
        if unit.pack_id != self.pack.pack_id or unit.segment_id != 0:
            raise ValueError(f"unit does not belong to shard {self.pack.pack_id}: {unit}")
        samples = unit.samples()
        if samples.start < 0 or samples[-1] >= len(self._offsets):
            raise ValueError(f"unit falls outside shard {self.pack.pack_id}: {unit}")
        offsets = self._offsets[samples.start:samples[-1] + 1:samples.step]
        for column, item in enumerate(self.schema):
            target = out[item.name]
            size = self._sizes[column]
            for row in range(unit.count):
                view = memoryview(target[row:row + 1]).cast("B")
                if len(view) != size:
                    raise ValueError(f"destination row of {item.name} is not a contiguous sample")
                offset = int(offsets[row, column])
                done = 0
                while done < size:
                    count = os.preadv(self._fd, [view[done:]], offset + done)
                    if count == 0:
                        raise OSError(f"shard {self.pack.pack_id} was truncated while decoding")
                    done += count

    def close(self) -> None:
        """Close the shard descriptor and offset map."""
        if self._fd >= 0:
            os.close(self._fd)
            self._fd = -1
        self._offsets = np.empty((0, len(self._sizes)), np.int64)


class TarSampleFormat:
    """:class:`~airdream_train.pipeline.format.PackFormat` for shards written by :func:`write_shards`.

    Each shard is one segment; units are ``C`` consecutive samples (C = 1 by default).
    """

    name = "tarsamples"

    def __init__(self, schema: SampleSchema | Mapping) -> None:
        self._schema = _schema(schema)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, TarSampleFormat) and other._schema == self._schema

    def __hash__(self) -> int:
        return hash(self._schema)

    def schema(self) -> SampleSchema:
        return self._schema

    def prepare(self, pack: PackRecord, tar_path: Path, out_dir: Path, reserve: Reserve) -> None:
        """Validate every member and store the payload offset of every (sample, field)."""
        _, members = _scan(scratch_path(tar_path), pack.pack_id, self._schema)
        if len(members) != pack.sample_count:
            raise ValueError(f"shard {pack.pack_id} holds {len(members)} samples, the index {pack.sample_count}")
        fields = list(self._schema)
        offsets = np.empty((len(members), len(fields)), np.int64)
        fd = os.open(scratch_path(tar_path), os.O_RDONLY | os.O_NOFOLLOW)
        try:
            for row, sample in enumerate(members):
                for column, (item, member) in enumerate(zip(fields, sample, strict=True)):
                    offsets[row, column] = _npy_data_offset(fd, member, item.np_dtype, item.shape)
        finally:
            os.close(fd)
        metadata = json.dumps({"format": _PREPARED_FORMAT, "generator": generator_tag(), "pack_id": pack.pack_id,
                               "pack_sha256": pack.sha256, "fields": list(self._schema.names)},
                              sort_keys=True).encode()
        reserve(offsets.nbytes + len(metadata) + 2 * 4096)
        np.save(out_dir / "offsets.npy", offsets, allow_pickle=False)
        (out_dir / "metadata.json").write_bytes(metadata)

    def open(self, pack: PackRecord, tar_path: Path, prepared_dir: Path) -> TarSampleReader:
        return TarSampleReader(self._schema, pack, tar_path, prepared_dir)
