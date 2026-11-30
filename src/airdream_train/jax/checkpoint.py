# SPDX-License-Identifier: MIT
# Maintained by AirDream group, Institute for AI Industry Research (AIR), Tsinghua University.
"""Replica-0 checkpoint writer and restore onto any target sharding.

Orbax finalizes through a directory that every writer can see, and node-local scratch is not
shared. Instead each controller writes the addressable shards whose ``replica_id`` is 0, one
file per shard, plus a per-node ``index.json`` into ``<generation>/slot-<node_rank>/``. Under HSDP
replica 0 holds a complete copy of the state. The core publisher archives and uploads each node's
directory; a restore stages every node's object into one generation directory and assembles each
target device's slice from the overlapping saved shards, so the restore topology may differ.

Saves are asynchronous: the caller passes an independent on-device snapshot (the training state
itself is donated by the next update), and a background thread copies it to the host and writes.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sys
import tempfile
from collections.abc import Callable, Iterable, Mapping
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any

import jax
import numpy as np

from .._signature import GENERATOR

__all__ = [
    "CHECKPOINT_FORMAT",
    "INDEX_FILE",
    "AsyncCheckpointer",
    "CheckpointFormatError",
    "read_index",
    "restore_replica_zero",
    "slot_directories",
    "state_fingerprint",
    "write_replica_zero",
]

CHECKPOINT_FORMAT = "airdream-jax-replica-zero-v1"
INDEX_FILE = "index.json"
_SLOT = re.compile(r"slot-([0-9]+)\Z")
_SHARD_FILE = re.compile(r"l[0-9]{6}-s[0-9]{6}\.bin\Z")
_BLOCK = 4 * 1024**2


class CheckpointFormatError(ValueError):
    """A checkpoint generation is incomplete, corrupt or incompatible with the restore target."""


def write_replica_zero(state: Any, directory: str | os.PathLike, *, slot: int,
                       metadata: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Write this controller's replica-0 shards and its index; return the index document.

    ``directory`` must not exist. The index is written last and atomically, so its presence
    marks a complete node directory.
    """
    if sys.byteorder != "little":
        raise CheckpointFormatError("the replica-0 format stores little-endian shards")
    destination = Path(directory)
    destination.mkdir(parents=True)
    leaves, _ = _leaves(state)
    index: dict[str, Any] = {
        "format": CHECKPOINT_FORMAT, "generator": GENERATOR, "slot": int(slot), "slots": jax.process_count(),
        "byte_order": "little", "metadata": json.loads(_json_bytes(dict(metadata or {}))), "leaves": [],
    }
    for ordinal, (path, array) in enumerate(leaves):
        dtype = np.dtype(array.dtype)
        entry = {"path": path, "shape": list(array.shape), "dtype": dtype.name, "shards": []}
        owned = [(_bounds(shard.index, array.shape), shard) for shard in array.addressable_shards
                 if shard.replica_id == 0]
        for number, (bounds, shard) in enumerate(sorted(owned, key=lambda item: item[0])):
            host = np.ascontiguousarray(np.asarray(shard.data), dtype=dtype)
            data = memoryview(host.reshape(-1).view(np.uint8))
            name = f"l{ordinal:06d}-s{number:06d}.bin"
            with (destination / name).open("xb") as stream:
                stream.write(data)
            entry["shards"].append({"bounds": [list(part) for part in bounds], "file": name,
                                    "size": data.nbytes, "sha256": hashlib.sha256(data).hexdigest()})
        index["leaves"].append(entry)
    _write_atomic(destination / INDEX_FILE, _json_bytes(index))
    return index


def read_index(directory: str | os.PathLike) -> dict[str, Any]:
    """Read and check one node directory's index."""
    directory = Path(directory)
    index = json.loads((directory / INDEX_FILE).read_bytes())
    match = _SLOT.fullmatch(directory.name)
    if (index.get("format") != CHECKPOINT_FORMAT or index.get("byte_order") != "little"
            or match is None or int(match[1]) != index.get("slot")):
        raise CheckpointFormatError(f"{directory} is not a {CHECKPOINT_FORMAT} node directory")
    return index


def slot_directories(generation: str | os.PathLike) -> list[Path]:
    """Every ``slot-<n>`` directory of a staged generation, which must be ``slot-0 .. slot-(N-1)``."""
    found = sorted((path for path in Path(generation).iterdir() if _SLOT.fullmatch(path.name)),
                   key=lambda path: int(path.name.split("-", 1)[1]))
    if not found or [int(path.name.split("-", 1)[1]) for path in found] != list(range(len(found))):
        raise CheckpointFormatError(f"{generation} lacks a contiguous set of slot-<n> directories")
    return found


def restore_replica_zero(template: Any, directories: Iterable[str | os.PathLike]) -> tuple[Any, list[dict]]:
    """Assemble a saved state onto ``template``'s shardings; return ``(state, indexes)``.

    ``template`` is a pytree of ``jax.Array`` or ``jax.ShapeDtypeStruct`` leaves with shardings;
    leaf paths, shapes and dtypes must equal the saved ones. Every shard file is verified against
    its size and SHA-256, and the saved shards must tile each array exactly once.
    """
    leaves, tree = _leaves(template)
    directories = [Path(path) for path in directories]
    indexes = [read_index(path) for path in directories]
    slots = [index["slot"] for index in indexes]
    if slots != list(range(len(slots))) or any(index["slots"] != len(slots) for index in indexes):
        raise CheckpointFormatError(f"checkpoint node directories {slots} are not one complete generation")
    restored = []
    for ordinal, (path, array) in enumerate(leaves):
        dtype = np.dtype(array.dtype)
        records = []
        for directory, index in zip(directories, indexes, strict=True):
            if len(index["leaves"]) != len(leaves):
                raise CheckpointFormatError("checkpoint leaf count differs from the restore target")
            entry = index["leaves"][ordinal]
            if (entry["path"], tuple(entry["shape"]), entry["dtype"]) != (path, tuple(array.shape), dtype.name):
                raise CheckpointFormatError(f"checkpoint leaf {entry['path']} {entry['dtype']}{entry['shape']} "
                                            f"differs from the target {path} {dtype.name}{list(array.shape)}")
            for shard in entry["shards"]:
                if not _SHARD_FILE.fullmatch(str(shard.get("file"))):
                    raise CheckpointFormatError(f"invalid shard file name in {directory}")
                records.append((_checked_bounds(shard["bounds"], array.shape), directory / shard["file"], shard))
        _check_tiling(path, array.shape, [bounds for bounds, _, _ in records])
        views = {bounds: _verified_view(file, shard, bounds, dtype) for bounds, file, shard in records}
        device_arrays = []
        for device, index in array.sharding.addressable_devices_indices_map(array.shape).items():
            target = _bounds(index, array.shape)
            host = np.empty(tuple(stop - start for start, stop in target), dtype=dtype)
            for bounds, view in views.items():
                overlap = _intersection(bounds, target)
                if overlap is not None:
                    host[_local(overlap, target)] = view[_local(overlap, bounds)]
            device_arrays.append(jax.device_put(host, device))
        restored.append(jax.make_array_from_single_device_arrays(array.shape, array.sharding, device_arrays))
    return jax.tree_util.tree_unflatten(tree, restored), indexes


class AsyncCheckpointer:
    """Write at most one generation at a time on a background thread."""

    def __init__(self, *, slot: int, write: Callable[..., dict[str, Any]] = write_replica_zero) -> None:
        self.slot = slot
        self._write = write
        self._worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="jax-checkpoint")
        self._pending: Future | None = None

    def submit(self, snapshot: Any, directory: str | os.PathLike, *,
               metadata: Callable[[Any], Mapping[str, Any]] | Mapping[str, Any] | None = None) -> Future:
        """Write ``snapshot`` (an independent device copy) to ``directory`` in the background.

        ``metadata`` may be a callable evaluated on the background thread with the ready snapshot,
        so device values such as the optimizer step can be recorded without a trainer-side sync.
        Waits for the previous generation's write first.
        """
        self.wait()
        directory = Path(directory)

        def run() -> dict[str, Any]:
            ready = jax.block_until_ready(snapshot)
            extra = metadata(ready) if callable(metadata) else metadata
            return self._write(ready, directory, slot=self.slot, metadata=extra)

        self._pending = self._worker.submit(run)
        return self._pending

    def wait(self) -> None:
        """Wait for the pending write, if any, and re-raise its failure."""
        pending, self._pending = self._pending, None
        if pending is not None:
            pending.result()

    def close(self) -> None:
        """Finish the pending write and stop the worker."""
        try:
            self.wait()
        finally:
            self._worker.shutdown(wait=True)


def state_fingerprint(state: Any) -> str:
    """SHA-256 over leaf paths, shapes, dtypes and values, independent of the sharding.

    Fully addressable leaves hash their logical value. On a multi-controller mesh, leaves that
    are not fully addressable hash this controller's distinct shards with their bounds.
    """
    digest = hashlib.sha256()
    leaves, _ = _leaves(state)
    for path, array in leaves:
        dtype = np.dtype(array.dtype)
        digest.update(_json_bytes([path, list(array.shape), dtype.str]))
        shards = {}
        for shard in array.addressable_shards:
            shards.setdefault(_bounds(shard.index, array.shape), shard)
        if array.is_fully_addressable:
            value = np.empty(array.shape, dtype=dtype)
            for bounds, shard in shards.items():
                value[_local(bounds, tuple((0, extent) for extent in array.shape))] = np.asarray(shard.data)
            digest.update(np.ascontiguousarray(value).reshape(-1).view(np.uint8))
            continue
        for bounds, shard in sorted(shards.items()):
            digest.update(_json_bytes([list(part) for part in bounds]))
            digest.update(np.ascontiguousarray(np.asarray(shard.data)).reshape(-1).view(np.uint8))
    return digest.hexdigest()


def _leaves(state: Any) -> tuple[list[tuple[str, Any]], Any]:
    pairs, tree = jax.tree_util.tree_flatten_with_path(state)
    leaves = []
    for key_path, array in pairs:
        if not isinstance(array, (jax.Array, jax.ShapeDtypeStruct)) or getattr(array, "sharding", None) is None:
            raise CheckpointFormatError(f"expected a sharded JAX array at {jax.tree_util.keystr(key_path)}")
        dtype = np.dtype(array.dtype)
        if jax.dtypes.issubdtype(array.dtype, jax.dtypes.prng_key) or dtype.hasobject or dtype.fields is not None:
            raise CheckpointFormatError("checkpoint leaves must be fixed-width numeric or boolean arrays")
        leaves.append((jax.tree_util.keystr(key_path), array))
    if not leaves or len({path for path, _ in leaves}) != len(leaves):
        raise CheckpointFormatError("checkpoint state needs unique, nonempty leaf paths")
    return leaves, tree


def _bounds(index: tuple, shape: tuple[int, ...]) -> tuple[tuple[int, int], ...]:
    if len(index) != len(shape) or not all(isinstance(part, slice) for part in index):
        raise CheckpointFormatError("checkpoint expects one rectangular slice per array shard")
    bounds = [part.indices(extent) for part, extent in zip(index, shape, strict=True)]
    if any(step != 1 or stop < start for start, stop, step in bounds):
        raise CheckpointFormatError("checkpoint supports contiguous shard intervals only")
    return tuple((start, stop) for start, stop, _ in bounds)


def _checked_bounds(bounds: Any, shape: tuple[int, ...]) -> tuple[tuple[int, int], ...]:
    try:
        parsed = tuple((int(start), int(stop)) for start, stop in bounds)
    except (TypeError, ValueError) as error:
        raise CheckpointFormatError("invalid checkpoint shard bounds") from error
    if len(parsed) != len(shape) or any(not 0 <= start <= stop <= extent
                                        for (start, stop), extent in zip(parsed, shape, strict=True)):
        raise CheckpointFormatError("checkpoint shard bounds fall outside the array")
    return parsed


def _volume(bounds: tuple[tuple[int, int], ...]) -> int:
    return math.prod(stop - start for start, stop in bounds)


def _intersection(left: tuple, right: tuple) -> tuple[tuple[int, int], ...] | None:
    """Nonempty overlap of two boxes, or None. Scalars (no dimensions) always overlap."""
    parts = tuple((max(a, c), min(b, d)) for (a, b), (c, d) in zip(left, right, strict=True))
    return None if any(start >= stop for start, stop in parts) else parts


def _local(inner: tuple, outer: tuple) -> tuple[slice, ...]:
    return tuple(slice(start - base, stop - base) for (start, stop), (base, _) in zip(inner, outer, strict=True))


def _check_tiling(path: str, shape: tuple[int, ...], parts: list[tuple]) -> None:
    total = math.prod(shape)
    if sum(_volume(part) for part in parts) != total or (total and not parts):
        raise CheckpointFormatError(f"saved shards do not cover {path} exactly once")
    for number, left in enumerate(parts):
        for right in parts[number + 1:]:
            overlap = _intersection(left, right)
            if overlap is not None and _volume(overlap):
                raise CheckpointFormatError(f"saved shards overlap in {path}")


def _verified_view(path: Path, shard: Mapping[str, Any], bounds: tuple, dtype: np.dtype) -> np.ndarray:
    shape = tuple(stop - start for start, stop in bounds)
    size = dtype.itemsize * math.prod(shape)
    if shard.get("size") != size or path.stat().st_size != size:
        raise CheckpointFormatError(f"checkpoint shard {path} has the wrong size")
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(_BLOCK):
            digest.update(block)
    if digest.hexdigest() != shard.get("sha256"):
        raise CheckpointFormatError(f"checkpoint shard {path} failed SHA-256 verification")
    if size == 0:
        return np.empty(shape, dtype=dtype)
    return np.memmap(path, mode="r", dtype=dtype, shape=shape)


def _write_atomic(path: Path, data: bytes) -> None:
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)
    descriptor = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _json_bytes(value: Any) -> bytes:
    return (json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()
