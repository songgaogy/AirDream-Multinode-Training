# SPDX-License-Identifier: MIT
# Maintained by AirDream group, Institute for AI Industry Research (AIR), Tsinghua University.
"""Publish verified per-slot checkpoint archives and atomic generation manifests.

Each node compresses its completed backend checkpoint directory on scratch
(``tar | zstd``), uploads it to an immutable attempt-specific object under the
shared rate cap, and records its size and digest. The coordinator verifies all
objects by readback, writes the generation manifest under a temporary name,
and links it into place to commit the generation.
"""

from __future__ import annotations

import fcntl
import hashlib
import hmac
import json
import os
import re
import shutil
import stat
import subprocess
import tarfile
import tempfile
import time
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import AbstractContextManager, contextmanager, nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import BinaryIO

from .. import generator_tag
from .digest import require_sha256
from .rates import READ_BLOCK_BYTES, EventSink, RateController, ignore_event
from .staging import CEPH_ROOT, relative_member_path, scratch_path

__all__ = ["MANIFEST_VERSION", "CheckpointError", "CheckpointObject", "CheckpointPublisher"]

MANIFEST_VERSION = 1


class CheckpointError(RuntimeError):
    """Checkpoint publication or verified restore could not complete."""


def _identifier(value: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", value):
        raise ValueError(f"invalid checkpoint identifier: {value!r}")
    return value


def _nonnegative(value: int) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"expected a nonnegative checkpoint number, got {value!r}")
    return value


def _sync_directory(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _generation_name(generation: int) -> str:
    return f"generation-{_nonnegative(generation):020d}"


@dataclass(frozen=True)
class CheckpointObject:
    """The identity, size and digest of one per-slot checkpoint archive."""

    slot: int
    relative_path: str
    size: int
    sha256: str

    def __post_init__(self) -> None:
        _nonnegative(self.slot)
        relative_member_path(self.relative_path)
        if type(self.size) is not int or self.size <= 0:
            raise ValueError("checkpoint object size must be a positive byte count")
        require_sha256(self.sha256)


class CheckpointPublisher:
    """Compress on scratch and publish a generation once every slot is verified.

    The coordinator holds :meth:`publication` while nodes upload their slots
    and through the manifest commit. Uploads to Ceph require ``reserve_upload``,
    a context factory that reserves the object's bytes against the authorized
    destination's quota (see :mod:`airdream_train.core.quota`). Reuse the node's
    rate controller so uploads share the stager's budget.
    """

    def __init__(
        self,
        scratch_root: str | Path,
        destination: str | Path,
        rate: RateController,
        *,
        reserve_upload: Callable[[int], AbstractContextManager] | None = None,
        scratch_only: bool = False,
        emit: EventSink = ignore_event,
    ) -> None:
        self.scratch_root = scratch_path(scratch_root)
        self.destination = Path(destination).resolve()
        if self.destination.is_relative_to(CEPH_ROOT) and reserve_upload is None:
            raise ValueError("Ceph checkpoint publication requires a quota reservation context")
        if scratch_only:
            scratch_path(self.destination)
        self.scratch_root.mkdir(parents=True, exist_ok=True)
        self.destination.mkdir(parents=True, exist_ok=True)
        self.rate = rate
        self.scratch_only = scratch_only
        self._reserve_upload = reserve_upload or (lambda size: nullcontext())
        self._emit = emit

    def _run_root(self, run_id: str) -> Path:
        return self._publication_path(f"runs/{_identifier(run_id)}")

    def _publication_path(self, relative: str) -> Path:
        path = self.destination / relative
        if path.resolve() != path or not path.is_relative_to(self.destination):
            raise CheckpointError("checkpoint publication requires direct paths inside its destination")
        return path

    @staticmethod
    def object_path(run_id: str, attempt_id: str, generation: int, slot: int) -> str:
        """Relative path of one slot's archive."""
        return (f"runs/{_identifier(run_id)}/attempts/{_identifier(attempt_id)}/"
                f"{_generation_name(generation)}/slot-{_nonnegative(slot)}.tar.zst")

    def manifest_path(self, run_id: str, generation: int) -> Path:
        """Absolute path of a generation manifest."""
        return self._publication_path(f"runs/{_identifier(run_id)}/manifests/{_generation_name(generation)}.json")

    def latest_manifest(self, run_id: str) -> Path | None:
        """Return the highest committed generation manifest of a run, if any."""
        directory = self._publication_path(f"runs/{_identifier(run_id)}/manifests")
        if not directory.is_dir():
            return None
        names = sorted(path.name for path in directory.iterdir()
                       if re.fullmatch(r"generation-\d{20}\.json", path.name))
        return directory / names[-1] if names else None

    @contextmanager
    def publication(self, run_id: str) -> Iterator[None]:
        """Admit one active coordinator per run while its publication is pending."""
        run_root = self._run_root(run_id)
        run_root.mkdir(parents=True, exist_ok=True)
        with (run_root / ".publish.lock").open("a+b") as lock:
            try:
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise CheckpointError(f"run {run_id!r} already has a pending publication") from error
            yield

    @staticmethod
    def _compress(checkpoint_dir: Path, archive: Path) -> None:
        if not checkpoint_dir.is_dir():
            raise ValueError(f"checkpoint input is not a directory: {checkpoint_dir}")
        # Completed backend files only: links and special files would not
        # restore under the same policy.
        for parent, dirs, files in os.walk(checkpoint_dir):
            for name in dirs + files:
                mode = (Path(parent) / name).lstat().st_mode
                if not (stat.S_ISDIR(mode) or stat.S_ISREG(mode)):
                    raise ValueError(f"checkpoint input must be regular files or directories: {name}")
        with subprocess.Popen(
            ["tar", "--sort=name", "--hard-dereference", "-C", str(checkpoint_dir), "-cf", "-", "--", "."],
            stdout=subprocess.PIPE,
        ) as tar:
            assert tar.stdout is not None
            try:
                zstd = subprocess.run(["zstd", "-q", "-1", "-T4", "-o", str(archive)], stdin=tar.stdout,
                                      check=False)
            finally:
                tar.stdout.close()
            tar_rc = tar.wait()
        if tar_rc != 0 or zstd.returncode != 0:
            raise CheckpointError(f"checkpoint compression failed (tar={tar_rc}, zstd={zstd.returncode})")

    def _transfer(self, source: Path, expected_size: int, destination: BinaryIO | None = None) -> str:
        """Copy or read back exactly ``expected_size`` bytes under the shared cap; return SHA-256."""
        digest = hashlib.sha256()
        writing = destination is not None and source.is_relative_to(self.scratch_root)
        fd = os.open(source, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
        with os.fdopen(fd, "rb", buffering=0) as data:
            info = os.fstat(data.fileno())
            if info.st_size != expected_size or not stat.S_ISREG(info.st_mode):
                raise CheckpointError(f"checkpoint object size or type mismatch: {source}")
            remaining = expected_size
            while remaining:
                size = min(READ_BLOCK_BYTES, remaining)
                if not self.scratch_only:
                    self.rate.acquire(size, operation="checkpoint_write" if writing else "checkpoint_read")
                block = data.read(size)
                if not block:
                    raise CheckpointError(f"checkpoint object truncated during read: {source}")
                digest.update(block)
                if destination is not None:
                    destination.write(block)
                remaining -= len(block)
            if os.fstat(data.fileno()).st_size != expected_size:
                raise CheckpointError(f"checkpoint object changed size during read: {source}")
        return digest.hexdigest()

    def _verify(self, item: CheckpointObject, destination: BinaryIO | None = None) -> None:
        source = self._publication_path(item.relative_path)
        try:
            actual_sha256 = self._transfer(source, item.size, destination)
        except OSError as error:
            raise CheckpointError(f"cannot read checkpoint object for slot {item.slot}: {source}") from error
        if not hmac.compare_digest(actual_sha256, item.sha256):
            raise CheckpointError(f"checkpoint object SHA-256 mismatch for slot {item.slot}: {source}")

    def upload(
        self, run_id: str, attempt_id: str, generation: int, slot: int, checkpoint_dir: str | Path,
        *, verify_on_commit: bool = False,
    ) -> CheckpointObject:
        """Compress, upload to an attempt-specific object and verify it by readback.

        Use ``verify_on_commit`` if the caller passes the uploaded object to
        :meth:`commit` for verification before treating it as durable.
        """
        relative = self.object_path(run_id, attempt_id, generation, slot)
        target = self._publication_path(relative)
        if os.path.lexists(target):
            raise FileExistsError(target)
        checkpoint = scratch_path(checkpoint_dir)
        if self.scratch_root.is_relative_to(checkpoint):
            raise ValueError("compression scratch must be outside the checkpoint input directory")
        with tempfile.TemporaryDirectory(prefix="checkpoint-upload-", dir=self.scratch_root) as directory:
            archive = Path(directory) / "checkpoint.tar.zst"
            started = time.time()
            self._compress(checkpoint, archive)
            size = archive.stat().st_size
            self._emit("checkpoint_compressed", generation=generation, slot=slot, bytes=size,
                       started_epoch=started, finished_epoch=time.time())
            if self.scratch_only:
                # The broker copies this closed archive to Ceph. Keep a single
                # compressed copy on scratch while its receipts are verified.
                archive.chmod(0o400)
                digest = self._transfer(archive, size)
                target.parent.mkdir(parents=True, exist_ok=True)
                os.link(archive, target)
                return CheckpointObject(slot, relative, size, digest)
            with self._reserve_upload(size):
                target.parent.mkdir(parents=True, exist_ok=True)
                with tempfile.NamedTemporaryFile(dir=target.parent, prefix=".upload-", delete=False) as partial:
                    temporary = Path(partial.name)
                    linked = False
                    try:
                        digest = self._transfer(archive, size, partial)
                        partial.flush()
                        os.fchmod(partial.fileno(), 0o400)
                        os.fsync(partial.fileno())
                        self._emit("checkpoint_upload_finished", generation=generation, slot=slot,
                                   bytes=size, epoch=time.time())
                        os.link(temporary, target)
                        linked = True
                        item = CheckpointObject(slot, relative, size, digest)
                        if not verify_on_commit:
                            self._verify(item)
                        _sync_directory(target.parent)
                    except BaseException:
                        if linked:
                            target.unlink(missing_ok=True)
                        raise
                    finally:
                        temporary.unlink(missing_ok=True)
        if not verify_on_commit:
            self._emit("checkpoint_object_verified", run_id=run_id, attempt_id=attempt_id,
                       generation=generation, slot=slot, bytes=item.size, sha256=item.sha256)
        return item

    @staticmethod
    def _manifest_data(
        run_id: str, attempt_id: str, generation: int, expected_slots: Iterable[int],
        objects: Iterable[CheckpointObject], cursors: Mapping[int, Mapping], config: Mapping,
        generator: str,
    ) -> dict:
        slots = sorted(_nonnegative(slot) for slot in expected_slots)
        if not slots or len(set(slots)) != len(slots):
            raise ValueError("a generation must have a nonempty list of unique slots")
        items = sorted(objects, key=lambda item: item.slot)
        if [item.slot for item in items] != slots:
            raise CheckpointError("generation does not contain exactly one object for each expected slot")
        if set(cursors) != set(slots) or any(not isinstance(cursor, Mapping) for cursor in cursors.values()):
            raise CheckpointError("generation does not contain a cursor for each expected slot")
        for item in items:
            if item.relative_path != CheckpointPublisher.object_path(run_id, attempt_id, generation, item.slot):
                raise CheckpointError(f"object for slot {item.slot} belongs to a different attempt or generation")
        if not isinstance(generator, str) or not generator:
            raise CheckpointError("checkpoint manifest lacks its generator")
        return {
            "version": MANIFEST_VERSION, "generator": generator, "run_id": run_id, "attempt_id": attempt_id,
            "generation": generation, "expected_slots": slots,
            "objects": [asdict(item) for item in items],
            "cursors": {str(slot): dict(cursors[slot]) for slot in slots},
            "config": dict(config),
        }

    def commit(
        self, run_id: str, attempt_id: str, generation: int, *, expected_slots: Iterable[int],
        objects: Iterable[CheckpointObject], cursors: Mapping[int, Mapping], config: Mapping,
    ) -> Path:
        """Verify every uploaded object, then make the complete manifest visible atomically."""
        target = self.manifest_path(run_id, generation)
        if os.path.lexists(target):
            raise FileExistsError(target)
        document = self._manifest_data(run_id, attempt_id, generation, expected_slots, objects, cursors,
                                       config, generator_tag())
        encoded = (json.dumps(document, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n").encode()
        for record in document["objects"]:
            self._verify(CheckpointObject(**record))
        with self._reserve_upload(len(encoded)):
            target.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=target.parent, prefix=".manifest-", delete=False) as partial:
                temporary = Path(partial.name)
                try:
                    self.rate.acquire(len(encoded), operation="manifest_write")
                    partial.write(encoded)
                    partial.flush()
                    os.fchmod(partial.fileno(), 0o400)
                    os.fsync(partial.fileno())
                    # Linking a completed file is atomic and fails if another
                    # attempt already committed this generation.
                    os.link(temporary, target)
                    _sync_directory(target.parent)
                finally:
                    temporary.unlink(missing_ok=True)
        self._emit("checkpoint_manifest_committed", run_id=run_id, attempt_id=attempt_id,
                   generation=generation, slots=document["expected_slots"])
        return target

    def read_manifest(
        self, manifest_path: str | Path, *, expected_sha256: str | None = None, max_bytes: int | None = None,
    ) -> dict:
        """Load a committed manifest and validate its object identities and slot coverage."""
        return self.read_committed_manifest(self.destination, manifest_path, expected_sha256=expected_sha256,
                                            max_bytes=max_bytes)

    @classmethod
    def read_committed_manifest(
        cls, destination: Path, manifest_path: str | Path, *,
        expected_sha256: str | None = None, max_bytes: int | None = None,
    ) -> dict:
        """Validate a pinned generation without creating a publication context."""
        path = Path(manifest_path).absolute()
        if not path.is_relative_to(destination / "runs") or path.resolve() != path:
            raise CheckpointError("checkpoint manifest must be inside the publication root")
        with path.open("rb") as stream:
            encoded = stream.read((max_bytes + 1) if max_bytes is not None else -1)
        if max_bytes is not None and len(encoded) > max_bytes:
            raise CheckpointError("checkpoint manifest exceeds its pinned size limit")
        if expected_sha256 is not None and not hmac.compare_digest(
            hashlib.sha256(encoded).hexdigest(), expected_sha256,
        ):
            raise CheckpointError("checkpoint manifest SHA-256 mismatch")
        data = json.loads(encoded)
        if data.get("version") != MANIFEST_VERSION:
            raise CheckpointError("unsupported checkpoint manifest version")
        expected_path = (destination / "runs" / _identifier(data["run_id"])
                         / "manifests" / f'{_generation_name(data["generation"])}.json')
        if path != expected_path:
            raise CheckpointError("checkpoint manifest is outside its committed generation path")
        canonical = cls._manifest_data(
            data["run_id"], data["attempt_id"], data["generation"], data["expected_slots"],
            (CheckpointObject(**item) for item in data["objects"]),
            {int(slot): value for slot, value in data["cursors"].items()}, data["config"],
            data.get("generator", ""),
        )
        if data != canonical:
            raise CheckpointError("invalid checkpoint manifest contents")
        return canonical

    @staticmethod
    def _extract(archive: Path, target: Path) -> None:
        target.mkdir()
        with subprocess.Popen(["zstd", "-q", "-d", "-c", "--", str(archive)], stdout=subprocess.PIPE) as zstd:
            assert zstd.stdout is not None
            try:
                with tarfile.open(fileobj=zstd.stdout, mode="r|") as tar:
                    for member in tar:
                        if member.name == "." and member.isdir():
                            continue
                        path = target / relative_member_path(member.name)
                        if member.isdir():
                            path.mkdir(parents=True, exist_ok=True)
                        elif member.isfile():
                            path.parent.mkdir(parents=True, exist_ok=True)
                            source = tar.extractfile(member)
                            assert source is not None
                            with source, path.open("xb") as output:
                                shutil.copyfileobj(source, output, length=1024 * 1024)
                        else:
                            raise CheckpointError(f"invalid checkpoint archive entry: {member.name}")
                # Drain the decompressor through its end-of-stream validation.
                while zstd.stdout.read(1024 * 1024):
                    pass
            finally:
                zstd.stdout.close()
            if zstd.wait() != 0:
                raise CheckpointError("checkpoint decompression failed")

    def restore(
        self, manifest_path: str | Path, scratch_destination: str | Path, *,
        slots: Iterable[int] | None = None, expected_sha256: str | None = None,
    ) -> Path:
        """Stage the requested committed objects, verify them and extract into a new scratch directory.

        The result holds one ``slot-<n>`` directory per restored slot.
        """
        manifest = self.read_manifest(manifest_path, expected_sha256=expected_sha256)
        selected = set(manifest["expected_slots"] if slots is None else (_nonnegative(slot) for slot in slots))
        if not selected or not selected.issubset(manifest["expected_slots"]):
            raise ValueError("restore requires one or more slots listed in the manifest")
        destination = scratch_path(scratch_destination)
        if os.path.lexists(destination):
            raise FileExistsError(destination)
        destination.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".restore-", dir=destination.parent) as directory:
            root = Path(directory)
            extracted = root / "extracted"
            extracted.mkdir()
            archive = root / "checkpoint.tar.zst"
            for value in manifest["objects"]:
                item = CheckpointObject(**value)
                if item.slot not in selected:
                    continue
                if self.scratch_only:
                    self._verify(item)
                    self._extract(self._publication_path(item.relative_path), extracted / f"slot-{item.slot}")
                    continue
                with archive.open("wb") as output:
                    self._verify(item, output)
                self._extract(archive, extracted / f"slot-{item.slot}")
                archive.unlink()
            extracted.rename(destination)
        return destination
