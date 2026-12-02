# SPDX-License-Identifier: MIT
# Maintained by AirDream group, Institute for AI Industry Research (AIR), Tsinghua University.
"""Verified, budgeted pack staging from Ceph to node-local scratch.

One fused pass per pack reads the source in 16 MiB blocks under the node pacer,
hashes with SHA-256, writes a partial file, calls fdatasync, compares size and
digest with the run index and renames. A scratch ledger reserves every pack
(and its preparation files) before any byte is written. Leases protect packs
from eviction; exhausted, unleased packs are evicted least recently exhausted first.
"""

from __future__ import annotations

import errno
import hashlib
import os
import shutil
import socket
import stat
import tempfile
import threading
import time
from collections.abc import Callable, Iterable, Iterator, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, BinaryIO

from .digest import require_sha256
from .rates import READ_BLOCK_BYTES, STARTING_STREAMS, EventSink, RateController, ignore_event

if TYPE_CHECKING:
    from typing_extensions import Self

__all__ = [
    "DataBudgetExceeded",
    "PackInput",
    "PackStager",
    "PackTransferError",
    "StagingError",
    "local_path",
    "relative_member_path",
    "scratch_path",
]

CEPH_ROOT = Path("/data")


def local_path(path: str | Path) -> Path:
    """Resolve a local working path; reject the cluster's Ceph mount."""
    result = Path(path).resolve()
    if result.is_relative_to(CEPH_ROOT):
        raise ValueError(f"working path must be on local storage: {result}")
    return result


def scratch_path(path: str | Path) -> Path:
    """Resolve a working path; inside a Slurm job it must lie within ``$LOCAL_SCRATCH``."""
    result = local_path(path)
    if "SLURM_JOB_ID" in os.environ:
        scratch = os.environ.get("LOCAL_SCRATCH")
        if not scratch or not result.is_relative_to(local_path(scratch)):
            raise ValueError("Slurm working paths must be within LOCAL_SCRATCH")
    return result


def relative_member_path(path: str) -> PurePosixPath:
    """Validate a POSIX path relative to its root (no absolute paths, ``..`` or NUL)."""
    relative = PurePosixPath(path)
    if relative.is_absolute() or ".." in relative.parts or not relative.parts or "\x00" in path:
        raise ValueError(f"expected a relative path inside its root: {path!r}")
    return relative


@dataclass(frozen=True)
class PackInput:
    """The four pinned fields the stager needs; a run-index PackRecord carries the same names."""

    pack_id: str
    relative_path: str
    size: int
    sha256: str

    def __post_init__(self) -> None:
        if not isinstance(self.pack_id, str) or not self.pack_id:
            raise ValueError("pack ID must be a nonempty string")
        relative_member_path(self.relative_path)
        if type(self.size) is not int or self.size <= 0:
            raise ValueError("pack size must be a positive byte count")
        require_sha256(self.sha256)


class StagingError(RuntimeError):
    """A pack could not be staged or leased."""


class DataBudgetExceeded(StagingError):
    """Insufficient data budget for the requested pack."""


class PackTransferError(StagingError):
    """A terminal copy or integrity error; the attempt should stop."""


class _BadPack(StagingError):
    pass


class _SourceReadError(StagingError):
    pass


@dataclass
class _Entry:
    pack: PackInput
    path: Path
    future: Future[Path] | None = None
    leased: int = 0
    exhausted_at: int | None = None
    ready: bool = False
    prepared_bytes: int = 0

    @property
    def prepared_path(self) -> Path:
        return self.path.with_suffix(".prepared")

    @property
    def reserved_bytes(self) -> int:
        return self.pack.size + self.prepared_bytes


class PackStager:
    """Own a scratch pack cache and its ledger for one node.

    Submit packs in window/lookahead order; each submission reserves its bytes.
    Keep packs active until their last planned visit and lease the files until
    decoding completes. Only exhausted packs with no leases can be evicted.
    """

    def __init__(
        self,
        source_root: str | Path,
        scratch_root: str | Path,
        data_budget_bytes: int,
        rate: RateController,
        *,
        streams: int = STARTING_STREAMS,
        node_rank: int = 0,
        node: str | None = None,
        worker_cpus: Sequence[int] | None = None,
        emit: EventSink = ignore_event,
        preverified: bool = False,
    ) -> None:
        if type(data_budget_bytes) is not int or data_budget_bytes <= 0:
            raise ValueError("data budget must be a positive integer byte count")
        if type(streams) is not int or streams < 1:
            raise ValueError("streams must be a positive integer")
        if type(node_rank) is not int or not 0 <= node_rank < rate.node_count:
            raise ValueError("node rank outside configured job geometry")
        self.source_root = Path(source_root).resolve(strict=True)
        if not self.source_root.is_dir():
            raise ValueError("source_root must be a directory")
        self.pack_dir = scratch_path(scratch_root) / "packs"
        self.pack_dir.parent.mkdir(parents=True, exist_ok=True)
        self.pack_dir.mkdir(mode=0o700, exist_ok=preverified)
        self._accept_preverified = preverified
        self.partial_dir = self.pack_dir / ".partial"
        self.partial_dir.mkdir(mode=0o700)
        self.data_budget_bytes = data_budget_bytes
        self.rate = rate
        self.streams = streams
        self.node = node or socket.gethostname()
        self._start_at = time.monotonic() + 2 * node_rank
        self._emit = emit
        self._entries: dict[str, _Entry] = {}
        if worker_cpus is None:
            self._executor = ThreadPoolExecutor(max_workers=streams, thread_name_prefix="pack-stager")
        else:
            from .supervisor import cpu_grant

            stage_cpus = cpu_grant(worker_cpus)
            self._executor = ThreadPoolExecutor(
                max_workers=streams, thread_name_prefix="pack-stager",
                initializer=os.sched_setaffinity, initargs=(0, stage_cpus),
            )
        self._lock = threading.RLock()
        self._reserved_bytes = 0
        self._peak_reserved_bytes = 0
        self._exhaustion_sequence = 0
        self._failure: PackTransferError | None = None
        self._transferred_bytes = 0
        self._started = time.monotonic()
        self._in_flight = 0
        self._active_source_reads = 0
        self._stalled_s = 0.0
        self._closed = False
        self._preloaded = False
        self._stop = threading.Event()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type: object, exc_value: object, traceback: object) -> None:
        self.close(cancel_pending=exc_type is not None)

    def close(self, *, cancel_pending: bool = False) -> None:
        """Stop accepting packs and join the copy threads."""
        with self._lock:
            self._closed = True
        if cancel_pending:
            self._stop.set()
        self._executor.shutdown(wait=True, cancel_futures=cancel_pending)

    def check_health(self) -> None:
        """Re-raise the first terminal transfer error."""
        with self._lock:
            if self._failure is not None:
                raise self._failure

    def _forget(self, entry: _Entry) -> None:
        if self._entries.get(entry.pack.pack_id) is entry:
            del self._entries[entry.pack.pack_id]
            self._reserved_bytes -= entry.reserved_bytes

    def _reserve_bytes(self, pack_id: str, size: int) -> None:
        shortage = self._reserved_bytes + size - self.data_budget_bytes
        if shortage <= 0:
            return
        candidates = [] if self._preloaded else sorted(
            (entry for entry in self._entries.values()
             if entry.ready and entry.leased == 0 and entry.exhausted_at is not None),
            key=lambda entry: entry.exhausted_at,
        )
        if sum(entry.reserved_bytes for entry in candidates) < shortage:
            raise DataBudgetExceeded(
                f"node {self.node}: cannot reserve {size} bytes for {pack_id!r} "
                f"with {self._reserved_bytes} of {self.data_budget_bytes} bytes reserved"
            )
        for entry in candidates:
            if entry.prepared_path.exists():
                shutil.rmtree(entry.prepared_path)
            entry.path.unlink()
            self._forget(entry)
            self._emit("pack_evicted", pack_id=entry.pack.pack_id, node=self.node, bytes=entry.reserved_bytes)
            shortage -= entry.reserved_bytes
            if shortage <= 0:
                break

    def submit(self, pack: PackInput) -> Future[Path]:
        """Reserve and enqueue a pack, or reuse a verified or in-flight copy."""
        pack = PackInput(pack.pack_id, pack.relative_path, pack.size, pack.sha256)
        with self._lock:
            self.check_health()
            if self._closed:
                raise StagingError("stager is closed")
            entry = self._entries.get(pack.pack_id)
            if entry is not None:
                if pack != entry.pack:
                    raise StagingError(f"metadata changed for pack {pack.pack_id!r}")
                entry.exhausted_at = None
                assert entry.future is not None
                return entry.future
            if self._preloaded or self._accept_preverified:
                raise StagingError(f"pack {pack.pack_id!r} was not staged before training")
            self._reserve_bytes(pack.pack_id, pack.size)
            entry = _Entry(pack, self.pack_dir / self.pack_filename(pack.pack_id))
            self._entries[pack.pack_id] = entry
            self._reserved_bytes += pack.size
            self._peak_reserved_bytes = max(self._peak_reserved_bytes, self._reserved_bytes)
            try:
                entry.future = self._executor.submit(self._stage, entry)
            except BaseException:
                self._forget(entry)
                raise
            entry.future.add_done_callback(lambda future: self._forget_if_cancelled(entry, future))
            return entry.future

    def preload(self, packs: Iterable[PackInput]) -> None:
        """Stage the complete input before consumers start and disallow further reads."""
        futures = [self.submit(pack) for pack in packs]
        for future in futures:
            future.result()
        with self._lock:
            self._preloaded = True

    @staticmethod
    def pack_filename(pack_id: str) -> str:
        return hashlib.sha256(pack_id.encode()).hexdigest() + ".tar"

    def use_preverified(self, packs: Iterable[PackInput]) -> None:
        """Adopt the exact local files previously verified by the allocation broker."""
        with self._lock:
            if not self._accept_preverified or self._preloaded or self._closed:
                raise StagingError("this stager is not accepting managed inputs")
            entries: dict[str, _Entry] = {}
            total = 0
            for row in packs:
                pack = PackInput(row.pack_id, row.relative_path, row.size, row.sha256)
                path = self.pack_dir / self.pack_filename(pack.pack_id)
                info = path.lstat()
                if path.resolve() != path or not stat.S_ISREG(info.st_mode) or info.st_size != pack.size:
                    raise StagingError(f"managed input has wrong type or size: {pack.pack_id!r}")
                digest = hashlib.sha256()
                try:
                    with path.open("rb", buffering=0) as stream:
                        while block := stream.read(READ_BLOCK_BYTES):
                            digest.update(block)
                        after = os.fstat(stream.fileno())
                except OSError as error:
                    raise StagingError(f"managed input cannot be read: {pack.pack_id!r}") from error
                if after.st_size != pack.size or digest.hexdigest() != pack.sha256:
                    raise StagingError(f"managed input failed its pinned digest: {pack.pack_id!r}")
                if pack.pack_id in entries:
                    raise StagingError(f"duplicate managed input: {pack.pack_id!r}")
                ready: Future[Path] = Future()
                ready.set_result(path)
                entries[pack.pack_id] = _Entry(pack, path, future=ready, ready=True)
                total += pack.size
            self._reserve_bytes("managed inputs", total)
            self._entries = entries
            self._reserved_bytes = self._peak_reserved_bytes = total
            self._preloaded = True

    def reuse_verified(self, pack: PackInput) -> Future[Path] | None:
        """Reactivate a verified local entry without scheduling an archive read."""
        pinned = PackInput(pack.pack_id, pack.relative_path, pack.size, pack.sha256)
        with self._lock:
            self.check_health()
            entry = self._entries.get(pinned.pack_id)
            if entry is None or not entry.ready:
                return None
            if entry.pack != pinned:
                raise StagingError(f"metadata changed for pack {pinned.pack_id!r}")
            entry.exhausted_at = None
            return entry.future

    def _forget_if_cancelled(self, entry: _Entry, future: Future[Path]) -> None:
        if future.cancelled():
            with self._lock:
                self._forget(entry)

    def mark_exhausted(self, pack_id: str) -> None:
        """Make a pack evictable once it has no leases (least recently exhausted first)."""
        with self._lock:
            entry = self._entries.get(pack_id)
            if entry is not None and entry.exhausted_at is None:
                self._exhaustion_sequence += 1
                entry.exhausted_at = self._exhaustion_sequence

    @contextmanager
    def pin(self, pack_id: str) -> Iterator[Future[Path]]:
        """Hold an admitted pack against eviction immediately, including during verification."""
        with self._lock:
            self.check_health()
            entry = self._entries.get(pack_id)
            if entry is None:
                raise StagingError(f"pack {pack_id!r} must be submitted before leasing")
            entry.leased += 1
        try:
            assert entry.future is not None
            yield entry.future
        finally:
            with self._lock:
                entry.leased -= 1

    @contextmanager
    def lease(self, pack_id: str, *, check_health: Callable[[], None] | None = None) -> Iterator[Path]:
        """Wait for verification and hold the local TAR against eviction."""
        with self.pin(pack_id) as future:
            waiting = not future.done()
            started = time.monotonic()
            try:
                if check_health is not None:
                    while not future.done():
                        check_health()
                        try:
                            future.result(timeout=0.05)
                        except FutureTimeout:
                            continue
                    check_health()
                path = future.result()
            finally:
                if waiting:
                    waited = time.monotonic() - started
                    with self._lock:
                        self._stalled_s += waited
                    self._emit("pack_stall", pack_id=pack_id, node=self.node, seconds=waited)
            yield path

    def reserve_prepared(self, pack_id: str, size: int) -> Path:
        """Charge ``size`` more preparation bytes to a verified, leased pack before writing them."""
        if type(size) is not int or size <= 0:
            raise ValueError("prepared footprint must be a positive byte count")
        with self._lock:
            self.check_health()
            entry = self._entries.get(pack_id)
            if entry is None or not entry.ready or not entry.leased:
                raise StagingError(f"preparation requires a verified lease for pack {pack_id!r}")
            self._reserve_bytes(pack_id, size)
            entry.prepared_bytes += size
            self._reserved_bytes += size
            self._peak_reserved_bytes = max(self._peak_reserved_bytes, self._reserved_bytes)
            return entry.prepared_path

    def prepared_path(self, pack_id: str) -> Path:
        """Return the private preparation directory path of a leased pack."""
        with self._lock:
            entry = self._entries.get(pack_id)
            if entry is None or not entry.leased:
                raise StagingError(f"prepared path requires a lease for pack {pack_id!r}")
            return entry.prepared_path

    def snapshot(self) -> dict[str, object]:
        """Return a node telemetry snapshot using the same ledger as eviction."""
        rate = self.rate.rate
        with self._lock:
            ready = sum(entry.ready for entry in self._entries.values())
            leases = sum(entry.leased for entry in self._entries.values())
            elapsed = max(time.monotonic() - self._started, 1e-9)
            return {
                "node": self.node, "streams": self.streams, "bytes_transferred": self._transferred_bytes,
                "average_read_bps": self._transferred_bytes / elapsed, "rate_bps": rate,
                "node_cap_bps": self.rate.node_cap, "backed_off": rate < self.rate.node_cap,
                "ready_packs": ready, "in_flight_packs": self._in_flight,
                "active_source_reads": self._active_source_reads,
                "queued_packs": len(self._entries) - ready - self._in_flight,
                "reserved_bytes": self._reserved_bytes, "data_budget_bytes": self.data_budget_bytes,
                "peak_reserved_bytes": self._peak_reserved_bytes, "active_leases": leases,
                "stall_s": self._stalled_s,
            }

    def _check_running(self) -> None:
        if self._stop.is_set():
            raise StagingError("staging stopped")

    def _stage(self, entry: _Entry) -> Path:
        pack = entry.pack
        started = time.monotonic()
        with self._lock:
            self._in_flight += 1
        try:
            if self._stop.wait(max(0.0, self._start_at - started)):
                self._check_running()
            for attempt in (1, 2):
                self._check_running()
                try:
                    self._copy_once(entry)
                except (_BadPack, _SourceReadError) as error:
                    if isinstance(error, _SourceReadError):
                        self.rate.read_failed()
                    if attempt == 2:
                        raise
                    self._emit("pack_retry", pack_id=pack.pack_id, node=self.node, reason=str(error))
                else:
                    break
            self._emit("pack_ready", pack_id=pack.pack_id, node=self.node, bytes=pack.size,
                       attempts=attempt, seconds=time.monotonic() - started)
        except BaseException as cause:
            error = PackTransferError(f"node {self.node}, pack {pack.pack_id!r}: {cause}")
            with self._lock:
                self._in_flight -= 1
                if self._failure is None:
                    self._failure = error
                    self._stop.set()
                self._forget(entry)
            raise error from cause
        with self._lock:
            self._in_flight -= 1
            entry.ready = True
        return entry.path

    def _open_source(self, pack: PackInput) -> BinaryIO:
        path = (self.source_root / pack.relative_path).resolve(strict=True)
        if not path.is_relative_to(self.source_root):
            raise StagingError(f"source path for {pack.pack_id!r} escapes its authorized root")
        fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
        try:
            if hasattr(os, "posix_fadvise"):
                # Disable kernel readahead so every Ceph byte passes through the pacer.
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_RANDOM)
        except OSError as error:
            if error.errno not in (errno.ENOSYS, errno.EINVAL, errno.EOPNOTSUPP):
                os.close(fd)
                raise
        return os.fdopen(fd, "rb", buffering=0)

    @staticmethod
    def _source_size(source: BinaryIO) -> int:
        info = os.fstat(source.fileno())
        if not stat.S_ISREG(info.st_mode):
            raise StagingError("pack source must be a regular file")
        return info.st_size

    @staticmethod
    def _drop_read_pages(source: BinaryIO, offset: int, count: int) -> None:
        if hasattr(os, "posix_fadvise"):
            try:
                os.posix_fadvise(source.fileno(), offset, count, os.POSIX_FADV_DONTNEED)
            except OSError as error:
                if error.errno not in (errno.ENOSYS, errno.EINVAL, errno.EOPNOTSUPP):
                    raise

    def _copy_once(self, entry: _Entry) -> None:
        pack = entry.pack
        digest = hashlib.sha256()
        copied = 0
        with tempfile.NamedTemporaryFile(dir=self.partial_dir, prefix=entry.path.stem + ".",
                                         delete=False) as partial:
            temp_path = Path(partial.name)
            try:
                try:
                    source = self._open_source(pack)
                except OSError as error:
                    raise _SourceReadError(f"open failed: {error}") from error
                with source:
                    self._check_source_size(source, pack.size)
                    while copied < pack.size:
                        self._check_running()
                        request = min(READ_BLOCK_BYTES, pack.size - copied)
                        self.rate.acquire(request)
                        self._check_running()
                        started = time.monotonic()
                        with self._lock:
                            self._active_source_reads += 1
                        try:
                            block = source.read(request)
                            latency = time.monotonic() - started
                            self._drop_read_pages(source, copied, len(block))
                        except OSError as error:
                            raise _SourceReadError(f"read failed: {error}") from error
                        finally:
                            with self._lock:
                                self._active_source_reads -= 1
                        if not block:
                            raise _BadPack(f"truncated TAR at {copied} bytes (expected {pack.size})")
                        self.rate.observe_read(len(block), latency)
                        with self._lock:
                            self._transferred_bytes += len(block)
                        digest.update(block)
                        partial.write(block)
                        copied += len(block)
                    self._check_source_size(source, pack.size)
                partial.flush()
                os.fdatasync(partial.fileno())
                if digest.hexdigest() != pack.sha256:
                    raise _BadPack("SHA-256 mismatch")
                self._check_running()
                os.replace(temp_path, entry.path)
            finally:
                temp_path.unlink(missing_ok=True)

    def _check_source_size(self, source: BinaryIO, expected: int) -> None:
        try:
            actual = self._source_size(source)
        except OSError as error:
            raise _SourceReadError(f"source stat failed: {error}") from error
        if actual != expected:
            raise _BadPack(f"size mismatch: expected {expected} bytes, found {actual}")
