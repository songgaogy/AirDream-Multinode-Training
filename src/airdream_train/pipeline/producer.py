# SPDX-License-Identifier: MIT
# Maintained by AirDream group, Institute for AI Industry Research (AIR), Tsinghua University.
"""Asynchronous, NUMA-local production of device updates from verified scratch packs.

One planner thread runs the sampler ahead into a shared-memory plan ring,
admits packs to the stager in first-use order, prepares verified packs on the
preparation threads and dispatches each device's update to the decode pool of
that device's NUMA domain. Each domain has one coordinator thread and spawned
decode worker processes that write straight into the per-device ring slot.
Slots are published in update order with eventfd notification. Leases are held
per pack visit and released after the last decode using the pack, once every
worker has closed its reader. Any worker death fails the producer.
"""

from __future__ import annotations

import ctypes
import gc
import mmap
import multiprocessing as mp
import os
import selectors
import shutil
import signal
import tempfile
import threading
import time
import traceback
from collections import Counter, deque
from collections.abc import Callable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import ExitStack, suppress
from dataclasses import dataclass, field
from math import ceil, prod
from multiprocessing.connection import Connection
from multiprocessing.reduction import DupFd
from pathlib import Path
from queue import SimpleQueue
from typing import TYPE_CHECKING, Any

import numpy as np

from ..core.index import PackRecord
from ..core.sampler import Cursor, PackVisit, Sampler, Unit
from ..core.staging import DataBudgetExceeded, PackStager
from ..core.supervisor import cpu_grant, pin_cpus
from .format import PackFormat, PackReader
from .ring import (
    COUNT,
    FIRST,
    MEMBER_COUNT,
    MEMBER_START,
    PACK,
    PASS,
    SEGMENT,
    STRIDE,
    UNIT_FIELDS,
    DeviceConsumer,
    DeviceEndpoint,
    DeviceRingFormat,
    _DeviceMapping,
    _DevicePublisher,
    event_fd,
    shared_fd,
)

if TYPE_CHECKING:
    from typing_extensions import Self

    from ..core.topology import CpuLayout

__all__ = ["DomainPlacement", "NodeProducer", "NodeProducerError"]


class NodeProducerError(RuntimeError):
    """A producer, preparation task or decode worker failed."""


@dataclass(frozen=True)
class DomainPlacement:
    """Local GPUs of one NUMA domain, its coordinator CPUs and one CPU tuple per decode worker."""

    domain: int
    devices: tuple[int, ...]
    coordinator_cpus: tuple[int, ...]
    worker_cpus: tuple[tuple[int, ...], ...]

    @classmethod
    def from_layout(cls, layout: CpuLayout) -> tuple[DomainPlacement, ...]:
        """Placements from a :class:`~airdream_train.core.topology.CpuLayout`."""
        return tuple(cls(domain.numa, domain.devices, domain.coordinator, domain.workers)
                     for domain in layout.domains)


@dataclass(frozen=True)
class _PackFiles:
    pack: PackRecord
    tar: Path
    prepared: Path


def _unit(row: np.ndarray, pack: PackRecord) -> Unit:
    return Unit(
        pack.pack_id, pack.source, int(row[PASS]), int(row[SEGMENT]), int(row[FIRST]), int(row[COUNT]),
        int(row[STRIDE]), int(row[MEMBER_START]), int(row[MEMBER_COUNT]),
    )


def _decode_worker(connection: Connection, rings: dict, cpus: tuple[int, ...], fmt: PackFormat) -> None:
    signal.signal(signal.SIGUSR1, signal.SIG_IGN)
    pin_cpus(cpus)
    mappings: dict[int, _DeviceMapping] = {}
    readers: dict[str, tuple[str, PackReader]] = {}
    try:
        for device, (handle, ring_format, depth) in rings.items():
            fd = handle.detach()
            try:
                mappings[device] = _DeviceMapping(fd, ring_format, depth)
            finally:
                os.close(fd)
        fills = tuple((item.name, item.fill) for item in fmt.schema())
        gc.freeze()
        while True:
            message = connection.recv()
            if message is None:
                break
            if message[0] == "drop":
                for pack_id in message[1]:
                    entry = readers.pop(pack_id, None)
                    if entry is not None:
                        entry[1].close()
                connection.send(("dropped", None))
                continue
            _, device, slot, micro, index, start, files = message
            ring = mappings[device]
            row = ring.plans[slot, micro, index]
            unit = _unit(row, files.pack)
            arrays = {name: array[micro, start:start + unit.count] for name, array in ring.arrays(slot).items()}
            for name, fill in fills:
                arrays[name].fill(fill)
            entry = readers.get(files.pack.pack_id)
            if entry is None or entry[0] != files.pack.sha256:
                if entry is not None:
                    entry[1].close()
                entry = (files.pack.sha256, fmt.open(files.pack, files.tar, files.prepared))
                readers[files.pack.pack_id] = entry
            stats = entry[1].decode(unit, arrays)
            connection.send(("decoded", dict(stats) if stats else None))
            del arrays, row
    except BaseException:
        try:
            connection.send(("error", traceback.format_exc()))
        except (BrokenPipeError, OSError):
            pass
        raise
    finally:
        for _, reader in readers.values():
            with suppress(Exception):
                reader.close()
        for ring in mappings.values():
            ring.close()
        connection.close()


@dataclass
class _DecodeBatch:
    update: int
    device: int
    slot: int
    visits: Counter
    files: dict[int, _PackFiles]
    remaining: int = 0
    stats: Counter = field(default_factory=Counter)


@dataclass(frozen=True)
class _Drop:
    sequence: int
    pack_ids: tuple[str, ...]


class _Domain:
    """One NUMA domain: a coordinator thread and its spawned decode workers."""

    def __init__(self, placement: DomainPlacement, publishers: list[_DevicePublisher], fmt: PackFormat,
                 completed: Callable[[Any], None], failed: Callable[[BaseException], None],
                 context: Any) -> None:
        self.placement = placement
        self.publishers = publishers
        self.fills = {item.name: item.fill for item in fmt.schema()}
        self.completed = completed
        self.failed = failed
        self.stop = threading.Event()
        self.inbox: SimpleQueue = SimpleQueue()
        self.wake = event_fd()
        self.processes: dict[Connection, Any] = {}
        self.thread = threading.Thread(target=self._run, name=f"airdream-numa-{placement.domain}")
        try:
            for cpus in placement.worker_cpus:
                parent, child = context.Pipe()
                rings = {
                    device: (DupFd(publishers[device].endpoint.ring_fd), publishers[device].endpoint.format,
                             publishers[device].endpoint.depth)
                    for device in placement.devices
                }
                process = context.Process(target=_decode_worker, args=(child, rings, cpus, fmt),
                                          name=f"airdream-decoder-numa-{placement.domain}")
                # The spawned interpreter imports modules before the worker
                # function pins itself, so start it with the worker's affinity.
                parent_affinity = os.sched_getaffinity(0)
                try:
                    pin_cpus(cpus)
                    process.start()
                except BaseException:
                    parent.close()
                    raise
                finally:
                    os.sched_setaffinity(0, parent_affinity)
                    child.close()
                self.processes[parent] = process
            self.thread.start()
        except BaseException:
            self.close()
            raise

    def _exited(self, pipe: Connection, cause: BaseException) -> NodeProducerError:
        process = self.processes[pipe]
        process.join(1)
        error = NodeProducerError(f"{process.name} ({process.pid}) exited with {process.exitcode}")
        error.__cause__ = cause
        return error

    def _send(self, pipe: Connection, message: object) -> None:
        try:
            pipe.send(message)
        except OSError as cause:
            raise self._exited(pipe, cause) from cause

    def submit(self, job: _DecodeBatch | _Drop) -> None:
        self.inbox.put(job)
        os.eventfd_write(self.wake, 1)

    def _enqueue(self, job: _DecodeBatch, tasks: deque) -> None:
        mapping = self.publishers[job.device].mapping
        plan = mapping.plans[job.slot]
        counts = mapping.counts[job.slot]
        for name, buffer in mapping.arrays(job.slot).items():
            fill = self.fills[name]
            for micro, count in enumerate(counts):
                buffer[micro, int(count):].fill(fill)
        for micro, rows in enumerate(plan):
            start = 0
            for index, row in enumerate(rows):
                files = job.files[int(row[PACK])]
                tasks.append((job, ("decode", job.device, job.slot, micro, index, start, files)))
                start += int(row[COUNT])
        job.remaining = plan.shape[0] * plan.shape[1]

    def _run(self) -> None:
        try:
            pin_cpus(self.placement.coordinator_cpus)
            tasks: deque = deque()
            outstanding: dict[Connection, deque] = {pipe: deque() for pipe in self.processes}
            drops: dict[int, int] = {}
            with selectors.PollSelector() as poll:
                poll.register(self.wake, selectors.EVENT_READ, ("wake", None))
                for pipe, process in self.processes.items():
                    poll.register(pipe, selectors.EVENT_READ, ("result", pipe))
                    poll.register(process.sentinel, selectors.EVENT_READ, ("exit", process))
                while not self.stop.is_set():
                    for key, _ in poll.select():
                        kind, obj = key.data
                        if self.stop.is_set():
                            return
                        if kind == "wake":
                            os.eventfd_read(self.wake)
                            while not self.inbox.empty():
                                item = self.inbox.get_nowait()
                                if isinstance(item, _Drop):
                                    drops[item.sequence] = len(outstanding)
                                    for pipe, pending in outstanding.items():
                                        self._send(pipe, ("drop", item.pack_ids))
                                        pending.append(item)
                                else:
                                    self._enqueue(item, tasks)
                        elif kind == "exit":
                            obj.join()
                            raise NodeProducerError(f"{obj.name} ({obj.pid}) exited with {obj.exitcode}")
                        else:
                            try:
                                status, value = obj.recv()
                            except (EOFError, OSError) as cause:
                                raise self._exited(obj, cause) from cause
                            if status == "error":
                                raise NodeProducerError(value)
                            item = outstanding[obj].popleft()
                            if isinstance(item, _Drop):
                                drops[item.sequence] -= 1
                                if drops[item.sequence] == 0:
                                    del drops[item.sequence]
                                    self.completed(item)
                            else:
                                if value:
                                    item.stats.update(value)
                                item.remaining -= 1
                                if item.remaining == 0:
                                    self.completed(item)
                    for pipe, pending in outstanding.items():
                        if not tasks:
                            break
                        if not pending:
                            job, task = tasks.popleft()
                            self._send(pipe, task)
                            pending.append(job)
        except BaseException as error:  # noqa: BLE001 - the thread reports every failure to the producer
            self.failed(error)

    def close(self) -> None:
        self.stop.set()
        os.eventfd_write(self.wake, 1)
        if self.thread.ident is not None:
            self.thread.join()
        # After a failure, no unread task can keep using a TAR once this returns.
        for pipe, process in self.processes.items():
            if process.is_alive():
                try:
                    pipe.send(None)
                except (BrokenPipeError, OSError):
                    pass
        deadline = time.monotonic() + 1
        for process in self.processes.values():
            process.join(max(0.0, deadline - time.monotonic()))
            if process.is_alive():
                process.terminate()
        deadline = time.monotonic() + 2
        for pipe, process in self.processes.items():
            process.join(max(0.0, deadline - time.monotonic()))
            if process.is_alive():
                process.kill()
                process.join()
            pipe.close()
            process.close()
        os.close(self.wake)


@dataclass
class _Visit:
    refs: int = 0
    pin: ExitStack | None = None
    dropping: int | None = None


@dataclass
class _Plan:
    update: int
    slot: int
    visits: tuple[Counter, ...]
    dispatched: set[int] = field(default_factory=set)
    finished: int = 0


def _advise(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    try:
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_WILLNEED)
    finally:
        os.close(fd)


def _residency(path: Path) -> tuple[int, int]:
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    try:
        size = os.fstat(fd).st_size
        if not size:
            return 0, 0
        pages = ceil(size / mmap.PAGESIZE)
        with mmap.mmap(fd, size, access=mmap.ACCESS_COPY) as region:
            flags = (ctypes.c_ubyte * pages)()
            view = ctypes.c_char.from_buffer(region)
            address = ctypes.addressof(view)
            del view
            mincore = ctypes.CDLL(None, use_errno=True).mincore
            if mincore(ctypes.c_void_p(address), ctypes.c_size_t(size), flags):
                reason = ctypes.get_errno()
                raise OSError(reason, os.strerror(reason), path)
            present = np.count_nonzero(np.ctypeslib.as_array(flags) & 1)
        return min(int(present) * mmap.PAGESIZE, size), size
    finally:
        os.close(fd)


def _disk_bytes(directory: Path) -> int:
    total = 0
    for parent, _, files in os.walk(directory):
        for name in files:
            info = os.lstat(os.path.join(parent, name))
            total += max(info.st_blocks * 512, info.st_size)
    return total


class NodeProducer:
    """One node-local sampler and staging ledger feeding NUMA-local decode pools and per-GPU rings.

    Construct it under the node supervisor's CPU grant; the supervisor keeps
    the producer, workers attach :meth:`endpoint` descriptors (or in-process
    :meth:`consumer` objects) and the supervisor acknowledges each optimizer
    update with :meth:`commit_update`. The producer owns and closes the stager.
    Every device microbatch holds the same number of sampler units; the units
    of an update are decoded concurrently and written in sampler order.
    """

    def __init__(
        self, sampler: Sampler, packs: Sequence[PackRecord], stager: PackStager, fmt: PackFormat,
        ring: DeviceRingFormat, domains: Sequence[DomainPlacement], *, planner_cpus: Sequence[int],
        prep_cpus: Sequence[int], prep_workers: int = 2, ring_depth: int = 8, plan_microbatches: int = 32,
        hot_lookahead: int = 4, poison_released: bool = False, staging_enabled: bool = True,
    ) -> None:
        self.sampler = sampler
        self.stager = stager
        self.fmt = fmt
        self.ring_format = ring
        self._closed = False
        self._wake_open = True
        self._closing = threading.Event()
        self._lock = threading.RLock()
        self._state_changed = threading.Condition(self._lock)
        self._failure: BaseException | None = None
        self._enabled = staging_enabled
        self._state = (False, False)
        self._cursor = sampler.committed_cursor
        self._next_update = self._cursor.committed_updates + 1
        first = self._next_update
        self._packs = {pack.pack_id: pack for pack in packs}
        self._pack_ids = tuple(pack.pack_id for pack in sampler.index.packs)
        ordinals = sorted(device for domain in domains for device in domain.devices)
        if not ordinals or ordinals != list(range(len(ordinals))):
            raise ValueError("NUMA placement must cover contiguous local ordinals exactly once")
        if (len({domain.domain for domain in domains}) != len(domains)
                or any(not domain.worker_cpus or not domain.devices for domain in domains)):
            raise ValueError("each NUMA domain must have devices and decode workers")
        for cpus in (planner_cpus, prep_cpus, *(domain.coordinator_cpus for domain in domains),
                     *(cpus for domain in domains for cpus in domain.worker_cpus)):
            cpu_grant(cpus)
        if min(prep_workers, ring_depth, plan_microbatches) < 1 or hot_lookahead < 0:
            raise ValueError("invalid preparation, ring or lookahead geometry")
        self._planner_cpus = tuple(planner_cpus)
        self._prep_workers = prep_workers
        self._accumulation = sampler.batches_per_update
        self._device_count = len(ordinals)
        self._units, extra = divmod(sampler.batch_units, self._device_count)
        if extra or not self._units:
            raise ValueError("sampler batch units must divide across local devices")
        if ring.accumulation != self._accumulation or ring.units != self._units:
            raise ValueError("ring geometry differs from the sampler's accumulation or units per device")
        if ring.microbatch < self._units * sampler.chunk:
            raise ValueError("ring microbatch is smaller than units per device times chunk")
        if ring.schema != fmt.schema():
            raise ValueError("ring schema differs from the pack format's schema")
        if set(sampler.pack_ids) - self._packs.keys():
            raise ValueError("pack records do not cover the sampler's packs")
        self._depth = max(ring_depth, ceil(plan_microbatches / self._accumulation))
        self._ring_depth = ring_depth
        self._hot_lookahead = hot_lookahead
        self._wake, self._failed = event_fd(), event_fd()
        shape = (self._depth, self._accumulation, self._device_count, self._units, UNIT_FIELDS)
        size = prod(shape) * np.dtype(np.uint64).itemsize
        fd = shared_fd("airdream-plan-ring", size)
        try:
            self._plan_mmap = mmap.mmap(fd, size)
        finally:
            os.close(fd)
        self._plan_rows = np.ndarray(shape, np.uint64, buffer=self._plan_mmap)
        self._pending: dict[int, _Plan] = {}
        self._free_plans = deque(range(self._depth))
        self._completed: SimpleQueue = SimpleQueue()
        self._visits: dict[PackVisit, _Visit] = {}
        self._drop_sequence = 0
        self._drops: dict[int, int] = {}
        self._staged: dict[str, Future[Path]] = {}
        self._retiring: set[Future[Path]] = set()
        self._preparing: dict[str, Future] = {}
        self._prepared: dict[str, _PackFiles] = {}
        self._readers: dict[str, PackReader] = {}
        self._prep_stats: dict[str, dict] = {}
        self._stage_order = tuple(dict.fromkeys(visit.pack_id for visit in sampler.stage_order()))
        self._window = set(sampler.window_refs())
        self._advised: set[str] = set()
        self._hot_paths: tuple[Path, ...] = ()
        self._decoded: Counter = Counter()
        self._samples_by_domain: Counter = Counter()
        self._scratch_wait: DataBudgetExceeded | None = None
        self._in_decode = 0
        self._domains: list[_Domain] = []
        self._domain_by_device: dict[int, _Domain] = {}
        self._publishers: list[_DevicePublisher] = []
        self._thread = threading.Thread(target=self._run, name="airdream-node-planner")
        self._prep = ThreadPoolExecutor(
            max_workers=prep_workers, thread_name_prefix="airdream-prepare",
            initializer=os.sched_setaffinity, initargs=(0, tuple(prep_cpus)),
        )
        context = mp.get_context("spawn")
        try:
            for _ in ordinals:
                self._publishers.append(
                    _DevicePublisher(ring, ring_depth, self._wake, self._failed, first, poison_released))
            for placement in domains:
                domain = _Domain(placement, self._publishers, fmt, self._record_completion, self._fail, context)
                self._domains.append(domain)
                self._domain_by_device.update((device, domain) for device in placement.devices)
            self._thread.start()
        except BaseException:
            self.close()
            raise

    # -- notification ---------------------------------------------------------

    def _notify(self, *_future: object) -> None:
        with self._lock:
            if self._wake_open:
                os.eventfd_write(self._wake, 1)

    def _record_completion(self, item: _DecodeBatch | _Drop) -> None:
        self._completed.put(item)
        self._notify()

    def _fail(self, error: BaseException) -> None:
        with self._lock:
            if self._failure is None:
                self._failure = error
                os.eventfd_write(self._failed, 1)
                self._notify()
                self._state_changed.notify_all()

    # -- public surface -------------------------------------------------------

    def check_health(self) -> None:
        """Raise NodeProducerError after any producer, preparation or worker failure."""
        with self._lock:
            if self._failure is not None:
                raise NodeProducerError(str(self._failure)) from self._failure
        self.stager.check_health()

    def endpoint(self, ordinal: int) -> DeviceEndpoint:
        """Descriptors of one local device's ring, for ``pass_fds`` to a worker process."""
        return self._publishers[ordinal].endpoint

    def consumer(self, ordinal: int) -> DeviceConsumer:
        """An in-process consumer of one local device's ring (with sample IDs)."""
        return self.endpoint(ordinal).attach(self._pack_ids)

    @property
    def pack_ids(self) -> tuple[str, ...]:
        """Run-index pack IDs in order (to attach endpoints with sample IDs)."""
        return self._pack_ids

    @property
    def worker_pids(self) -> tuple[int, ...]:
        return tuple(process.pid for domain in self._domains for process in domain.processes.values())

    @property
    def acquired_update(self) -> int:
        """The highest update that every local device has acquired (the next commit bound)."""
        return min(int(ring.mapping.last_acquired[0]) for ring in self._publishers)

    @property
    def cursor(self) -> Cursor:
        """Cursor of the last committed update."""
        with self._lock:
            return self._cursor

    def commit_update(self, update: int | None = None) -> Cursor:
        """Acknowledge the next update after every local device acquired it; return its cursor."""
        self.check_health()
        with self._lock:
            expected = self._cursor.committed_updates + 1
            if update is not None and update != expected:
                raise ValueError(f"expected optimizer update {expected}")
            if any(ring.mapping.last_acquired[0] < expected for ring in self._publishers):
                raise ValueError(f"optimizer update {expected} has unconsumed device slots")
            self._cursor = self.sampler.commit_update(expected)
            cursor = self._cursor
        self._notify()
        return cursor

    def set_staging_enabled(self, enabled: bool) -> None:
        """Pause or resume Ceph reads; a paused producer reuses verified local packs only."""
        with self._lock:
            self._enabled = bool(enabled)
            self._state = (self._state[0], False)
        self._notify()

    def await_lookahead(self, timeout: float | None = None) -> None:
        """Wait until the current window and lookahead packs are prepared."""
        self._await_state(0, timeout, "window and lookahead")

    def await_staging_idle(self, timeout: float | None = None) -> None:
        """Wait until every admitted read has finished."""
        self._await_state(1, timeout, "active staging")

    def _await_state(self, index: int, timeout: float | None, condition: str) -> None:
        with self._state_changed:
            ready = self._state_changed.wait_for(
                lambda: self._state[index] or self._failure is not None or self._closed, timeout=timeout,
            )
        self.check_health()
        if self._closed:
            raise NodeProducerError(f"producer closed while waiting for {condition}")
        if not ready:
            raise TimeoutError(f"timed out waiting for {condition}")

    # -- planner loop ---------------------------------------------------------

    def _plan_ahead(self) -> None:
        advanced = False
        while self._free_plans:
            with self._lock:
                if self._next_update > self._cursor.committed_updates + self._depth + self._ring_depth:
                    break
                plans = tuple(self.sampler.plan_batch() for _ in range(self._accumulation))
            slot = self._free_plans.popleft()
            rows = self._plan_rows[slot]
            for micro, plan in enumerate(plans):
                table = plan.index.segments[plan.segment_rows]
                target = rows[micro].reshape(-1, UNIT_FIELDS)
                target[:, PACK] = plan.pack_numbers
                target[:, PASS] = plan.pass_indices
                target[:, SEGMENT] = table["segment_id"]
                target[:, FIRST] = plan.starts
                target[:, COUNT] = plan.counts
                target[:, STRIDE] = table["stride"]
                target[:, MEMBER_START] = table["member_start"]
                target[:, MEMBER_COUNT] = table["member_count"]
            packs = self.sampler.index.packs
            by_device = tuple(
                Counter(
                    PackVisit(packs[int(number)].pack_id, packs[int(number)].source, int(pass_index))
                    for row in rows[:, device]
                    for number, pass_index in row[:, [PACK, PASS]]
                )
                for device in range(self._device_count)
            )
            for counts in by_device:
                for visit, count in counts.items():
                    self._visits.setdefault(visit, _Visit()).refs += count
            self._pending[self._next_update] = _Plan(self._next_update, slot, by_device)
            self._next_update += 1
            advanced = True
        if advanced:
            self._window = set(self.sampler.window_refs())
            self._stage_order = tuple(dict.fromkeys(visit.pack_id for visit in self.sampler.stage_order()))

    def _release_exhausted(self) -> None:
        for visit, reference in tuple(self._visits.items()):
            if reference.refs or visit in self._window or reference.dropping is not None:
                continue
            live = any(other.pack_id == visit.pack_id and other != visit and state.dropping is None
                       for other, state in self._visits.items())
            if live:
                # Another visit keeps the pack and the workers' readers in use.
                if reference.pin is not None:
                    reference.pin.close()
                del self._visits[visit]
                continue
            # Workers close their readers before the lease ends.
            self._drop_sequence += 1
            reference.dropping = self._drop_sequence
            self._drops[self._drop_sequence] = len(self._domains)
            for domain in self._domains:
                domain.submit(_Drop(self._drop_sequence, (visit.pack_id,)))

    def _finish_drop(self, sequence: int) -> None:
        self._drops[sequence] -= 1
        if self._drops[sequence]:
            return
        del self._drops[sequence]
        for visit, reference in tuple(self._visits.items()):
            if reference.dropping == sequence:
                if reference.pin is not None:
                    reference.pin.close()
                del self._visits[visit]

    def _admit(self) -> list[str]:
        first_use = (
            self._pack_ids[int(number)]
            for plan in self._pending.values()
            for device in range(self._device_count)
            if device not in plan.dispatched
            for number in self._plan_rows[plan.slot, :, device, :, PACK].flat
        )
        order = list(dict.fromkeys((*first_use, *self._stage_order)))
        wanted = set(order) | self._preparing.keys() | {visit.pack_id for visit in self._visits}
        for name in tuple(self._staged.keys() - wanted):
            reader = self._readers.pop(name, None)
            if reader is not None:
                reader.close()
            self.stager.mark_exhausted(name)
            self._retiring.add(self._staged.pop(name))
            self._prepared.pop(name, None)
            self._advised.discard(name)
        self._retiring = {future for future in self._retiring if not future.done()}
        self._scratch_wait = None
        for name in order:
            if name not in self._staged:
                try:
                    with self._lock:
                        pack = self._packs[name]
                        if self._enabled:
                            future: Future[Path] | None = self.stager.submit(pack)
                        else:
                            future = self.stager.reuse_verified(pack)
                            if future is None:
                                continue
                except DataBudgetExceeded as error:
                    # A completed decode can free a retiring pack's space.
                    self._scratch_wait = error
                    break
                assert future is not None
                self._staged[name] = future
                future.add_done_callback(self._notify)
        for visit, reference in self._visits.items():
            if reference.pin is None and visit.pack_id in self._staged:
                pin = ExitStack()
                pin.enter_context(self.stager.pin(visit.pack_id))
                reference.pin = pin
        return order

    def _prepare(self, name: str, pin: ExitStack, tar_path: Path) -> tuple[_PackFiles, dict]:
        pack = self._packs[name]
        started = time.perf_counter()
        reserved = 0
        with pin:
            path = self.stager.prepared_path(name)
            if not path.is_dir():
                temporary = Path(tempfile.mkdtemp(prefix=f".{path.name}.", dir=path.parent))
                try:
                    def reserve(nbytes: int) -> None:
                        nonlocal reserved
                        if type(nbytes) is not int or nbytes < 0:
                            raise ValueError("prepared reservations must be nonnegative byte counts")
                        if nbytes:
                            self.stager.reserve_prepared(name, nbytes)
                            reserved += nbytes

                    self.fmt.prepare(pack, tar_path, temporary, reserve)
                    used = _disk_bytes(temporary)
                    if used > reserved:
                        reserve(used - reserved)
                    os.rename(temporary, path)
                except BaseException:
                    shutil.rmtree(temporary, ignore_errors=True)
                    raise
        stats = {"reserved_bytes": reserved, "seconds": time.perf_counter() - started}
        return _PackFiles(pack, tar_path, path), stats

    def _prepare_verified(self, order: list[str]) -> None:
        for name, future in tuple(self._preparing.items()):
            if future.done():
                files, stats = future.result()
                del self._preparing[name]
                if name in self._staged:
                    self._readers[name] = self.fmt.open(files.pack, files.tar, files.prepared)
                    self._prepared[name] = files
                    self._prep_stats[name] = stats
        for name in order:
            if len(self._preparing) == self._prep_workers:
                break
            verified = self._staged.get(name)
            if name in self._prepared or name in self._preparing or verified is None or not verified.done():
                continue
            tar = verified.result()
            pin = ExitStack()
            pin.enter_context(self.stager.pin(name))
            try:
                future = self._prep.submit(self._prepare, name, pin, tar)
            except BaseException:
                pin.close()
                raise
            self._preparing[name] = future
            future.add_done_callback(self._notify)
        hot_names = [visit.pack_id for visit in self.sampler.window_refs()]
        hot_names += [name for name in self._stage_order if name not in hot_names][:self._hot_lookahead]
        paths = []
        for name in dict.fromkeys(hot_names):
            verified = self._staged.get(name)
            if verified is None or not verified.done():
                continue
            path = verified.result()
            if name not in self._advised:
                _advise(path)
                self._advised.add(name)
            paths.append(path)
        self._hot_paths = tuple(paths)

    def _collect(self) -> None:
        while not self._completed.empty():
            item = self._completed.get_nowait()
            if isinstance(item, _Drop):
                self._finish_drop(item.sequence)
                continue
            self._in_decode -= 1
            plan = self._pending[item.update]
            for visit, count in item.visits.items():
                self._visits[visit].refs -= count
            self._publishers[item.device].complete(item.update)
            self._decoded.update(item.stats)
            self._samples_by_domain[self._domain_by_device[item.device].placement.domain] += int(
                self._plan_rows[plan.slot, :, item.device, :, COUNT].sum()
            )
            self._plan_rows[plan.slot, :, item.device].fill(0)
            plan.visits[item.device].clear()
            plan.finished += 1
            if plan.finished == self._device_count:
                self._free_plans.append(plan.slot)
                del self._pending[item.update]

    def _dispatch(self) -> None:
        blocked: set[int] = set()
        for plan in self._pending.values():
            for device, ring in enumerate(self._publishers):
                if device in blocked or device in plan.dispatched:
                    continue
                visits = plan.visits[device]
                if not ring.available(plan.update) or any(v.pack_id not in self._prepared for v in visits):
                    blocked.add(device)
                    continue
                rows = self._plan_rows[plan.slot, :, device]
                files: dict[int, _PackFiles] = {}
                targets = 0
                for row in rows.reshape(-1, UNIT_FIELDS):
                    number = int(row[PACK])
                    pack_id = self._pack_ids[number]
                    pack_files = self._prepared[pack_id]
                    files[number] = pack_files
                    targets += int(self._readers[pack_id].valid_targets(_unit(row, pack_files.pack)))
                slot = ring.reserve(plan.update, rows, targets)
                if slot is None:
                    raise RuntimeError("available device ring slot changed before reservation")
                plan.dispatched.add(device)
                self._in_decode += 1
                self._domain_by_device[device].submit(_DecodeBatch(plan.update, device, slot, visits, files))

    def _check_stalled_budget(self) -> None:
        if self._scratch_wait is None or self._in_decode or self._preparing or self._drops:
            return
        if any(not future.done() for future in self._staged.values()):
            return
        for device, ring in enumerate(self._publishers):
            first = next((plan for plan in self._pending.values() if device not in plan.dispatched), None)
            if first is None or not ring.available(first.update):
                continue
            if any(visit.pack_id not in self._prepared for visit in first.visits[device]):
                raise self._scratch_wait

    def _run(self) -> None:
        try:
            pin_cpus(self._planner_cpus)
            gc.freeze()
            with selectors.PollSelector() as poll:
                poll.register(self._wake, selectors.EVENT_READ)
                while not self._closing.is_set():
                    self.check_health()
                    self._collect()
                    self._release_exhausted()
                    self._plan_ahead()
                    self._prepare_verified(self._admit())
                    self._dispatch()
                    self._check_stalled_budget()
                    state = (
                        all(name in self._prepared for name in self._stage_order),
                        not self._retiring and all(future.done() for future in self._staged.values()),
                    )
                    with self._state_changed:
                        if state != self._state:
                            self._state = state
                            self._state_changed.notify_all()
                    poll.select()
                    os.eventfd_read(self._wake)
        except BaseException as error:  # noqa: BLE001 - the thread reports every failure to the producer
            self._fail(error)

    # -- telemetry and shutdown -----------------------------------------------

    def snapshot(self, *, residency: bool = False) -> dict:
        """Planner, ring, preparation, decode and staging state for telemetry."""
        self.check_health()
        window = {visit.pack_id for visit in self._window}
        lookahead = set(self._stage_order) - window
        prepared = set(self._prepared.copy())
        report = {
            "plan_slots": len(self._pending),
            "plan_depth": self._depth,
            "planned_microbatches": len(self._pending) * self._accumulation,
            "ready_updates": [ring.ready_count for ring in self._publishers],
            "ring_depth": self._ring_depth,
            "shared_memory_bytes": int(self._plan_rows.nbytes) + sum(
                ring.endpoint.format.nbytes(ring.endpoint.depth) for ring in self._publishers
            ),
            "active_pack_visits": len(self._visits),
            "prepared_pack_ids": sorted(prepared),
            "lookahead_packs": len(lookahead),
            "ready_lookahead_packs": len(lookahead & prepared),
            "preparation_in_flight": len(self._preparing),
            "decode_updates_in_flight": self._in_decode,
            "preparation": self._prep_stats.copy(),
            "samples_by_domain": dict(self._samples_by_domain),
            "decode": dict(self._decoded),
            "staging": self.stager.snapshot(),
        }
        if residency:
            resident, total = 0, 0
            for path in self._hot_paths:
                try:
                    hot, size = _residency(path)
                except FileNotFoundError:
                    continue
                resident += hot
                total += size
            report["window_page_cache"] = {"resident_bytes": resident, "total_bytes": total}
        return report

    def close(self) -> None:
        """Stop the planner, workers and stager and release every lease and mapping."""
        if self._closed:
            return
        self._closed = True
        self._closing.set()
        with self._state_changed:
            self._state_changed.notify_all()
        self._notify()
        if self._thread.ident is not None:
            self._thread.join()
        os.eventfd_write(self._failed, 1)
        for domain in self._domains:
            domain.close()
        self._prep.shutdown(wait=True)
        for reader in self._readers.values():
            reader.close()
        self._readers.clear()
        for visit in self._visits.values():
            if visit.pin is not None:
                visit.pin.close()
        self.stager.close(cancel_pending=True)
        for ring in self._publishers:
            ring.close()
        self._plan_mmap.close()
        with self._lock:
            self._wake_open = False
            for fd in (self._wake, self._failed):
                os.close(fd)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, kind: object, _error: object, _traceback: object) -> None:
        try:
            if kind is None:
                self.check_health()
        finally:
            self.close()
