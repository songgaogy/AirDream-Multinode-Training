# SPDX-License-Identifier: MIT
# Maintained by AirDream group, Institute for AI Industry Research (AIR), Tsinghua University.
"""Per-device update rings in shared memory, written by the producer and read by trainers.

A ring is one ``memfd`` holding a metadata region (slot states, sample counts
and unit plans) followed by ``depth`` slots. A slot holds one device's whole
update in its final layout: every field is ``(accumulation, microbatch,
*field.shape)``, C-contiguous and 64-byte aligned. The producer publishes
completed slots strictly in update order through a semaphore eventfd; the
consumer releases a slot by marking it free and writing the wake eventfd.
There are no sleeps or polling on this path.
"""

from __future__ import annotations

import mmap
import os
import selectors
import time
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from math import prod
from typing import TYPE_CHECKING

import numpy as np

from .schema import SampleSchema

if TYPE_CHECKING:
    from typing_extensions import Self

__all__ = [
    "UNIT_FIELDS",
    "DeviceConsumer",
    "DeviceEndpoint",
    "DeviceLoan",
    "DeviceRingFormat",
    "event_fd",
    "shared_fd",
]

PACK, PASS, SEGMENT, FIRST, COUNT, STRIDE, MEMBER_START, MEMBER_COUNT = range(8)
UNIT_FIELDS = 8
_FREE, _WRITING, _READY, _LOANED, _COMPLETED = range(5)
_STATE, _UPDATE, _TARGETS = range(3)


def shared_fd(name: str, size: int) -> int:
    """Create a close-on-exec anonymous shared-memory file of ``size`` bytes."""
    fd = os.memfd_create(name, os.MFD_CLOEXEC)
    try:
        os.ftruncate(fd, size)
    except BaseException:
        os.close(fd)
        raise
    return fd


def event_fd(*, semaphore: bool = False) -> int:
    """Create a nonblocking, close-on-exec eventfd."""
    flags = os.EFD_CLOEXEC | os.EFD_NONBLOCK
    if semaphore:
        flags |= os.EFD_SEMAPHORE
    return os.eventfd(0, flags)


def _page(size: int) -> int:
    return ((size + mmap.PAGESIZE - 1) // mmap.PAGESIZE) * mmap.PAGESIZE


@dataclass(frozen=True)
class DeviceRingFormat:
    """Slot geometry of one device ring.

    ``units`` sampler units per device microbatch, ``microbatch`` the maximum
    samples per microbatch (``units * C``), ``accumulation`` microbatches per update.
    """

    schema: SampleSchema
    accumulation: int
    units: int
    microbatch: int

    def __post_init__(self) -> None:
        for name in ("accumulation", "units", "microbatch"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"ring {name} must be a positive integer")
        if self.microbatch < self.units:
            raise ValueError("a microbatch holds at least one sample per unit")

    @property
    def plan_shape(self) -> tuple[int, int, int]:
        return self.accumulation, self.units, UNIT_FIELDS

    def metadata_bytes(self, depth: int) -> int:
        """Page-rounded size of the metadata region for ``depth`` slots."""
        return _page(8 * (1 + depth * (3 + self.accumulation + prod(self.plan_shape))))

    def offsets(self) -> Iterator[tuple[str, tuple[int, ...], np.dtype, int]]:
        """(name, slot shape, dtype, byte offset within a slot) for each field."""
        offset = 0
        for item in self.schema:
            shape = (self.accumulation, self.microbatch, *item.shape)
            yield item.name, shape, item.np_dtype, offset
            offset += prod(shape) * item.np_dtype.itemsize
            offset = (offset + 63) & ~63

    @property
    def slot_bytes(self) -> int:
        """Bytes of one slot, 64-byte aligned."""
        *_, (_, shape, dtype, offset) = self.offsets()
        return (offset + prod(shape) * dtype.itemsize + 63) & ~63

    def nbytes(self, depth: int) -> int:
        """Total shared-memory bytes of a ring with ``depth`` slots."""
        return self.metadata_bytes(depth) + depth * self.slot_bytes

    def to_dict(self) -> dict:
        return {"schema": self.schema.to_dict(), "accumulation": self.accumulation, "units": self.units,
                "microbatch": self.microbatch}

    @classmethod
    def from_dict(cls, data: Mapping) -> DeviceRingFormat:
        return cls(SampleSchema.from_dict(data["schema"]), data["accumulation"], data["units"], data["microbatch"])


class _DeviceMapping:
    def __init__(self, fd: int, format: DeviceRingFormat, depth: int) -> None:
        self.format = format
        self.depth = depth
        self.memory = mmap.mmap(fd, format.nbytes(depth))
        accumulation = format.accumulation
        self.last_acquired = np.ndarray((1,), np.uint64, buffer=self.memory)
        self.status = np.ndarray((depth, 3), np.uint64, buffer=self.memory, offset=8)
        self.counts = np.ndarray((depth, accumulation), np.uint64, buffer=self.memory, offset=8 * (1 + depth * 3))
        self.plans = np.ndarray((depth, *format.plan_shape), np.uint64, buffer=self.memory,
                                offset=8 * (1 + depth * (3 + accumulation)))
        self._offsets = tuple(format.offsets())
        self._metadata = format.metadata_bytes(depth)

    @property
    def regions(self) -> tuple[tuple[int, int], ...]:
        payload = np.ndarray((1,), np.uint8, buffer=self.memory, offset=self._metadata)
        return ((payload.ctypes.data, self.format.nbytes(self.depth) - self._metadata),)

    def arrays(self, slot: int) -> dict[str, np.ndarray]:
        base = self._metadata + slot * self.format.slot_bytes
        return {
            name: np.ndarray(shape, dtype, buffer=self.memory, offset=base + offset)
            for name, shape, dtype, offset in self._offsets
        }

    def close(self) -> None:
        self.memory.close()


@dataclass(frozen=True)
class DeviceEndpoint:
    """Producer-owned descriptors of one ring, passed to a worker with ``pass_fds=endpoint.fds``."""

    ring_fd: int
    ready_fd: int
    wake_fd: int
    failed_fd: int
    format: DeviceRingFormat
    depth: int
    next_update: int
    poison: bool = False

    @property
    def fds(self) -> tuple[int, ...]:
        return self.ring_fd, self.ready_fd, self.wake_fd, self.failed_fd

    def to_dict(self) -> dict:
        """JSON-compatible description (descriptor numbers are valid only in a process that inherited them)."""
        return {"ring_fd": self.ring_fd, "ready_fd": self.ready_fd, "wake_fd": self.wake_fd,
                "failed_fd": self.failed_fd, "format": self.format.to_dict(), "depth": self.depth,
                "next_update": self.next_update, "poison": self.poison}

    @classmethod
    def from_dict(cls, data: Mapping) -> DeviceEndpoint:
        fields = dict(data)
        ring_format = DeviceRingFormat.from_dict(fields.pop("format"))
        return cls(format=ring_format, **fields)

    def attach(self, pack_ids: tuple[str, ...] = ()) -> DeviceConsumer:
        """Map the ring; ``pack_ids`` (run-index order) enables :attr:`DeviceLoan.sample_ids`."""
        return DeviceConsumer(self, pack_ids)


class DeviceLoan:
    """One device's update in its ring slot. Release only after the device copy has completed."""

    def __init__(self, ring: DeviceConsumer, slot: int, update: int, wait: float, was_empty: bool) -> None:
        self._ring = ring
        self._slot = slot
        self._released = False
        self.update = update
        self.input_wait_s = wait
        self.was_empty = was_empty
        self.arrays: dict[str, np.ndarray] = ring._mapping.arrays(slot)
        self.valid_targets = int(ring._mapping.status[slot, _TARGETS])
        self.anchor_counts: tuple[int, ...] = tuple(map(int, ring._mapping.counts[slot]))

    @property
    def sample_ids(self) -> tuple[tuple[tuple[str, int, int, int], ...], ...]:
        """Per microbatch, ``(pack_id, segment_id, sample, pass_index)`` of every sample row."""
        if self._released:
            raise RuntimeError("sample IDs require an active ring loan")
        if not self._ring._pack_ids:
            raise RuntimeError("attach the ring with run-index pack IDs to read sample IDs")
        return tuple(
            tuple(
                (self._ring._pack_ids[pack], segment, sample, pass_index)
                for pack, pass_index, segment, first, count, stride, _, _ in map(tuple, micro.tolist())
                for sample in range(first, first + count * stride, stride)
            )
            for micro in self._ring._mapping.plans[self._slot]
        )

    def release(self) -> None:
        """Return the slot to the producer."""
        if self._released:
            raise RuntimeError("ring loan already released")
        self._ring._release(self._slot)
        self._released = True


class DeviceConsumer:
    """One ordered consumer endpoint per local device."""

    def __init__(self, endpoint: DeviceEndpoint, pack_ids: tuple[str, ...] = ()) -> None:
        self.endpoint = endpoint
        self._pack_ids = tuple(pack_ids)
        self._mapping = _DeviceMapping(endpoint.ring_fd, endpoint.format, endpoint.depth)
        self._next_update = int(self._mapping.last_acquired[0]) + 1
        self._ready, self._wake, self._failed = (os.dup(fd) for fd in endpoint.fds[1:])
        self._poll = selectors.PollSelector()
        for fd in (self._failed, self._ready):
            self._poll.register(fd, selectors.EVENT_READ)
        self._loans: set[int] = set()
        self._closed = False

    @property
    def regions(self) -> tuple[tuple[int, int], ...]:
        """(address, nbytes) of the slot payload, for ``cudaHostRegister``."""
        return self._mapping.regions

    def acquire(self, timeout: float | None = None) -> DeviceLoan:
        """Wait for the next update in order; raise RuntimeError if the producer failed."""
        if self._closed:
            raise RuntimeError("device consumer is closed")
        started = time.monotonic()
        events = self._poll.select(0)
        was_empty = not events
        if was_empty:
            events = self._poll.select(timeout)
        readable = {key.fd for key, _ in events}
        if self._failed in readable:
            raise RuntimeError("node producer stopped before publishing the requested update")
        if self._ready not in readable:
            raise TimeoutError("device ring did not publish the requested update")
        os.eventfd_read(self._ready)
        update = self._next_update
        slot = (update - self.endpoint.next_update) % self.endpoint.depth
        status = self._mapping.status[slot]
        if status[_STATE] != _READY or status[_UPDATE] != update:
            raise RuntimeError(f"device ring publication sequence differs at update {update}")
        status[_STATE] = _LOANED
        self._loans.add(slot)
        self._next_update += 1
        self._mapping.last_acquired[0] = update
        return DeviceLoan(self, slot, update, time.monotonic() - started if was_empty else 0.0, was_empty)

    def _release(self, slot: int) -> None:
        if self.endpoint.poison:
            for array in self._mapping.arrays(slot).values():
                array.view(np.uint8).fill(0xA5)
        self._loans.remove(slot)
        self._mapping.status[slot, _STATE] = _FREE
        os.eventfd_write(self._wake, 1)

    def close(self) -> None:
        """Unmap the ring; every loan must have been released."""
        if self._closed:
            return
        if self._loans:
            raise RuntimeError("cannot close a device ring while transfers own loans")
        self._closed = True
        self._poll.close()
        self._mapping.close()
        for fd in (self._ready, self._wake, self._failed):
            os.close(fd)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_error: object) -> None:
        self.close()


class _DevicePublisher:
    """Producer side of one ring (internal to the producer process)."""

    def __init__(self, format: DeviceRingFormat, depth: int, wake: int, failed: int, first: int,
                 poison: bool) -> None:
        if type(depth) is not int or depth < 1:
            raise ValueError("ring depth must be a positive integer")
        fd = shared_fd("airdream-device-ring", format.nbytes(depth))
        try:
            ready = event_fd(semaphore=True)
        except BaseException:
            os.close(fd)
            raise
        self.endpoint = DeviceEndpoint(fd, ready, wake, failed, format, depth, first, poison)
        self.mapping = _DeviceMapping(fd, format, depth)
        self.mapping.last_acquired[0] = first - 1
        self._publish_update = first

    def slot(self, update: int) -> int:
        return (update - self.endpoint.next_update) % self.endpoint.depth

    def available(self, update: int) -> bool:
        return bool(self.mapping.status[self.slot(update), _STATE] == _FREE)

    @property
    def ready_count(self) -> int:
        return int(np.count_nonzero(self.mapping.status[:, _STATE] == _READY))

    def reserve(self, update: int, plan: np.ndarray, valid_targets: int) -> int | None:
        slot = self.slot(update)
        if self.mapping.status[slot, _STATE] != _FREE:
            return None
        counts = plan[:, :, COUNT].sum(axis=1)
        if counts.max() > self.endpoint.format.microbatch:
            raise ValueError("unit plans exceed the device ring's microbatch bound")
        self.mapping.status[slot] = _WRITING, update, valid_targets
        self.mapping.counts[slot] = counts
        self.mapping.plans[slot] = plan
        return slot

    def complete(self, update: int) -> None:
        slot = self.slot(update)
        status = self.mapping.status[slot]
        if status[_STATE] != _WRITING or status[_UPDATE] != update:
            raise RuntimeError(f"unexpected decode completion at update {update}")
        status[_STATE] = _COMPLETED
        published = 0
        while True:
            head = self.mapping.status[self.slot(self._publish_update)]
            if head[_STATE] != _COMPLETED or head[_UPDATE] != self._publish_update:
                break
            head[_STATE] = _READY
            self._publish_update += 1
            published += 1
        if published:
            os.eventfd_write(self.endpoint.ready_fd, published)

    def close(self) -> None:
        self.mapping.close()
        os.close(self.endpoint.ready_fd)
        os.close(self.endpoint.ring_fd)
