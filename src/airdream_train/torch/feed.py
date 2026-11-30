# SPDX-License-Identifier: MIT
# Maintained by AirDream group, Institute for AI Industry Research (AIR), Tsinghua University.
"""Device feed for ring loans and the ahead-of-time reduction of host valid-target counts.

``TorchDeviceFeed`` registers the ring's shared-memory regions once with ``cudaHostRegister``,
copies each microbatch of a loan with ``non_blocking=True`` on a dedicated copy stream, and
releases the loan from a reaper thread when the copy-complete event fires, so the training
thread never blocks on a transfer. The compute stream waits on the per-microbatch events right
before use. On CPU the copy is a synchronous clone and the loan is released immediately after it.

``TorchUpdateCounts`` all-reduces ``[valid_count, stop]`` per update, asynchronously and in update
order, on a dedicated gloo group. Posting the counts of update ``u + k`` while ``u`` is dispatched
gives the denominator and the all-ranks skip decision on the host before dispatch, with no
device read.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from datetime import timedelta
from typing import Any

import numpy as np
import torch
import torch.distributed as dist

__all__ = ["ReadyUpdate", "TorchDeviceFeed", "TorchUpdateCounts", "UpdateCounts"]


@dataclass(frozen=True)
class UpdateCounts:
    """Host counts of one update after the all-reduce."""

    update: int
    local_valid: int
    global_valid: int
    stop: bool


class TorchUpdateCounts:
    """Post one asynchronous ``[count, stop]`` all-reduce per update, in order, on a dedicated group.

    Every rank must submit the same sequence of updates. ``take(u)`` waits only for the host-side
    reduction of ``u`` (posted ``k`` updates earlier), never for the device.
    """

    def __init__(
        self, *, group: Any = None, start_update: int = 0, timeout: timedelta = timedelta(minutes=20)
    ) -> None:
        self._own_group = group is None
        self._group = dist.new_group(backend="gloo", timeout=timeout) if group is None else group
        self._next = start_update
        self._pending: deque[tuple[int, int, torch.Tensor, Any]] = deque()

    @property
    def next_update(self) -> int:
        """The update whose counts are submitted next."""
        return self._next

    @property
    def pending(self) -> int:
        """Number of submitted reductions not yet taken."""
        return len(self._pending)

    def reset(self, start_update: int) -> None:
        """Restart the sequence at ``start_update`` (after a restore); nothing may be pending."""
        if self._pending:
            raise RuntimeError("cannot restart the count sequence with reductions in flight")
        self._next = start_update

    def submit(self, update: int, local_count: int, *, stop: bool = False) -> None:
        """Start the all-reduce of this rank's host count (and stop vote) for ``update``."""
        local_count = int(local_count)
        if update != self._next or local_count < 0:
            raise ValueError(f"expected a nonnegative count for update {self._next}, got update {update}")
        counts = torch.tensor((local_count, int(bool(stop))), dtype=torch.int64)
        work = dist.all_reduce(counts, group=self._group, async_op=True)
        self._pending.append((update, local_count, counts, work))
        self._next += 1

    def take(self, update: int) -> UpdateCounts:
        """Return the reduced counts of the oldest pending update, which must be ``update``."""
        if not self._pending or self._pending[0][0] != update:
            raise ValueError(f"update {update} is not the oldest pending count reduction")
        _, local, counts, work = self._pending.popleft()
        work.wait()
        total, stop = (int(value) for value in counts.numpy())
        if not 0 <= local <= total:
            raise RuntimeError(f"reduced count {total} is below the local count {local} of update {update}")
        return UpdateCounts(update, local, total, stop > 0)

    def drain(self) -> None:
        """Wait for every pending reduction (all ranks must have posted the same updates)."""
        while self._pending:
            self._pending.popleft()[3].wait()

    def close(self) -> None:
        """Drain and destroy the group if this object created it."""
        self.drain()
        if self._own_group and self._group is not None:
            dist.destroy_process_group(self._group)
        self._group = None


class ReadyUpdate:
    """Device tensors of one loan; call :meth:`wait_microbatch` on the compute stream before use."""

    def __init__(
        self,
        update: int,
        microbatches: tuple[dict[str, torch.Tensor], ...],
        valid_targets: int,
        anchor_counts: tuple[int, ...],
        input_wait_s: float,
        device: torch.device,
        events: tuple[Any, ...],
    ) -> None:
        self.update = update
        self.microbatches = microbatches
        self.valid_targets = valid_targets
        self.anchor_counts = anchor_counts
        self.input_wait_s = input_wait_s
        self._device = device
        self._events = events

    def wait_microbatch(self, index: int) -> None:
        """Make the current stream wait for microbatch ``index``'s copy. No host synchronization."""
        if self._events:
            stream = torch.cuda.current_stream(self._device)
            stream.wait_event(self._events[index])
            for tensor in self.microbatches[index].values():
                tensor.record_stream(stream)


class TorchDeviceFeed:
    """Copy whole-update loans to one device and release each loan once its copy has completed.

    ``regions`` are the ring's ``(address, nbytes)`` allocations (``DeviceConsumer.regions``),
    registered once as pinned memory on CUDA. ``fields`` selects the arrays to copy (None: all).
    ``blocking_release`` makes the reaper wait on a blocking CUDA event, which yields its CPU
    instead of spinning (the frozen production setting).
    """

    def __init__(
        self,
        device: torch.device | str,
        regions: Iterable[tuple[int, int]] = (),
        *,
        fields: Sequence[str] | None = None,
        blocking_release: bool = True,
    ) -> None:
        self.device = torch.device(device)
        self.fields = None if fields is None else tuple(fields)
        self._regions = tuple((int(address), int(nbytes)) for address, nbytes in regions)
        self._registered: list[int] = []
        self._pending: deque[Future[None]] = deque()
        self._blocking_release = blocking_release
        self._stream: Any = None
        self._reaper: ThreadPoolExecutor | None = None
        self._closed = False
        if self.device.type == "cuda":
            if not self._regions:
                raise ValueError("CUDA transfers need the ring's shared-memory regions for cudaHostRegister")
            with torch.cuda.device(self.device):
                self._stream = torch.cuda.Stream(device=self.device)
                cudart = torch.cuda.cudart()
                try:
                    for address, nbytes in self._regions:
                        torch.cuda.check_error(cudart.cudaHostRegister(address, nbytes, 1))
                        self._registered.append(address)
                except BaseException:
                    self._unregister()
                    raise
            self._reaper = ThreadPoolExecutor(max_workers=1, thread_name_prefix="airdream-copy-release")

    def _arrays(self, loan: Any) -> dict[str, np.ndarray]:
        names = tuple(loan.arrays) if self.fields is None else self.fields
        arrays = {name: loan.arrays[name] for name in names}
        if not arrays:
            raise ValueError("a device transfer needs at least one field")
        accumulation = next(iter(arrays.values())).shape[0]
        if not accumulation or any(
            array.ndim < 2 or array.shape[0] != accumulation or not array.flags.c_contiguous
            for array in arrays.values()
        ):
            raise ValueError(
                "loan arrays must be C-contiguous (accumulation, microbatch, ...) whole-update arrays"
            )
        if self._stream is not None:
            for name, array in arrays.items():
                start = array.ctypes.data
                if not any(
                    address <= start and start + array.nbytes <= address + nbytes
                    for address, nbytes in self._regions
                ):
                    raise ValueError(f"field {name!r} lies outside the registered ring regions")
        return arrays

    def submit(self, loan: Any) -> ReadyUpdate:
        """Take ownership of ``loan``: start its copies and schedule its release after them."""
        if self._closed:
            raise RuntimeError("the device feed is closed")
        while self._pending and self._pending[0].done():
            self._pending.popleft().result()  # surface a failed release on the training thread
        microbatches: list[dict[str, torch.Tensor]] = []
        events: list[Any] = []
        try:
            arrays = self._arrays(loan)
            accumulation = next(iter(arrays.values())).shape[0]
            if self._stream is None:
                for index in range(accumulation):
                    microbatches.append(
                        {name: torch.from_numpy(array[index]).clone() for name, array in arrays.items()}
                    )
            else:
                with torch.cuda.stream(self._stream):
                    for index in range(accumulation):
                        microbatches.append(
                            {
                                name: torch.from_numpy(array[index]).to(self.device, non_blocking=True)
                                for name, array in arrays.items()
                            }
                        )
                        # Only the reaper waits on the last event from the host; compute waits on the device.
                        event = torch.cuda.Event(
                            blocking=self._blocking_release and index + 1 == accumulation
                        )
                        event.record(self._stream)
                        events.append(event)
        except BaseException:
            if self._stream is not None:
                self._stream.synchronize()
            loan.release()
            raise
        ready = ReadyUpdate(
            int(loan.update),
            tuple(microbatches),
            int(loan.valid_targets),
            tuple(int(count) for count in loan.anchor_counts),
            float(loan.input_wait_s),
            self.device,
            tuple(events),
        )
        if events:
            assert self._reaper is not None
            self._pending.append(self._reaper.submit(self._retire, events[-1], loan))
        else:
            loan.release()
        return ready

    def _retire(self, event: Any, loan: Any) -> None:
        with torch.cuda.device(self.device):
            event.synchronize()
        loan.release()

    def fence(self) -> None:
        """Wait until every submitted loan has been released (tests and shutdown)."""
        while self._pending:
            self._pending.popleft().result()

    def _unregister(self) -> None:
        if not self._registered:
            return
        with torch.cuda.device(self.device):
            cudart = torch.cuda.cudart()
            for address in self._registered:
                torch.cuda.check_error(cudart.cudaHostUnregister(address))
        self._registered.clear()

    def close(self) -> None:
        """Release every pending loan after its copy, then unregister the ring regions."""
        if self._closed:
            return
        self._closed = True
        try:
            self.fence()
        finally:
            if self._reaper is not None:
                self._reaper.shutdown(wait=True)
            self._unregister()
