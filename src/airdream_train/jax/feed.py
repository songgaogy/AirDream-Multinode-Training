# SPDX-License-Identifier: MIT
# Maintained by AirDream group, Institute for AI Industry Research (AIR), Tsinghua University.
"""Per-device host-to-device transfer of ring loans, without a host-side join.

Each loan already holds one device's whole update in final layout. A transfer thread per GPU
NUMA domain calls ``jax.device_put(slot_view, device)`` for every lane of its domain, then waits
for that shard alone and releases its loan. The global batch is assembled from the per-device
arrays with ``jax.make_array_from_single_device_arrays`` as soon as every domain has dispatched
its copies, so the trainer can enqueue the update while the copies are still in flight.
"""

from __future__ import annotations

import os
from collections import deque
from collections.abc import Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor, wait
from contextlib import ExitStack
from threading import Lock
from typing import Any

import jax
import numpy as np
from jax.sharding import NamedSharding, PartitionSpec

from .dist import AXES

__all__ = ["JaxDeviceFeed", "JaxTransfer", "default_domains"]


def default_domains(lanes: int, per_domain: int = 2) -> tuple[tuple[int, ...], ...]:
    """Group consecutive lanes; gpu02-gpu07 attach two A800s to each NUMA domain."""
    return tuple(tuple(range(start, min(start + per_domain, lanes))) for start in range(0, lanes, per_domain))


class JaxTransfer:
    """One update's device batch whose host-to-device copies may still be in flight."""

    def __init__(self, update: int, assembled: Future, released: tuple[Future, ...],
                 valid_targets: int, input_wait_s: float) -> None:
        self.update = update
        self.valid_targets = valid_targets  # this controller's host-known count
        self.input_wait_s = input_wait_s    # slowest local loan
        self._assembled = assembled
        self._released = released

    def arrays(self) -> tuple[dict[str, jax.Array], jax.Array]:
        """Return ``(batch, counts)`` once every domain has dispatched its copies.

        ``counts`` holds one int32 valid-target count per device, sharded like ``COUNT_SPEC``.
        """
        return self._assembled.result()

    def released(self) -> bool:
        """True once every loan of this update has been released."""
        return all(future.done() for future in self._released)

    def wait_released(self) -> None:
        """Wait until every domain has finished with its loans; re-raise the first transfer error."""
        wait(self._released)
        for future in self._released:
            future.result()


class JaxDeviceFeed:
    """Copy one loan per local device and assemble the global sharded batch.

    ``devices`` lists the controller's addressable devices in lane order; ``submit`` takes the
    loans in the same order. ``domains`` partitions the lanes into NUMA domains, each served by
    one transfer thread, optionally pinned to ``domain_cpus``. ``layout`` maps each field to its
    per-device ``(shape, dtype)``, which every loan must match.
    """

    def __init__(self, sharding: NamedSharding, devices: Sequence[Any], *,
                 layout: Mapping[str, tuple[tuple[int, ...], Any]],
                 domains: Sequence[Sequence[int]] | None = None,
                 domain_cpus: Sequence[Sequence[int] | None] | None = None) -> None:
        self.sharding = sharding
        self.counts = NamedSharding(sharding.mesh, PartitionSpec(AXES))
        self.devices = tuple(devices)
        self.layout = {name: (tuple(shape), np.dtype(dtype)) for name, (shape, dtype) in layout.items()}
        self.fields = tuple(self.layout)
        if (not self.fields or not self.devices or len(set(self.devices)) != len(self.devices)
                or set(self.devices) != set(sharding.addressable_devices)):
            raise ValueError("feed devices must be exactly the sharding's addressable devices, once each")
        if any(len(shape) < 2 for shape, _ in self.layout.values()):
            raise ValueError("feed fields need (accumulation, microbatch, ...) per-device shapes")
        self.domains = default_domains(len(self.devices)) if domains is None else tuple(
            tuple(int(lane) for lane in domain) for domain in domains)
        lanes = [lane for domain in self.domains for lane in domain]
        if sorted(lanes) != list(range(len(self.devices))) or any(not domain for domain in self.domains):
            raise ValueError("transfer domains must partition the local lanes")
        cpus = (None,) * len(self.domains) if domain_cpus is None else tuple(domain_cpus)
        if len(cpus) != len(self.domains):
            raise ValueError("domain_cpus needs one entry per transfer domain")
        # The CPU client can alias suitably aligned NumPy memory even with may_alias=False,
        # so a released and poisoned slot would leak into the device array. Copy there.
        self._copy_on_host = any(device.platform == "cpu" for device in self.devices)
        self._width = sharding.mesh.devices.size
        self._pending: deque[tuple[Future, ...]] = deque()
        self._stack = ExitStack()
        self._pools = tuple(self._stack.enter_context(ThreadPoolExecutor(
            max_workers=1, thread_name_prefix=f"jax-transfer-{index}",
            initializer=_pin if domain_cpu is not None else None,
            initargs=(tuple(domain_cpu),) if domain_cpu is not None else (),
        )) for index, domain_cpu in enumerate(cpus))

    def submit(self, loans: Sequence[Any]) -> JaxTransfer:
        """Start the copies of one update; the feed releases every loan, including on failure."""
        loans = tuple(loans)
        try:
            if len(loans) != len(self.devices):
                raise ValueError(f"the feed needs one loan per local device ({len(self.devices)}), got {len(loans)}")
            if len({loan.update for loan in loans}) != 1:
                raise ValueError("loans of one transfer belong to different updates")
            self._reconcile()
        except BaseException:
            _release_all(loans)
            raise
        dispatched = tuple(Future() for _ in self.domains)
        assembled: Future = Future()
        remaining = len(dispatched)
        lock = Lock()

        def gather(_done: Future) -> None:
            nonlocal remaining
            with lock:
                remaining -= 1
                if remaining:
                    return
            try:
                shards = [item for stage in dispatched for item in stage.result()]
                assembled.set_result(self._assemble(shards))
            except BaseException as error:  # noqa: BLE001 - surfaced through arrays()
                assembled.set_exception(error)

        for future in dispatched:
            future.add_done_callback(gather)
        work = []
        started = 0
        try:
            for pool, domain, future in zip(self._pools, self.domains, dispatched, strict=True):
                work.append(pool.submit(self._copy, domain, loans, future))
                started += 1
        except BaseException as error:
            for domain, future in zip(self.domains[started:], dispatched[started:], strict=True):
                _release_all(loans[lane] for lane in domain)
                future.set_exception(error)
            raise
        finally:
            if work:
                self._pending.append(tuple(work))
        return JaxTransfer(loans[0].update, assembled, tuple(work),
                           sum(int(loan.valid_targets) for loan in loans),
                           max(float(loan.input_wait_s) for loan in loans))

    def drain(self) -> None:
        """Wait for every submitted copy to finish and re-raise the first failure."""
        while self._pending:
            batch = self._pending.popleft()
            wait(batch)
            for future in batch:
                future.result()

    def close(self) -> None:
        """Finish in-flight copies, stop the transfer threads and re-raise the first failure."""
        self._stack.close()
        self.drain()

    def _reconcile(self) -> None:
        while self._pending and all(future.done() for future in self._pending[0]):
            for future in self._pending.popleft():
                future.result()

    def _copy(self, domain: tuple[int, ...], loans: tuple[Any, ...], dispatched: Future) -> None:
        placed: list[tuple[int, Any]] = []
        uncertain = None
        failure: BaseException | None = None
        try:
            for lane in domain:
                loan, device = loans[lane], self.devices[lane]
                views = {}
                for name, (shape, dtype) in self.layout.items():
                    view = loan.arrays[name]
                    if view.shape != shape or view.dtype != dtype or not view.flags.c_contiguous:
                        raise ValueError(f"loan field {name!r} is {view.dtype}{view.shape}, expected a "
                                         f"C-contiguous {dtype}{shape}")
                    views[name] = np.array(view, copy=True) if self._copy_on_host else view
                count = np.full((1,), loan.valid_targets, dtype=np.int32)
                uncertain = lane
                placed.append((lane, jax.device_put((views, count), device)))
                uncertain = None
            dispatched.set_result(placed)
        except BaseException as error:  # noqa: BLE001 - re-raised below after releasing loans
            dispatched.set_exception(error)
            failure = error
        done = {lane for lane, _ in placed}
        for lane, value in placed:
            try:
                jax.block_until_ready(value)  # only this shard's copy, not the update's compute
            except BaseException as error:  # noqa: BLE001 - re-raised after the release
                failure = failure or error
            loans[lane].release()
        for lane in domain:
            # A dispatch that raised may still read its slot, so that loan stays held.
            if lane not in done and lane != uncertain:
                loans[lane].release()
        if failure is not None:
            raise failure

    def _assemble(self, placed: list[tuple[int, Any]]) -> tuple[dict[str, jax.Array], jax.Array]:
        placed.sort(key=lambda item: item[0])
        batch = {}
        for name, (shape, _) in self.layout.items():
            global_shape = (shape[0], shape[1] * self._width, *shape[2:])
            batch[name] = jax.make_array_from_single_device_arrays(
                global_shape, self.sharding, [value[0][name] for _, value in placed])
        counts = jax.make_array_from_single_device_arrays(
            (self._width,), self.counts, [value[1] for _, value in placed])
        return batch, counts


def _pin(cpus: tuple[int, ...]) -> None:
    os.sched_setaffinity(0, cpus)  # Linux applies this to the calling thread only


def _release_all(loans: Any) -> None:
    for loan in loans:
        loan.release()
