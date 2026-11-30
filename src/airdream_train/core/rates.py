# SPDX-License-Identifier: MIT
# Maintained by AirDream group, Institute for AI Industry Research (AIR), Tsinghua University.
"""Ceph rate ceilings and the per-node pacer shared by the stager and checkpoint publisher.

Site policy: each node reads at most 500 MB/s and the job at most
``min(N x 500 MB/s, 0.33 x designed Ceph read capacity)``. The pacer halves its
rate when the p95 latency of full 16 MiB reads in a 30 s window exceeds three
times the quiet baseline, or when a read fails, and recovers by 10% of the cap
per window.
"""

from __future__ import annotations

import math
import threading
import time
from collections.abc import Callable
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .spec import RunSpec

__all__ = [
    "MAX_NODE_BPS",
    "QUIET_P95_S",
    "QUIET_READ_P95_MS",
    "READ_BLOCK_BYTES",
    "STARTING_STREAMS",
    "EventSink",
    "RateController",
    "ignore_event",
    "rate_caps",
]

MAX_NODE_BPS = 500_000_000
STARTING_STREAMS = 2
QUIET_READ_P95_MS = 26.88
QUIET_P95_S = QUIET_READ_P95_MS / 1000
READ_BLOCK_BYTES = 16 * 1024 * 1024

EventSink = Callable[..., None]


def ignore_event(event: str, **fields: object) -> None:
    """Default event sink that discards telemetry."""


def rate_caps(
    nodes: int, designed_read_capacity_bps: int | None, *, job_cap_override_bps: int | None = None,
) -> tuple[float, float]:
    """Return the (job, node) ceilings in decimal bytes per second.

    ``job_cap_override_bps`` is an administrator-authorized job cap. It can
    only lower the computed cap, or replace it when no designed capacity is known.
    """
    if type(nodes) is not int or nodes < 1:
        raise ValueError("nodes must be a positive integer")
    if job_cap_override_bps is not None and (
        type(job_cap_override_bps) is not int or job_cap_override_bps < nodes
    ):
        raise ValueError("the explicit job cap must provide at least one byte per second per node")
    if designed_read_capacity_bps is None:
        if job_cap_override_bps is None:
            raise ValueError("supply the designed Ceph capacity or the administrator-authorized job cap")
        job_cap = min(nodes * MAX_NODE_BPS, job_cap_override_bps)
        return job_cap, job_cap // nodes
    if type(designed_read_capacity_bps) is not int or designed_read_capacity_bps < 1:
        raise ValueError("the designed Ceph capacity must be positive decimal bytes per second")
    job_cap = min(nodes * MAX_NODE_BPS, 33 * designed_read_capacity_bps / 100)
    if job_cap_override_bps is not None and job_cap_override_bps < job_cap:
        return job_cap_override_bps, job_cap_override_bps // nodes
    return job_cap, job_cap / nodes


class RateController:
    """Pace reads and uploads across all threads on one node.

    Every caller charges its bytes before the I/O through :meth:`acquire`.
    Full 16 MiB source reads feed non-overlapping latency windows used for backoff.
    """

    def __init__(
        self,
        node_count: int,
        ceph_capacity_bytes_per_s: int | None,
        *,
        quiet_p95_s: float = QUIET_P95_S,
        capacity_source: str | None = None,
        bounded_node_cap_bps: int | None = None,
        job_cap_override_bps: int | None = None,
        window_s: float = 30.0,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
        emit: EventSink = ignore_event,
        trace_grants: bool = False,
    ) -> None:
        if bounded_node_cap_bps is not None and (
            type(bounded_node_cap_bps) is not int or not 0 < bounded_node_cap_bps <= MAX_NODE_BPS
        ):
            raise ValueError("bounded node rate must be within the site cap")
        if ceph_capacity_bytes_per_s is None and job_cap_override_bps is None:
            if node_count != 1 or bounded_node_cap_bps is None or not capacity_source:
                raise ValueError("single-node bounded staging requires an explicit cap and its provenance")
            job_cap = node_cap = bounded_node_cap_bps
        else:
            if job_cap_override_bps is not None and not capacity_source:
                raise ValueError("a job cap override requires its administrator provenance")
            job_cap, node_cap = rate_caps(
                node_count, ceph_capacity_bytes_per_s, job_cap_override_bps=job_cap_override_bps,
            )
            if bounded_node_cap_bps is not None:
                job_cap = min(job_cap, node_count * bounded_node_cap_bps)
                node_cap = min(node_cap, bounded_node_cap_bps)
        if not math.isfinite(quiet_p95_s) or quiet_p95_s <= 0:
            raise ValueError("quiet p95 must be positive and finite")
        if not math.isfinite(window_s) or window_s <= 0:
            raise ValueError("latency window must be positive and finite")
        self.node_count = node_count
        self.ceph_capacity_bytes_per_s = ceph_capacity_bytes_per_s
        self.job_cap = job_cap
        self.node_cap = node_cap
        self.capacity_source = capacity_source
        self.quiet_p95_s = quiet_p95_s
        self.window_s = float(window_s)
        self._clock = clock
        self._sleep = sleep
        self._emit = emit
        self._lock = threading.Lock()
        self._last_grant = clock()
        self._window_end = self._last_grant + self.window_s
        self._rate = self.node_cap
        self._latencies: list[float] = []
        self._grants: list[tuple[float, str, int, float]] | None = [] if trace_grants else None
        emit("rate_config", node_count=node_count, ceph_capacity_bytes_per_s=ceph_capacity_bytes_per_s,
             capacity_source=capacity_source, job_cap_bps=self.job_cap, node_cap_bps=self.node_cap,
             quiet_p95_s=quiet_p95_s)

    @classmethod
    def from_spec(cls, spec: RunSpec, **kwargs: object) -> RateController:
        """Use the capacity provenance and quiet baseline pinned in a run specification."""
        config = spec.data["ceph"]
        return cls(spec.data["placement"]["nodes"], config["designed_read_capacity_bps"],
                   quiet_p95_s=config["quiet_p95_ms"] / 1000, capacity_source=config["capacity_source"],
                   job_cap_override_bps=config.get("job_cap_override_bps"), **kwargs)

    def _set_rate(self, rate: float, reason: str, p95_s: float | None = None) -> None:
        if rate != self._rate:
            self._rate = rate
            self._emit("rate_change", rate_bps=rate, reason=reason, p95_s=p95_s)

    def _advance(self, now: float) -> None:
        while now >= self._window_end:
            p95_s = 0.0
            if self._latencies:
                self._latencies.sort()
                p95_s = self._latencies[math.ceil(0.95 * len(self._latencies)) - 1]
                self._latencies.clear()
            if p95_s > 3 * self.quiet_p95_s:
                self._set_rate(self._rate / 2, "read_latency", p95_s)
            elif self._rate < self.node_cap:
                recovered = self._rate + 0.1 * self.node_cap
                if math.isclose(recovered, self.node_cap, rel_tol=1e-15):
                    recovered = self.node_cap
                self._set_rate(min(self.node_cap, recovered), "recovery", p95_s)
            self._window_end += self.window_s
            if self._rate == self.node_cap and now >= self._window_end:
                elapsed = math.floor((now - self._window_end) / self.window_s) + 1
                self._window_end += elapsed * self.window_s

    @property
    def rate(self) -> float:
        """Current paced rate in bytes per second, after any backoff."""
        with self._lock:
            self._advance(self._clock())
            return self._rate

    def acquire(self, num_bytes: int, *, operation: str = "stager_read") -> None:
        """Block until ``num_bytes`` may be transferred at the current rate."""
        if type(num_bytes) is not int or num_bytes <= 0:
            raise ValueError("rate charge must be a positive integer byte count")
        while True:
            with self._lock:
                now = self._clock()
                self._advance(now)
                wait_s = self._last_grant + num_bytes / self._rate - now
                if wait_s <= 0:
                    if self._grants is not None:
                        self._grants.append((time.time(), operation, num_bytes, now - self._last_grant))
                    self._last_grant = now
                    return
                wait_s = min(wait_s, self._window_end - now)
            self._sleep(wait_s)

    def grant_receipt(self, start_epoch: float, end_epoch: float) -> dict:
        """Summarize all paced operations in a wall-clock interval (requires ``trace_grants``)."""
        with self._lock:
            if self._grants is None or end_epoch <= start_epoch:
                raise ValueError("rate evidence requires a traced pacer and a positive interval")
            grants = [row for row in self._grants if start_epoch <= row[0] <= end_epoch]
        traffic: dict[str, int] = {}
        for _, operation, size, _ in grants:
            traffic[operation] = traffic.get(operation, 0) + size
        maximum = max((size / elapsed for _, _, size, elapsed in grants if elapsed > 0), default=0.0)
        return {"bytes": traffic, "grants": len(grants), "node_cap_bps": self.node_cap,
                "job_cap_bps": self.job_cap, "peak_paced_bytes_s": maximum,
                "seconds": end_epoch - start_epoch,
                "average_combined_bytes_s": sum(traffic.values()) / (end_epoch - start_epoch)}

    def observe_read(self, num_bytes: int, latency_s: float) -> None:
        """Record the latency of one source read; only full 16 MiB reads count."""
        if num_bytes != READ_BLOCK_BYTES:
            return
        with self._lock:
            self._advance(self._clock())
            self._latencies.append(latency_s)

    def read_failed(self) -> None:
        """Halve the rate after a source read error and restart the latency window."""
        with self._lock:
            now = self._clock()
            self._advance(now)
            self._set_rate(self._rate / 2, "read_error")
            self._latencies.clear()
            self._window_end = now + self.window_s
