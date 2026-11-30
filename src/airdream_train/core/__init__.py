# SPDX-License-Identifier: MIT
# Maintained by AirDream group, Institute for AI Industry Research (AIR), Tsinghua University.
"""Framework-free, dataset-agnostic primitives (numpy only; never torch or JAX).

Modules: ``digest`` (canonical JSON, SHA-256), ``index`` (run index and pack
assignment), ``spec`` (run specification), ``sampler`` (deterministic sampler),
``rates`` (Ceph caps and pacer), ``staging`` (pack stager and scratch ledger),
``members`` (bounded TAR member views), ``topology`` (sysfs topology and CPU
layout), ``supervisor`` (affinity and fail-fast supervision), ``stop`` (stop
agreement), ``checkpoint`` and ``quota`` (checkpoint publication), ``telemetry``
(JSON lines) and ``nccl`` (NCCL transport verification). Import the submodules
directly; this package imports none of them eagerly.
"""

__all__ = [
    "checkpoint", "digest", "index", "members", "nccl", "quota", "rates", "sampler", "spec", "staging",
    "stop", "supervisor", "telemetry", "topology",
]
