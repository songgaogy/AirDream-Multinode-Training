# SPDX-License-Identifier: MIT
# Maintained by AirDream group, Institute for AI Industry Research (AIR), Tsinghua University.
"""Multi-controller initialization and the hybrid ``('replica', 'fsdp')`` device mesh.

One JAX process (controller) runs per node and owns the node's ``G`` GPUs. The mesh has one row
per node (``replica``) and one column per local GPU (``fsdp``): HSDP shards parameters along a row
over NVLink and replicates them across rows over InfiniBand. The batch is sharded over both axes,
so global row block ``node_rank * G + lane`` belongs to local lane ``lane`` of node ``node_rank``,
which is the order of the node's ring consumers.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import jax
import numpy as np
from jax.experimental import mesh_utils
from jax.sharding import Mesh, NamedSharding, PartitionSpec

__all__ = [
    "AXES",
    "BATCH_SPEC",
    "COUNT_SPEC",
    "JaxTopology",
    "batch_sharding",
    "count_sharding",
    "initialize",
    "replicated",
    "shutdown",
    "single_process_topology",
]

AXES = ("replica", "fsdp")
BATCH_SPEC = PartitionSpec(None, AXES)  # (accumulation, global microbatch rows, *field shape)
COUNT_SPEC = PartitionSpec(AXES)        # one host-known valid-target count per device


@dataclass(frozen=True)
class JaxTopology:
    """The verified process and device layout of this controller."""

    nodes: int
    node_rank: int
    gpus_per_node: int
    mesh: Mesh
    local_devices: tuple[Any, ...]  # addressable devices in mesh order (ring consumer order)
    distributed: bool               # True when `initialize` started the multi-controller runtime

    @property
    def world_size(self) -> int:
        """Number of data-parallel devices in the mesh."""
        return self.nodes * self.gpus_per_node

    def context_fields(self) -> dict[str, Any]:
        """Fields of the library's ``TrainContext`` that this topology determines.

        JAX runs one controller per node, so ``rank`` is the node rank, ``local_rank`` is 0 and
        ``world_size`` counts devices (the data-parallel width used for the global batch).
        """
        return {
            "rank": self.node_rank, "world_size": self.world_size, "local_rank": 0,
            "node_rank": self.node_rank, "nodes": self.nodes, "gpus_per_node": self.gpus_per_node,
            "mesh": self.mesh, "local_devices": self.local_devices,
        }

    def describe(self) -> dict[str, Any]:
        """JSON-serializable description for launch receipts."""
        return {
            "axes": list(AXES), "mesh_shape": list(self.mesh.devices.shape), "nodes": self.nodes,
            "node_rank": self.node_rank, "gpus_per_node": self.gpus_per_node,
            "process_index": jax.process_index(), "process_count": jax.process_count(),
            "mesh_processes": [[device.process_index for device in row] for row in self.mesh.devices],
            "local_devices": [
                {"lane": lane, "id": device.id, "local_hardware_id": device.local_hardware_id,
                 "platform": device.platform, "kind": device.device_kind}
                for lane, device in enumerate(self.local_devices)
            ],
            "jax": jax.__version__, "distributed": self.distributed,
        }


def batch_sharding(mesh: Mesh) -> NamedSharding:
    """Sharding of a ``(accumulation, rows, ...)`` batch over both mesh axes."""
    return NamedSharding(mesh, BATCH_SPEC)


def count_sharding(mesh: Mesh) -> NamedSharding:
    """Sharding of the per-device valid-target count vector."""
    return NamedSharding(mesh, COUNT_SPEC)


def replicated(mesh: Mesh) -> NamedSharding:
    """Fully replicated sharding on ``mesh``."""
    return NamedSharding(mesh, PartitionSpec())


def initialize(coordinator: str, *, nodes: int, node_rank: int, gpus_per_node: int,
               platform: str | None = "gpu", timeout_s: int = 300) -> JaxTopology:
    """Start the multi-controller runtime, then build and verify the hybrid mesh.

    Must run before anything queries JAX devices or backends. ``coordinator`` is
    ``host:port`` of node 0 on the bond1 network. ``platform`` is the expected device platform
    (``"gpu"`` for CUDA, ``"cpu"`` for loopback tests, ``None`` to accept any single platform).
    """
    _check_geometry(nodes, node_rank, gpus_per_node)
    jax.distributed.initialize(
        coordinator_address=coordinator, num_processes=nodes, process_id=node_rank,
        local_device_ids=list(range(gpus_per_node)), initialization_timeout=timeout_s,
    )
    local_devices = jax.local_devices()
    devices = jax.devices()
    observed = (jax.process_index(), jax.process_count(), len(local_devices), len(devices))
    expected = (node_rank, nodes, gpus_per_node, nodes * gpus_per_node)
    if observed != expected:
        raise RuntimeError(f"JAX topology (process, processes, local devices, devices) {observed} "
                           f"differs from the launch geometry {expected}")
    _check_platform(devices, platform)
    hybrid = mesh_utils.create_hybrid_device_mesh(
        mesh_shape=(1, gpus_per_node), dcn_mesh_shape=(nodes, 1), devices=devices, process_is_granule=True,
    )
    # Keep lane order equal to the visible CUDA ordinals, which is the ring consumer order,
    # even where the physical topology order differs in a partial allocation.
    rows = np.asarray([sorted(row, key=lambda device: device.id) for row in hybrid], dtype=object)
    if any(not all(device.process_index == replica for device in row) for replica, row in enumerate(rows)):
        raise RuntimeError("the fsdp mesh axis crosses node boundaries")
    if set(rows[node_rank]) != set(local_devices):
        raise RuntimeError("the local mesh row differs from this controller's addressable devices")
    if platform == "gpu" and [device.local_hardware_id for device in rows[node_rank]] != list(range(gpus_per_node)):
        raise RuntimeError("JAX local devices differ from the visible CUDA ordinals")
    mesh = Mesh(rows, AXES)
    _check_batch_layout(mesh)
    return JaxTopology(nodes, node_rank, gpus_per_node, mesh, tuple(rows[node_rank]), True)


def single_process_topology(*, nodes: int = 1, gpus_per_node: int | None = None,
                            devices: list[Any] | None = None) -> JaxTopology:
    """Mesh for one controller that owns every device: CPU tests and single-node smoke runs.

    ``nodes > 1`` simulates several mesh rows inside one process, so replica collectives and
    replica-0 checkpoint ownership can be exercised with
    ``XLA_FLAGS=--xla_force_host_platform_device_count=8``.
    """
    devices = list(jax.devices() if devices is None else devices)
    if gpus_per_node is None:
        gpus_per_node = len(devices) // max(nodes, 1)
    _check_geometry(nodes, 0, gpus_per_node)
    if nodes * gpus_per_node > len(devices):
        raise ValueError(f"{nodes} x {gpus_per_node} mesh needs more than the {len(devices)} visible devices")
    if jax.process_count() != 1:
        raise RuntimeError("single_process_topology requires a single JAX process; use initialize()")
    _check_platform(devices, None)
    rows = np.asarray(devices[:nodes * gpus_per_node], dtype=object).reshape(nodes, gpus_per_node)
    mesh = Mesh(rows, AXES)
    _check_batch_layout(mesh)
    return JaxTopology(nodes, 0, gpus_per_node, mesh, tuple(rows.flat), False)


def shutdown() -> None:
    """Shut down the multi-controller runtime if this process started it."""
    from jax._src import distributed

    if distributed.global_state.client is not None:
        jax.distributed.shutdown()


def _check_geometry(nodes: int, node_rank: int, gpus_per_node: int) -> None:
    if min(nodes, gpus_per_node) < 1 or not 0 <= node_rank < nodes:
        raise ValueError(f"invalid JAX geometry: nodes={nodes} node_rank={node_rank} gpus_per_node={gpus_per_node}")


def _check_platform(devices: list[Any], platform: str | None) -> None:
    platforms = {device.platform for device in devices}
    if len(platforms) != 1 or (platform is not None and platforms != {platform}):
        raise RuntimeError(f"JAX devices use platforms {sorted(platforms)}, expected {platform or 'one platform'}")


def _check_batch_layout(mesh: Mesh) -> None:
    """Device ``k`` in row-major mesh order must own rows ``[k * b, (k + 1) * b)`` of every batch."""
    width = mesh.devices.size * 2
    slices = batch_sharding(mesh).devices_indices_map((1, width))
    for rank, device in enumerate(mesh.devices.flat):
        part = slices[device][1]
        if not isinstance(part, slice) or part.indices(width) != (2 * rank, 2 * rank + 2, 1):
            raise RuntimeError("the mesh does not give each device a contiguous lane slice of the batch")
