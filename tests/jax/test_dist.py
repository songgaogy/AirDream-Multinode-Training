# SPDX-License-Identifier: MIT
# Maintained by AirDream group, Institute for AI Industry Research (AIR), Tsinghua University.
"""Mesh construction and the lane-to-batch mapping."""

from __future__ import annotations

import pytest

jax = pytest.importorskip("jax")

from airdream_train.jax.dist import AXES, batch_sharding, single_process_topology

pytestmark = pytest.mark.skipif(jax.device_count() < 8, reason="needs eight host-platform devices")


@pytest.mark.parametrize(("nodes", "gpus"), [(1, 8), (2, 4)])
def test_single_process_mesh_maps_lanes_to_contiguous_rows(nodes: int, gpus: int) -> None:
    topology = single_process_topology(nodes=nodes)
    assert topology.mesh.axis_names == AXES
    assert topology.mesh.devices.shape == (nodes, gpus)
    assert topology.local_devices == tuple(topology.mesh.devices.flat)
    rows = batch_sharding(topology.mesh).devices_indices_map((2, 3 * nodes * gpus, 5))
    for lane, device in enumerate(topology.local_devices):
        assert rows[device][1] == slice(3 * lane, 3 * lane + 3)
    fields = topology.context_fields()
    assert (fields["rank"], fields["local_rank"], fields["world_size"]) == (0, 0, nodes * gpus)
    assert topology.describe()["mesh_shape"] == [nodes, gpus]


def test_invalid_geometry_is_rejected() -> None:
    with pytest.raises(ValueError):
        single_process_topology(nodes=3, gpus_per_node=4)
    with pytest.raises(ValueError):
        single_process_topology(nodes=0)
