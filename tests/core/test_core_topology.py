# SPDX-License-Identifier: MIT
# Maintained by AirDream group, Institute for AI Industry Research (AIR), Tsinghua University.
"""Node topology from synthetic sysfs and the design CPU layout (24/14/24/14 usable cores)."""

from __future__ import annotations

import pytest

from airdream_train.core.topology import NodeTopology, compute_layout, cpu_list, cpus_in_list
from airdream_train.pipeline.producer import DomainPlacement

CORES_PER_SOCKET_NUMA = 24
SMT_OFFSET = 96
GPU_BUSES = ("0000:0e:00.0", "0000:13:00.0", "0000:4b:00.0", "0000:51:00.0",
             "0000:8d:00.0", "0000:92:00.0", "0000:c9:00.0", "0000:cf:00.0")


def synthetic_sysfs(root, *, bond_numa=2):
    """Four NUMA domains of 24 cores with SMT siblings ``n`` and ``n + 96``, 8 GPUs, 8 HCAs and bond1."""
    sys = root / "sys"
    distance = {0: "10 12 32 32", 1: "12 10 32 32", 2: "32 32 10 12", 3: "32 32 12 10"}
    for numa in range(4):
        node = sys / f"devices/system/node/node{numa}"
        node.mkdir(parents=True)
        first = numa * CORES_PER_SOCKET_NUMA
        last = first + CORES_PER_SOCKET_NUMA - 1
        node.joinpath("cpulist").write_text(f"{first}-{last},{first + SMT_OFFSET}-{last + SMT_OFFSET}\n")
        node.joinpath("distance").write_text(distance[numa] + "\n")
    for core in range(4 * CORES_PER_SOCKET_NUMA):
        for cpu in (core, core + SMT_OFFSET):
            topology = sys / f"devices/system/cpu/cpu{cpu}/topology"
            topology.mkdir(parents=True)
            topology.joinpath("thread_siblings_list").write_text(f"{core},{core + SMT_OFFSET}\n")
    for ordinal, bus in enumerate(GPU_BUSES):
        device = sys / "bus/pci/devices" / bus
        device.mkdir(parents=True)
        device.joinpath("numa_node").write_text(f"{ordinal // 2}\n")
    for number in range(8):
        hca = sys / f"class/infiniband/mlx5_{number}/device"
        hca.mkdir(parents=True)
        hca.joinpath("numa_node").write_text(f"{number // 2}\n")
    bond = sys / "class/net/bond1/bonding"
    bond.mkdir(parents=True)
    bond.joinpath("slaves").write_text("ens20f0np0 ens20f1np1\n")
    for name in ("ens20f0np0", "ens20f1np1"):
        device = sys / f"class/net/{name}/device"
        device.mkdir(parents=True)
        device.joinpath("numa_node").write_text(f"{bond_numa}\n")
    return root


def production_grant():
    """Slurm core specialization leaves 24/14/24/14 physical cores (both siblings) on NUMA 0-3."""
    cores = []
    for numa, usable in enumerate((24, 14, 24, 14)):
        first = numa * CORES_PER_SOCKET_NUMA
        cores.extend(range(first, first + usable))
    return sorted(cores + [core + SMT_OFFSET for core in cores])


def test_cpu_lists_round_trip():
    assert cpus_in_list("0-3,8,10-11\n") == {0, 1, 2, 3, 8, 10, 11}
    assert cpu_list({11, 0, 3}) == "0,3,11"


@pytest.mark.parametrize(("backend", "trainer", "decode"), [
    ("torch", 4, {0: 19, 1: 9, 2: 14, 3: 9}),
    ("jax", 2, {0: 21, 1: 11, 2: 16, 3: 11}),
])
def test_production_grant_reproduces_the_design_table(tmp_path, backend, trainer, decode):
    grant = production_grant()
    assert len(grant) == 152
    topology = NodeTopology.from_sysfs(synthetic_sysfs(tmp_path), gpu_bdfs=GPU_BUSES, cpus=grant)
    assert topology.bond_numa == 2 and topology.hcas["mlx5_5"] == 2
    assert [gpu.numa for gpu in topology.gpus] == [0, 0, 1, 1, 2, 2, 3, 3]
    layout = compute_layout(topology, grant, backend=backend)
    table = layout.table()
    for numa in range(4):
        expected = {"trainer": trainer, "coordinator": 1, "decode": decode[numa]}
        if numa == 2:
            expected.update(stager=2, planner=1, prep=2)
        assert table[numa] == expected, numa
    assert sum(sum(roles.values()) for roles in table.values()) == 76
    # Every consumer receives both SMT siblings of its cores.
    rank0 = layout.trainer_cpus(0)
    assert len(rank0) == (4 if backend == "torch" else 2) and rank0[0] + SMT_OFFSET in rank0
    assert all(len(worker) == 2 for domain in layout.domains for worker in domain.workers)
    assert set(layout.stager) | set(layout.planner) | set(layout.prep) <= {cpu for cpu in grant
                                                                           if topology.cpu_numa[cpu] == 2}
    used = [cpu for domain in layout.domains for group in (*domain.trainer, domain.coordinator, *domain.workers)
            for cpu in group] + list(layout.stager + layout.planner + layout.prep)
    assert sorted(used) == grant
    placements = DomainPlacement.from_layout(layout)
    assert [placement.devices for placement in placements] == [(0, 1), (2, 3), (4, 5), (6, 7)]
    assert len(layout.controller_cpus) == 8 * (4 if backend == "torch" else 2)
    assert layout.to_dict()["table"]["2"]["stager"] == 2


def test_partial_grants_borrow_from_the_nearest_domain_and_fail_clearly(tmp_path):
    root = synthetic_sysfs(tmp_path)
    grant = [cpu for core in range(4, 13) for cpu in (core, core + SMT_OFFSET)]  # nine cores on NUMA 0
    topology = NodeTopology.from_sysfs(root, gpu_bdfs=GPU_BUSES[:2], cpus=grant)
    layout = compute_layout(topology, grant, backend="torch", stager_cores=1, prep_cores=1)
    table = layout.table()
    assert table == {0: {"trainer": 4, "coordinator": 1, "decode": 1, "stager": 1, "planner": 1, "prep": 1}}
    with pytest.raises(ValueError, match="too few physical cores"):
        compute_layout(topology, grant[:8], backend="torch")
    remote = [cpu for core in range(48, 60) for cpu in (core, core + SMT_OFFSET)]  # NUMA 2 only
    topology = NodeTopology.from_sysfs(root, gpu_bdfs=GPU_BUSES[:2], cpus=remote)
    layout = compute_layout(topology, remote, backend="jax")
    assert layout.table()[2]["trainer"] == 2 and layout.domains[0].numa == 0
    with pytest.raises(ValueError, match="missing from the sysfs"):
        NodeTopology.from_sysfs(root, gpu_bdfs=GPU_BUSES[:1], cpus=[500])
