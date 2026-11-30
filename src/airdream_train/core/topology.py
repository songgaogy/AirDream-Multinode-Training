# SPDX-License-Identifier: MIT
# Maintained by AirDream group, Institute for AI Industry Research (AIR), Tsinghua University.
"""Node topology from sysfs and the design CPU layout computed from the actual Slurm CPU grant.

Production nodes leave 24/14/24/14 usable physical cores on NUMA 0-3; each
domain hosts two GPUs and ``bond1`` sits on NUMA 2. The layout per domain is::

    PyTorch trainers      2 cores per local GPU (JAX: 1 core per GPU for its controller)
    stager + publisher    2 cores   } on the bond1 domain only
    node planner          1 core    }
    pack preparation      2 cores   }
    producer coordinator  1 core
    decode workers        the remainder, one worker per physical core

Every consumer receives all granted SMT siblings of its cores. Domains short of
cores borrow from the nearest domains by sysfs distance. :func:`compute_layout`
is pure, so it is tested on synthetic sysfs trees.
"""

from __future__ import annotations

import os
import re
import subprocess
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

__all__ = [
    "CpuLayout",
    "DomainCpus",
    "Gpu",
    "NodeTopology",
    "compute_layout",
    "cpu_list",
    "cpus_in_list",
    "node_layout",
    "visible_gpu_bdfs",
]

_GPU_UUID = re.compile(r"GPU-[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}", re.IGNORECASE)
_BDF = re.compile(r"[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]")


def cpus_in_list(value: str) -> set[int]:
    """Parse a Linux CPU list such as ``0-3,8,10-11``."""
    result: set[int] = set()
    for interval in value.strip().split(","):
        if not interval:
            continue
        ends = [int(number) for number in interval.split("-")]
        result.update(range(ends[0], ends[-1] + 1))
    return result


def cpu_list(values: Iterable[int]) -> str:
    """Format CPUs as a comma-separated list for ``taskset`` and logs."""
    return ",".join(map(str, sorted(values)))


def _normalize_bdf(value: str) -> str:
    domain, bus, rest = value.strip().lower().split(":")
    device, function = rest.split(".")
    return f"{int(domain, 16):04x}:{int(bus, 16):02x}:{int(device, 16):02x}.{int(function, 16)}"


def visible_gpu_bdfs(visible: str | None = None) -> tuple[str, ...]:
    """Map ``CUDA_VISIBLE_DEVICES`` (in CUDA ordinal order) to PCI addresses with ``nvidia-smi``.

    Only the granted GPUs are queried; no CUDA context is created.
    """
    value = os.environ.get("CUDA_VISIBLE_DEVICES", "") if visible is None else visible
    entries = [entry.strip() for entry in value.split(",") if entry.strip()]
    if not entries or len(set(entries)) != len(entries):
        raise ValueError("CUDA_VISIBLE_DEVICES does not list distinct granted GPUs")
    output = subprocess.check_output(
        ["nvidia-smi", "-i", ",".join(entries), "--query-gpu=uuid,index,pci.bus_id", "--format=csv,noheader"],
        text=True, timeout=30,
    )
    by_key: dict[str, str] = {}
    for row in output.splitlines():
        uuid, index, bus = (part.strip() for part in row.split(","))
        bdf = _normalize_bdf(bus)
        by_key[uuid.lower()] = bdf
        by_key[index] = bdf
    result = []
    for entry in entries:
        key = entry.lower() if _GPU_UUID.fullmatch(entry) else entry
        if key not in by_key:
            raise ValueError(f"nvidia-smi did not report granted GPU {entry}")
        result.append(by_key[key])
    if len(set(result)) != len(result):
        raise ValueError("granted GPUs did not map to distinct PCI devices")
    return tuple(result)


@dataclass(frozen=True)
class Gpu:
    """A granted GPU by CUDA ordinal, with its PCI address and NUMA node."""

    ordinal: int
    pci_bdf: str
    numa: int


@dataclass(frozen=True)
class NodeTopology:
    """CPU, NUMA, GPU, HCA and bond1 locality of one node."""

    cpu_numa: Mapping[int, int]
    cpu_core: Mapping[int, int]
    distances: Mapping[int, tuple[int, ...]]
    gpus: tuple[Gpu, ...]
    hcas: Mapping[str, int] = field(default_factory=dict)
    bond_numa: int | None = None

    @classmethod
    def from_sysfs(
        cls, root: str | Path = "/", *, gpu_bdfs: Sequence[str] = (), bond: str = "bond1",
        cpus: Iterable[int] | None = None,
    ) -> NodeTopology:
        """Read topology below ``root`` (``/`` or a synthetic tree) for the given CPUs and GPUs."""
        base = Path(root)
        nodes = base / "sys/devices/system/node"
        cpu_numa: dict[int, int] = {}
        distances: dict[int, tuple[int, ...]] = {}
        for node in sorted(nodes.glob("node[0-9]*")):
            numa = int(node.name[4:])
            for cpu in cpus_in_list((node / "cpulist").read_text()):
                cpu_numa[cpu] = numa
            distance = node / "distance"
            if distance.is_file():
                distances[numa] = tuple(int(value) for value in distance.read_text().split())
        if not cpu_numa:
            raise ValueError("sysfs lists no NUMA CPUs")
        wanted = sorted(cpu_numa if cpus is None else cpus)
        cpu_core: dict[int, int] = {}
        for cpu in wanted:
            if cpu not in cpu_numa:
                raise ValueError(f"CPU {cpu} is missing from the sysfs NUMA topology")
            siblings = base / f"sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list"
            cpu_core[cpu] = min(cpus_in_list(siblings.read_text())) if siblings.is_file() else cpu
        gpus = []
        for ordinal, bdf in enumerate(gpu_bdfs):
            address = _normalize_bdf(bdf)
            if _BDF.fullmatch(address) is None:
                raise ValueError(f"invalid GPU PCI address: {bdf}")
            numa = int((base / "sys/bus/pci/devices" / address / "numa_node").read_text())
            if numa < 0:
                raise ValueError(f"missing NUMA topology for granted GPU {address}")
            gpus.append(Gpu(ordinal, address, numa))
        hcas = {}
        infiniband = base / "sys/class/infiniband"
        if infiniband.is_dir():
            for device in sorted(infiniband.iterdir()):
                numa_file = device / "device/numa_node"
                if numa_file.is_file():
                    hcas[device.name] = int(numa_file.read_text())
        bond_numa = None
        slaves = base / f"sys/class/net/{bond}/bonding/slaves"
        if slaves.is_file():
            domains = {int((base / f"sys/class/net/{name}/device/numa_node").read_text())
                       for name in slaves.read_text().split()}
            if len(domains) != 1 or min(domains) < 0:
                raise ValueError(f"unable to identify the {bond} NUMA domain")
            bond_numa = domains.pop()
        return cls({cpu: cpu_numa[cpu] for cpu in wanted}, cpu_core, distances, tuple(gpus), hcas, bond_numa)

    def distance(self, source: int, target: int) -> int:
        """sysfs distance between two NUMA nodes (10 locally, 20 if unknown)."""
        row = self.distances.get(source)
        if row is None or target >= len(row):
            return 10 if source == target else 20
        return row[target]


@dataclass(frozen=True)
class DomainCpus:
    """CPU assignment of one NUMA domain that hosts local GPUs."""

    numa: int
    devices: tuple[int, ...]
    trainer: tuple[tuple[int, ...], ...]
    coordinator: tuple[int, ...]
    workers: tuple[tuple[int, ...], ...]


@dataclass(frozen=True)
class CpuLayout:
    """The node CPU layout; each tuple holds logical CPUs (all granted SMT siblings)."""

    backend: str
    bond_numa: int
    domains: tuple[DomainCpus, ...]
    stager: tuple[int, ...]
    planner: tuple[int, ...]
    prep: tuple[int, ...]
    cpu_numa: Mapping[int, int]
    cpu_core: Mapping[int, int]

    def trainer_cpus(self, ordinal: int) -> tuple[int, ...]:
        """Trainer CPUs of one local GPU (PyTorch rank, or that GPU's share of the JAX controller)."""
        for domain in self.domains:
            if ordinal in domain.devices:
                return domain.trainer[domain.devices.index(ordinal)]
        raise KeyError(f"GPU ordinal {ordinal} is not in the layout")

    @property
    def controller_cpus(self) -> tuple[int, ...]:
        """All trainer CPUs, for a single JAX controller process."""
        return tuple(sorted(cpu for domain in self.domains for cpus in domain.trainer for cpu in cpus))

    def _cores(self, cpus: Iterable[int]) -> set[int]:
        return {self.cpu_core[cpu] for cpu in cpus}

    def table(self) -> dict[int, dict[str, int]]:
        """Physical cores per role and NUMA domain, as in the design table."""
        result: dict[int, dict[str, int]] = defaultdict(lambda: defaultdict(int))
        core_numa = {self.cpu_core[cpu]: numa for cpu, numa in self.cpu_numa.items()}

        def count(role: str, cpus: Iterable[int]) -> None:
            for core in self._cores(cpus):
                result[core_numa[core]][role] += 1

        for domain in self.domains:
            count("trainer", (cpu for cpus in domain.trainer for cpu in cpus))
            count("coordinator", domain.coordinator)
            count("decode", (cpu for cpus in domain.workers for cpu in cpus))
        count("stager", self.stager)
        count("planner", self.planner)
        count("prep", self.prep)
        return {numa: dict(roles) for numa, roles in sorted(result.items())}

    def to_dict(self) -> dict:
        """JSON-compatible description for the node receipt."""
        return {
            "backend": self.backend, "bond_numa": self.bond_numa,
            "domains": [{"numa": d.numa, "devices": list(d.devices), "trainer": [list(c) for c in d.trainer],
                         "coordinator": list(d.coordinator), "workers": [list(c) for c in d.workers]}
                        for d in self.domains],
            "stager": list(self.stager), "planner": list(self.planner), "prep": list(self.prep),
            "table": {str(k): v for k, v in self.table().items()},
        }


def compute_layout(
    topology: NodeTopology,
    grant: Iterable[int],
    *,
    backend: str = "torch",
    trainer_cores_per_gpu: int | None = None,
    stager_cores: int = 2,
    planner_cores: int = 1,
    prep_cores: int = 2,
    coordinator_cores: int = 1,
) -> CpuLayout:
    """Assign the granted CPUs to the design roles (pure; no system calls).

    ``trainer_cores_per_gpu`` defaults to 2 for PyTorch and 1 for JAX. Every
    domain with GPUs needs at least one decode worker.
    """
    if backend not in {"torch", "jax"}:
        raise ValueError("backend must be torch or jax")
    per_gpu = trainer_cores_per_gpu if trainer_cores_per_gpu is not None else (2 if backend == "torch" else 1)
    for name, value, minimum in (("trainer_cores_per_gpu", per_gpu, 1), ("stager_cores", stager_cores, 1),
                                 ("planner_cores", planner_cores, 1), ("prep_cores", prep_cores, 1),
                                 ("coordinator_cores", coordinator_cores, 1)):
        if type(value) is not int or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}")
    if not topology.gpus:
        raise ValueError("the layout requires at least one granted GPU")
    cpus = sorted(set(grant))
    missing = [cpu for cpu in cpus if cpu not in topology.cpu_numa or cpu not in topology.cpu_core]
    if not cpus or missing:
        raise ValueError(f"the CPU grant contains CPUs missing from the topology: {missing}")

    siblings: dict[int, list[int]] = defaultdict(list)
    for cpu in cpus:
        siblings[topology.cpu_core[cpu]].append(cpu)
    free: dict[int, list[int]] = defaultdict(list)  # numa -> physical cores in order
    core_numa = {}
    for core, members in sorted(siblings.items()):
        numa = topology.cpu_numa[members[0]]
        if any(topology.cpu_numa[cpu] != numa for cpu in members):
            raise ValueError(f"SMT siblings of core {core} span NUMA domains")
        free[numa].append(core)
        core_numa[core] = numa
    domains_in_use = sorted({gpu.numa for gpu in topology.gpus})
    bond = topology.bond_numa if topology.bond_numa is not None else domains_in_use[0]
    numas = sorted(set(free) | set(domains_in_use) | {bond})

    def nearest(numa: int) -> list[int]:
        return sorted(numas, key=lambda other: (topology.distance(numa, other), other != numa, other))

    def take(numa: int, count: int, role: str) -> tuple[int, ...]:
        chosen: list[int] = []
        for other in nearest(numa):
            while free[other] and len(chosen) < count:
                chosen.append(free[other].pop(0))
            if len(chosen) == count:
                break
        if len(chosen) < count:
            raise ValueError(f"the CPU grant has too few physical cores for the {role} "
                             f"({count} needed near NUMA {numa})")
        return tuple(cpu for core in chosen for cpu in siblings[core])

    # Trainers first take their own domain's cores, then borrow if needed.
    trainer: dict[int, tuple[int, ...]] = {}
    pending = []
    for gpu in topology.gpus:
        own = min(per_gpu, len(free[gpu.numa]))
        trainer[gpu.ordinal] = tuple(cpu for _ in range(own) for cpu in siblings[free[gpu.numa].pop(0)])
        if own < per_gpu:
            pending.append((gpu, per_gpu - own))
    for gpu, shortfall in pending:
        trainer[gpu.ordinal] += take(gpu.numa, shortfall, f"trainer of GPU {gpu.ordinal}")
    stager = take(bond, stager_cores, "stager")
    planner = take(bond, planner_cores, "planner")
    prep = take(bond, prep_cores, "pack preparation")
    coordinators = {numa: take(numa, coordinator_cores, f"coordinator of NUMA {numa}") for numa in domains_in_use}
    workers: dict[int, list[tuple[int, ...]]] = {numa: [] for numa in domains_in_use}
    for numa in domains_in_use:
        while free[numa]:
            workers[numa].append(tuple(siblings[free[numa].pop(0)]))
    # Cores of domains without GPUs serve the nearest GPU domain.
    for numa in numas:
        if numa in workers:
            continue
        target = min(domains_in_use, key=lambda other: (topology.distance(numa, other), other))
        while free[numa]:
            workers[target].append(tuple(siblings[free[numa].pop(0)]))
    for numa in domains_in_use:
        if not workers[numa]:
            raise ValueError(f"NUMA domain {numa} has no CPU left for decode workers")
    result = []
    for numa in domains_in_use:
        devices = tuple(gpu.ordinal for gpu in topology.gpus if gpu.numa == numa)
        result.append(DomainCpus(numa, devices, tuple(trainer[ordinal] for ordinal in devices),
                                 coordinators[numa], tuple(workers[numa])))
    return CpuLayout(backend, bond, tuple(result), stager, planner, prep,
                     {cpu: topology.cpu_numa[cpu] for cpu in cpus}, {cpu: topology.cpu_core[cpu] for cpu in cpus})


def node_layout(backend: str, *, root: str | Path = "/", gpu_bdfs: Sequence[str] | None = None,
                **settings: int) -> tuple[NodeTopology, CpuLayout]:
    """Read this process's CPU grant, the granted GPUs and sysfs, and compute the layout."""
    grant = sorted(os.sched_getaffinity(0))
    bdfs = visible_gpu_bdfs() if gpu_bdfs is None else tuple(gpu_bdfs)
    topology = NodeTopology.from_sysfs(root, gpu_bdfs=bdfs, cpus=grant)
    return topology, compute_layout(topology, grant, backend=backend, **settings)
