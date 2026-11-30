# SPDX-License-Identifier: MIT
# Maintained by AirDream group, Institute for AI Industry Research (AIR), Tsinghua University.
"""Process-group setup, the HSDP device mesh, model wrapping and the NCCL transport check.

The node supervisor starts one worker per GPU with ``RANK``, ``LOCAL_RANK``, ``WORLD_SIZE``,
``MASTER_ADDR`` and ``MASTER_PORT`` (plus ``LOCAL_WORLD_SIZE``). Ranks are contiguous per node:
``rank = node_rank * gpus_per_node + local_rank``. On CUDA each worker selects ``cuda:LOCAL_RANK``
among the UUIDs that Slurm placed in ``CUDA_VISIBLE_DEVICES`` and never opens another GPU.
"""

from __future__ import annotations

import importlib
import os
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from datetime import timedelta
from typing import Any

import torch
import torch.distributed as dist
from torch import nn

__all__ = [
    "CONTROL_TIMEOUT",
    "DEFAULT_TIMEOUT",
    "DistInfo",
    "build_mesh",
    "current",
    "device_pci_bdf",
    "init_distributed",
    "new_gloo_group",
    "shutdown",
    "verify_nccl_transport",
    "wrap_model",
]

DEFAULT_TIMEOUT = timedelta(minutes=15)
"""Collective timeout of the default group (design: explicit, about 15 min)."""

CONTROL_TIMEOUT = timedelta(minutes=20)
"""Timeout of the host-side gloo groups (counts, checkpoints); longer than the default group."""

_CURRENT: DistInfo | None = None


@dataclass(frozen=True)
class DistInfo:
    """Rank geometry and device of this worker after :func:`init_distributed`."""

    rank: int
    world_size: int
    local_rank: int
    gpus_per_node: int
    node_rank: int
    nodes: int
    device: torch.device
    backend: str

    def describe(self) -> dict[str, Any]:
        """Return a JSON-ready summary for telemetry."""
        return {
            "rank": self.rank,
            "world_size": self.world_size,
            "local_rank": self.local_rank,
            "gpus_per_node": self.gpus_per_node,
            "node_rank": self.node_rank,
            "nodes": self.nodes,
            "device": str(self.device),
            "backend": self.backend,
            "torch": str(torch.__version__),
        }


def _geometry(environ: Mapping[str, str], gpus_per_node: int | None, cuda: bool) -> tuple[int, int, int, int]:
    missing = [
        key
        for key in ("RANK", "LOCAL_RANK", "WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT")
        if key not in environ
    ]
    if missing:
        raise RuntimeError(f"distributed launch variables are not set: {', '.join(missing)}")
    rank, local_rank, world = (int(environ[key]) for key in ("RANK", "LOCAL_RANK", "WORLD_SIZE"))
    if gpus_per_node is None:
        if "LOCAL_WORLD_SIZE" in environ:
            gpus_per_node = int(environ["LOCAL_WORLD_SIZE"])
        else:
            gpus_per_node = torch.cuda.device_count() if cuda else world
    if world <= 0 or gpus_per_node <= 0 or world % gpus_per_node or not 0 <= rank < world:
        raise ValueError(f"invalid rank geometry: rank {rank}, world {world}, {gpus_per_node} per node")
    if local_rank != rank % gpus_per_node:
        raise ValueError("ranks must be contiguous within each node: LOCAL_RANK != RANK % gpus_per_node")
    return rank, local_rank, world, gpus_per_node


def _check_cuda_grant(environ: Mapping[str, str], gpus_per_node: int, node_rank: int) -> None:
    visible = [item for item in environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if item]
    if len(visible) != gpus_per_node or len(set(visible)) != gpus_per_node:
        raise RuntimeError("CUDA_VISIBLE_DEVICES does not list exactly this node's GPU grant")
    if torch.cuda.device_count() != gpus_per_node:
        raise RuntimeError("CUDA enumeration differs from the GPU grant in CUDA_VISIBLE_DEVICES")
    if "SLURM_NODEID" in environ and int(environ["SLURM_NODEID"]) != node_rank:
        raise RuntimeError("SLURM_NODEID does not match the contiguous rank layout")


def init_distributed(
    *,
    gpus_per_node: int | None = None,
    device_type: str | None = None,
    timeout: timedelta = DEFAULT_TIMEOUT,
    threads: int | None = 1,
    environ: Mapping[str, str] | None = None,
) -> DistInfo:
    """Initialize the default process group from the launch environment.

    CUDA uses ``init_process_group("nccl", device_id=cuda:LOCAL_RANK)`` (eager communicator
    creation, so NCCL logs its transports at startup); CPU uses gloo. ``threads`` sets the
    intra-op and inter-op CPU thread counts of this worker (one logical CPU per rank in the
    frozen production layout); ``None`` leaves torch's defaults.
    """
    global _CURRENT
    environ = os.environ if environ is None else environ
    if device_type is None:
        device_type = "cuda" if torch.cuda.is_available() else "cpu"
    if device_type not in ("cuda", "cpu"):
        raise ValueError(f"unsupported device type {device_type!r}")
    cuda = device_type == "cuda"
    rank, local_rank, world, width = _geometry(environ, gpus_per_node, cuda)
    node_rank = rank // width
    if threads is not None:
        torch.set_num_threads(threads)
        try:
            torch.set_num_interop_threads(threads)
        except RuntimeError:  # already fixed once inter-op work has started in this process
            pass
    if cuda:
        _check_cuda_grant(environ, width, node_rank)
        device = torch.device("cuda", local_rank)
        torch.cuda.set_device(device)
        backend = "nccl"
        options: dict[str, Any] = {"device_id": device}
    else:
        device = torch.device("cpu")
        backend = "gloo"
        options = {}
    if dist.is_initialized():
        raise RuntimeError("the default process group is already initialized")
    address = environ["MASTER_ADDR"]
    address = f"[{address}]" if ":" in address and not address.startswith("[") else address
    dist.init_process_group(
        backend,
        init_method=f"tcp://{address}:{int(environ['MASTER_PORT'])}",
        rank=rank,
        world_size=world,
        timeout=timeout,
        **options,
    )
    if (dist.get_rank(), dist.get_world_size()) != (rank, world):
        raise RuntimeError("distributed ranks differ from the launch environment")
    _CURRENT = DistInfo(rank, world, local_rank, width, node_rank, world // width, device, backend)
    return _CURRENT


def current() -> DistInfo:
    """Return the :class:`DistInfo` of the last :func:`init_distributed` call."""
    if _CURRENT is None or not dist.is_initialized():
        raise RuntimeError("init_distributed() has not been called in this process")
    return _CURRENT


def shutdown() -> None:
    """Destroy every process group of this worker (call once, at exit)."""
    global _CURRENT
    if dist.is_initialized():
        dist.destroy_process_group()
    _CURRENT = None


def new_gloo_group(timeout: timedelta = CONTROL_TIMEOUT) -> Any:
    """Create a world-sized gloo group for host-side collectives. Collective: all ranks, same order."""
    return dist.new_group(backend="gloo", timeout=timeout)


def build_mesh(info: DistInfo, parallel: str) -> Any:
    """Return the 2-D ``("replicate", "shard")`` mesh for ``hsdp`` (nodes x GPUs per node), else None.

    The shard dimension stays inside a node (NVLink); the replicate dimension crosses nodes.
    """
    if parallel == "ddp":
        return None
    if parallel != "hsdp":
        raise ValueError(f"unknown parallelism {parallel!r}; expected 'ddp' or 'hsdp'")
    from torch.distributed.device_mesh import init_device_mesh

    mesh = init_device_mesh(
        info.device.type, (info.nodes, info.gpus_per_node), mesh_dim_names=("replicate", "shard")
    )
    if tuple(mesh.get_coordinate() or ()) != (info.node_rank, info.local_rank):
        raise RuntimeError("the HSDP shard group crosses a node boundary")
    return mesh


def _units(model: nn.Module, shard_modules: Any) -> list[nn.Module]:
    if shard_modules is None:
        return []
    units = list(shard_modules(model) if callable(shard_modules) else shard_modules)
    if any(unit is model for unit in units):
        raise ValueError("shard_modules must not include the root module; it is always sharded last")
    return units


def wrap_model(
    model: nn.Module,
    ctx: Any,
    shard_modules: Callable[[nn.Module], Iterable[nn.Module]] | Iterable[nn.Module] | None = None,
    *,
    bucket_cap_mb: float | None = None,
    gradient_as_bucket_view: bool = True,
    reshard_after_forward: bool = False,
    param_dtype: torch.dtype | None = None,
    reduce_dtype: torch.dtype | None = torch.float32,
) -> nn.Module:
    """Wrap ``model`` (already on ``ctx.device``) for ``ctx.parallel``.

    ``ddp``: ``DistributedDataParallel`` with ``bucket_cap_mb`` (None: torch's 25 MB) and
    ``gradient_as_bucket_view``. ``hsdp``: FSDP2 ``fully_shard`` on ``ctx.mesh`` for every module
    of ``shard_modules`` and then the root, with ``reshard_after_forward`` (False keeps gathered
    weights from forward to backward, like ZeRO-2) and a ``MixedPrecisionPolicy`` of
    ``param_dtype`` / ``reduce_dtype``.
    """
    if ctx.parallel == "ddp":
        from torch.nn.parallel import DistributedDataParallel

        device_ids = [ctx.device.index] if ctx.device.type == "cuda" else None
        return DistributedDataParallel(
            model,
            device_ids=device_ids,
            bucket_cap_mb=bucket_cap_mb,
            gradient_as_bucket_view=gradient_as_bucket_view,
        )
    if ctx.parallel != "hsdp":
        raise ValueError(f"unknown parallelism {ctx.parallel!r}; expected 'ddp' or 'hsdp'")
    if ctx.mesh is None:
        raise ValueError("HSDP needs the 2-D ('replicate', 'shard') mesh in ctx.mesh")
    from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

    policy = MixedPrecisionPolicy(param_dtype=param_dtype, reduce_dtype=reduce_dtype)
    for unit in _units(model, shard_modules):
        fully_shard(unit, mesh=ctx.mesh, mp_policy=policy, reshard_after_forward=reshard_after_forward)
    return fully_shard(model, mesh=ctx.mesh, mp_policy=policy, reshard_after_forward=reshard_after_forward)


def _nccl_module() -> Any:
    try:
        module = importlib.import_module("airdream_train.core.nccl")
    except ImportError as error:
        raise RuntimeError("airdream_train.core.nccl is not available to parse NCCL logs") from error
    missing = [name for name in ("parse_node_logs", "verify_reports") if not hasattr(module, name)]
    if missing:
        raise RuntimeError(f"airdream_train.core.nccl lacks {', '.join(missing)}")
    return module


def device_pci_bdf(device: torch.device) -> str:
    """PCI address (``dddd:bb:dd.f``) of a CUDA device, as NCCL logs it in ``busId``."""
    properties = torch.cuda.get_device_properties(device)
    return f"{properties.pci_domain_id:04x}:{properties.pci_bus_id:02x}:{properties.pci_device_id:02x}.0"


def _gather(value: Any, group: Any) -> list[Any]:
    gathered: list[Any] = [None] * dist.get_world_size(group)
    dist.all_gather_object(gathered, value, group=group)
    return gathered


def verify_nccl_transport(
    log_path: str | os.PathLike[str],
    *,
    parallel: str | None = None,
    pci_bdf: str | None = None,
    group: Any = None,
) -> dict[str, Any]:
    """Check that cross-node NCCL data uses ``NET/IB/<rail>/GDRDMA``; return the evidence on every rank.

    Collective: call on all ranks after the first update, so that the shard and replica
    communicators have connected their channels; a small all-reduce first exercises the world
    communicator. ``log_path`` is this rank's ``NCCL_DEBUG_FILE`` (``NCCL_DEBUG=INFO``,
    ``NCCL_DEBUG_SUBSYS=INIT,NET``) on the node's local disk. Local rank 0 of each node parses its
    node's logs with :func:`airdream_train.core.nccl.parse_node_logs`; every rank then runs
    ``verify_reports`` (world communicator always, replica lanes for ``parallel == "hsdp"``).
    ``pci_bdf`` overrides this rank's GPU address (default: from the CUDA device properties).
    Raises ``RuntimeError`` when a node's logs could not be parsed and ``ValueError`` when the
    transport rules fail.
    """
    nccl = _nccl_module()
    info = current()
    if pci_bdf is None:
        if info.device.type != "cuda":
            raise ValueError("pci_bdf is required without a CUDA device")
        pci_bdf = device_pci_bdf(info.device)
    warm = torch.ones(1, device=info.device)
    dist.all_reduce(warm)
    if info.device.type == "cuda":
        torch.cuda.synchronize(info.device)
    dist.barrier(group=group)
    entries = _gather(
        {"node": info.node_rank, "local_rank": info.local_rank, "path": str(log_path), "pci_bdf": pci_bdf},
        group,
    )
    report: Any = None
    if info.local_rank == 0:
        node = sorted(
            (entry for entry in entries if entry["node"] == info.node_rank),
            key=lambda entry: entry["local_rank"],
        )
        try:
            report = nccl.parse_node_logs(
                [entry["path"] for entry in node],
                slot=info.node_rank,
                devices={entry["local_rank"]: entry["pci_bdf"] for entry in node},
            )
        except (OSError, ValueError) as error:
            report = {"slot": info.node_rank, "error": f"{type(error).__name__}: {error}"}
    reports = [item for item in _gather(report, group) if item is not None]
    errors = [item for item in reports if "error" in item]
    if errors:
        raise RuntimeError(f"NCCL transport evidence incomplete: {errors}")
    return nccl.verify_reports(reports, require_world=True, require_replicas=parallel == "hsdp")
