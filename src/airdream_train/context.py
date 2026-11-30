# SPDX-License-Identifier: MIT
# Maintained by AirDream group, Institute for AI Industry Research (AIR), Tsinghua University.
"""Backend-neutral training context passed to the user's ``build_training(ctx)``.

The launch worker builds one context per training process. PyTorch subclasses it in
:mod:`airdream_train.torch.trainer` (adding ``device`` and ``mesh``); the JAX worker uses
:class:`JaxTrainContext` (adding ``mesh`` and ``local_devices``). This module imports neither
torch nor JAX.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

__all__ = ["JaxTrainContext", "TrainContext"]


@dataclass
class TrainContext:
    """Fields common to both backends.

    ``rank`` / ``world_size`` / ``local_rank`` follow the backend's process model: PyTorch runs one
    process per GPU (``world_size`` = N x G processes); JAX runs one controller per node
    (``rank`` = node rank, ``local_rank`` = 0, ``world_size`` = N x G devices). ``options`` is the
    ``[model]`` table of ``run.toml``; ``work_dir`` is the node-local working directory.
    """

    backend: str
    rank: int
    world_size: int
    local_rank: int
    node_rank: int
    nodes: int
    gpus_per_node: int
    parallel: str
    schema: Any
    microbatch: int
    accumulation: int
    seed: int
    options: dict[str, Any]
    work_dir: Path


@dataclass
class JaxTrainContext(TrainContext):
    """The JAX context: the ``("replica", "fsdp")`` mesh and this controller's devices in lane order."""

    mesh: Any = None
    local_devices: tuple[Any, ...] = field(default_factory=tuple)
