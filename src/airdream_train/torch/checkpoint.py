# SPDX-License-Identifier: MIT
# Maintained by AirDream group, Institute for AI Industry Research (AIR), Tsinghua University.
"""Backend-native checkpoint generations: DCP model and optimizer state plus per-rank runtime state.

Layout of one generation directory (the same path on every node's local scratch)::

    <directory>/dcp/.metadata            written by rank 0 only
    <directory>/dcp/__<rank>_0.distcp    this rank's share of model and optimizer state
    <directory>/rank-<rank>.pt           scheduler, RNG streams, update and trainer counters

DCP deduplicates replicated tensors, so each node writes about 1/N of the state. Restoring needs
the union of all nodes' files in one directory (the publisher's per-slot archives, merged).
:func:`save` stages the state into private CPU memory before it returns, so training may
continue while the background thread writes; at most one save should be pending at a time.
"""

from __future__ import annotations

import os
import random
from collections.abc import Mapping
from concurrent.futures import Future
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint.state_dict import (
    get_model_state_dict,
    get_optimizer_state_dict,
    set_model_state_dict,
    set_optimizer_state_dict,
)

from .. import generator_tag

__all__ = ["FORMAT", "STATE_DIRECTORY", "capture_rng", "restore", "restore_rng", "runtime_path", "save"]

FORMAT = 1
STATE_DIRECTORY = "dcp"


def runtime_path(directory: str | os.PathLike[str], rank: int) -> Path:
    """Return the per-rank runtime file of a generation."""
    return Path(directory) / f"rank-{rank:05d}.pt"


def capture_rng(device: torch.device) -> dict[str, Any]:
    """Return this process's torch, CUDA, Python and NumPy RNG states in a weights-only-loadable form."""
    name, keys, position, has_gauss, cached = np.random.get_state()
    return {
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
        "python": random.getstate(),
        "numpy": [name, [int(key) for key in keys], int(position), int(has_gauss), float(cached)],
    }


def restore_rng(state: Mapping[str, Any], device: torch.device) -> None:
    """Restore the RNG states captured by :func:`capture_rng`."""
    torch.set_rng_state(state["torch"])
    if device.type == "cuda":
        if state["cuda"] is None:
            raise ValueError("the checkpoint has no CUDA RNG state for a CUDA device")
        torch.cuda.set_rng_state(state["cuda"], device)
    version, internal, gauss = state["python"]
    random.setstate((version, tuple(internal), gauss))
    name, keys, position, has_gauss, cached = state["numpy"]
    np.random.set_state((name, np.asarray(keys, dtype=np.uint32), position, has_gauss, cached))


def _write_atomic(path: Path, value: Any) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.partial")
    torch.save(value, temporary)
    temporary.replace(path)


def save(
    directory: str | os.PathLike[str],
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    *,
    update: int,
    rank: int,
    world_size: int,
    device: torch.device,
    process_group: Any,
    scheduler: Any = None,
    extra: Mapping[str, Any] | None = None,
) -> Future[Path]:
    """Capture model, optimizer, scheduler and RNG state, then write them asynchronously.

    Collective over ``process_group`` (a gloo group, separate from the training groups). The
    state is copied to CPU before this function returns; the returned future resolves to the
    generation directory once this rank's DCP files (and rank 0's ``.metadata``) are written.
    An optimizer without state yet (no committed step) is saved as absent, never initialized.
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    state: dict[str, Any] = {"model": get_model_state_dict(model)}
    has_optimizer_state = bool(optimizer.state)
    if has_optimizer_state:
        state["optimizer"] = get_optimizer_state_dict(model, optimizer)
    _write_atomic(
        runtime_path(directory, rank),
        {
            "format": FORMAT,
            "generator": generator_tag(),
            "update": int(update),
            "rank": int(rank),
            "world_size": int(world_size),
            "optimizer_state": has_optimizer_state,
            "scheduler": None if scheduler is None else scheduler.state_dict(),
            "rng": capture_rng(device),
            "extra": dict(extra or {}),
        },
    )
    written = dcp.async_save(state, checkpoint_id=directory / STATE_DIRECTORY, process_group=process_group)
    result: Future[Path] = Future()

    def finish(future: Future[Any]) -> None:
        error = future.exception()
        if error is None:
            result.set_result(directory)
        else:
            result.set_exception(error)

    written.add_done_callback(finish)
    return result


def restore(
    directory: str | os.PathLike[str],
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    *,
    rank: int,
    world_size: int,
    device: torch.device,
    process_group: Any,
    scheduler: Any = None,
) -> dict[str, Any]:
    """Load a generation written by :func:`save` into the wrapped model and its optimizer.

    Collective over ``process_group``. Restores scheduler and RNG state and returns this rank's
    runtime record (``update``, ``extra``, ...). The world size must match the saved one.
    """
    directory = Path(directory)
    runtime = torch.load(runtime_path(directory, rank), map_location="cpu", weights_only=True)
    if runtime.get("format") != FORMAT or runtime.get("rank") != rank:
        raise ValueError(f"{runtime_path(directory, rank)} is not a format-{FORMAT} record of rank {rank}")
    if runtime["world_size"] != world_size:
        raise ValueError(f"generation was written by {runtime['world_size']} ranks, not {world_size}")
    if (runtime["scheduler"] is None) != (scheduler is None):
        raise ValueError("scheduler presence differs between the generation and this trainer")
    optimizer.zero_grad(set_to_none=True)
    state: dict[str, Any] = {"model": get_model_state_dict(model)}
    if runtime["optimizer_state"]:
        state["optimizer"] = get_optimizer_state_dict(model, optimizer)  # initializes empty state, lr = 0
    else:
        optimizer.state.clear()
    dcp.load(state, checkpoint_id=directory / STATE_DIRECTORY, process_group=process_group)
    set_model_state_dict(model, state["model"])
    if runtime["optimizer_state"]:
        set_optimizer_state_dict(model, optimizer, state["optimizer"])
    if scheduler is not None:
        scheduler.load_state_dict(runtime["scheduler"])
    restore_rng(runtime["rng"], device)
    return runtime
