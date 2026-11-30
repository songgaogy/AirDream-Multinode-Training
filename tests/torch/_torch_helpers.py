# SPDX-License-Identifier: MIT
# Maintained by AirDream group, Institute for AI Industry Research (AIR), Tsinghua University.
"""Shared models, data, scenarios and the multi-process runner for the PyTorch backend tests (CPU, gloo)."""

from __future__ import annotations

import contextlib
import json
import socket
import tempfile
from collections.abc import Callable, Iterator
from datetime import timedelta
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from airdream_train.pipeline.testing import ArrayConsumer
from airdream_train.torch import dist as backend_dist
from airdream_train.torch.trainer import TorchOptions, TorchTrainer, TorchTraining, TrainContext, init_context

__all__ = [
    "FEATURES",
    "ORACLE_ATOL",
    "ORACLE_RTOL",
    "OUTPUTS",
    "Probe",
    "RecordingConsumer",
    "free_port",
    "full_parameters",
    "loss_sum",
    "make_data",
    "oracle_parameters",
    "probe_training",
    "run_nccl_check",
    "run_ranks",
    "scenario_loans",
    "scenario_normalization",
    "scenario_replica_sync",
    "scenario_resume",
    "scenario_skip",
    "scenario_stop",
    "world",
]

FEATURES, HIDDEN, OUTPUTS = 4, 8, 3
LEARNING_RATE = 0.125
# fp32 trainer against a float64 full-batch oracle: the trainer sums microbatches, ranks and the
# all-reduce in a different order than one full-batch sum, so agreement is to fp32 rounding only.
ORACLE_ATOL, ORACLE_RTOL = 2e-7, 1e-6
TEST_TIMEOUT = timedelta(seconds=120)


def free_port() -> int:
    """Return a free localhost TCP port."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


class _Schema:
    """Stand-in for pipeline.schema.SampleSchema; the trainer never reads it."""

    fields = ()


@contextlib.contextmanager
def world(
    rank: int = 0,
    world_size: int = 1,
    *,
    port: int | None = None,
    gpus_per_node: int | None = None,
    parallel: str = "ddp",
    work_dir: Path | None = None,
) -> Iterator[TrainContext]:
    """Initialize a gloo world through the library's own ``init_context`` and tear it down."""
    gpus_per_node = world_size if gpus_per_node is None else gpus_per_node
    environ = {
        "RANK": str(rank),
        "LOCAL_RANK": str(rank % gpus_per_node),
        "WORLD_SIZE": str(world_size),
        "LOCAL_WORLD_SIZE": str(gpus_per_node),
        "MASTER_ADDR": "127.0.0.1",
        "MASTER_PORT": str(port or free_port()),
    }
    ctx = init_context(
        schema=_Schema(),
        work_dir=work_dir or Path(tempfile.gettempdir()),
        parallel=parallel,
        microbatch=3,
        accumulation=2,
        seed=11,
        device_type="cpu",
        timeout=TEST_TIMEOUT,
        environ=environ,
    )
    try:
        yield ctx
    finally:
        backend_dist.shutdown()


class Probe(nn.Module):
    """Two layers with an uneven FSDP2 shard (3 x 8 over 2 ranks) and optional dropout."""

    def __init__(self, dropout: float = 0.0) -> None:
        super().__init__()
        self.first = nn.Linear(FEATURES, HIDDEN)
        self.drop = nn.Dropout(dropout)
        self.second = nn.Linear(HIDDEN, OUTPUTS)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.second(self.drop(torch.tanh(self.first(features))))


def loss_sum(model: nn.Module, batch: dict[str, torch.Tensor]) -> torch.Tensor:
    """Masked squared-error SUM; masked targets hold NaN and must not leak."""
    residual = torch.where(batch["mask"], model(batch["x"]) - batch["y"], 0.0)
    return residual.square().sum()


def probe_training(
    seed: int, *, optimizer: str = "sgd", dropout: float = 0.0, scheduler: bool = False
) -> TorchTraining:
    """Build the probe bundle with a seeded init."""
    torch.manual_seed(seed)
    model = Probe(dropout)
    if optimizer == "sgd":

        def make(parameters: Any) -> torch.optim.Optimizer:
            return torch.optim.SGD(parameters, lr=LEARNING_RATE, momentum=0.9)
    else:

        def make(parameters: Any) -> torch.optim.Optimizer:
            return torch.optim.AdamW(parameters, lr=1e-2, weight_decay=0.1, foreach=False)

    schedule = None
    if scheduler:

        def schedule(opt: torch.optim.Optimizer) -> Any:
            return torch.optim.lr_scheduler.LambdaLR(opt, lambda step: 1.0 / (1.0 + step))

    return TorchTraining(
        model, make, loss_sum, shard_modules=lambda root: (root.first, root.second), scheduler=schedule
    )


def make_data(
    rank: int,
    accumulation: int,
    microbatch: int,
    *,
    empty_updates: tuple[int, ...] = (),
    empty_ranks: tuple[int, ...] = (),
    seed: int = 7,
) -> Callable[[int], tuple[dict, int, tuple]]:
    """Deterministic per-(rank, update) arrays for ``ArrayConsumer``; masked targets are NaN."""

    def make(update: int) -> tuple[dict[str, np.ndarray], int, tuple[int, ...]]:
        rng = np.random.default_rng([seed, rank, update])
        x = rng.standard_normal((accumulation, microbatch, FEATURES), dtype=np.float32)
        y = rng.standard_normal((accumulation, microbatch, OUTPUTS), dtype=np.float32)
        mask = rng.random((accumulation, microbatch, OUTPUTS)) < 0.6
        if update in empty_updates or rank in empty_ranks:
            mask[:] = False
        y[~mask] = np.nan
        return {"x": x, "y": y, "mask": mask}, int(mask.sum()), (microbatch,) * accumulation

    return make


class RecordingConsumer(ArrayConsumer):
    """ArrayConsumer that records acquisition and release order."""

    def __init__(self, make: Callable[[int], Any], *, start: int = 0) -> None:
        super().__init__(make, start=start)
        self.events: list[tuple[str, int]] = []

    def acquire(self, timeout: float | None = None) -> Any:
        loan = super().acquire(timeout)
        self.events.append(("acquire", loan.update))
        release = loan.release

        def recorded() -> None:
            self.events.append(("release", loan.update))
            release()

        loan.release = recorded
        return loan


def full_parameters(trainer: TorchTrainer) -> dict[str, torch.Tensor]:
    """Full (gathered) parameters by unwrapped name; collective under HSDP."""
    from torch.distributed.tensor import DTensor

    result = {}
    for name, parameter in trainer.model.named_parameters():
        value = parameter.full_tensor() if isinstance(parameter, DTensor) else parameter
        result[name.removeprefix("module.")] = value.detach().clone()
    return result


def oracle_parameters(
    initial: dict[str, torch.Tensor], world_size: int, make: Callable[[int, int], Any], update: int
) -> dict[str, torch.Tensor]:
    """float64 SGD step on the full-batch masked mean over every rank and microbatch."""
    model = Probe().double()
    model.load_state_dict({name: value.double() for name, value in initial.items()})
    total, count = torch.zeros((), dtype=torch.float64), 0
    for rank in range(world_size):
        arrays, valid, _ = make(rank, update)
        mask = torch.from_numpy(arrays["mask"])
        predictions = model(torch.from_numpy(arrays["x"]).double())
        total = (
            total
            + torch.where(mask, predictions - torch.from_numpy(arrays["y"]).double(), 0.0).square().sum()
        )
        count += valid
    (total / count).backward()
    return {name: (value - LEARNING_RATE * value.grad).detach() for name, value in model.named_parameters()}


def _trainer(
    ctx: TrainContext,
    training: TorchTraining,
    make: Callable[[int], Any],
    *,
    start: int = 0,
    options: TorchOptions | None = None,
    **kwargs: Any,
) -> tuple[TorchTrainer, RecordingConsumer]:
    consumer = RecordingConsumer(make, start=start)
    return TorchTrainer(ctx, training, [consumer], options=options, **kwargs), consumer


def scenario_normalization(ctx: TrainContext) -> dict[str, Any]:
    """One update; rank 0 has no valid target when the world has several ranks."""
    empty = (0,) if ctx.world_size > 1 else ()

    def make_rank(rank: int, update: int) -> Any:
        return make_data(rank, ctx.accumulation, ctx.microbatch, empty_ranks=empty)(update)

    training = probe_training(3)
    initial = {name: value.detach().clone() for name, value in training.model.state_dict().items()}
    trainer, _ = _trainer(ctx, training, lambda update: make_rank(ctx.rank, update))
    try:
        trainer.step(0)
        actual = full_parameters(trainer)
        expected = oracle_parameters(initial, ctx.world_size, make_rank, 0)
        errors = {name: float((actual[name].double() - expected[name]).abs().max()) for name in expected}
        close = all(
            torch.allclose(actual[name].double(), expected[name], atol=ORACLE_ATOL, rtol=ORACLE_RTOL)
            for name in expected
        )
        metrics = trainer.metrics(flush=True)
        return {
            "close": close,
            "max_error": max(errors.values()),
            "fingerprint_local": trainer.fingerprint(),
            "fingerprint_full": trainer.fingerprint(full=True),
            "global_valid": metrics["global_valid_targets"],
            "local_valid": metrics["valid_targets"],
            "expected_global": sum(make_rank(rank, 0)[1] for rank in range(ctx.world_size)),
        }
    finally:
        trainer.close()


def scenario_skip(ctx: TrainContext) -> dict[str, Any]:
    """Update 1 is empty on every rank: state, step count and RNG must not change."""
    make = make_data(ctx.rank, ctx.accumulation, ctx.microbatch, empty_updates=(1,))
    trainer, consumer = _trainer(ctx, probe_training(5, optimizer="adamw", dropout=0.25), make)
    try:
        trainer.step(0)
        before = (trainer.fingerprint(), trainer.fingerprint(full=True), torch.get_rng_state().clone())
        trainer.step(1)
        after = (trainer.fingerprint(), trainer.fingerprint(full=True), torch.get_rng_state().clone())
        trainer.step(2)
        changed = trainer.fingerprint(full=True) != after[1]
        metrics = trainer.metrics(flush=True)
        return {
            "unchanged": before[:2] == after[:2],
            "rng_unchanged": bool(torch.equal(before[2], after[2])),
            "committed": trainer.committed_updates,
            "skipped": metrics["skipped"],
            "changed_after": changed,
            "released": sorted(u for kind, u in consumer.events if kind == "release"),
        }
    finally:
        trainer.close()


def scenario_resume(ctx: TrainContext, directory: Path, *, empty_first: bool = False) -> dict[str, Any]:
    """Save after update 2 (async), continue to 4; a fresh, differently seeded trainer restores, continues."""
    directory = Path(directory)
    empty = (0,) if empty_first else ()
    save_at, last = (0, 2) if empty_first else (2, 4)
    make = make_data(ctx.rank, ctx.accumulation, ctx.microbatch, empty_updates=empty)
    trainer, _ = _trainer(ctx, probe_training(5, optimizer="adamw", dropout=0.25, scheduler=True), make)
    try:
        for update in range(save_at + 1):
            trainer.step(update)
        saved, saved_step = trainer.fingerprint(full=True), trainer.committed_updates
        future = trainer.save(directory, save_at)
        for update in range(save_at + 1, last + 1):
            trainer.step(update)
        assert future.result() == directory
        uninterrupted = (trainer.fingerprint(), trainer.fingerprint(full=True))
        lr = trainer.optimizer.param_groups[0]["lr"]
    finally:
        trainer.close()
    restored, _ = _trainer(
        ctx, probe_training(99, optimizer="adamw", dropout=0.25, scheduler=True), make, start=save_at + 1
    )
    try:
        fresh = restored.fingerprint(full=True)
        record = restored.restore(directory)
        update = record["update"]
        at_save = restored.fingerprint(full=True)
        for step in range(update + 1, last + 1):
            restored.step(step)
        resumed = (restored.fingerprint(), restored.fingerprint(full=True))
        return {
            "update": update,
            "fresh_differs": fresh != saved,
            "restored_equals_saved": at_save == saved,
            "resumed_equals": resumed == uninterrupted,
            "lr_equal": restored.optimizer.param_groups[0]["lr"] == lr,
            "committed": restored.committed_updates,
            "optimizer_step": record["optimizer_step"],
            "saved_step": saved_step,
        }
    finally:
        restored.close()


def scenario_stop(ctx: TrainContext) -> dict[str, Any]:
    """The last rank votes stop with update 3's counts; every rank must see stop_update == 3 at step 3."""
    make = make_data(ctx.rank, ctx.accumulation, ctx.microbatch)
    vote = (lambda update: update == 3) if ctx.rank == ctx.world_size - 1 else None
    trainer, _ = _trainer(ctx, probe_training(5), make, stop_vote=vote)
    try:
        seen = []
        for update in range(5):
            trainer.step(update)
            seen.append(trainer.stop_update)
        return {"seen": seen}
    finally:
        trainer.close()


def scenario_loans(ctx: TrainContext, count_lead: int = 2) -> dict[str, Any]:
    """Record acquisition and release order over four updates."""
    make = make_data(ctx.rank, ctx.accumulation, ctx.microbatch)
    trainer, consumer = _trainer(ctx, probe_training(5), make, options=TorchOptions(count_lead=count_lead))
    try:
        for update in range(4):
            trainer.step(update)
        events = list(consumer.events)
    finally:
        trainer.close()
    return {"events": events, "after_close": list(consumer.events)}


def scenario_replica_sync(ctx: TrainContext) -> dict[str, Any]:
    """Perturb the init on every node but the first; HSDP setup must restore replica agreement."""
    training = probe_training(3)
    if ctx.node_rank:
        with torch.no_grad():
            training.model.first.weight.add_(1.0)
    trainer, _ = _trainer(ctx, training, make_data(ctx.rank, ctx.accumulation, ctx.microbatch))
    try:
        return {
            "fingerprint_full": trainer.fingerprint(full=True),
            "fingerprint_local": trainer.fingerprint(),
        }
    finally:
        trainer.close()


def _worker(rank: int, world_size: int, port: int, gpus_per_node: int, parallel: str, out: str) -> None:
    out_dir = Path(out)
    with world(rank, world_size, port=port, gpus_per_node=gpus_per_node, parallel=parallel) as ctx:
        results = {
            "normalization": scenario_normalization(ctx),
            "skip": scenario_skip(ctx),
            "resume": scenario_resume(ctx, out_dir / "generation-2"),
            "resume_empty_first": scenario_resume(ctx, out_dir / "generation-0", empty_first=True),
            "stop": scenario_stop(ctx),
            "loans": scenario_loans(ctx),
        }
        if parallel == "hsdp":
            results["replica_sync"] = scenario_replica_sync(ctx)
        results["node_rank"] = ctx.node_rank
    (out_dir / f"rank-{rank}.json").write_text(json.dumps(results))


def run_ranks(world_size: int, gpus_per_node: int, parallel: str, out_dir: Path) -> list[dict[str, Any]]:
    """Spawn ``world_size`` gloo ranks running every scenario; return their results by rank."""
    import torch.multiprocessing as mp

    out_dir.mkdir(parents=True, exist_ok=True)
    mp.start_processes(
        _worker,
        args=(world_size, free_port(), gpus_per_node, parallel, str(out_dir)),
        nprocs=world_size,
        start_method="spawn",
    )
    return [json.loads((out_dir / f"rank-{rank}.json").read_text()) for rank in range(world_size)]


def _nccl_worker(rank: int, world_size: int, port: int, log_dir: str, out: str) -> None:
    from airdream_train.torch.dist import verify_nccl_transport

    with world(rank, world_size, port=port, gpus_per_node=1):
        try:
            result: dict[str, Any] = {
                "evidence": verify_nccl_transport(
                    Path(log_dir) / f"nccl-rank-{rank}.log", parallel="ddp", pci_bdf="0000:18:00.0"
                )
            }
        except (RuntimeError, ValueError) as error:
            result = {"error": f"{type(error).__name__}: {error}"}
    (Path(out) / f"rank-{rank}.json").write_text(json.dumps(result, default=str))


def run_nccl_check(log_dir: Path, out_dir: Path, world_size: int = 2) -> list[dict[str, Any]]:
    """Run verify_nccl_transport on gloo ranks posing as one GPU (busId 18000) on each of two nodes."""
    import torch.multiprocessing as mp

    out_dir.mkdir(parents=True, exist_ok=True)
    mp.start_processes(
        _nccl_worker,
        args=(world_size, free_port(), str(log_dir), str(out_dir)),
        nprocs=world_size,
        start_method="spawn",
    )
    return [json.loads((out_dir / f"rank-{rank}.json").read_text()) for rank in range(world_size)]
