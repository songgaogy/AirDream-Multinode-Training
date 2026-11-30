# SPDX-License-Identifier: MIT
# Maintained by AirDream group, Institute for AI Industry Research (AIR), Tsinghua University.
"""PyTorch trainer: context, the user's training bundle and the sync-free update loop.

``step(u)`` takes the host-reduced valid-target count of ``u`` (posted ``count_lead`` updates
earlier), runs ``accumulation`` microbatches with gradient synchronization only on the last one,
scales each local masked loss sum by ``world_size / global_valid_count`` and steps the optimizer.
When the global count is zero every rank skips the whole update. It then acquires the loans that
keep the count reduction ``count_lead`` updates ahead and starts the copy of ``u + 1``. Nothing in
``step()`` reads a device value on the host, waits for a transfer or runs a stop collective.
"""

from __future__ import annotations

import gc
import hashlib
import random
from collections import deque
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import Future
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass, fields
from datetime import timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
import torch.distributed as dist

from ..context import TrainContext as _CommonContext
from . import checkpoint
from .dist import CONTROL_TIMEOUT, DEFAULT_TIMEOUT, build_mesh, init_distributed, new_gloo_group, wrap_model
from .feed import ReadyUpdate, TorchDeviceFeed, TorchUpdateCounts

if TYPE_CHECKING:
    from typing_extensions import Self

    from ..pipeline.schema import SampleSchema

__all__ = [
    "FROZEN_GEOMETRY",
    "TorchOptions",
    "TorchTrainer",
    "TorchTraining",
    "TrainContext",
    "init_context",
    "seed_everything",
]

FROZEN_GEOMETRY: Mapping[str, Any] = {
    "parallel": "hsdp",
    "microbatch": 32,
    "accumulation": 2,
    "seed": 20261129,
}
"""Batch geometry of the frozen production configuration (vision reference, 3 x 8 A800)."""


@dataclass
class TrainContext(_CommonContext):
    """Built by the library and passed to the user's ``build_training(ctx)``.

    The common fields come from :class:`airdream_train.context.TrainContext`.
    """

    device: torch.device
    mesh: Any = None  # 2-D ("replicate", "shard") DeviceMesh for hsdp, else None


@dataclass
class TorchTraining:
    """Returned by the user's ``build_training(ctx)``.

    ``loss_sum(model, batch)`` receives the wrapped model and one microbatch of device tensors
    (``(microbatch, *field.shape)`` per field) and returns the masked SUM over its valid targets;
    the trainer normalizes by the global count. ``shard_modules(model)`` lists the HSDP units
    (the root is always sharded last); ``scheduler(optimizer)`` is stepped once per committed update.
    """

    model: torch.nn.Module
    optimizer: Callable[[Iterable[torch.nn.Parameter]], torch.optim.Optimizer]
    loss_sum: Callable[[torch.nn.Module, dict[str, torch.Tensor]], torch.Tensor]
    shard_modules: Callable[[torch.nn.Module], Iterable[torch.nn.Module]] | None = None
    scheduler: Callable[[torch.optim.Optimizer], Any] | None = None


@dataclass(frozen=True)
class TorchOptions:
    """Backend settings; the defaults are the frozen production configuration.

    precision: "auto" (bf16 autocast and FSDP2 bf16 parameters with fp32 reduction on CUDA,
        fp32 on CPU), "bf16" or "fp32".
    reshard_after_forward: HSDP keeps gathered weights from forward to backward when False.
    bucket_cap_mb, gradient_as_bucket_view: DDP bucketing (None: torch's 25 MB).
    count_lead: count reductions run this many updates ahead (k >= 1); the trainer holds up to
        ``count_lead + 1`` ring loans, so the ring depth must exceed it.
    blocking_release: the copy reaper waits on a blocking CUDA event instead of spinning.
    input_fields: ring fields copied to the device (None: all).
    input_timeout_s: timeout of one ring acquisition (None: wait indefinitely).
    """

    precision: str = "auto"
    reshard_after_forward: bool = False
    bucket_cap_mb: float | None = None
    gradient_as_bucket_view: bool = True
    count_lead: int = 2
    blocking_release: bool = True
    input_fields: tuple[str, ...] | None = None
    input_timeout_s: float | None = None

    def __post_init__(self) -> None:
        if self.precision not in ("auto", "bf16", "fp32"):
            raise ValueError("precision must be 'auto', 'bf16' or 'fp32'")
        if self.count_lead < 1:
            raise ValueError("count_lead must be at least 1")
        if self.input_fields is not None:
            object.__setattr__(self, "input_fields", tuple(self.input_fields))

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> TorchOptions:
        """Build options from a TOML table, rejecting unknown keys."""
        data = dict(data or {})
        unknown = set(data) - {item.name for item in fields(cls)}
        if unknown:
            raise ValueError(f"unknown torch options: {', '.join(sorted(unknown))}")
        return cls(**data)

    def bf16(self, device: torch.device) -> bool:
        """Whether this configuration trains in bf16 on ``device``."""
        return self.precision == "bf16" or (self.precision == "auto" and device.type == "cuda")


def seed_everything(seed: int, device: torch.device) -> None:
    """Seed Python, NumPy, torch and (on CUDA) the device generator."""
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed(seed)


def _rank_seed(seed: int, rank: int) -> int:
    return int(np.random.SeedSequence([seed, rank]).generate_state(1, np.uint64)[0] >> np.uint64(1))


def init_context(
    *,
    schema: SampleSchema,
    work_dir: str | Path,
    parallel: str = FROZEN_GEOMETRY["parallel"],
    microbatch: int = FROZEN_GEOMETRY["microbatch"],
    accumulation: int = FROZEN_GEOMETRY["accumulation"],
    seed: int = FROZEN_GEOMETRY["seed"],
    options: Mapping[str, Any] | None = None,
    gpus_per_node: int | None = None,
    device_type: str | None = None,
    timeout: timedelta = DEFAULT_TIMEOUT,
    environ: Mapping[str, str] | None = None,
) -> TrainContext:
    """Initialize distributed state, build the mesh and seed every rank identically for model init."""
    if microbatch < 1 or accumulation < 1:
        raise ValueError("microbatch and accumulation must be positive")
    info = init_distributed(
        gpus_per_node=gpus_per_node, device_type=device_type, timeout=timeout, environ=environ
    )
    mesh = build_mesh(info, parallel)
    seed_everything(seed, info.device)
    return TrainContext(
        backend="torch",
        rank=info.rank,
        world_size=info.world_size,
        local_rank=info.local_rank,
        node_rank=info.node_rank,
        nodes=info.nodes,
        gpus_per_node=info.gpus_per_node,
        parallel=parallel,
        schema=schema,
        microbatch=microbatch,
        accumulation=accumulation,
        seed=seed,
        options=dict(options or {}),
        work_dir=Path(work_dir),
        device=info.device,
        mesh=mesh,
    )


@dataclass
class _Interval:
    first_update: int | None = None
    last_update: int | None = None
    updates: int = 0
    committed: int = 0
    skipped: int = 0
    valid_targets: int = 0
    global_valid_targets: int = 0
    input_wait_s: float = 0.0
    input_wait_max_s: float = 0.0
    lr: float | None = None
    optimizer_steps: int = 0

    def merge(self, other: _Interval) -> None:
        if other.updates:
            self.first_update = other.first_update if self.first_update is None else self.first_update
            self.last_update = other.last_update
        for name in (
            "updates",
            "committed",
            "skipped",
            "valid_targets",
            "global_valid_targets",
            "input_wait_s",
        ):
            setattr(self, name, getattr(self, name) + getattr(other, name))
        self.input_wait_max_s = max(self.input_wait_max_s, other.input_wait_max_s)
        self.lr, self.optimizer_steps = other.lr, other.optimizer_steps


def _local(tensor: torch.Tensor, full: bool) -> torch.Tensor:
    from torch.distributed.tensor import DTensor

    if isinstance(tensor, DTensor):
        return tensor.full_tensor() if full else tensor.to_local()
    return tensor


def _hash_tensor(digest: Any, label: str, tensor: torch.Tensor) -> None:
    tensor = tensor.detach()
    digest.update(f"{label}|{tensor.dtype}|{tuple(tensor.shape)}|".encode())
    digest.update(tensor.contiguous().reshape(-1).view(torch.uint8).cpu().numpy().tobytes())


class TorchTrainer:
    """One rank of DDP or FSDP2 HSDP training fed by one device ring consumer.

    ``Trainer(ctx, training, consumers)`` wraps the model, builds the optimizer and scheduler,
    creates the dedicated gloo groups (counts, then checkpoints; collective, same order on every
    rank), sets per-rank RNG streams derived from ``ctx.seed`` and freezes the GC. The consumer is
    owned by the caller and is not closed here.
    """

    def __init__(
        self,
        ctx: TrainContext,
        training: TorchTraining,
        consumers: Sequence[Any] | Any,
        *,
        options: TorchOptions | None = None,
        stop_vote: Callable[[int], bool] | None = None,
    ) -> None:
        if ctx.backend != "torch":
            raise ValueError(f"TorchTrainer needs a torch context, got {ctx.backend!r}")
        consumers = tuple(consumers) if isinstance(consumers, Sequence) else (consumers,)
        if len(consumers) != 1:
            raise ValueError("a PyTorch worker drives exactly one device, so it takes exactly one consumer")
        self.ctx = ctx
        self.options = options or TorchOptions()
        self._consumer = consumers[0]
        self._loss_sum = training.loss_sum
        self._stop_vote = stop_vote
        self._bf16 = self.options.bf16(ctx.device)
        model = training.model.to(ctx.device)
        self.model = wrap_model(
            model,
            ctx,
            training.shard_modules,
            bucket_cap_mb=self.options.bucket_cap_mb,
            gradient_as_bucket_view=self.options.gradient_as_bucket_view,
            reshard_after_forward=self.options.reshard_after_forward,
            param_dtype=torch.bfloat16 if self._bf16 else None,
            reduce_dtype=torch.float32,
        )
        if ctx.parallel == "hsdp":
            self._synchronize_replicas()
        self.optimizer = training.optimizer(self.model.parameters())
        self.scheduler = None if training.scheduler is None else training.scheduler(self.optimizer)
        self._counts = TorchUpdateCounts(timeout=CONTROL_TIMEOUT)  # group creation order: counts, checkpoints
        self._checkpoint_group = new_gloo_group(CONTROL_TIMEOUT)
        self._feed = TorchDeviceFeed(
            ctx.device,
            self._consumer.regions,
            fields=self.options.input_fields,
            blocking_release=self.options.blocking_release,
        )
        self._held: deque[Any] = deque()  # acquired loans whose counts are posted, not yet copied
        self._ready: deque[ReadyUpdate] = deque()  # loans whose copy has been submitted
        self._acquired_through: int | None = None
        self._next: int | None = None
        self._last: int | None = None
        self._committed = 0
        self._stop_update: int | None = None
        self._save: Future[Path] | None = None
        self._interval = _Interval()
        self._loss = self._zero()
        self._closed_intervals: deque[tuple[_Interval, torch.Tensor, Any]] = deque()
        self._closed = False
        seed_everything(_rank_seed(ctx.seed, ctx.rank), ctx.device)
        gc.collect()
        gc.freeze()

    # ------------------------------------------------------------------ setup helpers

    def _zero(self) -> torch.Tensor:
        return torch.zeros((), dtype=torch.float32, device=self.ctx.device)

    @torch.no_grad()
    def _synchronize_replicas(self) -> None:
        """Copy replica 0's shards to every replica, as DDP does at construction."""
        mesh = self.ctx.mesh
        if mesh["replicate"].size() > 1:
            group = mesh.get_group("replicate")
            for parameter in self.model.parameters():
                dist.broadcast(_local(parameter, False), group=group, group_src=0)
        for buffer in self.model.buffers():
            dist.broadcast(buffer, src=0)

    # ------------------------------------------------------------------ properties

    @property
    def committed_updates(self) -> int:
        """Optimizer steps taken (skipped updates excluded), including restored ones."""
        return self._committed

    @property
    def last_update(self) -> int | None:
        """The last stepped (or restored) update."""
        return self._last

    @property
    def stop_update(self) -> int | None:
        """First update whose all-reduced stop vote was set on any rank (lagged by ``count_lead``)."""
        return self._stop_update

    # ------------------------------------------------------------------ input

    def _check_open(self) -> None:
        if self._closed:
            raise RuntimeError("the trainer is closed")

    def _acquire_through(self, last: int) -> None:
        assert self._acquired_through is not None
        while self._acquired_through < last:
            expected = self._acquired_through + 1
            loan = self._consumer.acquire(timeout=self.options.input_timeout_s)
            if int(loan.update) != expected:
                loan.release()
                raise RuntimeError(f"the ring delivered update {loan.update}, expected {expected}")
            counts = tuple(loan.anchor_counts)
            if len(counts) != self.ctx.accumulation or any(
                array.shape[:2] != (self.ctx.accumulation, self.ctx.microbatch)
                for array in loan.arrays.values()
            ):
                loan.release()
                raise ValueError(
                    f"loan {expected} does not have ({self.ctx.accumulation}, {self.ctx.microbatch}) rows"
                )
            stop = bool(self._stop_vote(expected)) if self._stop_vote is not None else False
            self._counts.submit(expected, loan.valid_targets, stop=stop)
            self._held.append(loan)
            self._acquired_through = expected

    def _copy(self, update: int) -> None:
        loan = self._held.popleft()
        if int(loan.update) != update:
            raise RuntimeError(f"held loan {loan.update} is not the next update {update}")
        self._ready.append(self._feed.submit(loan))

    def _prime(self, update: int) -> None:
        self._counts.reset(update)
        self._acquired_through = update - 1
        self._acquire_through(update + self.options.count_lead)
        self._copy(update)

    # ------------------------------------------------------------------ update

    def _sync(self, final: bool) -> AbstractContextManager[Any]:
        if self.ctx.parallel == "ddp":
            return nullcontext() if final else self.model.no_sync()
        self.model.set_requires_gradient_sync(final)
        self.model.set_is_last_backward(final)
        return nullcontext()

    def _autocast(self) -> AbstractContextManager[Any]:
        if not self._bf16:
            return nullcontext()
        return torch.autocast(device_type=self.ctx.device.type, dtype=torch.bfloat16)

    def _compute(self, ready: ReadyUpdate, global_valid: int) -> None:
        scale = self.ctx.world_size / global_valid
        self.optimizer.zero_grad(set_to_none=True)
        final = len(ready.microbatches) - 1
        total: torch.Tensor | None = None
        for index, batch in enumerate(ready.microbatches):
            ready.wait_microbatch(index)
            with self._sync(index == final):
                with self._autocast():
                    value = self._loss_sum(self.model, batch)
                (value * scale).backward()
            value = value.detach().float()
            total = value if total is None else total + value
        self.optimizer.step()
        if self.scheduler is not None:
            self.scheduler.step()
        assert total is not None
        self._loss.add_(total)
        self._committed += 1

    def step(self, update: int) -> None:
        """Run update ``update`` (consecutive from the first call or the restored update + 1)."""
        self._check_open()
        if self._next is not None and update != self._next:
            raise ValueError(f"expected update {self._next}, got {update}")
        if not self._ready:
            self._prime(update)
        ready = self._ready.popleft()
        if ready.update != update:
            raise RuntimeError(f"the next copied loan is update {ready.update}, not {update}")
        counts = self._counts.take(update)
        if counts.stop and self._stop_update is None:
            self._stop_update = update
        interval = self._interval
        interval.first_update = update if interval.first_update is None else interval.first_update
        interval.last_update = update
        interval.updates += 1
        interval.valid_targets += counts.local_valid
        interval.global_valid_targets += counts.global_valid
        interval.input_wait_s += ready.input_wait_s
        interval.input_wait_max_s = max(interval.input_wait_max_s, ready.input_wait_s)
        if counts.global_valid:
            self._compute(ready, counts.global_valid)
            interval.committed += 1
        else:  # every rank sees the same reduced count, so all skip together
            interval.skipped += 1
        del ready
        self._last = update
        self._next = update + 1
        self._acquire_through(update + 1 + self.options.count_lead)
        self._copy(update + 1)

    # ------------------------------------------------------------------ checkpoints

    def boundary(self) -> None:
        """Wait for all queued device work (tests and checkpoint boundaries only)."""
        if self.ctx.device.type == "cuda":
            torch.cuda.synchronize(self.ctx.device)

    def _wait_save(self) -> None:
        if self._save is not None:
            pending, self._save = self._save, None
            pending.result()

    def save(self, directory: str | Path, update: int) -> Future[Path]:
        """Start an asynchronous generation of the state after ``update`` (collective).

        Waits for the previous save, synchronizes the device and copies the state to CPU before
        returning. The future resolves to ``directory`` once this rank's files are written.
        """
        self._check_open()
        if self._last is None or update != self._last:
            raise ValueError(f"save() captures the state after the last update {self._last}, not {update}")
        self._wait_save()
        self.boundary()
        self._save = checkpoint.save(
            directory,
            self.model,
            self.optimizer,
            update=update,
            rank=self.ctx.rank,
            world_size=self.ctx.world_size,
            device=self.ctx.device,
            process_group=self._checkpoint_group,
            scheduler=self.scheduler,
            extra={"optimizer_step": self._committed},
        )
        return self._save

    def restore(self, directory: str | Path) -> dict[str, Any]:
        """Load a generation written by :meth:`save` before the first step.

        Returns ``{"update", "optimizer_step"}``; the next step is ``update + 1``.
        """
        self._check_open()
        if self._ready or self._held or self._last is not None:
            raise RuntimeError("restore() must run before the first step")
        runtime = checkpoint.restore(
            directory,
            self.model,
            self.optimizer,
            rank=self.ctx.rank,
            world_size=self.ctx.world_size,
            device=self.ctx.device,
            process_group=self._checkpoint_group,
            scheduler=self.scheduler,
        )
        self._committed = int(runtime["extra"]["optimizer_step"])
        self._last = int(runtime["update"])
        self._next = self._last + 1
        return {"update": self._last, "optimizer_step": self._committed}

    # ------------------------------------------------------------------ metrics and tests

    def _report(self, interval: _Interval, loss_sum: float) -> dict[str, Any]:
        return {
            "update": interval.last_update,
            "first_update": interval.first_update,
            "updates": interval.updates,
            "committed": interval.committed,
            "skipped": interval.skipped,
            "optimizer_step": interval.optimizer_steps,
            "valid_targets": interval.valid_targets,
            "global_valid_targets": interval.global_valid_targets,
            "loss_sum": loss_sum,
            "loss": loss_sum / interval.valid_targets if interval.valid_targets else None,
            "input_wait_s": interval.input_wait_s,
            "input_wait_max_s": interval.input_wait_max_s,
            "lr": interval.lr,
            "stop_update": self._stop_update,
        }

    def metrics(self, *, flush: bool = False) -> dict[str, Any]:
        """Close the current interval and return the previous one as host values.

        Keys: ``update`` (last update of the interval), ``first_update``, ``updates``, ``committed``,
        ``skipped``, ``optimizer_step`` (total), ``valid_targets`` and ``loss_sum`` (this rank),
        ``global_valid_targets``, ``loss``, ``input_wait_s``, ``input_wait_max_s``, ``lr``, ``stop_update``.

        The device loss of the closed interval is copied to pinned memory asynchronously and read
        on the next call, so this never waits for running work. The first call returns ``{}``.
        ``flush=True`` (end of run, tests) waits and returns every unreported interval merged.
        ``loss`` is this rank's masked mean; the run-wide mean is the sum of ``loss_sum`` over
        ranks divided by the sum of ``valid_targets``.
        """
        interval, loss = self._interval, self._loss
        interval.lr = float(self.optimizer.param_groups[0]["lr"])
        interval.optimizer_steps = self._committed
        self._interval, self._loss = _Interval(), self._zero()
        event = None
        if loss.device.type == "cuda":
            host = torch.empty((), dtype=torch.float32, pin_memory=True)
            host.copy_(loss, non_blocking=True)
            event = torch.cuda.Event()
            event.record(torch.cuda.current_stream(loss.device))
            loss = host
        self._closed_intervals.append((interval, loss, event))
        if not flush and len(self._closed_intervals) < 2:
            return {}
        merged, total = _Interval(), 0.0
        while self._closed_intervals:
            interval, loss, event = self._closed_intervals.popleft()
            if event is not None:
                event.synchronize()
            merged.merge(interval)
            total += float(loss)
            if not flush:
                break
        return self._report(merged, total)

    def fingerprint(self, *, full: bool = False) -> str:
        """SHA-256 of parameters, optimizer state and the step count (tests; synchronizes the device).

        ``full=False`` hashes this rank's shards; ``full=True`` gathers HSDP tensors first and is
        collective (every rank must call it).
        """
        digest = hashlib.sha256(f"committed={self._committed}".encode())
        for name, parameter in self.model.named_parameters():
            _hash_tensor(digest, f"parameter/{name}", _local(parameter, full))
            for key, value in sorted(self.optimizer.state.get(parameter, {}).items()):
                if torch.is_tensor(value):
                    _hash_tensor(digest, f"optimizer/{name}/{key}", _local(value, full))
                else:
                    digest.update(f"optimizer/{name}/{key}={value!r}".encode())
        return digest.hexdigest()

    # ------------------------------------------------------------------ shutdown

    def close(self) -> None:
        """Finish the pending save, release held loans after their copies and destroy the groups."""
        if self._closed:
            return
        self._closed = True
        try:
            self._wait_save()
        finally:
            while self._held:
                self._held.popleft().release()
            self._ready.clear()
            try:
                self._feed.close()
            finally:
                self._counts.close()
                dist.destroy_process_group(self._checkpoint_group)
                gc.unfreeze()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()
