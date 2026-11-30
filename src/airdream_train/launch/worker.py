# SPDX-License-Identifier: MIT
# Maintained by AirDream group, Institute for AI Industry Research (AIR), Tsinghua University.
"""Training worker (``python -m airdream_train.launch.worker WORKER.json``), started by the node supervisor.

PyTorch runs one worker per GPU (one ring consumer each); JAX runs one controller per node that
consumes every local ring. The worker builds the backend context, calls the user's
``build_training(ctx)``, restores the staged generation, then trains updates
``first_update .. last_update``. Before every update (and, for PyTorch, before posting the
look-ahead counts of an update) it claims the update from the node's shared stop state, so the
supervisor-agreed stop update is honoured without a stop collective. Every
``checkpoint_every`` updates and at the end it saves a generation into
``<work>/generations/<update>`` and reports it to the supervisor, which publishes it; at most one
generation is pending. Errors are reported on the control channel and end the process non-zero.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import os
import shlex
import signal
import sys
import threading
import time
import traceback
from collections.abc import Callable
from pathlib import Path
from typing import Any

from ..context import JaxTrainContext
from ..core.stop import StopState
from ..pipeline.ring import DeviceEndpoint
from .control import ControlChannel, read_json

__all__ = ["NoUpdates", "main"]

METRICS_EVERY = 20
NO_UPDATES_STATUS = 3


class NoUpdates(RuntimeError):
    """The agreed stop arrived before this attempt's first update."""


def _entry(reference: str) -> Callable[[Any], Any]:
    module, _, function = reference.partition(":")
    return getattr(importlib.import_module(module), function)


class _TracingConsumer:
    """Record the sample IDs and an input digest of every acquired loan (``[train] trace``)."""

    def __init__(self, consumer: Any, path: Path, device: int) -> None:
        self._consumer = consumer
        self._device = device
        self._stream = path.open("a")

    @property
    def regions(self) -> tuple[tuple[int, int], ...]:
        return self._consumer.regions

    def acquire(self, timeout: float | None = None) -> Any:
        loan = self._consumer.acquire(timeout)
        ids = hashlib.sha256(json.dumps(loan.sample_ids, separators=(",", ":")).encode()).hexdigest()
        digest = hashlib.sha256()
        for name in sorted(loan.arrays):
            array = loan.arrays[name]
            digest.update(f"{name}|{array.dtype}|{array.shape}|".encode())
            digest.update(memoryview(array).cast("B"))
        self._stream.write(json.dumps({
            "update": int(loan.update), "device": self._device, "sample_ids_sha256": ids,
            "inputs_sha256": digest.hexdigest(), "valid_targets": int(loan.valid_targets),
            "anchor_counts": list(loan.anchor_counts)}) + "\n")
        self._stream.flush()
        return loan

    def close(self) -> None:
        self._stream.close()
        self._consumer.close()


class _Checkpoints:
    """At most one pending generation: save, report ``saved``, wait for ``committed``."""

    def __init__(self, channel: ControlChannel, generations: Path, save: Callable[[Path, int], Any]) -> None:
        self.channel = channel
        self.generations = generations
        self._save = save
        self.pending: int | None = None
        self.last_saved: int | None = None
        self.committed: set[int] = set()
        self.error: BaseException | None = None
        self._lock = threading.Lock()

    def check(self) -> None:
        if self.error is not None:
            raise RuntimeError("a background checkpoint write failed") from self.error

    def wait_committed(self, update: int) -> None:
        while update not in self.committed:
            self.check()
            message = self.channel.receive(timeout=None)
            if message.get("event") == "committed":
                self.committed.add(int(message["update"]))

    def save(self, update: int) -> None:
        if self.pending is not None:
            self.wait_committed(self.pending)
            self.pending = None
        self.check()
        directory = self.generations / str(update)
        directory.mkdir(parents=True, exist_ok=True)
        self.channel.send("save", update=update)
        future = self._save(directory, update)
        self.pending = update
        self.last_saved = update

        def done(result: Any) -> None:
            error = result.exception()
            if error is not None:
                self.error = error
                try:
                    self.channel.send("error", error=f"checkpoint {update}: {error!r}")
                except OSError:
                    pass
                return
            self.channel.send("saved", update=update)

        future.add_done_callback(done)


def _train_loop(job: dict, channel: ControlChannel, stop: StopState, step: Callable[[int], None],
                save: Callable[[Path, int], Any], after_first: Callable[[int], dict],
                metrics: Callable[[], dict], reporter: bool) -> int:
    first, limit, every = job["first_update"], job["last_update"], job["checkpoint_every"]
    checkpoints = _Checkpoints(channel, Path(job["generations_dir"]), save)
    last = None
    for update in range(first, limit + 1):
        checkpoints.check()
        if not stop.claim(update):
            break
        step(update)
        last = update
        if update == first:
            channel.send("first_update", update=update, epoch=time.time(), **after_first(update))
        if update % every == 0:
            checkpoints.save(update)
        if reporter and (update - first + 1) % METRICS_EVERY == 0:
            channel.send("metrics", metrics=metrics())
    if last is None:
        raise NoUpdates("the agreed stop arrived before the first update of this attempt")
    if checkpoints.last_saved != last:
        checkpoints.save(last)
    checkpoints.wait_committed(last)
    return last


def _schema(job: dict) -> Any:
    return DeviceEndpoint.from_dict(job["endpoints"][0]).format.schema


def _consumers(job: dict) -> list[Any]:
    pack_ids = tuple(job["pack_ids"])
    result = []
    for device, data in zip(job["devices"], job["endpoints"], strict=True):
        consumer = DeviceEndpoint.from_dict(data).attach(pack_ids)
        if job["trace"]:
            path = Path(job["output_dir"]) / f"inputs-rank-{job['rank']}.jsonl"
            consumer = _TracingConsumer(consumer, path, device)
        result.append(consumer)
    return result


def run_torch(job: dict, channel: ControlChannel) -> dict:
    """One PyTorch rank: DDP or FSDP2 HSDP over this worker's GPU (gloo on CPU for local runs)."""
    from ..torch import dist as backend_dist
    from ..torch.trainer import TorchOptions, TorchTrainer, init_context

    stop = StopState(job["stop_path"])
    ctx = init_context(
        schema=_schema(job), work_dir=job["work_dir"], parallel=job["parallel"], microbatch=job["microbatch"],
        accumulation=job["accumulation"], seed=job["seed"], options=job["options"],
        gpus_per_node=job["gpus_per_node"], device_type="cpu" if job["local"] else "cuda")
    consumers = _consumers(job)
    trainer = None
    try:
        training = _entry(job["entry_point"])(ctx)
        trainer = TorchTrainer(ctx, training, consumers, options=TorchOptions.from_dict(job["backend_options"]),
                               stop_vote=lambda update: not stop.claim(update))
        if job["restored"]:
            restored = trainer.restore(job["restored"])
            if restored["update"] != job["first_update"] - 1:
                raise ValueError(f"restored update {restored['update']} does not precede {job['first_update']}")
        channel.send("ready", rank=ctx.rank)

        def after_first(update: int) -> dict:
            if job["local"] or job["nodes"] == 1:
                return {}
            verdict = backend_dist.verify_nccl_transport(job["nccl_log"], parallel=job["parallel"])
            return {"nccl": {key: value for key, value in verdict.items() if key != "communicators"}}

        last = _train_loop(job, channel, stop, trainer.step, trainer.save, after_first,
                           lambda: trainer.metrics(), reporter=ctx.local_rank == 0)
        result = {"last_update": last, "stop_update": stop.stop_update, "metrics": trainer.metrics(flush=True)}
        if job["trace"]:
            result["fingerprint"] = trainer.fingerprint()
        return result
    finally:
        try:
            if trainer is not None:
                trainer.close()
        finally:
            for consumer in consumers:
                consumer.close()
            stop.close()
            backend_dist.shutdown()


def _verify_jax_nccl(job: dict) -> dict:
    """Exchange each controller's parsed NCCL log over the JAX coordinator and verify the transports."""
    from jax._src import distributed

    from ..core.nccl import parse_node_logs, verify_reports

    client = distributed.global_state.client
    if client is None:
        raise RuntimeError("the JAX coordinator is unavailable for the NCCL transport check")
    slot = job["node_rank"]
    try:
        report: dict = parse_node_logs([job["nccl_log"]], slot=slot, devices=dict(enumerate(job["pci_bdfs"])))
    except (OSError, ValueError) as error:
        report = {"slot": slot, "error": f"{type(error).__name__}: {error}"}
    prefix = "airdream-train/nccl"
    client.key_value_set_bytes(f"{prefix}/{slot}", json.dumps(report).encode())
    reports = [json.loads(client.blocking_key_value_get_bytes(f"{prefix}/{peer}", 120_000))
               for peer in range(job["nodes"])]
    errors = [row for row in reports if "error" in row]
    if errors:
        raise RuntimeError(f"NCCL transport evidence incomplete: {errors}")
    verdict = verify_reports(reports, require_world=True, require_replicas=job["parallel"] == "hsdp")
    client.wait_at_barrier(f"{prefix}/verified", 120_000)
    return verdict


def run_jax(job: dict, channel: ControlChannel) -> dict:
    """One JAX controller over every local device (host-platform devices for local runs)."""
    from ..jax.compile import configure_compilation

    options = dict(job["backend_options"])
    gpus = job["gpus_per_node"]
    if job["local"]:
        flags = [flag for flag in shlex.split(os.environ.get("XLA_FLAGS", ""))
                 if not flag.startswith("--xla_force_host_platform_device_count")]
        os.environ["XLA_FLAGS"] = shlex.join([*flags, f"--xla_force_host_platform_device_count={gpus}"])
    seed_cache = Path.cwd() / "jax-cache"
    configure_compilation(
        Path(job["cache_dir"]) / "jax", nodes=job["nodes"], deterministic_ops=bool(options.get("deterministic_ops")),
        platform="cpu" if job["local"] else "cuda", import_from=seed_cache if seed_cache.is_dir() else None)
    from ..jax import dist as jax_dist
    from ..jax.trainer import JaxTrainer

    if job["local"]:
        topology = jax_dist.single_process_topology(nodes=1, gpus_per_node=gpus)
    else:
        topology = jax_dist.initialize(job["coordinator"], nodes=job["nodes"], node_rank=job["node_rank"],
                                       gpus_per_node=gpus, platform="gpu")
    stop = StopState(job["stop_path"])
    ctx = JaxTrainContext(
        backend="jax", parallel=job["parallel"], schema=_schema(job), microbatch=job["microbatch"],
        accumulation=job["accumulation"], seed=job["seed"], options=dict(job["options"]),
        work_dir=Path(job["work_dir"]), **topology.context_fields())
    consumers = _consumers(job)
    trainer = None
    try:
        training = _entry(job["entry_point"])(ctx)
        trainer = JaxTrainer(
            ctx, training, consumers, domains=job["domains"], domain_cpus=job["domain_cpus"],
            metrics_interval=int(options.get("metrics_interval", 10)), input_timeout_s=options.get("input_timeout_s"),
            mirror_cache=Path(job["cache_dir"]) / "jax" if job["nodes"] > 1 else None)
        if job["restored"]:
            restored = trainer.restore(job["restored"])
            if restored.get("update") != job["first_update"] - 1:
                raise ValueError(f"restored update {restored.get('update')} does not precede {job['first_update']}")
        channel.send("ready", rank=ctx.rank)

        def after_first(update: int) -> dict:
            if job["local"] or job["nodes"] == 1:
                return {}
            trainer.boundary()
            verdict = _verify_jax_nccl(job)
            return {"nccl": {key: value for key, value in verdict.items() if key != "communicators"}}

        last = _train_loop(job, channel, stop, trainer.step, trainer.save, after_first, trainer.metrics,
                           reporter=True)
        trainer.boundary()
        result = {"last_update": last, "stop_update": stop.stop_update, "metrics": trainer.metrics()}
        if job["trace"]:
            result["fingerprint"] = trainer.fingerprint()
        return result
    finally:
        try:
            if trainer is not None:
                trainer.close()
        finally:
            for consumer in consumers:
                consumer.close()
            stop.close()
            if not job["local"]:
                jax_dist.shutdown()


def main(argv: list[str] | None = None) -> int:
    """Run one worker from its supervisor-written description."""
    signal.signal(signal.SIGUSR1, signal.SIG_IGN)  # the node supervisor owns the stop signal
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1:
        raise SystemExit("usage: python -m airdream_train.launch.worker WORKER.json")
    job = read_json(args[0])
    channel = ControlChannel.from_fd(job["control_fd"])
    try:
        result = (run_torch if job["backend"] == "torch" else run_jax)(job, channel)
        channel.send("completed", rank=job["rank"], **result)
        return 0
    except NoUpdates as error:
        print(f"worker {job['rank']}: {error}", file=sys.stderr, flush=True)
        _report(channel, error)
        return NO_UPDATES_STATUS
    except BaseException as error:  # noqa: BLE001 - every failure is reported to the supervisor
        traceback.print_exc()
        _report(channel, error)
        return 1
    finally:
        channel.close()


def _report(channel: ControlChannel, error: BaseException) -> None:
    try:
        channel.send("error", error="".join(traceback.format_exception(error))[-8000:])
    except OSError:
        pass


if __name__ == "__main__":
    raise SystemExit(main())
