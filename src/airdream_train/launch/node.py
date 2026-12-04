# SPDX-License-Identifier: MIT
# Maintained by AirDream group, Institute for AI Industry Research (AIR), Tsinghua University.
"""Node supervisor: one per node (``python -m airdream_train.launch.node``).

The supervisor verifies the staged run specification, the Slurm grant and the code inputs,
pins its threads per :class:`~airdream_train.core.topology.CpuLayout`, restores a committed
generation, starts the stager and the producer, and starts the workers (PyTorch: one per GPU;
JAX: one per node) with their ring descriptors and a control socket. It owns SIGUSR1 and
SIGTERM: on SIGUSR1 (or the batch script's ``STOP_REQUESTED`` marker) node 0 agrees the stop
update with every node over TCP (:func:`airdream_train.core.stop.agree_stop`); workers read it
from shared memory, save a final generation and exit. Checkpoint generations are published
asynchronously (one at a time): every node uploads its archive, node 0 commits the manifest
and keeps ``[checkpoint] keep`` generations. Any worker exit before completion tears the node
down and returns non-zero. At the end the node's output directory is archived to the attempt
directory with a ready receipt; the batch script then writes ``SUCCESS``.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import selectors
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import traceback
from collections import OrderedDict
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import AbstractContextManager, ExitStack, nullcontext
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from ..config import MAX_NODE_BPS, RunConfig
from ..core.checkpoint import CheckpointObject, CheckpointPublisher, _sync_directory
from ..core.rates import RateController
from ..core.sampler import Cursor
from ..core.spec import RunAttempt, RunSpec
from ..core.staging import CEPH_ROOT, PackStager, scratch_path
from ..core.stop import StopServer, StopState, agree_stop
from ..core.telemetry import JsonlTelemetry
from ..core.topology import CpuLayout, Gpu, NodeTopology, compute_layout, cpu_list
from .control import ControlChannel, read_json, wait_json, write_json
from .managed import publish as managed_publish
from .package import load_code_inputs, resume_key

__all__ = ["COMPACT_ROLES", "NodeSupervisor", "WorkerFailed", "check_rendezvous", "fit_layout", "local_layout", "main"]

GPU_UUID = re.compile(r"GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}")
PEER_TIMEOUT_S = 900.0
POLL_S = 0.05
CURSOR_HISTORY = 256
TOKEN_ENV = "AIRDREAM_STOP_TOKEN"


class WorkerFailed(RuntimeError):
    """A worker exited before completing; ``status`` is its exit status."""

    def __init__(self, rank: int, status: int) -> None:
        super().__init__(f"worker rank {rank} exited with status {status}")
        self.rank = rank
        self.status = status


class Terminated(RuntimeError):
    """SIGTERM arrived."""


def check_rendezvous(address: str, port: int) -> None:
    """Fail clearly when the job-derived coordinator port is occupied on this node."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        try:
            listener.bind((address, port))
        except OSError as error:
            raise RuntimeError(f"cannot bind the rendezvous {address}:{port}: {error}") from error


def interface_address(name: str = "bond1") -> str:
    """The global IPv4 address of an interface (the supervisor's stop endpoint)."""
    output = subprocess.check_output(["ip", "-o", "-4", "addr", "show", "dev", name, "scope", "global"],
                                     text=True, timeout=10)
    addresses = [field.split("/", 1)[0] for line in output.splitlines()
                 for index, field in enumerate(line.split()) if index == 3]
    if len(addresses) != 1:
        raise RuntimeError(f"expected one IPv4 address on {name}, found {addresses}")
    return addresses[0]


COMPACT_ROLES = {"trainer_cores_per_gpu": 1, "stager_cores": 1, "planner_cores": 1, "prep_cores": 1,
                 "coordinator_cores": 1}


def fit_layout(topology: NodeTopology, grant: tuple[int, ...] | list[int], backend: str) -> tuple[CpuLayout, str]:
    """The design layout; for small shared grants the compact one (one core per role), and if the
    grant's cores sit on other NUMA domains than its GPUs, the compact roles on one flat domain."""
    try:
        return compute_layout(topology, grant, backend=backend), "design"
    except ValueError as design:
        try:
            return compute_layout(topology, grant, backend=backend, **COMPACT_ROLES), "compact"
        except ValueError:
            pass
        flat = NodeTopology({cpu: 0 for cpu in topology.cpu_numa}, dict(topology.cpu_core), {0: (10,)},
                            tuple(Gpu(gpu.ordinal, gpu.pci_bdf, 0) for gpu in topology.gpus), {}, 0)
        try:
            return compute_layout(flat, grant, backend=backend, **COMPACT_ROLES), "flat"
        except ValueError:
            raise design from None


def local_layout(backend: str, devices: int, grant: tuple[int, ...] | None = None) -> CpuLayout:
    """A one-domain layout over this process's CPUs for local CPU runs (roles share CPUs if short)."""
    cpus = tuple(sorted(os.sched_getaffinity(0) if grant is None else grant))
    gpus = tuple(Gpu(ordinal, f"0000:00:{ordinal:02x}.0", 0) for ordinal in range(devices))
    topology = NodeTopology({cpu: 0 for cpu in cpus}, {cpu: cpu for cpu in cpus}, {0: (10,)}, gpus, {}, 0)
    try:
        return compute_layout(topology, cpus, backend=backend, trainer_cores_per_gpu=1, stager_cores=1,
                              planner_cores=1, prep_cores=1, coordinator_cores=1)
    except ValueError:
        from ..core.topology import DomainCpus

        shared = cpus
        trainer = tuple((cpus[ordinal % len(cpus)],) for ordinal in range(devices))
        workers = tuple((cpu,) for cpu in cpus[-2:])
        domain = DomainCpus(0, tuple(range(devices)), trainer, shared, workers)
        return CpuLayout(backend, 0, (domain,), shared, shared, shared, {cpu: 0 for cpu in cpus},
                         {cpu: cpu for cpu in cpus})


@dataclass
class _Worker:
    rank: int
    local_rank: int
    process: subprocess.Popen
    channel: ControlChannel
    log: Path
    ready: bool = False
    completed: dict | None = None


@dataclass
class _Generation:
    update: int
    cursor: Cursor
    saved: set[int] = field(default_factory=set)
    started: float = field(default_factory=time.monotonic)


class NodeSupervisor:
    """Run one node of an attempt; :meth:`run` returns the node's exit status."""

    def __init__(self, *, work: Path, attempt: Path, spec_sha256: str, coordinator: str, port: int,
                 resume: Path | None = None, resume_sha256: str | None = None, local_devices: int | None = None,
                 attempt_id: str | None = None, updates: int | None = None,
                 checkpoint_every: int | None = None) -> None:
        self.work = scratch_path(work)
        self.attempt = Path(attempt).absolute()
        self.spec_sha256 = spec_sha256
        self.coordinator = coordinator
        self.port = port
        self.resume = resume
        self.resume_sha256 = resume_sha256
        self.local = local_devices is not None
        self.local_devices = local_devices
        self.attempt_id = attempt_id or os.environ.get("SLURM_JOB_ID", "")
        self.updates = updates
        self.checkpoint_every = checkpoint_every
        self.output = self.work / "output"
        self.output.mkdir(parents=True, exist_ok=True)
        self.code = self.work / "code"
        self.telemetry: JsonlTelemetry | None = None
        self.slot = 0
        self.nodes = 1
        self.workers: list[_Worker] = []
        self.cursors: OrderedDict[int, Cursor] = OrderedDict()
        self.generations: dict[int, _Generation] = {}
        self.publishing: tuple[int, Future] | None = None
        self.committed: list[int] = []
        self.receipt: dict | None = None
        self.stop_requested = False
        self.terminate = False
        self.stop_update: int | None = None
        self.first_update = 1
        self.closing = threading.Event()
        self._agreement: Future | None = None
        self._stop_addresses: list[tuple[str, int]] | None = None
        self._last_marker_check = 0.0
        self._stop_state: StopState | None = None
        self._selector: selectors.BaseSelector | None = None
        self._managed = False
        self._durable_destination: Path | None = None

    @property
    def single_node_isolated(self) -> bool:
        """Whether this is a Slurm single-node run using scratch-only controls."""
        return self._managed

    # ------------------------------------------------------------------ logging

    def emit(self, event: str, **fields: object) -> None:
        if self.telemetry is not None:
            self.telemetry.emit(event, **fields)

    def say(self, message: str) -> None:
        print(f"[node {self.slot}] {message}", flush=True)

    # ------------------------------------------------------------------ entry

    def run(self) -> int:
        """Train this node's share of the attempt and publish the node's output archive."""
        status = 1
        try:
            status = self._train()
        except Terminated:
            status = 128 + signal.SIGTERM
            self.say("terminated by SIGTERM")
        except WorkerFailed as error:
            status = error.status if 0 < error.status < 256 else 1
            self.say(f"FAILED: {error}")
            self._record_failure(error)
        except BaseException as error:  # noqa: BLE001 - every failure is reported and published
            status = 1
            self.say(f"FAILED: {type(error).__name__}: {error}")
            self._record_failure(error)
        try:
            self._publish_node(status)
        except BaseException as error:  # noqa: BLE001
            self.say(f"cannot publish the node output archive: {error}")
            status = status or 1
        return status

    def _record_failure(self, error: BaseException) -> None:
        text = "".join(traceback.format_exception(error))
        (self.output / "failure.txt").write_text(text)
        print(text, file=sys.stderr, flush=True)
        self.emit("failure", error=f"{type(error).__name__}: {error}")

    # ------------------------------------------------------------------ setup

    def _load(self) -> tuple[RunSpec, RunConfig]:
        spec = RunSpec.load(self.work / "run-spec.json", self.spec_sha256)
        config = RunConfig.load(self.code / "run.toml").with_updates(self.updates, self.checkpoint_every)
        if (config.run.backend, config.train.parallel, config.train.microbatch, config.train.accumulation) != (
            spec.data["backend"], spec.data["parallel"], spec.data["update"]["microbatch"],
            spec.data["update"]["accumulation"],
        ):
            raise ValueError("the packaged run.toml differs from the run specification")
        return spec, config

    def _check_grant(self, spec: RunSpec) -> tuple[int, int, int]:
        placement, budgets = spec.data["placement"], spec.data["budgets"]
        nodes, gpus = placement["nodes"], placement["gpus_per_node"]
        if self.local:
            if nodes != 1 or gpus != self.local_devices or "SLURM_JOB_ID" in os.environ:
                raise RuntimeError("local runs use one node outside Slurm with the requested device count")
            return 1, 0, gpus
        visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
        if (len(visible) != gpus or len(set(visible)) != gpus
                or any(GPU_UUID.fullmatch(device) is None for device in visible)):
            raise RuntimeError("Slurm did not provide the requested UUID-valued GPU grant")
        if int(os.environ["SLURM_JOB_NUM_NODES"]) != nodes:
            raise RuntimeError("Slurm placement differs from the run specification")
        slot = int(os.environ["SLURM_NODEID"])
        if not 0 <= slot < nodes:
            raise RuntimeError("invalid SLURM_NODEID")
        if len(os.sched_getaffinity(0)) < budgets["cpus_per_node"]:
            raise RuntimeError("the Slurm CPU grant is smaller than the pinned budget")
        if int(os.environ.get("SLURM_MEM_PER_NODE", "0")) * 2**20 < budgets["memory_bytes"]:
            raise RuntimeError("the Slurm memory grant is smaller than the pinned budget")
        if nodes == 1:
            if self.attempt != scratch_path(self.attempt) or self.attempt != self.work / "attempt":
                raise ValueError("single-node attempt controls must be under allocation scratch")
            self._durable_destination = Path(spec.data["checkpoint_destination"])
            if not self._durable_destination.is_relative_to(CEPH_ROOT):
                raise ValueError("the declared checkpoint destination must be on Ceph")
            self._managed = True
        elif not self.attempt.is_relative_to(CEPH_ROOT):
            raise RuntimeError("the attempt directory must be on Ceph")
        return nodes, slot, gpus

    def _layout(self, backend: str, gpus: int) -> CpuLayout:
        if self.local:
            assert self.local_devices is not None
            return local_layout(backend, self.local_devices)
        from ..core.topology import visible_gpu_bdfs

        grant = sorted(os.sched_getaffinity(0))
        topology = NodeTopology.from_sysfs("/", gpu_bdfs=visible_gpu_bdfs(), cpus=grant)
        layout, kind = fit_layout(topology, grant, backend)
        if kind != "design":
            self.say(f"the CPU grant is below the design layout; using the {kind} layout (one core per role)")
        if sum(len(domain.devices) for domain in layout.domains) != gpus:
            raise RuntimeError("the CPU layout does not cover every granted GPU")
        return layout

    def _reservation(self, destination: Path) -> Callable[[int], AbstractContextManager] | None:
        if not destination.resolve().is_relative_to(CEPH_ROOT):
            return None
        from ..core.quota import ceph_upload_reservation

        return ceph_upload_reservation(destination, self.attempt_id, self.slot)

    def _restore(self, spec: RunSpec, publisher: CheckpointPublisher, backend: str) -> tuple[Cursor | None, Path | None]:
        if self.single_node_isolated and self.resume is not None:
            resume_path = Path(self.resume)
            if not resume_path.is_relative_to(publisher.destination / "runs") or resume_path.resolve() != resume_path:
                raise ValueError("single-node resume manifests must be staged in the local publication tree")
        latest = publisher.latest_manifest(spec.run_id)
        if self.resume is None:
            if latest is not None:
                raise ValueError(f"run {spec.run_id} already committed {latest.name}; resume from it or choose a "
                                 "new [run] name")
            return None, None
        if latest is None or latest != Path(self.resume).absolute():
            raise ValueError(f"resume from the newest committed generation of run {spec.run_id}: {latest}")
        manifest = publisher.read_manifest(self.resume, expected_sha256=self.resume_sha256, max_bytes=1 << 20)
        config = manifest["config"]
        if (manifest["run_id"] != spec.run_id or manifest["expected_slots"] != list(range(self.nodes))
                or config.get("resume_key") != resume_key(spec)):
            raise ValueError("the committed generation does not pin this run, data and placement")
        started = time.monotonic()
        restored = publisher.restore(self.resume, self.work / "restored", expected_sha256=self.resume_sha256)
        if backend == "torch":
            combined = self.work / "restored-torch"
            combined.mkdir()
            for slot_dir in sorted(restored.glob("slot-*")):
                for member in sorted(slot_dir.rglob("*")):
                    target = combined / member.relative_to(slot_dir)
                    if member.is_dir():
                        target.mkdir(exist_ok=True)
                    else:
                        os.link(member, target)
            restored = combined
        cursor = Cursor.from_dict(manifest["cursors"][str(self.slot)])
        if cursor.committed_updates != manifest["generation"]:
            raise ValueError("the committed cursor and generation differ")
        self.emit("restored", generation=manifest["generation"], seconds=time.monotonic() - started)
        self.say(f"restored generation {manifest['generation']} from {self.resume}")
        return cursor, restored

    # ------------------------------------------------------------------ main

    def _train(self) -> int:
        spec, config = self._load()
        backend = spec.data["backend"]
        self.nodes, self.slot, gpus = self._check_grant(spec)
        identity = RunAttempt(spec, self.attempt_id)
        stack = ExitStack()
        with stack:
            self.telemetry = stack.enter_context(JsonlTelemetry(self.output / "supervisor-events.jsonl"))
            stack.callback(setattr, self, "telemetry", None)
            layout = self._layout(backend, gpus)
            write_json(self.output / "layout.json", {"slot": self.slot, "layout": layout.to_dict()})
            (self.output / "grant.txt").write_text(
                f"job_id={self.attempt_id}\nnode_rank={self.slot}\n"
                f"cpus={cpu_list(os.sched_getaffinity(0))}\n"
                f"gpu_uuids={os.environ.get('CUDA_VISIBLE_DEVICES', '') if not self.local else 'cpu'}\n")
            node_cap = config.ceph.node_cap_bps
            rate = RateController.from_spec(
                spec, bounded_node_cap_bps=node_cap if node_cap < MAX_NODE_BPS else None, emit=self.emit)
            self.say(f"{backend} {spec.data['parallel']} run {spec.run_id}, attempt {self.attempt_id}, "
                     f"{self.nodes} x {gpus} devices; Ceph caps job {rate.job_cap:.0f} B/s, node {rate.node_cap:.0f} B/s")
            index, assignment = load_code_inputs(self.code, spec)
            destination = Path(spec.data["checkpoint_destination"])
            # Single-node training owns a scratch-local publication tree.  A
            # completed object and manifest are mirrored to the durable
            # project only after local commit through the controlled bridge.
            publisher_destination = self.work / "published" if self.single_node_isolated else destination
            publisher = CheckpointPublisher(
                self.work / "publish", publisher_destination, rate,
                reserve_upload=None if self.single_node_isolated else self._reservation(destination),
                scratch_only=self.single_node_isolated,
                emit=self.emit,
            )
            if self.slot == 0:
                stack.enter_context(publisher.publication(spec.run_id))
                if not self.local:
                    check_rendezvous(self.coordinator, self.port)
            cursor, restored = self._restore(spec, publisher, backend)
            sampler = spec.sampler(index, assignment, self.slot, cursor=cursor)
            from ..datasets import get_format
            from ..pipeline.producer import DomainPlacement, NodeProducer
            from ..pipeline.ring import DeviceRingFormat

            fmt = get_format(spec.data["data"]["format"], spec.data["data"]["options"])
            units = spec.data["sampler"]["units"] // gpus
            ring = DeviceRingFormat(fmt.schema(), spec.data["update"]["accumulation"], units,
                                    spec.data["update"]["microbatch"])
            source = self.work if self.single_node_isolated else spec.data["data"]["archive_root"]
            stager = PackStager(source, self.work, spec.data["budgets"]["pack_bytes"],
                                rate, streams=spec.data["sampler"]["S"], node_rank=self.slot,
                                worker_cpus=layout.stager, emit=self.emit, preverified=self.single_node_isolated)
            packs = tuple(index.pack(pack_id) for pack_id in assignment.slots[self.slot])
            if self.single_node_isolated:
                stack.enter_context(stager)
                stager.use_preverified(packs)
                self.say(f"loaded all {len(packs)} preverified dataset packs from scratch")
            producer = stack.enter_context(NodeProducer(
                sampler, packs, stager, fmt, ring, DomainPlacement.from_layout(layout), planner_cpus=layout.planner,
                prep_cpus=layout.prep, ring_depth=config.data.ring_depth))
            self.first_update = producer.cursor.committed_updates + 1
            if self.first_update > config.train.updates:
                raise ValueError(f"the run already reached update {config.train.updates}")
            stop_state = stack.enter_context(StopState(self.work / "stop.state", create=True))
            self._stop_state = stop_state
            token = os.environ.get(TOKEN_ENV, "")
            if not token:
                raise RuntimeError(f"{TOKEN_ENV} must carry the launch-private stop token")
            address = "127.0.0.1" if self.local or self.single_node_isolated else interface_address("bond1")
            server = stack.enter_context(StopServer((address, 0), stop_state, token))
            write_json(self.attempt / f"stop-{self.slot}.json", {"job_id": self.attempt_id, "slot": self.slot,
                                                                 "address": server.address[0],
                                                                 "port": server.address[1]})
            executor = stack.enter_context(ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="checkpoint-publish",
                initializer=os.sched_setaffinity, initargs=(0, layout.stager)))
            stack.callback(self.closing.set)
            self._spawn(spec, config, layout, producer, index, restored, stack)
            os.sched_setaffinity(0, layout.stager)  # after every child and pinned thread validated its CPUs
            self._install_signals(stack)
            result = self._loop(spec, config, identity, producer, publisher, executor, token)
            write_json(self.output / "producer.json", {"slot": self.slot, "snapshot": producer.snapshot()})
        return result

    def _install_signals(self, stack: ExitStack) -> None:
        def request(signum: int, _frame: object) -> None:
            if signum == signal.SIGTERM:
                self.terminate = True
            else:
                self.stop_requested = True

        previous = {signum: signal.signal(signum, request) for signum in (signal.SIGUSR1, signal.SIGTERM)}
        signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGUSR1})
        stack.callback(lambda: [signal.signal(signum, handler) for signum, handler in previous.items()])

    # ------------------------------------------------------------------ workers

    def _spawn(self, spec: RunSpec, config: RunConfig, layout: CpuLayout, producer: Any, index: Any,
               restored: Path | None, stack: ExitStack) -> None:
        backend = spec.data["backend"]
        gpus = spec.data["placement"]["gpus_per_node"]
        workers_dir = self.work / "workers"
        workers_dir.mkdir(exist_ok=True)
        common = {
            "backend": backend, "local": self.local, "nodes": self.nodes, "node_rank": self.slot,
            "gpus_per_node": gpus, "parallel": spec.data["parallel"], "seed": spec.data["sampler"]["seed"],
            "microbatch": spec.data["update"]["microbatch"], "accumulation": spec.data["update"]["accumulation"],
            "entry_point": spec.data["entry_point"], "options": dict(config.model),
            "backend_options": config.backend_options, "work_dir": str(self.work), "output_dir": str(self.output),
            "generations_dir": str(self.work / "generations"), "stop_path": str(self.work / "stop.state"),
            "restored": str(restored) if restored else None, "first_update": self.first_update,
            "last_update": config.train.updates, "checkpoint_every": config.train.checkpoint_every,
            "trace": config.train.trace, "coordinator": f"{self.coordinator}:{self.port}",
            "pack_ids": list(producer.pack_ids) if config.train.trace else [],
            "cache_dir": str(self.work / "cache"),
            "domains": [list(domain.devices) for domain in layout.domains],
            "domain_cpus": [sorted({cpu for cpus in domain.trainer for cpu in cpus}) for domain in layout.domains],
        }
        if not self.local and backend == "jax":
            from ..core.topology import visible_gpu_bdfs

            common["pci_bdfs"] = list(visible_gpu_bdfs())
        ranks = range(gpus) if backend == "torch" else range(1)
        selector = selectors.DefaultSelector()
        stack.callback(selector.close)
        self._selector = selector
        stack.callback(self._stop_workers)
        for local_rank in ranks:
            rank = self.slot * gpus + local_rank if backend == "torch" else self.slot
            devices = [local_rank] if backend == "torch" else list(range(gpus))
            endpoints = [producer.endpoint(device) for device in devices]
            parent, child = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
            fds = tuple(fd for endpoint in endpoints for fd in endpoint.fds) + (child.fileno(),)
            document = {**common, "rank": rank, "local_rank": local_rank, "devices": devices,
                        "endpoints": [endpoint.to_dict() for endpoint in endpoints], "control_fd": child.fileno()}
            environment = dict(os.environ)
            environment.pop(TOKEN_ENV, None)
            environment.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                               PYTHONUNBUFFERED="1")
            if backend == "torch":
                cpus = layout.trainer_cpus(local_rank)
                environment.update(
                    RANK=str(rank), LOCAL_RANK=str(local_rank), WORLD_SIZE=str(self.nodes * gpus),
                    LOCAL_WORLD_SIZE=str(gpus), MASTER_ADDR=self.coordinator, MASTER_PORT=str(self.port),
                    GLOO_SOCKET_IFNAME="lo" if self.local or self.single_node_isolated else "bond1",
                    NCCL_DEBUG_FILE=str(self.output / f"nccl-rank-{rank}.log"))
                document["nccl_log"] = str(self.output / f"nccl-rank-{rank}.log")
            else:
                cpus = layout.controller_cpus
                environment["NCCL_DEBUG_FILE"] = str(self.output / f"nccl-node-{self.slot}.log")
                document["nccl_log"] = environment["NCCL_DEBUG_FILE"]
            path = workers_dir / f"rank-{rank}.json"
            write_json(path, document)
            log = self.output / f"worker-{rank}.log"
            with log.open("ab") as stream:
                process = subprocess.Popen(
                    [sys.executable, "-m", "airdream_train.core.supervisor", "--pinned-child", ",".join(map(str, cpus)),
                     sys.executable, "-u", "-m", "airdream_train.launch.worker", str(path)],
                    start_new_session=True, env=environment, pass_fds=fds, stdout=stream, stderr=subprocess.STDOUT,
                    cwd=self.code)
            child.close()
            channel = ControlChannel(parent)
            worker = _Worker(rank, local_rank, process, channel, log)
            self.workers.append(worker)
            selector.register(channel.fileno(), selectors.EVENT_READ, worker)
        write_json(self.output / "workers.json", {
            "slot": self.slot, "supervisor_pid": os.getpid(),
            "workers": [{"rank": worker.rank, "pid": worker.process.pid} for worker in self.workers]})
        self.emit("workers_started", ranks=[worker.rank for worker in self.workers], first_update=self.first_update)

    def _stop_workers(self) -> None:
        active = []
        for worker in self.workers:
            if worker.process.poll() is None:
                try:
                    os.killpg(worker.process.pid, signal.SIGTERM)
                    active.append(worker)
                except ProcessLookupError:
                    pass
        deadline = time.monotonic() + 10
        while active and time.monotonic() < deadline:
            active = [worker for worker in active if worker.process.poll() is None]
            time.sleep(0.05)
        for worker in active:
            try:
                os.killpg(worker.process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        for worker in self.workers:
            worker.process.wait()
            worker.channel.close()

    def _broadcast(self, event: str, **fields: object) -> None:
        for worker in self.workers:
            if worker.process.poll() is None:
                try:
                    worker.channel.send(event, **fields)
                except OSError:
                    pass

    # ------------------------------------------------------------------ loop

    def _loop(self, spec: RunSpec, config: RunConfig, identity: RunAttempt, producer: Any,
              publisher: CheckpointPublisher, executor: ThreadPoolExecutor, token: str) -> int:
        expected = len(self.workers)
        while True:
            if self.terminate:
                raise Terminated()
            for key, _ in self._selector.select(POLL_S):
                worker: _Worker = key.data
                for message in worker.channel.read_available():
                    self._handle(worker, message, spec, config, producer, publisher, executor)
                if worker.channel.closed:
                    self._selector.unregister(key.fd)
            finished = 0
            for worker in self.workers:
                status = worker.process.poll()
                if status is None:
                    continue
                if status != 0:
                    self.emit("child_failed", rank=worker.rank, status=status)
                    raise WorkerFailed(worker.rank, status if status > 0 else 128 - status)
                for message in worker.channel.read_available():
                    self._handle(worker, message, spec, config, producer, publisher, executor)
                if worker.completed is None:
                    raise WorkerFailed(worker.rank, 1)
                finished += 1
            if finished == expected:
                break
            producer.check_health()
            self._commit_acquired(producer)
            self._check_stop(token)
            self._check_publication()
        if self.publishing is not None:
            self._wait_publication()
        return self._finish(spec, identity, publisher)

    def _commit_acquired(self, producer: Any) -> None:
        acquired = producer.acquired_update
        while producer.cursor.committed_updates < acquired:
            cursor = producer.commit_update()
            self.cursors[cursor.committed_updates] = cursor
            while len(self.cursors) > CURSOR_HISTORY:
                self.cursors.popitem(last=False)

    def _cursor(self, update: int, producer: Any) -> Cursor:
        self._commit_acquired(producer)
        if update not in self.cursors:
            raise RuntimeError(f"the sampler cursor of update {update} was not retained")
        return self.cursors[update]

    def _handle(self, worker: _Worker, message: dict, spec: RunSpec, config: RunConfig, producer: Any,
                publisher: CheckpointPublisher, executor: ThreadPoolExecutor) -> None:
        event = message.get("event")
        if event == "ready":
            worker.ready = True
            if all(item.ready for item in self.workers):
                if self.single_node_isolated and self.resume is not None:
                    # Workers report ready only after materializing the restored state.
                    if spec.data["backend"] == "torch":
                        shutil.rmtree(self.work / "restored-torch")
                    shutil.rmtree(self.work / "restored")
                self.say(f"workers ready; first update {self.first_update}")
                self.emit("workers_ready")
        elif event == "first_update":
            self.emit("first_update", rank=worker.rank, **{k: v for k, v in message.items() if k != "event"})
            if worker.local_rank == 0:
                write_json(self.output / "first-update.json", {**message, "slot": self.slot})
                self.say(f"first update {message['update']} done"
                         + (f"; NCCL {message['nccl'].get('data_transport')}" if message.get("nccl") else ""))
        elif event == "save":
            update = int(message["update"])
            if update not in self.generations:
                self.generations[update] = _Generation(update, self._cursor(update, producer))
        elif event == "saved":
            update = int(message["update"])
            if update not in self.generations:
                self.generations[update] = _Generation(update, self._cursor(update, producer))
            generation = self.generations[update]
            generation.saved.add(worker.rank)
            if len(generation.saved) == len(self.workers):
                if self.publishing is not None:
                    raise RuntimeError("a second generation completed while one is still publishing")
                self.publishing = (update, executor.submit(
                    self._publish_generation, spec, config, publisher, generation))
        elif event == "metrics":
            metrics = message.get("metrics") or {}
            self.emit("metrics", rank=worker.rank, **metrics)
            if worker.rank == 0 and metrics.get("update") is not None:
                loss = metrics.get("loss")
                self.say(f"update {metrics.get('update')}: loss {loss if loss is None else f'{loss:.6g}'}, "
                         f"input wait {metrics.get('input_wait_s', 0):.3f} s")
        elif event == "completed":
            worker.completed = message
            write_json(self.output / f"completed-rank-{worker.rank}.json", message)
            self.emit("completed", rank=worker.rank, last_update=message.get("last_update"))
        elif event == "error":
            self.emit("worker_error", rank=worker.rank, error=message.get("error", "")[:4000])
            raise WorkerFailed(worker.rank, 1)
        else:
            raise RuntimeError(f"unknown worker message {event!r}")

    def _check_stop(self, token: str) -> None:
        now = time.monotonic()
        if not self.stop_requested and now - self._last_marker_check > 2.0:
            self._last_marker_check = now
            if (self.attempt / "STOP_REQUESTED").is_file():
                self.stop_requested = True
        if self.stop_requested and self._agreement is None:
            self.emit("stop_requested", signal="SIGUSR1")
            self.say("stop requested")
            pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="stop-agreement")
            self._agreement = pool.submit(self._agree, token) if self.slot == 0 else pool.submit(lambda: None)
            pool.shutdown(wait=False)
        if self._agreement is not None and self._agreement.done():
            self._agreement.result()
        boundary = self._stop_state.stop_update
        if boundary is not None and self.stop_update is None:
            self.stop_update = boundary
            self.emit("stop_agreed", stop_update=boundary)
            write_json(self.output / "stop.json", {"stop_update": boundary})
            self.say(f"stop agreed: updates before {boundary} complete this attempt")

    def _agree(self, token: str) -> int:
        addresses = []
        for slot in range(self.nodes):
            row = wait_json(self.attempt / f"stop-{slot}.json", 120, check=self._check_closing)
            if row["job_id"] != self.attempt_id or row["slot"] != slot:
                raise RuntimeError(f"stop endpoint receipt of slot {slot} names another attempt")
            addresses.append((row["address"], int(row["port"])))
        return agree_stop(addresses, token)

    def _check_closing(self) -> None:
        if self.closing.is_set():
            raise RuntimeError("the node is shutting down")

    # ------------------------------------------------------------------ checkpoints

    def _publish_generation(self, spec: RunSpec, config: RunConfig, publisher: CheckpointPublisher,
                            generation: _Generation) -> dict:
        update = generation.update
        root = self.work / "generations" / str(update)
        directory = root if spec.data["backend"] == "torch" else root / f"slot-{self.slot}"
        raw = sum(path.stat().st_size for path in directory.rglob("*") if path.is_file())
        if raw >= spec.data["budgets"]["checkpoint_bytes"]:
            raise ValueError(f"backend state ({raw} bytes) exceeds the pinned scratch checkpoint budget")
        started = time.monotonic()
        item = publisher.upload(spec.run_id, self.attempt_id, update, self.slot, directory,
                                verify_on_commit=self.nodes > 1)
        write_json(self.attempt / f"checkpoint-{update}-slot-{self.slot}.json",
                   {"object": asdict(item), "cursor": generation.cursor.to_dict()})
        done = self.attempt / f"checkpoint-{update}.json"
        if self.slot == 0:
            peers = {slot: read_json(self.attempt / f"checkpoint-{update}-slot-{slot}.json") if slot == 0 else
                     wait_json(self.attempt / f"checkpoint-{update}-slot-{slot}.json", PEER_TIMEOUT_S,
                               check=self._check_closing)
                     for slot in range(self.nodes)}
            manifest = publisher.commit(
                spec.run_id, self.attempt_id, update, expected_slots=range(self.nodes),
                objects=(CheckpointObject(**row["object"]) for row in peers.values()),
                cursors={slot: row["cursor"] for slot, row in peers.items()},
                config={"run_spec_sha256": spec.digest, "resume_key": resume_key(spec),
                        "backend": spec.data["backend"], "parallel": spec.data["parallel"], "update": update})
            path = manifest
            digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
            if self.single_node_isolated:
                assert self._durable_destination is not None
                run_root = Path("runs") / spec.run_id
                item_path = publisher.destination / item.relative_path
                managed_publish(item_path, "checkpoint", str(Path(item.relative_path).relative_to(run_root)),
                                sha256=item.sha256)
                relative = manifest.relative_to(publisher.destination)
                managed_publish(manifest, "checkpoint", str(relative.relative_to(run_root)), control=True, sha256=digest)
                path = self._durable_destination / relative
            pin = {"path": str(path), "sha256": digest,
                   "generation": update, "job_id": self.attempt_id}
            write_json(done, pin)
            self._prune(publisher, spec.run_id, 1 if self.single_node_isolated else config.checkpoint.keep)
        receipt = wait_json(done, PEER_TIMEOUT_S, check=self._check_closing)
        if receipt["generation"] != update or receipt["job_id"] != self.attempt_id:
            raise RuntimeError("the generation receipt names another update or attempt")
        shutil.rmtree(root)
        self.emit("checkpoint_committed", generation=update, seconds=time.monotonic() - started, bytes=item.size)
        return receipt

    def _prune(self, publisher: CheckpointPublisher, run_id: str, keep: int) -> None:
        directory = publisher.manifest_path(run_id, 0).parent
        manifests = sorted(path for path in directory.glob("generation-*.json"))
        for path in manifests[:-keep]:
            manifest = publisher.read_manifest(path)
            path.unlink()
            for row in manifest["objects"]:
                target = publisher.destination / row["relative_path"]
                target.unlink(missing_ok=True)
                for parent in (target.parent, target.parent.parent):
                    try:
                        parent.rmdir()
                    except OSError:
                        break
            self.emit("checkpoint_pruned", generation=manifest["generation"])

    def _check_publication(self) -> None:
        if self.publishing is None or not self.publishing[1].done():
            return
        update, future = self.publishing
        self.publishing = None
        receipt = future.result()
        self.receipt = receipt
        self.committed.append(update)
        self.generations.pop(update, None)
        write_json(self.output / "committed-checkpoint.json", receipt)
        self._broadcast("committed", update=update)
        self.say(f"committed generation {update}: {receipt['path']}")

    def _wait_publication(self) -> None:
        assert self.publishing is not None
        self.publishing[1].result()
        self._check_publication()

    # ------------------------------------------------------------------ completion

    def _finish(self, spec: RunSpec, identity: RunAttempt, publisher: CheckpointPublisher) -> int:
        last = {worker.completed["last_update"] for worker in self.workers if worker.completed}
        if len(last) != 1:
            raise RuntimeError(f"workers completed different updates: {sorted(last)}")
        last_update = last.pop()
        if self.receipt is None or self.receipt["generation"] != last_update:
            raise RuntimeError("the final update has no committed generation")
        manifest_path = (publisher.manifest_path(spec.run_id, self.receipt["generation"])
                         if self.single_node_isolated else Path(self.receipt["path"]))
        manifest = publisher.read_manifest(manifest_path, expected_sha256=self.receipt["sha256"], max_bytes=1 << 20)
        if (manifest["run_id"] != identity.run_id or manifest["attempt_id"] != identity.attempt_id
                or manifest["expected_slots"] != list(range(self.nodes))
                or manifest["config"].get("run_spec_sha256") != identity.run_spec_sha256):
            raise ValueError("the final manifest identifies another run, attempt or specification")
        # The coordinator verified every object before committing this exact manifest.
        write_json(self.output / "run.json", {
            "run_id": spec.run_id, "run_spec_sha256": spec.digest, "slot": self.slot, "attempt": self.attempt_id,
            "first_update": self.first_update, "last_update": last_update, "stop_update": self.stop_update,
            "committed_generations": self.committed, "manifest": self.receipt,
            "completed": [worker.completed for worker in self.workers],
        })
        self.say(f"completed updates {self.first_update}..{last_update}; final generation {last_update} verified")
        return 0

    def _publish_node(self, status: int) -> None:
        """Archive the output directory to ``<attempt>/node-<slot>.tar.zst`` with a ready receipt."""
        if not self.attempt.is_dir() or (not self.local and not self.single_node_isolated
                                         and not self.attempt.is_relative_to(CEPH_ROOT)):
            return
        job = self.attempt_id
        (self.output / "job-status.txt").write_text(f"job_id={job}\nnode_rank={self.slot}\nexit_code={status}\n")
        if self.telemetry is not None:
            write_json(self.output / "telemetry-summary.json", self.telemetry.summary())
        name = f"node-{self.slot}.tar.zst"
        archive = self.work / name
        CheckpointPublisher._compress(self.output, archive)
        size = archive.stat().st_size

        if self.single_node_isolated:
            result = managed_publish(archive, "attempt", name)
            ready = self.attempt / f"node-{self.slot}.ready"
            ready.write_text(
                f"{self.attempt_id} {self.slot} {result['size']} {result['sha256']}\n",
                encoding="ascii",
            )
            managed_publish(ready, "attempt", ready.name, control=True)
            self.emit("node_output_published", path=result["destination"], bytes=result["size"], sha256=result["sha256"])
            return

        partial = self.attempt / f".{name}.partial"
        ready = self.attempt / f"node-{self.slot}.ready"
        if partial.exists() or ready.exists() or (self.attempt / name).exists():
            raise FileExistsError(f"node slot {self.slot} already published its output")
        rate = RateController(1, None, bounded_node_cap_bps=MAX_NODE_BPS // max(self.nodes, 1),
                              capacity_source="node output archive at the per-node share of the job cap")
        reservation = self._reservation(self.attempt)
        with reservation(size) if reservation is not None else nullcontext():
            digest = hashlib.sha256()
            try:
                with archive.open("rb") as source, partial.open("xb") as target:
                    for block in iter(lambda: source.read(4 << 20), b""):
                        rate.acquire(len(block), operation="node_output")
                        target.write(block)
                        digest.update(block)
                    target.flush()
                    os.fsync(target.fileno())
                check = hashlib.sha256()
                with partial.open("rb") as copy:
                    for block in iter(lambda: copy.read(4 << 20), b""):
                        rate.acquire(len(block), operation="node_output_readback")
                        check.update(block)
                if check.digest() != digest.digest() or partial.stat().st_size != size:
                    raise OSError("the node output archive changed during publication")
                os.link(partial, self.attempt / name)
            finally:
                partial.unlink(missing_ok=True)
        pending = ready.with_name(ready.name + ".partial")
        with pending.open("x") as receipt:
            receipt.write(f"{job} {self.slot} {size} {digest.hexdigest()}\n")
            receipt.flush()
            os.fsync(receipt.fileno())
        pending.replace(ready)
        _sync_directory(self.attempt)


def main(argv: list[str] | None = None) -> int:
    """Command-line entry of the node supervisor (started by the batch script or ``airdream-train local``)."""
    # Block SIGUSR1 before any thread or child exists: children inherit the mask, so a stop
    # signal can never kill a worker during start-up; the supervisor unblocks it in its loop.
    signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGUSR1})
    parser = argparse.ArgumentParser(prog="airdream_train.launch.node", description=__doc__.splitlines()[0])
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--attempt", type=Path, required=True)
    parser.add_argument("--spec-sha256", required=True)
    parser.add_argument("--coordinator", required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--resume-sha256")
    parser.add_argument("--local-devices", type=int)
    parser.add_argument("--attempt-id")
    parser.add_argument("--updates", type=int)
    parser.add_argument("--checkpoint-every", type=int)
    args = parser.parse_args(argv)
    if (args.resume is None) != (args.resume_sha256 is None):
        parser.error("--resume and --resume-sha256 go together")
    supervisor = NodeSupervisor(
        work=args.work, attempt=args.attempt, spec_sha256=args.spec_sha256, coordinator=args.coordinator,
        port=args.port, resume=args.resume, resume_sha256=args.resume_sha256, local_devices=args.local_devices,
        attempt_id=args.attempt_id, updates=args.updates, checkpoint_every=args.checkpoint_every)
    return supervisor.run()


if __name__ == "__main__":
    raise SystemExit(main())
