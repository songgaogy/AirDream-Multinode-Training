# Architecture and interface contract

Maintained by AirDream group, Institute for AI Industry Research (AIR), Tsinghua University.

This file is the contract between the subpackages. Change it only together with every caller.

## Glossary

| Term | Meaning |
| --- | --- |
| pack | One TAR shard on Ceph, 1–6 GB (median ~3 GB). The unit of staging, caching and leasing. |
| sample | One training example. For AirDream it is one anchor (episode window). |
| segment | A contiguous run of samples inside a pack where neighbouring samples may be grouped. AirDream: one episode. Generic data: usually the whole pack. |
| unit | `C` consecutive samples of one segment (`C = 1` gives independent samples). The sampler's draw. |
| slot | A logical node in the pack assignment. Node rank `r` owns slot `r`. |
| update | One optimizer step. `accumulation` microbatches of `microbatch` samples per device. |
| loan | One device's whole update in a shared-memory ring slot, in final device layout. |

## Layers offered to users

| Level | User writes | Library provides |
| --- | --- | --- |
| 1. AirDream preset | `build_training(ctx)` (model, optimizer, masked loss) and `run.toml` | everything else (`datasets.airdream`) |
| 2a. Generic TAR samples | converts data to TAR shards with `datasets.tarsamples.write_shards`, then as level 1 | `datasets.tarsamples` decoder |
| 2b. Custom format | a `PackFormat` (decoder into fixed-shape numpy rows) | staging, sampling, producer, rings, device feed, checkpoint, launch |
| 3. Primitives | own data loader and loop | `core`: stager with Ceph rate caps, scratch ledger, checkpoint publisher, supervisor, stop agreement, NCCL check |

## Package layout and owners

```
src/airdream_train/
  __init__.py, _signature.py       version and watermark (no heavy imports)
  config.py                        RunConfig loaded from run.toml, cluster-rule check     [launch]
  context.py                       TrainContext (common fields), JaxTrainContext          [launch]
  core/        framework-free, dataset-agnostic primitives (numpy only)                 [data]
    digest.py      canonical_json, sha256_file, require_sha256
    index.py       Segment, PackRecord, PackSegments, RunIndex, build_index, Assignment, assign_packs
    spec.py        RunSpec, RunAttempt
    sampler.py     Sampler, Unit, PackVisit, BatchPlan, Cursor
    rates.py       rate_caps, RateController (500 MB/s per node, job cap, p95 backoff)
    staging.py     PackStager (fused copy+SHA-256, ledger, leases, cache), PackInput, StagingError
    members.py     Member, MemberTable, MemberView (seekable bounded view into a local TAR)
    topology.py    NodeTopology (GPU/HCA/bond1 -> NUMA from sysfs), CpuLayout (design CPU table),
                   compute_layout(topology, grant, backend=) (pure), node_layout(backend) (this process)
    supervisor.py  ChildCommand, supervise, cpu_grant, pin_cpus
    stop.py        StopState, StopServer, agree_stop  (stop update agreed over TCP, read from shm)
    checkpoint.py  CheckpointPublisher, CheckpointObject, CheckpointError (tar|zstd, upload, verify, commit)
    quota.py       Ceph quota reservation before uploads
    telemetry.py   JsonlTelemetry
    nccl.py        parse_node_logs, verify_reports: fail on cross-node NET/Socket or missing GDR
  pipeline/    producer engine (numpy only)                                             [data]
    schema.py      Field, SampleSchema
    format.py      PackFormat, PackReader protocols (the dataset adapter API)
    ring.py        DeviceRingFormat, DeviceEndpoint, DeviceConsumer, DeviceLoan
    producer.py    NodeProducer, DomainPlacement
    testing.py     ArrayConsumer: in-process consumer for backend tests (already provided)
  datasets/    adapters (numpy, av, pyarrow; never torch or JAX)                         [data]
    __init__.py    get_format(name, options) registry: "airdream", "tarsamples", "pkg.mod:Class"
    tarsamples.py  TarSampleFormat, write_shards, build_tar_index, tar_segments
    airdream/      LeRobot v3 packs: catalog.py, mp4.py, prepare.py, planner.py, decoder.py,
                   profile.py (RobotProfile, SourceProfile, SOURCES), format.py (LeRobotFormat)
  torch/       PyTorch backend (imports torch lazily from launch)                        [torch]
    dist.py, feed.py, checkpoint.py, trainer.py
  jax/         JAX backend                                                               [jax]
    dist.py, feed.py, compile.py, checkpoint.py, trainer.py
  launch/      node supervisor, worker entry, CLI, Slurm template, packaging             [launch]
    cli.py         airdream-train: init, index, plan, package, submit, local, status
    node.py        NodeSupervisor (one per node), fit_layout, check_rendezvous
    worker.py      PyTorch rank / JAX controller loop (claims, checkpoints, NCCL check)
    package.py     run index, code tree, archives, build_spec, resume_key, publish_package
    local.py       prepare_local / run_local (one node, CPU devices, local Ceph stand-in)
    status.py      verify_attempt (SUCCESS, job-status.txt, node archives, manifest digests)
    control.py     ControlChannel (supervisor-worker JSON lines), atomic control files
    templates/     job.sbatch (multi-node batch script), run.toml (schema), presets/ (init)
```

Every source file starts with:

```python
# SPDX-License-Identifier: MIT
# Maintained by AirDream group, Institute for AI Industry Research (AIR), Tsinghua University.
```

Every JSON artifact the library writes (run spec, index, manifest, telemetry summary) carries
`"generator": airdream_train.generator_tag()`.

## Data contracts

### Index (`core/index.py`)

- `Segment(segment_id, start, count, stride=1, member_start=0, member_count=0)`: `count` eligible samples beginning at sample `start` of segment `segment_id`. `member_*` index the pack's member table when a format needs it.
- `PackRecord(pack_id, relative_path, size, sha256, source, segment_start, segment_count, sample_count, unit_count)`. `relative_path` is relative to the authorized archive root on Ceph.
- `RunIndex`: packs plus a flat segment table, digest-pinned (`write(path) -> sha256`, `load(path, expected_sha256)`, `RunIndex.build(rows, chunk=C, exclude=())` in memory). `build_index(path, rows, *, chunk=1, exclude=()) -> sha256` streams `PackSegments(pack, segments)` rows to disk. `index.chunk` is C; `index.excluded_pack_ids` records packs withheld on purpose. Units resolve through prefix sums; samples are never listed one by one.
- `assign_packs(index, slots, seed, exclude=())` → `Assignment(index_sha256, seed, slots, excluded_pack_ids, generator)` (stratified longest-processing-time per source; the seed only breaks ties between equal packs; digest pinned, `to_dict()/from_dict(data, sha256)`).

### Sampler (`core/sampler.py`)

`Sampler(index, assignment, slot=, seed=, window=W, lookahead=L, batch_units=, batches_per_update=, chunk=C, source_shares=None, cursor=None)`. `Unit(pack_id, source, pass_index, segment_id, start, count, stride, member_start, member_count)`; `Unit.samples()` iterates sample indexes. Deterministic: output depends only on seed, slot and batch index, never on staging timing. `commit_update(update) -> Cursor`; `Cursor.to_dict()/from_dict()` (a few KB).

### Schema and format (`pipeline/schema.py`, `pipeline/format.py`)

```python
@dataclass(frozen=True)
class Field:
    name: str
    shape: tuple[int, ...]       # per sample, without batch dims
    dtype: str                   # numpy dtype name; images stay "uint8"
    fill: int | float | bool = 0 # value for masked / padding rows

@dataclass(frozen=True)
class SampleSchema:
    fields: tuple[Field, ...]
    def to_dict(self) -> dict: ...
    @classmethod
    def from_dict(cls, data) -> "SampleSchema": ...

class PackFormat(Protocol):      # picklable; built from (name, options); no torch/JAX import
    name: str
    def schema(self) -> SampleSchema: ...
    def prepare(self, pack: PackRecord, tar_path: Path, out_dir: Path, reserve: Callable[[int], None]) -> None: ...
        # once per verified pack, in first-use order, on the producer's preparation threads; out_dir exists
        # and is empty; call reserve(n) before writing n bytes (charges the scratch ledger; may raise
        # DataBudgetExceeded). The producer renames out_dir into place and charges any shortfall.
    def open(self, pack: PackRecord, tar_path: Path, prepared_dir: Path) -> "PackReader": ...
        # inside producer processes; cached per worker while the pack is leased

class PackReader(Protocol):
    def valid_targets(self, unit: Unit) -> int: ...
        # loss-normalization count, known on the host before decoding (default: unit.count)
    def decode(self, unit: Unit, out: Mapping[str, np.ndarray]) -> Mapping[str, int | float] | None: ...
        # out[name].shape == (unit.count, *field.shape), C-contiguous ring rows pre-filled with each fill;
        # write every row; masked cells keep fill. Optional counters are summed into producer telemetry.
    def close(self) -> None: ...
```

AirDream's schema keeps today's names: `frames` uint8 `(cameras, history, H, W, 3)`, `observation_mask`, `observation_ns` (fill −1), `state`, `state_mask`, `actions`, `action_mask`.

### Ring and loan (`pipeline/ring.py`), consumed by backends

```python
class DeviceConsumer:
    regions: tuple[tuple[int, int], ...]          # (address, nbytes) for cudaHostRegister
    def acquire(self, timeout: float | None = None) -> DeviceLoan: ...
    def close(self) -> None: ...

class DeviceLoan:
    update: int
    arrays: dict[str, np.ndarray]   # (accumulation, microbatch, *field.shape), C-contiguous, final layout;
                                    # rows beyond anchor_counts[i] are already cleared to fill
    valid_targets: int              # this device's whole update, host-known
    anchor_counts: tuple[int, ...]  # samples per microbatch
    input_wait_s: float
    def release(self) -> None: ...  # call only after the device copy has completed
```

`DeviceRingFormat(schema, accumulation, units, microbatch)` is the slot geometry (`units` sampler units per device microbatch, `microbatch = units × C` rows); the depth lives on the endpoint. `DeviceEndpoint(ring_fd, ready_fd, wake_fd, failed_fd, format, depth, next_update, poison=False)`: `to_dict()/from_dict()` and `.fds` let the node supervisor pass a ring to a worker process via `pass_fds`; `attach(pack_ids=()) -> DeviceConsumer` maps it (with run-index pack IDs, `DeviceLoan.sample_ids` gives `(pack_id, segment_id, sample, pass_index)` per row). `acquire` raises `RuntimeError` once the producer has failed and `TimeoutError` on timeout. `pipeline/testing.ArrayConsumer` implements the same consumer API in-process for tests.

### Producer (`pipeline/producer.py`)

`NodeProducer(sampler, packs, stager, fmt: PackFormat, ring: DeviceRingFormat, domains: Sequence[DomainPlacement], *, planner_cpus, prep_cpus, prep_workers=2, ring_depth=8, plan_microbatches=32, hot_lookahead=4, poison_released=False, staging_enabled=True)`. One planner, one decode pool per NUMA domain, one ring per local device, in-order delivery with eventfd. Leases per pack visit; released after the last decode using the pack, once every worker has closed its reader. `endpoint(i)`, `consumer(i)`, `pack_ids`, `cursor`, `commit_update(update) -> Cursor` (after every local device acquired it), `check_health()`, `snapshot()`, `set_staging_enabled()`, `await_lookahead()`, `close()`. Fail fast on any worker death. `DomainPlacement(domain, devices, coordinator_cpus, worker_cpus)`; `DomainPlacement.from_layout(cpu_layout)`. The producer owns and closes the stager.

### Run specification (`core/spec.py`)

`RunSpec(mapping)` is canonical JSON with exactly: `version` (1), `generator`, `run_id`, `backend` (`torch`|`jax`), `entry_point` (`module:function`), `parallel` (`ddp`|`hsdp`), `placement {nodes, gpus_per_node}`, `budgets {cpus_per_node, memory_bytes, scratch_bytes, pack_bytes, checkpoint_bytes}`, `data {format, options, archive_root}`, `index_sha256`, `assignment_sha256`, `archives {name: sha256}`, `sampler {seed, W, L, S, C, units, source_shares}`, `update {accumulation, microbatch}` (`microbatch = units / gpus_per_node × C`), `ceph {designed_read_capacity_bps, capacity_source, quiet_p95_ms[, job_cap_override_bps]}`, `checkpoint_destination`. `write(path) -> sha256`, `load(path, sha256)`, `caps`, `sampler(index, assignment, slot, cursor=None)`; `RateController.from_spec(spec)`.

### CPU layout (`core/topology.py`)

`compute_layout(topology, grant, *, backend, trainer_cores_per_gpu=None (torch 2, jax 1), stager_cores=2, planner_cores=1, prep_cores=2, coordinator_cores=1) -> CpuLayout`. Every role receives all granted SMT siblings of its cores; stager, planner and preparation go to the bond1 domain; each GPU domain gets one coordinator and the remaining cores as one decode worker each; short domains borrow from the nearest by sysfs distance. `CpuLayout`: `domains` (`DomainCpus(numa, devices, trainer, coordinator, workers)`), `stager`, `planner`, `prep`, `trainer_cpus(ordinal)`, `controller_cpus` (JAX), `table()`, `to_dict()`.

## Backend contracts

Both backends expose the same trainer surface. Nothing in `step()` synchronizes the host with the device.

```python
@dataclass
class TrainContext:              # built by the library, passed to build_training(ctx)
    backend: str                 # "torch" | "jax"
    rank: int; world_size: int; local_rank: int; node_rank: int; nodes: int; gpus_per_node: int
    parallel: str                # "ddp" | "hsdp"
    schema: SampleSchema
    microbatch: int; accumulation: int
    seed: int
    options: dict                # the user's [model] table from run.toml
    work_dir: Path
    # torch adds: device, mesh (2-D ("replicate","shard") DeviceMesh for hsdp, else None)
    # jax adds: mesh (("replica","fsdp")), local_devices
```

PyTorch, returned by the user's `build_training(ctx)`:

```python
@dataclass
class TorchTraining:
    model: torch.nn.Module                                   # unwrapped, on ctx.device
    optimizer: Callable[[Iterable[torch.nn.Parameter]], torch.optim.Optimizer]
    loss_sum: Callable[[torch.nn.Module, dict[str, torch.Tensor]], torch.Tensor]
        # masked SUM over the microbatch's valid targets; the library normalizes by the global count
    shard_modules: Callable[[torch.nn.Module], Iterable[torch.nn.Module]] | None = None  # HSDP units
    scheduler: Callable[[torch.optim.Optimizer], Any] | None = None
```

JAX, returned by the user's `build_training(ctx)`:

```python
@dataclass
class JaxTraining:
    init_params: Callable[[jax.Array], Any]                  # PRNG key -> fp32 param pytree
    loss_sum: Callable[[Any, dict[str, jax.Array], jax.Array], tuple[jax.Array, dict]]
        # (params, batch, key) -> (masked sum, aux metrics)
    optimizer: Any            # optax-style object with init(params) and update(grads, state, params)
    param_spec: Callable[[tuple, Any], PartitionSpec] | None = None  # None: replicate (ddp) or shard dim 0 over "fsdp" (hsdp)
    fields: tuple[str, ...] | None = None  # schema fields copied to the device; None: all (64-bit fields need x64)
```

JAX specifics (`airdream_train.jax`):

- `dist.initialize(coordinator, *, nodes, node_rank, gpus_per_node, platform="gpu") -> JaxTopology` runs `jax.distributed.initialize` before any device query and verifies the hybrid mesh; `dist.single_process_topology(nodes=1)` is the one-process fallback (CPU tests). `JaxTopology.context_fields()` supplies `rank` (= node rank), `local_rank` (= 0), `world_size` (= N × G devices), `node_rank`, `nodes`, `gpus_per_node`, `mesh`, `local_devices` (mesh row order = consumer order).
- `compile.configure_compilation(cache_dir, *, nodes, deterministic_ops=False, platform="cuda", import_from=None, expected_manifest_sha256=None)` must run before `import jax` (the package `__init__` is lazy). `export_cache` / `install_cache` stage the persistent cache with a manifest digest.
- `JaxTrainer(ctx, training, consumers, *, domains=None, domain_cpus=None, metrics_interval=10, input_timeout_s=None, mirror_cache=None)`. `loss_sum` sees the full (gathered) fp32 params and one device's microbatch (leading dim `microbatch`); its aux values must be scalars and are reported as global sums. HSDP gathers parameters once per update inside the node and reduce-scatters the accumulated gradients (retained weights); there is no per-layer resharding.
- `save(directory, update)` writes `<directory>/slot-<node_rank>/` (replica-0 shards and `index.json`); the future resolves to that index. `restore(directory)` takes the staged generation holding every node's `slot-*` directory, may use another mesh or parallel mode, and returns the saved metadata (`update`, `optimizer_step`, ...).
- `metrics()` keys: `update`, `loss`, `valid_targets`, `committed`, `optimizer_step`, `input_wait_s` and the aux names. `fingerprint()` covers params, optimizer state, step and PRNG key.

Trainer surface (`torch.trainer.TorchTrainer`, `jax.trainer.JaxTrainer`):

```python
trainer = Trainer(ctx, training, consumers)  # consumers: one per local device (JAX: all local devices)
trainer.restore(directory)                    # backend-native generation written by save()
trainer.step(update)                          # acquire loans for update, copy ahead, compute; no host sync
future = trainer.save(directory, update)      # async; device state captured before it returns
trainer.boundary()                            # device sync; tests and checkpoint boundaries only
trainer.metrics() -> dict                     # late metrics (one interval behind), host floats
trainer.fingerprint() -> str                  # SHA-256 of params+optimizer state, for tests
trainer.close()
```

Normalization: PyTorch scales each local loss sum by `world_size / global_valid_count`; the count for update `u + k` is all-reduced asynchronously on a dedicated group from host loan counts. JAX divides the global masked sum by `max(global_count, 1)` and selects the old state when the count is zero (no `lax.cond`).

PyTorch specifics (`airdream_train.torch`):

```python
ctx = torch.trainer.init_context(schema=, work_dir=, parallel="hsdp", microbatch=32, accumulation=2,
                                 seed=20261129, options=None, gpus_per_node=None, device_type=None)
    # init_distributed (RANK/LOCAL_RANK/WORLD_SIZE/MASTER_ADDR/MASTER_PORT[/LOCAL_WORLD_SIZE]; nccl with
    # device_id=cuda:LOCAL_RANK, gloo on CPU; 15 min timeout; 1 CPU thread), build_mesh, identical seeding
trainer = TorchTrainer(ctx, training, [consumer], *, options=TorchOptions(), stop_vote=None)
trainer.restore(directory) -> dict         # {"update", "optimizer_step"}; the next step is update + 1
trainer.metrics(*, flush=False) -> dict    # first call {}; flush=True waits and merges (end of run, tests)
    # keys: update, first_update, updates, committed, skipped, optimizer_step, valid_targets, loss_sum,
    # global_valid_targets, loss (this rank's masked mean), input_wait_s, input_wait_max_s, lr, stop_update
trainer.fingerprint(*, full=False) -> str  # full=True gathers HSDP shards (collective)
trainer.committed_updates, trainer.last_update, trainer.stop_update
```

- `TorchOptions` (a `[torch]` table via `TorchOptions.from_dict`) defaults to the frozen production configuration: `precision="auto"` (bf16 autocast plus FSDP2 bf16 parameters with fp32 reduction on CUDA, fp32 on CPU), `reshard_after_forward=False`, `gradient_as_bucket_view=True`, `bucket_cap_mb=None` (25 MB), `count_lead=2`, `blocking_release=True`, `input_fields=None` (copy all), `input_timeout_s=None`.
- `loss_sum(model, batch)` receives the wrapped model (DDP or FSDP2) and one microbatch dict of device tensors `(microbatch, *field.shape)`.
- The trainer holds at most `count_lead + 1` loans (one copied ahead, the rest counted ahead), so the ring depth must exceed `count_lead + 1`. Loans are released by a reaper thread after the copy-complete event (CPU: right after the clone).
- `stop_vote(update) -> bool` is optional: it is sampled when that update's counts are posted and all-reduced with them; `stop_update` is the first stepped update for which any rank voted. The supervisor-agreed stop (`core.stop`) remains the primary mechanism.
- Setup order on every rank: wrap the model (HSDP then broadcasts replica 0's shards over `"replicate"`), build optimizer and scheduler, create the counts and checkpoint gloo groups, derive per-rank RNG streams from `ctx.seed`, `gc.freeze()`.
- Generation layout written by `save()` on each node's local disk: `dcp/` (DCP `async_save` of `get_model_state_dict` and, once it has state, `get_optimizer_state_dict`, on the checkpoint gloo group; rank 0 writes `.metadata`) and `rank-<rank:05d>.pt` (update, scheduler state, torch/CUDA/Python/NumPy RNG, counters, generator tag). Restore needs the union of all nodes' files in one directory and the same world size.
- `dist.verify_nccl_transport(log_path, *, parallel=None, pci_bdf=None)`: collective, after the first update. Local rank 0 of each node runs `core.nccl.parse_node_logs` over its node's logs; every rank runs `core.nccl.verify_reports(require_world=True, require_replicas=parallel == "hsdp")`.

## Process model (launch)

```
gpu01:  airdream-train index -> plan -> package [--publish] -> submit (lab-submit --kind gpu) -> status
Slurm:  job.sbatch (batch step)
          bootstrap srun step, one task per node: stage environment.tar.zst and code.tar.zst from the
            package to the node's $LOCAL_SCRATCH, verify the pinned SHA-256s, extract
          training srun step, one task per node: python -m airdream_train.launch.node
            stager -> scratch -> producer (decode workers) -> rings -> workers
        batch step writes SUCCESS and job-status.txt into attempts/<job>/
local:  airdream-train local = the same node supervisor on one node, N CPU devices, temporary scratch,
        a local archive root and a local directory standing in for Ceph
```

One supervisor per node (`python -m airdream_train.launch.node`): verifies the run spec against the pinned SHA-256, pins CPUs per `core.topology.CpuLayout` (the design layout, or one core per role when a shared grant is too small), starts stager and producer, starts workers (`python -m airdream_train.launch.worker`; PyTorch: one per GPU, JAX: one per node) with ring fds and a control socket (`launch/control.py`), owns SIGUSR1/SIGTERM, agrees the stop update with the other nodes (`core.stop`), publishes checkpoints, fails fast on any child exit and archives the node's output directory. SIGUSR1 reaches the supervisors as a step signal (`--signal=USR1@lead`, never `B:`): they agree a stop update, drain to a committed generation and exit 0. The batch script never starts work outside the two `srun` steps and never uses SSH.

Package layout on Ceph (`[checkpoint] destination`): `packages/<version>/{environment.tar.zst, code.tar.zst, run-spec.json, package.json}` (an owned environment archive already on Ceph is referenced, not copied), `attempts/<job>/` (receipts, node output archives, `SUCCESS`, `job-status.txt`), `logs/`, `runs/<name>/manifests/generation-<n:020d>.json` and `runs/<name>/attempts/<job>/generation-<n:020d>/slot-<r>.tar.zst`. `code.tar.zst` holds the run directory's sources, `run.toml`, the run index and assignment under `.airdream/`, and the library under `lib/` (first on `PYTHONPATH`, so the packaged library version runs even if the environment has another). Pinned budgets: `scratch_bytes = --tmp - 1 GiB` (Slurm metadata and bootstrap files), `memory_bytes = --mem - 4 GiB` (the bootstrap step), `pack_bytes = max(budget, (W + L + S) x (p95 pack x 1.10 + 4 MiB))`, `checkpoint_bytes` the remainder after environment, code, caches, outputs and 5% headroom. Success of an attempt is established only by `airdream-train status` (SUCCESS, job-status.txt `exit_code=0`, node archives, one committed manifest naming the attempt and the final update, Slurm `COMPLETED 0:0` from sacct or the controller while available).

For single-node Slurm runs, the scratch budget also covers the complete indexed dataset and its preparation files. The supervisor verifies every archive before starting the producer and workers. The pack stager then serves only those local copies and retains them through the run. Multi-node supervisors may continue staging shards while the workers train.

Supervisor and worker protocol (JSON lines over one `socketpair` per worker):

- worker -> supervisor: `ready` (model built, generation restored), `first_update` (with the NCCL verdict on multi-node GPU runs), `save` / `saved` (generation `u` captured / written to `<work>/generations/<u>`), `metrics` (local rank 0, every 20 updates), `completed` (last update, metrics, `[train] trace` fingerprint), `error` (traceback; the supervisor fails the node).
- supervisor -> worker: `committed` (generation `u` is in a committed manifest). A worker blocks before saving generation `u2` until `u1` is committed, so at most one publication is pending.
- The supervisor commits each update to the producer as soon as every local device acquired it (`NodeProducer.acquired_update`) and keeps recent cursors, so a generation's cursor is exactly the sampler state after update `u`.
- Publication of generation `u`: each node uploads `slot-<r>.tar.zst` (torch: the node's DCP files; JAX: `slot-<r>/`) under the shared rate cap and writes `attempts/<job>/checkpoint-<u>-slot-<r>.json` (object and cursor); node 0 waits for every slot, commits the manifest (config: `run_spec_sha256`, `resume_key`, backend, update), writes `checkpoint-<u>.json`, keeps `[checkpoint] keep` manifests and deletes older generations' objects; every node then deletes its local generation.
- Stop: workers claim update `u` from the node's `StopState` before stepping it (PyTorch also when posting its look-ahead counts), so the boundary node 0 agrees after SIGUSR1 or `STOP_REQUESTED` (`agree_stop`: highest claimed + 1) is never crossed and no stop collective runs. Workers then save the last stepped update, wait for its commit and exit 0; a stop before the first update exits 3.
- Resume (`submit --resume-latest`, `local --resume latest`): only from the run's newest committed manifest, whose `resume_key` (spec without archives, budgets, Ceph caps and generator) must match; node `r` restores every slot object (torch merges them into one directory), the sampler restarts from cursor `r` and the first update is the generation + 1. A run name with committed generations cannot start fresh.
- Failure: any worker exit before `completed`, a producer or stager error, a publication error or SIGTERM tears down every worker group (TERM, then KILL), closes the producer, publishes the node output archive with the exit status and returns non-zero; `--kill-on-bad-exit=1` ends the other nodes. The last committed generation stays valid.

## CLI and run.toml

`airdream-train` (entry `airdream_train.launch.cli:main`) reads `run.toml` in the current directory (`--config` overrides).

| Command | Purpose |
| --- | --- |
| `init DIR --preset airdream-torch\|airdream-jax\|tarsamples-torch` | copy an example run directory |
| `index` | build the run index, its receipt and the pack assignment for `[slurm] nodes` |
| `plan` | print the Slurm request, scratch split, CPU layout and Ceph caps; exit 1 on any rule violation |
| `package --environment ARCHIVE \| --environment-prefix DIR [--publish]` | build and pin archives and `run-spec.json` on gpu01 local storage; publish to Ceph atomically |
| `submit --version V [--resume MANIFEST SHA \| --resume-latest] [--updates N] [--dry-run]` | render the batch script, print and run `lab-submit --kind gpu`; `--dry-run` only renders |
| `local [--devices N] [--updates N] [--resume latest]` | single-node CPU run with the production code path |
| `status ATTEMPT \| --job JOB [--verify-objects]` | verify an attempt |

`plan`, `package` and `submit` refuse: `--mem` above 740G or 0, a missing `--tmp` or `--time`, a time above 3 days, more than 6 nodes, whole-node requests that are not exclusive (and exclusive partial nodes), Ceph caps above the published 500 MB/s job cap, a checkpoint destination outside `/data/$USER/`, and an archive root outside `/data`. The signal is always `--signal=USR1@<lead>` without `B:`.

`run.toml` tables (unknown keys are rejected except inside `[model]` and `[data.options]`; `launch/templates/run.toml` is the commented template, `config.py` the parser):

| Table | Keys |
| --- | --- |
| `[run]` | `name`, `backend` (`torch`\|`jax`), `entry` (`file.py:function`), `seed` |
| `[slurm]` | `nodes`, `gpus_per_node`, `exclusive`, `cpus_per_task`, `mem`, `tmp` (required), `time` (required), `signal_lead_s` |
| `[data]` | `format` (`airdream`\|`tarsamples`\|`pkg.mod:Class`), `archive_root`, `chunk`, `units`, `window`, `lookahead`, `streams`, `budget`, `ring_depth`, `source_shares` |
| `[data.index]` | `path`, `builder`, `catalogs`, `split`, `packs_per_source`, `local_root`, `source` |
| `[data.options]` | keyword arguments of the pack format |
| `[train]` | `parallel` (`ddp`\|`hsdp`), `microbatch`, `accumulation`, `updates`, `checkpoint_every`, `trace` |
| `[checkpoint]` | `destination`, `keep` |
| `[ceph]` | `job_cap_bps`, `node_cap_bps`, `quiet_p95_ms`, `capacity_source` |
| `[torch]` / `[jax]` | backend options (`TorchOptions` keys; `deterministic_ops`, `metrics_interval`, `input_timeout_s`) |
| `[model]` | free-form, delivered as `ctx.options` |

## Rules for contributors

- Core, pipeline and datasets import neither torch nor JAX (tested).
- No sleeps or polling on the hot path; eventfd notification.
- Bitwise-identical sample IDs, masks, input values and cursors under any worker timing (tested).
- CPU-only tests; torch/JAX tests use `pytest.importorskip`.
