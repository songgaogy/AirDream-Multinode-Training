# Design insights: the principles behind the data and launch design

Each entry gives the rule, then the reason. Numbers and job IDs are in measurements.md and pitfalls.md. Source: DESIGN rev 5 decisions 1-11, HANDOFF Steps 6-7, and the administrator's own corrections during planning.

Scope of the template: dataloading (Ceph, scratch, RAM, device memory), checkpointing, resume, multi-node launch and communication. The model's own speed (kernels, attention, MFU) belongs to each project. Reference profiles are load generators.

## 1. Data placement and staging

### Node-owned pack shards, no cross-node sample traffic
Each node owns a disjoint set of packs, built once per run by longest-processing-time dealing per source so every shard has about the same source mix, and samples it independently with a counter-based RNG keyed by (run seed, slot, batch index).
Reason: nothing but the update count is coordinated between nodes, so the data path scales linearly and gradient averaging mixes the shards every update. Never add a rank sampler or WebDataset splitter on top: it discards data.

### Sliding window, lookahead and cache sized for mixing and resume, not scratch
The window holds `W` packs (default 32), the lookahead `L = max(4, packs consumed in 30 min)`, and `S` stager streams (start at 2). Exhausted packs stay cached while space allows.
Reason: a 20 TB corpus gives 3.3-10 TB per node against about 1.7 TB scratch, so the corpus streams; steady Ceph demand is 2-30 MB/s per node regardless of corpus size (7.4 KB per anchor). `W` is set by the resume budget (window must restage in about 10 min) and by batch diversity (about `N x W` packs per batch), and a lookahead of 30 min rides out a Ceph stall. A shard that fits scratch becomes resident after one pass.

### Whole-TAR staging in one fused pass, with rate caps and p95 backoff
Per pack: sequential 16 MiB reads, in-process SHA-256, write to `.partial`, fdatasync, size and digest check against the run index, rename. Stage the TARs unwrapped; read members by offset. Stager pinned to 2-4 physical cores on the bond1-local NUMA domain (NUMA 2).
Reason: the TARs hold H.264 and Parquet (zstd saved 0.21%); serial copy, hash and unpack passes reported 75-80 MiB/s against 320-340 MiB/s for the read alone. The stager shares CPU with NCCL proxy threads and Ceph OSDs, so it is capped at 500 MB/s per node and halves its rate when 30 s p95 read latency exceeds 3x the quiet baseline.

### Space ledger and leases
Reserve a pack's bytes before opening the source; count preparation files; hold a lease per pack visit from first plan reference until the last decode; evict only unleased packs, least recently exhausted first, after closing memory maps.
Reason: a pack can sit in the window for two passes, and evicting a mapped file under a decoder corrupts reads. Pack state lives in a shared-memory table so the hot path makes no stager RPCs.

### Scratch sizing and a data-path rule
`--tmp` = env + code + initial weights + `(W+L+S) x p95 pack` + 5-10% prep arrays + checkpoint space (restore of a full generation, or one share plus its compressed copy) + decoder cache + 5% headroom.
Reason: Slurm deletes scratch at job end, and Ceph must never be a working tree: all training reads, including streaming from a compressed dataset, use local copies.

## 2. Input pipeline

### CPU and RAM as an independent asynchronous producer, one per NUMA domain
Pipeline: pack preparation at admission, one node planner at least 32 microbatches ahead, one producer per NUMA domain with decode workers pinned to it, in-order delivery by eventfd (no sleeps or polling). Trainers only consume.
Reason: in Steps 4-6 CPU stayed at 2-11% busy while exposed wait was 24-40%; the limit was serialization in the trainers, not decode capacity. A slow item then delays a queue, not the GPU. Core split per node (physical cores 24/14/24/14): trainers 4 per domain (2 per rank), stager and publisher 2 and planner 1 and prep 2 on NUMA 2, coordinator 1 per domain, rest to decode.

### Per-GPU rings in final device layout, uint8 to the device
One slot holds a device's whole update, accumulation microbatches contiguous. The producer writes frames straight into destination rows and clears rows and masks beyond the anchor count. Normalization, resize and augmentation run on the GPU.
Reason: no host join or relayout remains, and uint8 keeps H2D at about 1.8 GB/s per node at 2,000 anchors/s. Depth is sized in seconds of training (8+ updates; 64 slots x 8 GPUs about 15 GB). PyTorch pins the ring (`cudaHostRegister`) and copies on a side stream; JAX uses a per-device `device_put` thread.

### Arithmetic frame addressing with a moov guard at prep time
Frame = `frame_offset + i`, `frame_offset = round(from_timestamp x fps)`; history and horizon use the integer rule `frame x 10^9 // fps`; data rows `dataset_from_index + i`. Prep reads `moov` tables once (0.42% of bytes) and falls back to the stored timeline for off-grid files. Decoder seeks once to the stored keyframe PTS (MP4 seeks use DTS) and decodes continuously, selecting by PTS equality.
Reason: LeRobot v3 on a nominal grid needs no PTS planning; camera skew is 0 and age is fixed by fps (administrator's insight). The guard keeps the fast path from failing on data the old reader accepted.

### Reader modes: C and U are a modeling decision
`C=1` gives independent anchors (about 35 anchors/s per core; needs many cores or NVDEC); `C=4-8` shares decoded frames; U units per microbatch (U x C = microbatch) restore diversity. Default C=4, U=8.
Reason: random access decodes about 27 frames per anchor for 6 returned; grouping nearby anchors cut seeks 144 to 36 and gave 2.36x. One C=32 unit per microbatch gives only 32 episodes per 1,024-anchor batch. Choose by validation loss and record both.

### Determinism
Window membership depends only on the batch index and RNG, never on transfer timing; each slot saves a cursor of a few KB (pass counters, permutation positions, window membership, batch index). Evaluation uses a separate validation assignment with masked padding.
Reason: resume reproduces IDs and masks bitwise and restage can happen in any order.

## 3. Training loop and communication

### No host synchronization per update
Copy the next batch while the current update runs; know valid-target counts on the host and reduce them ahead (async all-reduce of `[count, stop]` for u+k); compute-and-select instead of `lax.cond`; supervisors agree on the stop update and publish it in shared memory; read metrics k updates late; `gc.freeze()` after setup.
Reason: `.item()`, blocking transfers, whole-step conditionals and stop collectives idle the GPU and make replay "ceilings" dispatch-bound. Masked loss averages over valid targets of all replicas and the whole accumulation window; ranks with an empty slice still join collectives.

### Parallelism by memory: DDP below about 1B parameters, HSDP otherwise
Training state is about 16 bytes per parameter (checkpoint about 12). DDP while replicated state and activations fit 40 GB; HSDP shards across the node's 8 GPUs and replicates across nodes (FSDP2 on a 2-D mesh; JAX hybrid mesh `('replica','fsdp')`); shard across nodes only if measured.
Reason: HSDP keeps parameter gathers on NVLink and sends about one third of the IB volume of cross-node FSDP; replica 0 holds a full copy for checkpointing. A 387M-parameter vision model needs about 6 GB of state, so full sharding and full activation recompute only cost throughput.

### NCCL on the IB rails, checked at every launch
Data on eight HDR rails with GPUDirect RDMA; bond1 for Ceph, Slurm and the bootstrap. Source the site profile explicitly; do not override HCA, algorithm or protocol; log transports at init and fail on any cross-node `NET/Socket` or non-GDR channel; set an explicit timeout.
Reason: the fabrics are separate, so storage cannot stall collectives on the wire, but one bad PCIe link (gpu06) or missing GDR (BC-Linux before OFED 5.8) silently cut cross-node bandwidth (gpu06 link: 9.71 vs about 142 GB/s at 2 x 8; BC-Linux without GDR: about 6 vs 18 GB/s at one GPU per node). Check 2 x 8 bus bandwidth above 100 GB/s before blaming the input path.

## 4. Checkpoint, signals and recovery

### Asynchronous checkpoints published as tar|zstd with a manifest commit
Save asynchronously to local scratch (PyTorch DCP `async_save`; JAX replica-0 indexed shards, because Orbax needs a shared directory), then per node `tar | zstd -1 -T4`, upload to an immutable attempt path at the stager's shared rate cap, verify size and SHA-256, and let the coordinator write the generation manifest under a temp name and rename it. One publication pending at a time; check quota before upload; cadence 30-60 min.
Reason: only a renamed manifest makes a generation eligible, so a partial or failed upload is never resumed. Cost was 0.040-0.213% at a 30-min cadence with no data stall.

### Supervisor owns signals, fails fast, resumes from committed generations
One supervisor per node starts the stager, producer, workers and publisher; traps SIGUSR1 and SIGTERM; kills all children on the first failure and exits non-zero; `srun --kill-on-bad-exit=1`. No elastic restart; a hang ends through the NCCL timeout and watchdog; the next chained allocation restores the last committed generation. Never start a sharded checkpoint collective from a signal handler.
Reason: PyTorch and JAX share one process model, `torchrun` does not handle SIGUSR1, and a lost node takes its scratch with it. The stop update is agreed over bond1 TCP, workers write a final generation only if the publication p95 fits in the time left, and the lead is `--signal=USR1@L` (357 s measured).

### Resume checks
Stage the committed generation (all objects under HSDP; common weights plus own cursor under DDP), restage window and lookahead from the cursor, and compare the first batch IDs with the recorded next IDs. Changing N or G is a repartition boundary starting at the next pass. Completed training needs `SUCCESS`, a matching archive manifest and hashes, `job-status.txt` with job ID and `exit_code=0`, and Slurm `COMPLETED 0:0`; queue disappearance proves nothing.

## 5. Process and delivery

- Python for orchestration and I/O, native libraries for compute (FFmpeg through PyAV or TorchCodec, NVDEC, OpenSSL, zstd). Custom C++ or Rust only for a profiled bottleneck (Python above about 10% of decode-worker time), behind the same ring protocol. Reason: staging is I/O-bound and releases the GIL.
- Framework-neutral core: preparation, planner and decode processes import neither torch nor JAX; backend feed modules import them lazily. A versioned library with thin copyable examples beats copied scripts, which fork staging, quota, signal and resume fixes.
- The project supplies `build_training(context)` (backend-native model, optimizer, objective exposing masked loss sum and valid-target count), optionally `read_batch` or a decode hook, and the batch profile.
- Measure before tuning: audit the hot path and use CPU fixtures to settle correctness before whole-node rounds; measure ceilings first, then end-to-end (see testing-protocol.md). Short paired tests replace long serial ones.
- GPU decode (NVDEC through PyNvVideoCodec or DALI on the job's own GPU, DLPack handoff) is an option when CPU is short; verify NVDEC is actually used, GPU memory high-water and pixel agreement. It was not needed: C=4 gave 4.89 k anchors/s per node.
