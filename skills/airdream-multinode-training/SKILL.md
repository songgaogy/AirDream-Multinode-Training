---
name: airdream-multinode-training
description: Write, size, launch and verify high-performance multi-node / multi-GPU training on the AirDream cluster (gpu02–gpu07, 8×A800-40GB per node, Slurm, CephFS). Use whenever a task involves distributed PyTorch or JAX training on this cluster, staging datasets from Ceph to local scratch, a data loader that must keep GPUs busy, checkpointing or resuming across Slurm allocations, NCCL/InfiniBand setup, or sizing --mem/--tmp/--cpus for a training job. Covers the maintained `airdream-train` package and the rules to follow when writing your own code.
---

# Multi-node training on the AirDream cluster

Maintained by AirDream group, Institute for AI Industry Research (AIR), Tsinghua University.

The cluster rules in `/etc/cluster/AGENTS_SERVER.md` come first. The user guide is `/etc/cluster/AGENT_TRAINING.md`. This skill adds the reasoning and the evidence behind it.

## 1. Pick the level

| The user has | Use |
| --- | --- |
| AirDream / LeRobot v3 packs under `/data/AirDream-Dataset` | Level 1: `airdream-train init <dir> --preset airdream-torch` (or `airdream-jax`). Edit `build_training` and `run.toml` only. |
| Another dataset that fits as fixed-shape numpy arrays per sample | Level 2a: convert once to TAR shards with `airdream_train.datasets.tarsamples.write_shards`, then `--preset tarsamples-torch`. |
| A format that must be decoded on the fly (video, compressed images, point clouds) | Level 2b: implement a `PackFormat` (see `references/examples.md`). Staging, sampling, the producer, rings, feeds, checkpoints and launch stay the library's. |
| Their own loader and training loop | Level 3: use `airdream_train.core` primitives (stager with rate caps, checkpoint publisher, supervisor, stop agreement, NCCL check) and follow section 3 by hand. |

Prefer the highest level that fits. Do not copy the library's internals into a project.

## 2. Workflow

1. Read `/etc/cluster/AGENTS_SERVER.md` and `/etc/cluster/AGENT_TRAINING.md`.
2. `airdream-train init`, then edit `train.py:build_training` (model, optimizer, masked loss sum) and `run.toml`.
3. `airdream-train index` builds the digest-pinned run index and the per-node pack assignment.
4. `airdream-train local` runs a CPU smoke test on gpu01 (2 devices, tiny model). Fix everything here, not on whole nodes.
5. `airdream-train plan` prints the Slurm request, CPU layout, scratch size and Ceph caps, and rejects rule violations.
6. `airdream-train package`, then `airdream-train submit --dry-run`, then `submit`.
7. Check for GDRDMA on every cross-node NCCL channel at first update. At the end, use `airdream-train status --verify-objects` to verify `SUCCESS`, the job status, node archives and committed checkpoint. Check promptly for `COMPLETED 0:0` in `sacct` or `scontrol show job <jobid>`.

## 3. Rules that make it fast (keep them in your own code too)

- **Training reads from local scratch.** Stage whole packs (1–6 GB TARs) to `$LOCAL_SCRATCH` in one fused pass (16 MiB reads, SHA-256 while copying, fdatasync, rename). Single-node jobs must stage their full input before training. Multi-node jobs may prefetch archive shards in the background. Pack loose small files into compressed TAR archives on local storage. Store already-compressed media in TAR shards.
- **Ceph rate:** at most 500 MB/s per node and 500 MB/s per job including checkpoint uploads; halve on p95 latency > 3× quiet baseline, recover 10% per 30 s.
- **Each node owns a disjoint shard of packs.** No sample crosses nodes; gradient averaging mixes them. Never add `DistributedSampler` or a WebDataset rank splitter on top.
- **Sliding window `W` + lookahead `L` + cache.** `W=32` for production, `W=8` for throughput tests; `L ≥ 30 min of consumption`; a 15-min Ceph stall must not stall training.
- **CPU+RAM is an asynchronous producer**, separate from the trainer: prepare each pack once (metadata into mmap arrays), plan far ahead with vectorized integers, decode in one pool per NUMA domain, write straight into per-GPU shared-memory rings in the final device layout. Images stay `uint8` until the GPU.
- **For LeRobot v3 video, address frames by arithmetic** (`frame_offset + i`, `frame_offset = round(from_timestamp × fps)`), checked once against the MP4 `moov` tables at preparation. Never demux packets or validate timestamps per batch.
- **No host↔device synchronization per update.** Copy the next batch while the current one runs; count valid targets on the host and all-reduce them ahead; agree the stop update between supervisors over TCP; read metrics late. No `.item()`, no blocking `device_put`, no per-update collective stop check, no whole-step `lax.cond`.
- **JAX:** build the global array from per-device shards (`device_put` per device + `make_array_from_single_device_arrays`); never join on the host. Compile once ahead of time and share the executable and autotune cache across hosts.
- **Parallelism by memory:** DDP when 16 B/param + activations fit 40 GB (≲1 B params); otherwise HSDP (shard inside the node over NVLink, replicate across nodes).
- **NCCL:** source `/etc/profile.d/nccl-cluster.sh`; do not override `NCCL_IB_HCA`, `NCCL_ALGO`, `NCCL_PROTO`; fail the launch on any cross-node `NET/Socket` or missing GDR.
- **Process model:** one supervisor per node (`srun --ntasks-per-node=1 --kill-on-bad-exit=1`), owns `SIGUSR1`/`SIGTERM`, fails fast on any child exit. Not the torchrun elastic agent.
- **Checkpoints:** asynchronous save to scratch, `tar | zstd -1` and upload at the shared rate cap to an attempt-specific Ceph path, verify size + SHA-256, then commit a manifest by rename. Resume only from committed manifests. `--signal=USR1@357` (no `B:`).
- **CPU budget:** exclusive nodes give 24/14/24/14 usable physical cores on NUMA 0–3 (152 CPUs). PyTorch ranks get 2 cores each (JAX controller 1 per GPU); stager, planner and preparation sit on NUMA 2 (`bond1`); the rest decode.

## 4. Sizing in one table

| Item | Value |
| --- | --- |
| Production request | `--nodes=N --ntasks-per-node=1 --exclusive --gres=gpu:8 --cpus-per-task=152 --mem=720G --tmp=<sized> --signal=USR1@357`. `--time` is limited to 72 hours on one node and 240 hours on at least two nodes. |
| Shared test | `--nodes=2 --ntasks-per-node=1 --gres=gpu:2 --cpus-per-task=16 --mem=64G --tmp=96G --time=00:15:00` |
| `--tmp` | env + code + weights + `(W+L+S) × p95 pack` × 1.1 + checkpoint restore + 5%; always explicit |
| CPU decode, H.264 224² | ≈35 samples/s per core at C=1, ≈136 at C=4, ≈200 at C=8; producer ≥4,890 samples/s per node at C=4 |
| Host→device | ≈0.9 MB per 6-frame uint8 sample; 2,000 samples/s ≈ 1.8 GB/s per node |
| NCCL bus bandwidth | ≈147 GB/s 1×8, ≈142 GB/s 2×8 all-reduce at 256 MiB |
| Ceph | ≈620 MB/s single-node bulk; first W=32 window ≈100 GB ≈ 3.5–7 min |

Full tables with job IDs: `references/measurements.md`. Hardware facts: `references/hardware.md`.

## 5. Verify performance the right way

Measure ceilings first (device replay without per-update sync, host producer into null consumers), then compare paired A-B-B-A blocks of ~15 s, replay vs real input, on the same samples. Exposed input cost `1 − local/replay` < 2% (fail at 5%), throughput ≥ 95% of replay, worst p95 within 3%. A comparison takes 2–4 min of timed work. Run reader-only tests as CPU class. After 30 minutes of runtime, the valid time-weighted 15-minute GPU average must be above 75% for multi-node GPU-class jobs and at least 40% for single-node GPU-class jobs. See `references/testing-protocol.md`.

## 6. References

| File | Read when |
| --- | --- |
| `references/examples.md` | Writing `build_training`, a `PackFormat`, converting data to TAR shards, or using core primitives in your own loop |
| `references/pitfalls.md` | Something is slow or wrong; before designing a new input path. Each entry: symptom → cause → fix → evidence |
| `references/design-insights.md` | You need the reason behind a rule above |
| `references/measurements.md` | Sizing a job or judging whether a number is normal |
| `references/hardware.md` | GPUs, NVLink, IB rails, NUMA, memory, scratch, Ceph, Slurm limits |
| `references/testing-protocol.md` | Benchmarking an input or checkpoint change |
