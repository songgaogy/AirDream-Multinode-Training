# Multi-node training on the AirDream cluster

Maintained by AirDream group, Institute for AI Industry Research (AIR), Tsinghua University.

Read `/etc/cluster/AGENTS_SERVER.md` first. This guide covers multi-node and multi-GPU training on gpu02–gpu07. The `airdream-train` repository includes an agent skill at `skills/airdream-multinode-training/`. You need read access to clone the private repository. [AirDream-Multinode-Training](https://github.com/songgaogy/AirDream-Multinode-Training)

## 1. Hardware in one table

| Item | Value |
| --- | --- |
| Training nodes | gpu02–gpu07, Slurm partition `train`. Wall time is limited to 72 hours on one node and 240 hours on at least two nodes. |
| GPUs | 8 × A800-SXM4-40GB per node, NVLink between all 8 |
| Inter-node network | 8 × 200 Gb/s HDR InfiniBand per node, one rail per GPU, GPUDirect RDMA |
| Storage network | `bond1`: 2 × 25 GbE, used for Ceph, Slurm and the NCCL bootstrap |
| CPU | 2 × EPYC 7K62. A whole-node job gets 152 logical CPUs, which are 24/14/24/14 physical cores on NUMA 0–3. Each NUMA domain has 2 GPUs. `bond1` is on NUMA 2. |
| Memory | At most 740G per node with `--mem` (Slurm reserves the rest). Never `--mem=0`. |
| Local scratch | `$LOCAL_SCRATCH`: NVMe XFS, about 1.7 TB per node. You get only what `--tmp` requests, and it is deleted when the job ends. |
| Ceph (`/data`) | Holds compressed archives only. 500 GB personal limit per `/data/$USER`. Never train from it. |

## 2. Measured performance (reference numbers)

| Path | Measured |
| --- | --- |
| NCCL all-reduce, 256 MiB | about 147 GB/s bus bandwidth on 1 × 8, about 142 GB/s on 2 × 8 |
| Ceph → scratch, one node | about 620 MB/s bulk. The policy cap is 500 MB/s per node and 500 MB/s per job. |
| CPU H.264 decode at 224 × 224, per physical core | about 35 samples/s at C = 1 (independent samples), about 135 at C = 4, about 200 at C = 8 |
| Host producer, whole node, 9 decode workers per NUMA domain | about 1,600 samples/s at C = 1, about 4,900 at C = 4, about 7,300 at C = 8 |
| Input overhead vs. GPU-only replay (vision model, 2 × 8) | PyTorch 0.3%, JAX 1.3%. |
| Scaling from 1 × 8 to 3 × 8 (vision model) | PyTorch 93.6%, JAX 97.4% |
| 15-min Ceph outage | No training stall. The lookahead refilled about 9 GB in 42 s. |
| Asynchronous checkpoint every 30 min (3 × 8) | Less than 0.25% throughput cost. Publication takes about 2.5 min. |
| Cold start / resume to first update (W = 32) | Under 270 s |

A sample here is a 6-frame `uint8` observation (3 cameras × 2 timesteps, 224 × 224). It is about 0.9 MB on the GPU.

## 3. Choose a level

| Your situation | What to do |
| --- | --- |
| You train on AirDream (LeRobot v3) data in `/data/AirDream-Dataset` | **Level 1.** Run `airdream-train init myrun --preset airdream-torch` (or `airdream-jax`). Edit only `train.py:build_training` and `run.toml`. |
| Other data that fits fixed-shape numpy arrays per sample | **Level 2a.** Convert the data once to TAR shards with `airdream_train.datasets.tarsamples.write_shards`, then use `--preset tarsamples-torch`. |
| Data that must be decoded during training (video, compressed images, point clouds) | **Level 2b.** Write a `PackFormat` class that decodes one local pack into numpy rows (see `examples/custom_format/`). The library still does staging, sampling, decoding workers, GPU feeding, checkpoints and launch. |
| You keep your own loader and training loop | **Level 3.** Use `airdream_train.core` (stager with Ceph rate caps, checkpoint publisher, node supervisor, stop agreement, NCCL check), and follow section 5 in your own code. |

## 4. Workflow

On gpu01, clone the repository into your local workspace and create a CLI environment. This example uses the PyTorch CUDA 12.6 build and the dependencies for AirDream data.

```bash
git clone git@github.com:songgaogy/AirDream-Multinode-Training.git airdream-train-src
uv venv ~/venvs/airdream-train --python 3.12
source ~/venvs/airdream-train/bin/activate
uv pip install --index-url https://download.pytorch.org/whl/cu126 'torch==2.11.0'
uv pip install './airdream-train-src[torch,airdream]'
```

For JAX, install `jax[cuda12]==0.6.2` and `./airdream-train-src[jax,airdream]` instead. Match the backend and CUDA 12 dependencies in the relocatable environment staged to the compute nodes.

Create and submit a run from gpu01.

```bash
airdream-train init myrun --preset airdream-torch    # copies train.py and run.toml
cd myrun
# 1. Edit train.py:build_training (model, optimizer, masked loss sum) and run.toml.
# 2. Level 1: copy the catalog you train on (about 16 MB) from
#    /data/AirDream-Dataset/_metadata/<name>/<sha256>/ to catalogs/<name>/
#    and put its SHA-256 (listed in /data/AirDream-Dataset/index.json) into [data.index] catalogs.
airdream-train index                                 # builds the run index and per-node pack assignment
airdream-train local --updates 20                    # CPU smoke test on gpu01: fix everything here first
airdream-train plan                                  # prints the Slurm request, CPU layout, scratch and Ceph caps; rejects rule violations
airdream-train package --environment-prefix <relocatable-env-dir> --publish
airdream-train submit --version <version> --dry-run  # check the rendered sbatch and the lab-submit command
airdream-train submit --version <version>
airdream-train submit --version <version> --resume-latest   # next allocation: resume from the last committed checkpoint
airdream-train status --job <jobid> --verify-objects
```

For the relocatable environment, use a standalone Python with the project dependencies installed into its prefix, or pass an existing owned `.tar.zst` archive with `--environment`. `local` keeps everything in a temporary directory and uses a local folder in place of Ceph. It runs PyTorch on gloo or JAX on CPU host devices.

### Shared Slurm smoke test

For a single-node Slurm job under the managed storage policy, build and
publish the package with the current client and retain its gpu01 run index.
`airdream-train submit` registers the entire package, its assigned data packs
and a specific committed checkpoint when resuming. The allocation stages and
verifies these files before user code starts. Use `lab-scratch <JobID> ls` or
`lab-scratch <JobID> tail <path> --follow` on gpu01 while the allocation is
running. Write TensorBoard events under `$OUTPUT_DIR` so they are included in
the node archive. Weights & Biases defaults to offline recording there.
Single-node checkpoints retain their existing format. The broker publishes
completed generations and the final result. The supervisor keeps the latest
checkpoint on scratch. Manage durable retention from gpu01 for managed runs.
The launcher's `[checkpoint] keep` continues to apply to local and multi-node
runs. Managed GPU images need `zstd`, `nvidia-smi` and the cluster NCCL profile.

Run `airdream-train init smoke --preset tarsamples-torch`, then enter `smoke`. Set `[data].archive_root` and `[checkpoint].destination` to new directories under `/data/$USER`. Generate the toy archive shards and index with `python make_shards.py`. Run `airdream-train local --updates 2 --checkpoint-every 1`, then copy `shards/*.tar` unchanged into the configured archive root. Run `plan` and `package` as above. Submit with `--updates 2`, verify the final checkpoint using `status --job <jobid> --verify-objects`, and submit again with `--resume-latest --updates 3`. In the second attempt, each node should report update 3 as its first update.

On Dec 1, 2026, PyTorch and JAX HSDP each completed 40 updates with the AirDream fixture on gpu05 and gpu06, two GPUs per node (jobs 41252 and 41253). Both runs reported `NET/IB/GDRDMA`, published generation 40, and verified through `airdream-train status` and Slurm. PyTorch job 41254 restored generation 40 in a fresh allocation and committed generation 42. Job 41256 resumed from generation 42 and committed generation 44 in 47 s of wall time.

Contents of `run.toml` (every example is fully commented):

| Table | Main keys |
| --- | --- |
| `[run]` | `name`, `backend` (`torch` or `jax`), `entry` (`train.py:build_training`), `seed` |
| `[slurm]` | `nodes`, `gpus_per_node`, `exclusive`, `cpus_per_task`, `mem`, `tmp`, `time`, `signal_lead_s` |
| `[data]` | `format`, `archive_root`, `chunk` (C), `window` (W), `lookahead` (L), `streams` (S), `[data.index]`, `[data.options]` |
| `[train]` | `parallel` (`ddp` or `hsdp`), `microbatch`, `accumulation`, `updates`, `checkpoint_every` |
| `[checkpoint]` | `destination` (under `/data/$USER`), `keep` |
| `[ceph]` | `node_cap_bps`, `job_cap_bps`. Leave both at 500 MB/s unless the administrator says otherwise. |
| `[torch]` / `[jax]` | backend options. The defaults are the tested production settings. |
| `[model]` | free-form, passed to your code as `ctx.options` |

What you write in `build_training(ctx)`:

- **PyTorch:** return `TorchTraining(model, optimizer, loss_sum, shard_modules=None, scheduler=None)`.
- **JAX:** return `JaxTraining(init_params, loss_sum, optimizer, param_spec=None)`.
- `loss_sum` returns the masked **sum** over valid targets in one microbatch. The library divides by the global count of valid targets.
- `ctx` gives `rank`, `world_size`, `schema`, `microbatch`, `accumulation`, `options` and the device or mesh.

## 5. Rules that keep the GPUs busy

These apply whether or not you use the package.

1. **Never read training data from Ceph.**
   - Stage whole TAR packs of 1–6 GB to `$LOCAL_SCRATCH` and train from the local copy.
   - Single-node jobs stage their full input before training. Multi-node jobs may prefetch verified archive shards in the background.
   - Copy and hash in one pass: 16 MiB reads, SHA-256 while copying, fdatasync, rename.
   - Package loose small files on local storage as `.tar.zst` archives. Store already-compressed media in TAR shards. Small-file and metadata-heavy workloads on Ceph are strictly prohibited.
2. **Respect the Ceph caps.**
   - At most 500 MB/s per node and 500 MB/s per job, including checkpoint uploads.
   - Halve the rate when the p95 read latency exceeds 3 × the quiet baseline, then raise it back gradually.
3. **Each node owns a disjoint set of packs.** No sample travels between nodes. Do not add `DistributedSampler` or a WebDataset rank splitter on top of this, because data would be dropped silently.
4. **Use a sliding window of packs.**
   - Sample from W packs on scratch (W = 32 in production) and stage the next L packs ahead.
   - For multi-node background staging, L must cover at least 30 min of consumption so that a Ceph stall does not stall training.
   - In a single-node job, the sampler draws its full window and lookahead from packs staged before training.
   - Keep exhausted packs as a cache while scratch allows.
5. **Run the data producer on the CPU, separate from the trainer.**
   - Read each pack's metadata once into memory-mapped arrays.
   - Plan batches far ahead with vectorized integer arithmetic.
   - Decode with one worker pool per NUMA domain.
   - Write directly into per-GPU shared-memory rings, in the exact layout the GPU needs.
   - Keep images `uint8` until they are on the GPU.
   - Never pickle samples or build Python objects per sample.
6. **LeRobot v3 video:** frame `i` of an episode is `frame_offset + i` with `frame_offset = round(from_timestamp × fps)`. Check this once per file against the MP4 `moov` tables when the pack is prepared. Never demux packets or check timestamps per batch.
7. **Do not synchronize the host with the GPU once per update.**
   - Copy the next batch while the current one computes.
   - Count valid targets on the host and all-reduce the count ahead of time.
   - Read metrics a few updates late.
   - Agree the stop update between node supervisors over TCP.
   - Avoid `.item()`, blocking transfers, per-update collective stop checks and a whole-step `lax.cond`.
8. **JAX specifics.**
   - Build each global batch from per-device shards: `device_put` to each device, then `make_array_from_single_device_arrays`. Never join the shards on the host first.
   - Compile once ahead of time and share the compiled executable and autotune cache across all hosts.
9. **Choose parallelism by memory.**
   - Training state takes about 16 bytes per parameter.
   - Use DDP up to about 1 B parameters on 40 GB GPUs.
   - Above that, use HSDP: shard within the node over NVLink and replicate across nodes.
   - The JAX backend's HSDP stores sharded state but gathers the full fp32 parameters once per update, so full parameters and gradients must still fit on one GPU. For larger JAX models, supply a `param_spec` and gather per layer in your model.
10. **NCCL.**
    - Source `/etc/profile.d/nccl-cluster.sh` on every node.
    - Do not override `NCCL_IB_HCA`, `NCCL_ALGO` or `NCCL_PROTO`.
    - Run once with `NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,NET`. Stop if any cross-node channel is `NET/Socket` or lacks GDR.
11. **Process model.**
    - Run one supervisor per node (`srun --ntasks-per-node=1 --kill-on-bad-exit=1`).
    - The supervisor starts the workers, owns SIGUSR1 and SIGTERM, and exits non-zero as soon as any child fails.
    - Do not rely on the torchrun elastic agent, which does not handle SIGUSR1.
12. **CPU placement** on an exclusive node:
    - PyTorch: 2 physical cores per rank. A JAX controller: 1 core per GPU.
    - Stager, planner and pack preparation go on NUMA 2, next to `bond1`.
    - All remaining cores decode.
13. **Checkpoints.**
    - Save asynchronously to scratch.
    - Compress with `tar | zstd -1` and upload at the shared Ceph cap to a new path for each attempt.
    - Verify the size and SHA-256, then commit a manifest by atomic rename.
    - Resume only from committed manifests. Save every 30–60 min.

## 6. Slurm requests

| Use | Request |
| --- | --- |
| Multi-node production | `--nodes=N --ntasks-per-node=1 --exclusive --gres=gpu:8 --cpus-per-task=152 --mem=720G --tmp=<from plan> --time=<up to 10-00:00:00> --signal=USR1@357`, with `N >= 2` |
| Shared multi-node test | `--nodes=2 --ntasks-per-node=1 --gres=gpu:2 --cpus-per-task=16 --mem=64G --tmp=96G --time=00:15:00` |
| Reader-only or staging-only test | CPU class (`lab-submit --kind cpu`) with zero GPUs |

- Submit with `lab-submit --kind gpu` from gpu01. `airdream-train submit` does this for you.
- `--signal=USR1@357` has no `B:` prefix, so the signal reaches the job steps. 357 s covers a final checkpoint publication.
- Always set `--tmp` explicitly. Include the compressed and expanded environment and code, staged packs and their preparation files, checkpoint restore, caches, output and headroom. Size a single-node job for the full input. Regenerate any single-node package built before this policy. `airdream-train plan` estimates scratch from the indexed pack sizes. Packaging checks the actual archives against the budget.
- After 30 minutes of runtime, a multi-node GPU-class job must sustain a valid time-weighted GPU utilization **above 75%** across all allocated GPUs over the trailing 15 minutes. At 75% or lower the job is subject to cancellation. Single-node GPU-class jobs are subject to cancellation below 40% over the same window. Keep data-only tests in CPU class.
- Chain allocations for runs longer than the applicable wall-time limit. Resume each allocation from the last committed checkpoint with `submit --resume-latest`.

## 7. Measure before you tune

1. **Find the ceilings first.**
   - GPU-only replay of a few batches already on the device, with no per-update synchronization.
   - Host producer capacity into a consumer that does nothing.
   - The producer should exceed the replay rate by at least 1.3 ×.
2. **Compare in short paired blocks.**
   - Warm up until the rate is stable (at most 60 s).
   - Run A-B-B-A blocks of about 15 s each, replay against real input, on the same samples.
3. **Compute the input overhead** as `1 − real-input rate / replay rate` over matched blocks.
   - Target: below 2%. Treat 5% as a failure.
   - The worst p95 update time should stay within 3% of replay.
4. **Keep data-path changes bitwise neutral.** A change to the data path must keep sample IDs, masks and cursors bitwise identical between arms.
5. **Keep comparisons short.** One comparison needs 2–4 min of timed work. Run all comparisons that share staged data in one allocation.

## 8. Before you finish

- [ ] `airdream-train local` passed: resume from a checkpoint and USR1 shutdown both work.
- [ ] `airdream-train plan` reports no violations.
- [ ] The first-update log shows GDRDMA on every cross-node channel.
- [ ] Ceph rates stayed within the caps.
- [ ] `airdream-train status --verify-objects` confirms `SUCCESS`, the matching job ID and `exit_code=0` in `job-status.txt`, the node archives, and the committed manifest and checkpoint objects. Check for Slurm `COMPLETED 0:0` promptly using `sacct` or `scontrol show job <jobid>` while the record is available.
- [ ] A restore into a fresh allocation reached the next optimizer update.
