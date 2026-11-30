# Cluster facts for sizing a multi-node job (gpu02-gpu07)

Observed 26-30 Nov 2026 during the robot-pretraining qualification. The server rules in `/etc/claude-code/CLAUDE.md` and `/etc/cluster/AGENTS_SERVER.md` take precedence over everything here. Re-check Slurm state (`scontrol show node`) before pinning numbers.

## 1. Compute node (all six nodes)

| Item | Value |
| --- | --- |
| GPUs | 8 x A800-SXM4-40GB (40 GB each), driver 560.35.03 (CUDA 12.6) |
| NVLink | 8 links per GPU at 25 GB/s each (seen on gpu03, gpu04); NCCL uses `P2P/CUMEM/read`. gpu01 shows only `PXB`/`SYS`: no NVLink conclusions from gpu01 |
| CPU | 2 x EPYC 7K62, 48 cores each, SMT2 = 192 logical CPUs, four NUMA domains |
| Per NUMA domain | 2 GPUs and 2 IB HCAs behind one PCIe bridge; one rail per GPU |
| Slurm CPU grant, exclusive job | 152 logical CPUs = 24 / 14 / 24 / 14 physical cores on NUMA 0 / 1 / 2 / 3 (48 / 28 / 48 / 28 logical). `CoreSpecCount=20`, all in NUMA 3 |
| Memory | `RealMemory=1031600` MiB, `MemSpecLimit=262144` MiB, so at most 769,456 MiB (about 751 GiB) per job per node. Use `--mem` of 740G or less (examples 720G). Never `--mem=0` |
| Memory accounting | Page cache and memory-mapped files count in the job cgroup but are reclaimable. Shared-memory rings and pinned buffers count fully |
| Ceph OSDs | Three per compute node, outside the job cgroup; they use CPU and bond1 bandwidth on the training node |
| Host to device | Transfer is about 1.8 GB/s per node at 2,000 anchors/s (uint8), far below PCIe Gen4 |

## 2. Network

| Item | Value |
| --- | --- |
| IB rails | Eight active 200 Gb/s HDR ports per node (`mlx5_0`-`mlx5_5`, `mlx5_8`, `mlx5_9`); raw 8 x 25 GB/s per direction. NCCL uses GPUDirect RDMA on every rail (`NET/IB/*/GDRDMA`) |
| Measured per rail | CUDA-buffer RDMA about 24 GB/s one way; eight rails 191.5 GB/s one way, 289.86 full duplex (healthy pair) |
| `bond1` | 802.3ad LACP, hash `layer3+4`, two 25 GbE members on NUMA 2. Carries CephFS, Slurm and the NCCL bootstrap (`NCCL_SOCKET_IFNAME==bond1`). One TCP flow is limited to 25 Gb/s, the node to about 6 GB/s, shared with the node's own OSDs |
| Separate fabrics | IB (collectives) and Ethernet (storage) are physically separate; CPU, memory and PCIe are still shared |
| TCP between nodes | Provider ingress allows new connections on ephemeral ports 32768-60999 among gpu02-gpu07 (30 of 30 directed echoes passed after the 27 Nov rule change, jobs 37097, 37098). Keep the rendezvous port in this range |
| Other | 1 GbE `bond0` exists; do not use it for data |
| NCCL | 2.28.9. Profile `/etc/profile.d/nccl-cluster.sh` (SHA-256 `db661fb29251c8c6982d8f5e55f7edb06d0d34353909a21e1836014cae113694` on gpu05-gpu07; identical digest on Ubuntu nodes). Source it explicitly on the non-login launch path. Do not override `NCCL_IB_HCA`, `NCCL_ALGO`, `NCCL_PROTO` |
| Launch-time check | `NCCL_DEBUG=INFO`, `NCCL_DEBUG_SUBSYS=INIT,NET`; fail the launch on any cross-node `NET/Socket` channel or a channel without GDR. Set an explicit collective timeout (about 15 min; longer for first compilation and checkpoint load) |

## 3. Software cohorts

| | gpu02-gpu04 | gpu05-gpu07 |
| --- | --- | --- |
| OS | Ubuntu, kernel 5.15 | BC-Linux 4.19 (`4.19.0-240.23.36.el8_2.bclinux`) |
| CUDA toolkit | 12.6.2 | 12.6.3 |
| OFED | 24.07-0.6.1.0 | MLNX_OFED 5.8-7.0.6.1 rebuilt offline for this kernel (27 Nov); `nvidia_peermem` autoloads; two systemd `.link` rules pin `ens20f0`/`ens20f1` names so `bond1` reattaches |
| Pitfalls | - | Cohort PATH lacked `scontrol` (37465, exit 127). Before the OFED fix, GDR was absent and NCCL ran about 6 GB/s with host staging |
| IB firmware | - | 20.35.3006 (gpu05, gpu06); gpu07 20.39.3560 on seven rails, 20.43.2566 on `mlx5_2`; vendor table lists 20.35.4554/4506 |

- Pin the environment per cohort and test import, CUDA allocation, guarded launch and resume on each. Reference pins: robot-pretraining-core 0.1.2 at Step 5, JAX/jaxlib 0.6.2, Orbax 0.11.24, PyAV 15.1 (gpu01 decode tests), CUDA 12 jaxlib for driver 560 (minimum 525).
- Slurm 21.08.5, `select/cons_tres`, `CR_CORE_MEMORY`, `task/affinity`, Lua admission plugin. gpu01 is submission host and controller; MUNGE and slurmd on every node.

## 4. Storage

| Tier | Facts |
| --- | --- |
| `$LOCAL_SCRATCH` (`/scratch`) | XFS on NVMe with project quotas; physical 1.920 TB (Ubuntu), 1.919 TB (BC-Linux); 1.809-1.906 TB free; Slurm `TmpDisk=1700000` MB. Request with `--tmp`; the prolog defaults to 50 GiB when `--tmp` is omitted or zero (Step 0 jobs showed a 1 GiB effective limit). Deleted when the job ends. Bootstrap metadata consumes part of the grant |
| Scratch used in practice | 96 GiB shared 2x2 tests; 160-192 GiB for pause/cold/resume and 2x8 performance; 240 GiB for streaming forecast; 400 GB example for a 20 TB corpus |
| Ceph `/data` | CephFS data pool EC 5+1 on 18 x 1.92 TB NVMe (31.44 TiB raw), 3 OSDs on each of six nodes, 417 PGs, baseline warning `POOL_TOO_MANY_PGS`. Root quota 25.289 TB; on 27 Nov 10.7 TB free; AirDream occupies 3.913 TB |
| Personal Ceph limit | 500 GB per `/data/<user>` tree; a 7 B model checkpoint generation is about 84 GB. Large runs need registered project storage |
| gpu01 | `/home/<user>` and `/public/<user>` each 200 GB; at most two GPUs per user; build and submit here |
| Ceph is not hot storage | Archives only. Stage to scratch, verify, extract, train from scratch |
| Ceph rate policy | 500 MB/s per node; job ceiling `min(N x 500, 0.33 x designed aggregate read capacity)`. Designed capacity is still unknown; administrator override 500 MB/s aggregate for qualification (250 MB/s per node at N=2, 166.67 at N=3) |
| Ceph latency baseline | Quiet 16 MiB reads p50/p95/p99 16.11/26.88/31.67 ms (job 37301) |
| Open | A 20 TB corpus does not fit the current pool or quota; needs capacity and registered project storage |

## 5. Slurm and submission rules (summary of server rules)

| Rule | Detail |
| --- | --- |
| Partition | `train`, gpu02-gpu07, three-day limit; long runs are chains of allocations |
| Submit | From gpu01 with `lab-submit` (`--kind gpu` or `--kind cpu`). `srun` only for steps inside an allocation. Never SSH to a compute node. Bypassing admission is prohibited. `lab-submit --test-only` forecasts admission |
| Shared test shape | `--nodes=2 --ntasks-per-node=1 --gres=gpu:2 --cpus-per-task=16 --mem=64G --tmp=96G --time=01:00:00` |
| Production shape | `--nodes=N --ntasks-per-node=1 --exclusive --gres=gpu:8 --cpus-per-task=152 --mem=720G --tmp=<sized> --time=<=3 days> --signal=USR1@357`. Use allocation-level unqualified `--exclusive` (`=user` would admit your other jobs) |
| Signal | `--signal=USR1@L` without `B:`; default lead 357 s (see measurements.md); initial launcher warning 600 s |
| Resources | Request GPUs, CPUs, memory, `--tmp` and time explicitly. No whole-node, `--mem=0` or all-GPU requests for convenience |
| GPU isolation | Preserve Slurm's UUID-valued `CUDA_VISIBLE_DEVICES`; never open an unassigned GPU (including EGL/Vulkan renderers); decoders use only assigned GPUs |
| Utilization | GPU-class jobs of 30+ min with a valid weighted 15-min GPU average below 40% are cancelled (40% passes). CPU class (zero GPUs, or one via `lab-submit --kind cpu -- --gpus=1 job.sbatch`) is exempt |
| CPU-class slots | Two concurrent one-GPU CPU-class slots per UID (also while pending); zero-GPU CPU jobs and GPU-class jobs do not use them. Whole-node CPU-only requests go to the administrator |
| Exclusivity witness | Distinct-UID exclusivity not yet witnessed (administrator TODO) |
| Existing template | `server-guide/job.sbatch` rejects multi-node by design; the multi-node batch template is a separate draft (`robot-pretraining-core/slurm/PRODUCTION.md`) |
| Steps | Bootstrap step (`srun --ntasks-per-node=1`), then training step with `--kill-on-bad-exit=1`; publish archives within the training step |
| Rendezvous | Coordinator on the first node's bond1 address; port derived from job ID inside 32768-60999, checked by binding |
| Process model | PyTorch: supervisor starts G workers per node (`RANK = node_rank*G + local_rank`). JAX: one process per node, `jax.distributed.initialize(..., local_device_ids=range(G))` |

## 6. Known hardware status

| Node | Status |
| --- | --- |
| gpu06 | Gen4 x1 link (0000:a2:00.0 to 0000:9d:10.0, above GPU 0000:a4:00.0) caused 9.71 GB/s 2x8 all-reduce; power cycle did not fix it; passed requalification 30 Nov (job 40269 x16 on 80 of 80 addresses; 40270 at 144.00 GB/s). Repair steps are not in the reports |
| gpu04 | PCIe x8 link at 0000:6e:10.0 to 0000:70:00.0 (`mlx5_3`); other nodes run x16; impact not measured |
| gpu07 | `mlx5_8:1` was down on 26 Nov, ACTIVE at 15:52 on 27 Nov; BC-Linux OFED pilot rolled back once (bond1 renamed), then accepted |
| Ceph health | 18 OSDs up and in, 417 PGs active+clean throughout; the `POOL_TOO_MANY_PGS` warning is baseline |

## 7. AirDream dataset facts for sizing

| Item | Value |
| --- | --- |
| Snapshots | 1,241 TARs, 3.885 TB, 275,710 episodes, 524,247,532 frame rows (incl. validation); median pack 2.95 GiB, max 5.72 GiB |
| Density | About 7.4 KB per timestep; a median pack holds about 430 k anchors |
| Training index | 1,225 packs, 273,175 episodes, 516,541,774 anchors across five sources (after excluding three ABC packs) |
| Exclude until reconciled | ABC `insert/pack-000062`, `pick_place/pack-000033`, `tool_use/pack-000008` (one extra episode row each) |
| Layout | Manifests declare `encoding=tar`, no outer compression; members addressed through `pack_members.parquet` offsets on the verified local TAR; never open MP4s on Ceph or enumerate directories at run time |

| Source | Packs | Hz | Cameras | Median / max pack (GiB) |
| --- | ---: | ---: | --- | ---: |
| ABC train | 429 (426 used) | 30 | head, both wrists | 2.92 / 3.31 |
| FastUMI dual-arm | 127 | 20 | both wrists | 0.80 / 0.92 |
| FastUMI single-arm | 50 | 20 | right wrist | 0.72 / 0.84 |
| Galaxea Open World | 335 | 15 | head, both wrists | 3.22 / 5.41 |
| MolmoAct2 YAM | 287 | 30 | head, both wrists | 4.06 / 5.72 |

- Real MP4s checked: timescale 15360, no B-frames, no edit list, `moov` before `mdat`, one episode per file, `from_timestamp = 0`; 640 x 360 for MolmoAct2 (4.6x the pixels of 224 x 224). FastUMI real packs were not probed.
- Default batch profile: three cameras, history offsets -4 and 0 ticks at 30 Hz, state at anchor, 16 action slots, 34-dim state/action, 224 x 224 uint8.
