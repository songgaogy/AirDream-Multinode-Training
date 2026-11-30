# Measurements worth knowing

All figures are from the qualification project, 26-30 Nov 2026. Job IDs are Slurm jobs; names are reports in `ServerMaintaining/validation/`.
"(d)" = derived here by arithmetic from the cited numbers, not stated in the source. Rates are anchors/s per node unless noted. One anchor is about 0.9 MB as uint8 (6 x 224 x 224 x 3) and carries about 417 valid action targets.

## 1. NCCL bus bandwidth (GB/s, 256 MiB unless noted; all-reduce / all-gather / reduce-scatter)

| Layout | Nodes | Result | Job |
| --- | --- | --- | --- |
| 1 x 8 | gpu02 | 147.14 / 136.24 / 138.56 | 37311 |
| 2 x 8, healthy pair | gpu02+gpu05 | 142.00 / 135.86 / 136.43 (median 142.00-150.66 over 256 MiB-4 GiB; 2 GiB all-reduce 148.93) | 37467 |
| 2 x 8 after gpu06 repair | gpu05+gpu06 | 144.00 all-reduce, 138.80 all-gather (6 of 6 blocks above 100) | 40270 |
| 2 x 8, quiet baseline in contention test | gpu05+gpu07 | 140.94 all-reduce (FP32) | 37567 |
| 2 x 8, gpu06 on a Gen4 x1 link | gpu05+gpu06 | 9.71 / 9.72 / 9.72 (9.70-9.71 up to 4 GiB) | 37303 |
| 4 x 4, includes degraded gpu06 | gpu04-gpu07 | 73.14 / 70.41 / 71.07 | 37313 |
| 14 ranks, GPU A4 excluded (diagnostic) | gpu05+gpu06 | 127.79, seven GDRDMA rails | 37350 |
| 2 hosts x 2 GPUs, 64 MiB, 4 CPUs | gpu03+gpu04 | 34.8 bus (23.2 alg); local pairs 112.2 | 36589 |
| Algorithm control on the x1 link | gpu05+gpu06 | Ring/Simple 9.74, Tree/Simple 17.58 | 37344 |

- Latency, job 36589: 8 B = 12.39 us (local pairs) and 28.57 us (two hosts); 25 MiB = 0.280 and 1.181 ms.
- One GPU per node, 512 MiB all-reduce before to after the BC-Linux OFED/GDR fix: gpu07 6.029 to 18.007 (37189); gpu05 5.955 to 18.160 (37192 to 37197); gpu06 6.100 to 18.157 (37198 to 37201).
- CUDA-buffer RDMA, one rail, one way: 23.98/23.54 (37181), 23.97/23.98 and 36.36 simultaneous (37197), 23.99/24.00 and 36.39 (37201).
- Eight-rail CUDA-buffer RDMA, healthy pair: 191.51 / 191.50 one way, 289.86 summed full duplex (step1-healthy-pool).
- Raw eight-rail on the x1 pair: host/GPU 65.25/14.09 forward, 65.07/14.29 reverse (37344).
- Projections from these (bandwidth only): 2 GiB bf16 DDP gradient all-reduce 386.2 ms at 9.71 GB/s; 25.2 ms at 148.93 GB/s (DESIGN).

## 2. Ceph staging and latency

| Measurement | Value | Job / report |
| --- | --- | --- |
| Quiet 16 MiB read p50/p95/p99 | 16.11 / 26.88 / 31.67 ms | 37301 |
| One node, bulk read, 2 streams, 180 s | 620.22 MB/s (622.10 verified incl. warmup and drain); 4 streams stopped on p99; 8 not measured | 37301 |
| Two nodes, 500 MB/s per node target | 392.16 / 436.65 per node, 828.81 aggregate, 16.22% deviation (gate 10%): failed | 37308, 37312 |
| Two nodes, 300 MB/s recovery | stopped in warmup, rolling p99 176.748 / 190.403 ms | 37312 |
| Real packs staged for Step 3 (12.57 GB, five sources) | 416.2-427.8 MB/s with 500 MB/s authorized | 37700, 37703, 37706 |
| Staging for host-capacity job | 93.62 GB (90.06 GB packs); pack read p99 24.93 ms; 0 bytes read in timed blocks | 40035 |
| Staging under 250 MB/s cap | 90.063 GB, p99 18.60 ms; Ceph health unchanged over 320 samples | 41028 |
| Per-pack steady demand | 7.4 KB per anchor (3.885 TB / 524.2 M rows); 2-30 MB/s per node at 256-4,000 anchors/s | DESIGN |
| Time floor to stage W=32 (about 100 GB) | at 500 MB/s 3.3 min; at 250 MB/s 6.7 min | DESIGN |

Rate policy: 500 MB/s per node; job `min(N x 500, 0.33 x designed capacity)`; designed capacity still unknown (administrator override 500 MB/s aggregate = 250 per node at N=2, 166.67 at N=3).

## 3. Contention between staging and collectives (budget: 5% slowdown)

| Test | Placement | Staging median | Dedicated cores | Shared cores | Job |
| --- | --- | --- | --- | --- | --- |
| 4 CPUs, 2 ranks + copy process, 25 MiB all-reduce | gpu03+gpu04 | one copy per node | - | 1.80x (1.111 to 1.918/1.973 ms) | 36593 |
| Step 1c at 250 MB/s per node | gpu05+gpu06 (x1 link) | 499.49 / 498.74 MB/s | 0.038% | 0.042% | 37321 |
| Healthy pair | gpu05+gpu07 | 497.96 / 496.21 | 1.598% | 3.698% | 37567 |
| After gpu06 repair | gpu05+gpu06 | 499.57 / 499.19 | 2.76% | 3.03% | 40276 |

The 37321 figures understate the effect, because the pair was PCIe-limited. Peak matched read p99 in 40276 was 28.71 / 26.03 ms.

## 4. Decode capacity

| Source | Mode | Value | Job / report |
| --- | --- | --- | --- |
| gpu01, one pinned CPU, one codec thread, PyAV 15.1, 288 frames per trial | uniform anchors | 36.9 to 37.6 anchors/s (seeks 144 to 144) | DESIGN, no job |
| same | four groups of four nearby anchors | 40.1 to 94.8 (seeks 144 to 36, decoded frames 1,224 to 432) | DESIGN, no job |
| Random access decode amplification | about 27 frames decoded per anchor to return 6 | | DESIGN |

Step 3 reader, valid anchors/s for one lane (decode workers 2 / 4 / 6 / 8), planning excluded, one lane at a time (jobs 37700, 37703, 37706):

| C | 2 | 4 | 6 | 8 | per worker at 4 and 8 (d) |
| --- | ---: | ---: | ---: | ---: | --- |
| 1 | 71.9 | 142.6 | 211.8 | 277.2 | 35.7 / 34.7 |
| 8 | 249.1 | 496.8 | 738.1 | 918.7 | 124.2 / 114.8 |
| 32 | 393.1 | 778.9 | 1,076.5 | 1,145.6 | 194.7 / 143.2 |

- Retained C=32, 6 workers: 0.56 decode cores (0.65 reader cores) per 100 anchors/s; 0.62 decoded frames per returned frame; block p95 host-ready wait 257.6 ms; 4.94 GiB RSS; 553 MiB shared memory.
- Prep cost per pack: ABC 2.356 s, FastUMI dual 0.463 s, single 0.504 s, Galaxea 0.058 s, MolmoAct2 0.033 s (step6b-input). Planner: 5.4 M units/s on one CPU; p95 plan per 32-anchor microbatch 3.632 to 0.802 ms (MolmoAct2).

## 5. Host producer capacity (four NUMA domains at once, null consumers, planner on)

| C | U | Workers per domain | Worst domain scaled to node | Empty acquisitions at pace | Job |
| --- | --- | --- | ---: | --- | --- |
| 1 | 32 | 4 / 9 | 768.0 / 1,587.2 | 908 / 143 | 41028 |
| 4 | 8 | 4 / 9 | 2,265.2 / 4,890.9 | 0 / 0 | 41028 |
| 8 | 4 | 4 / 9 | 3,340.0 / 7,269.3 | 0 / 0 | 41028 |
| 8 | - | 4 / 9 | 3,331 (869 empty) / 7,252 | 869 / 0 | 40035 |
| 32 | - | 4 / 9 | 5,888 / 12,726 | 0 / 0 | 40035 |

- Pace in 41028: 1,600.147 (vision demand). Target in 40035: 3,358.119 = 1.3 x 2,583.169 (foreach job 39875).
- Per decode worker at nine workers per domain, assuming 36 workers (d): C=1 44, C=4 136, C=8 202, C=32 353.
- Producer RSS sum 19.92 GB (C=32, 40035) vs 34.99 GB (C=4, nine workers, 41028); the sum can double-count shared pages. Ring plus plan allocation grew 176 KiB.
- Slot size about 29 MB per 32-anchor microbatch; input ring 3.71 GB in 40217.

## 6. Replay ceilings and device feed (6d, job 40020, gpu05+gpu07, HSDP, 32 x 2)

| Profile | 1 x 8 | 2 x 8 | p95 2 x 8 | Scaling | Kernel busy |
| --- | ---: | ---: | ---: | ---: | --- |
| PyTorch input-stress | 2,095 | 1,616 | 348 ms | 0.771 | 60.1% (rank 4) |
| PyTorch vision | 919 | 828 | 644 ms | 0.901 | - |
| JAX input-stress | 2,162 | 1,896 | 272 ms | 0.877 | - |
| JAX vision | 820 | 800 | 642 ms | 0.975 | 99.2-99.4% |

- 1 x 8 jobs: 39683 (PyTorch input-stress), 39695 (PyTorch vision), 39688 (JAX). All four traces: 0 device-to-host copies, 0 syncs inside updates.
- Device feed: PyTorch 115,585, JAX 16,976.
- PyTorch input-stress 1 x 8 options: foreach 2,583 vs 2,123 scalar (39875); fused 2,564 vs 2,077 (39882); two cores +1.15% (39883); retained weights +12.4% to 1,831 (2 x 8); 64 x 1 +41.2%, failed exact parity.
- Frozen reference trainers, for context (compute is out of scope): PyTorch vision 1,198.00 at 32.36% MFU (40682), JAX vision 834.47 at 22.54% (40945), JAX input-stress 1,911.23, PyTorch input-stress reference 2,353.98 (40760).
- JAX with `--xla_gpu_deterministic_ops`: 200.30 anchors/s, p95 2.562 s; default CUDA kernels 820.09, p95 0.624 s (40484).

## 7. Exposed input cost, 1 - local/replay over matched blocks

| Stage | Case | Job | Mean (worst) | Worst p95 ratio |
| --- | --- | --- | --- | --- |
| Before rework | PyTorch W=32 C=32 1B HSDP: 952 vs 1,709 | 39168 | 24.5% wait | - |
| Before rework | JAX: 472 vs 850 | 39160, 39161 | 40% wait | - |
| 6f re-scored (6.5a) | PyTorch input-stress | 40037 | 1.39% (1.74%) | 1.015 |
| | PyTorch input-stress, blocking reaper | 40261 | 0.70% (1.01%) | 1.008 |
| | PyTorch vision | 40063 | 0.59% (0.95%) | 1.010 |
| | JAX input-stress | 40203 | 2.21% (2.38%) | 1.025 |
| | JAX vision | 40217 | 1.41% (1.59%) | 1.016 |
| 6.5d, C=4 U=8 | PyTorch vision | 41061 | 0.312% (0.603%) | 0.99721 |
| | JAX vision | 41081 | 1.251% (1.366%) | 1.01420 |
| | PyTorch input-stress | 41089 | 2.480% (2.672%) | pass |
| | JAX input-stress | 41091 | 2.435% (2.497%) | pass |
| | PyTorch input-stress, separate copy probe | 41110 | 1.843% (2.417%) | 1.00633 |
| 7b streaming vs local, W=8 | PyTorch vision | 41163 | 0.248%, CI -0.037 to 0.532 | pooled p95 461.239 vs 460.466 ms |
| 7c 3 x 8 slowest slot | PyTorch / JAX vision | 41186 / 41187 | 0.505% / 1.589% | 482.148 / 628.178 ms (local) |

Gates: goal below 2%, failure at 5%; throughput at least 95% of replay; p95 within 3%. Replay block-to-block variation: 3-20 ms in p95, 4.9-5.8% in rate.

## 8. Scaling (vision, 32 x 2, anchors/s per node unless stated)

| Backend | Q1 (1 x 8) | Q2 2 x 8 | Q3 3 x 8 aggregate, replay / local | Efficiency | Job |
| --- | ---: | --- | --- | --- | --- |
| PyTorch | 1,229.037 aggregate | local 2,336.874, streaming 2,333.539 (7b 41163); replay 2,288.656, local 2,280.715 (41061) | 3,452.656 / 3,436.348 | 93.64% / 93.20% | 41186 |
| JAX | 849.778 aggregate | replay 1,658.487, local 1,640.271 (41081) | 2,483.142 / 2,443.434 | 97.40% / 95.85% | 41187 |

Q2 local and streaming were 95.07% and 94.93% of twice the captured PyTorch Q1. Pooled p95 PyTorch 477.042 / 482.148 ms, JAX 618.633 / 628.178 ms. GDRDMA on every rail.

## 9. Cold start and resume, W=32, first update from verified environment readiness (gate 300 s, 270 s with margin)

| Backend | Cold | Resume | Jobs |
| --- | --- | --- | --- |
| PyTorch, before rework | 283.070 s | 344.739 s, then 312.173, then 286.963 with early preload | 39014; step 4 rework |
| PyTorch | 262.370 | 286.566 | 39182, 39184 |
| PyTorch | 248.13 / 246.82 | 291.49 / 290.73 | 40247, 40250 |
| PyTorch, selected trainer | 245.974 | 253.372 | 41096, 41101 |
| JAX | 266.222 | 288.457 (303.559 without the preparation limit) | 39116, 39122, 39118 |
| JAX | 244.117 | 288.548 | 39169, 39171 |
| JAX | 271.61 / 271.54 | 299.46 / 299.29 (0.54 s margin) | 40257, 40259 |
| JAX, selected trainer | 241.273 | 265.808 | 41103, 41109 |

Resumed first update is bitwise equal to the uninterrupted run in every row. JAX compile at resume: model init 20.972 s, update 27.924 s (39122). Cached executable load 15.39-15.96 s vs 73.30-73.64 s cold (40647).

## 10. Ceph stall and refill

| Job | Backend | Pause | Result |
| --- | --- | --- | --- |
| 38084 | PyTorch (slow trainer) | 900 s, 1,575 updates | 4 and 3 lookahead packs consumed, 0 pack waits, 20.50% exposed wait |
| 39172 / 39188 | JAX / PyTorch | 912 / 1,680 updates | 0 Ceph reads, 0 pack waits |
| 40240 | PyTorch | 911.09 s | 0 pack reads; 3 and 2 packs consumed |
| 40252 | JAX | 934.11 s | 0 pack reads; 4 and 2 packs consumed |
| 41163 | PyTorch, C=4 | 914.2 s | gpu05 refilled 8.805 GB in 41.93 s, gpu07 3.453 GB in 14.34 s at 250 MB/s per node; 346 health samples, no change |

Floors (7b forecast): W=32 archive window at least 223.5 s at 250 MB/s per node (242.7 s with 4.8 GB restore); lookahead of 30 min covers 1 pack at 256 anchors/s, 8 at 2,000, 17 at 4,000 (DESIGN).

## 11. Checkpoint overlap and publication (3 x 8, streaming, 500 MB/s job cap)

| Metric | PyTorch 41223 | JAX 41226 |
| --- | --- | --- |
| Publications | 2 | 2 |
| Worst cost at 30-min cadence | 0.213% | 0.040% |
| Publication p95 | 122.57 s | 147.72 s |
| Update p95 during publication | 502.60 ms | 631.48 ms |
| Combined Ceph rate, average / peak bound | 339.51-351.13 / 499.947 MB/s | 180.12-192.88 / 333.749 MB/s |
| Minimum ready lookahead | 3 packs | 6 packs |
| Data stall | none | none |

- Publication p95 117.376 s, longest update 0.784 s (37717) gave a 240 s lead in step 4. Production default `--signal=USR1@357` (2 x 147.72 + 0.63 + 60 = 356.1 rounded up (d)); gate for 30-min cadence is below 1%.
- Each backend has two uploads only, so "p95" is the slower of two. The earlier NCCL-timeout recovery took about 241 s (DESIGN revision 3). A 3 B model checkpoint is about 36 GB (12 x params).
- Real USR1 at end of allocation: 41192 (exit 0:0, update 13,619); chained resume 41195 (update 13,620); rank SIGKILL during 13,621; Step 5 witnessed USR1 at 332 s for a 330 s warning (39117).

## 12. Before-rework trainers (why Steps 4-6 failed), valid targets/s on the slowest rank unless stated

| Report / job | Device | Local | Streaming | Note |
| --- | ---: | ---: | ---: | --- |
| Step 4 PyTorch rework | 73,185 | 45,174 | 44,702 | 61.73% and 61.08% of replay; exposed wait up to 23.35% / 22.86% |
| Step 5 JAX | - | 17.1% of device | 17.6% | strict equal-count blocks infeasible |
| 39168 PyTorch retained weights | 85,752 | 47,786 | 47,146 | 24.46% exposed |
| 39160 / 39161 JAX processes | - | 21,487 | 21,421 | 56.4% of replay; wait 39.8% / 40.1% |
