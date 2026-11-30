# Pitfalls: detours of the robot-pretraining qualification (26-30 Nov 2026)

Format: Symptom, Root cause, Fix, Evidence. "R#" = root-cause labels in HANDOFF Step 6, "F#" = Step 6.5 findings.
Evidence cites job IDs or report names in `ServerMaintaining/validation/` (abbreviated `step6-*` etc.). "Inference" means not isolated by a test.

## A. Input path (Steps 3-6)

### 1. Timestamp/PTS demux per batch
- **Symptom:** Local input 952 (PyTorch) and 472 (JAX) anchors/s/node vs 1,709/850 replay, with CPU busy only 2-11% per NUMA domain.
- **Cause (R1):** On every episode-cache miss the planner demuxed every packet of every camera MP4 to rebuild the grid `i/fps`, which LeRobot v3 already guarantees. 447 full scans for 176 planner calls, about 229 MB read per update per node, 79% of planner CPU.
- **Fix:** Arithmetic addressing `frame_offset + i`, `frame_offset = round(from_timestamp*fps)`. Read each MP4 `moov` sample tables once at pack-prep time; off-grid files fall back to a stored timeline. Decoder selects by PTS equality and fails hard on mismatch. Never validate the Parquet `timestamp` column in the hot path.
- **Evidence:** profile 39151; step6-replan-probes (moov = full demux on 789/789 real MP4s; 0 mismatches over 880,422 anchors; 0.133 s vs 10.66 s); step6b-input (1,228,189 real anchors matched).

### 2. Per-lane caches and repeated metadata reads
- **Symptom:** Planning time scaled with lanes, not work.
- **Cause (R2):** Each lane had its own episode cache and missed 175 of 176 units; every lane re-read the same pack metadata.
- **Fix:** One node planner computes every device slice once from prepared, memory-mapped arrays shared by all workers.
- **Evidence:** 39151 (175/176 misses); step6-followup (processes cut planning round trip from 20.5 s to 2.16 s on gpu05, still a stop-gap).

### 3. Python objects and pickling of samples
- **Symptom:** Serialization in the trainer processes, not decode, limited throughput.
- **Cause (R3):** State and actions travelled as about 578 Python objects per anchor, pickled three times.
- **Fix:** Vectorized integer plans in shared memory; state/actions copied with `np.take` into ring rows; no pickling of decoded arrays or per-sample objects.
- **Evidence:** HANDOFF Step 6 R3; step6e-producer (26 tests, bitwise parity with the reader); step6b-input (5.4 M units/s planner).

### 4. Synchronous planning inside next_batch
- **Symptom:** Planning exposed 1.9-2.7 s per update (JAX) even after bounded plans.
- **Cause (R4):** One planning request in flight, issued inside `next_batch`; three stager socket RPCs per microbatch, one a telemetry snapshot.
- **Fix:** Planner runs 32+ microbatches ahead into a shared-memory plan ring; pack state and leases live in a shared-memory table, so the hot path makes no RPCs.
- **Evidence:** 39113 (2.662 s planning in 2.697 s lane reads); 38065 (63.1 ms/microbatch PyTorch); 39124 and 39138 (bounded plans only moved exposed wait 75.0 to 74.2% and 75.6 to 74.9%).

### 5. JAX host-side join and non-contiguous transfers
- **Symptom:** 102 ms per update spent assembling batches on the host.
- **Cause (R5):** Lane copy plus join, then non-contiguous per-device slices (accumulation makes shard slices strided, so jaxlib adds a rearrangement copy).
- **Fix:** Per-update slot per GPU in final layout; `jax.device_put(slot_view, device)` per local device, then `make_array_from_single_device_arrays`, one update ahead. Release the slot only after that shard's `block_until_ready`. Clear rows and masks beyond a slice's anchor count (stale True masks count as valid targets). In CPU tests force a copy: `device_put` aliases shared memory on CPU even with `may_alias=False`.
- **Evidence:** step6-replan-probes T2 (48/48 shards bitwise equal; 376 ms to 83 ms per update, CPU only, indicative); step6c-loops (bitwise on 8 CPU devices).

### 6. Host synchronization in the training loop
- **Symptom:** GPU idle between updates with a full ready-batch queue.
- **Cause (R6, R7):** JAX: blocking transfer, three `.item()` reads and a `synchronize()` per update; whole-step `lax.cond` copies its predicate to the host; `process_allgather` stop check every 8 updates. PyTorch: `all_reduce(valid).item()` before every forward; gloo stop check every 5 updates.
- **Fix:** Copy ahead on a side stream; valid counts from host masks, async all-reduce of `[count, stop]` for update u+k on a dedicated group; compute-and-select with `/max(count,1)` instead of `lax.cond`; supervisors agree on a stop update over bond1 TCP and publish it in shared memory; metrics read k updates late; `gc.freeze()` after setup.
- **Evidence:** HANDOFF Step 6 R6/R7; step6c-loops (stop update 9 agreed; empty update leaves state, count and PRNG unchanged); 6d traces (0 D2H copies and 0 syncs inside updates).

### 7. Dispatch-bound PyTorch trainer
- **Symptom:** 2x8 PyTorch input-stress scaled at 0.771 with 60.1% kernel busy.
- **Cause (R8):** One logical core per rank; scalar AdamW (`foreach=False`); eager FSDP2 hooks. Rank 14 of 39152: forward+backward+AdamW used 463-525 ms CPU wall for 205 ms of GPU work.
- **Fix:** Two physical cores per rank in the layout; `foreach`/`fused` AdamW; retained unsharded weights when memory fits. These are trainer choices, outside the template scope.
- **Evidence:** 39152; 6d jobs 39875 (foreach 2,583 vs 2,123 scalar), 39882 (fused 2,564 vs 2,077), 39883 (two cores +1.15%), 40020 (0.771).

### 8. Replay "ceilings" that synchronized every update
- **Symptom:** Local-vs-replay comparisons said the input path was the limiter; targets were set against a dispatch-latency number.
- **Cause (R9):** Replay synchronized every update; the toy model read a 7x7 pixel subsample (23 tokens per anchor).
- **Fix:** Re-measure ceilings with the sync-free loops before any end-to-end run (device replay, device feed, host capacity). Add a full-frame vision profile as a second load generator.
- **Evidence:** 39168, 39160, 39161 (synchronized references); step6d-ceilings (job 40020).

### 9. Reader capacity measured without planning, one lane at a time
- **Symptom:** Step 3 projected 8,612 valid anchors/s per node; real local input reached 952 and 472.
- **Cause (R10):** The benchmark excluded planning and timed lanes serially.
- **Fix:** Measure capacity with all four NUMA domains running at once into null consumers, with planner on, at the paced target; require 1.3x the highest ceiling.
- **Evidence:** step3-reader (jobs 37700, 37703, 37706); step6e-producer (job 40035); step6.5c (job 41028).

### 10. C=32 with one unit per microbatch
- **Symptom:** A 1,024-anchor global batch drew from only 32 episodes (high sample correlation).
- **Cause (F4):** Chunked mode was chosen for decode amplification, with U=1 unit per GPU microbatch.
- **Fix:** U units of C anchors per microbatch with U*C = microbatch size. Default C=4, U=8, nine workers per NUMA domain. Choose C and U by validation loss.
- **Evidence:** step6.5c job 41028 (C=4 gives at least 4,890.9 anchors/s/node, 0 empty acquisitions at the 1,600.15 pace); C=1 reached 768.0 (4 workers/domain, 908 empty acquisitions) and 1,587.2 (9 workers, 143 empty).

### 11. DistributedSampler or WebDataset splitter on node-owned shards
- **Symptom (design rule):** Silent data loss.
- **Cause:** A rank-splitter on top of host-owned packs discards the other ranks' share.
- **Fix:** Partition exactly once, at pack assignment (LPT balancing, per-node disjoint slots). No rank splitting after that.
- **Evidence:** DESIGN Stage 2; step2-core (disjoint-slot and exact-pass-coverage tests passed).

## B. Staging and storage

### 12. zstd wrapping of already-compressed media
- **Symptom:** Extra decompress pass and double scratch for no gain.
- **Cause:** AirDream TARs hold H.264 MP4 and Parquet.
- **Fix:** Stage TARs as-is; read members by offset from the verified local TAR. Administrator ruling, 26 Nov.
- **Evidence:** zstd level 1 saved 0.21% on a MolmoAct2 pack (DESIGN revision 3 table).

### 13. Ceph copy throughput mis-measured as a sum of serial passes
- **Symptom:** "Copy-through-ready" of 80 and 75 MiB/s.
- **Cause:** 275.77 MiB divided by copy+fdatasync (1.35/1.50 s) + separate `sha256sum` (1.27/1.30 s) + unpack (0.81/0.86 s). A single 4 MiB-block read ran 320-340 MiB/s.
- **Fix:** One fused pass per pack: 16 MiB sequential reads, in-process SHA-256, write to `.partial`, fdatasync, rename. `posix_fadvise(DONTNEED)` on the source. Report bulk read, verified-pack and per-node rates separately.
- **Evidence:** job 36593 (DESIGN revision 3); step3-reader staged and verified at 416.2-427.8 MB/s.

### 14. Ceph load gates that fail on noise
- **Symptom:** Two-node staging failed a +/-10% gate (16.22% deviation) and a 300 MB/s retry stopped in warmup on p99 176.7/190.4 ms.
- **Cause:** p99 and per-node variance used as hard gates on a shared EC pool whose OSDs sit on the training nodes.
- **Fix:** Administrator ceilings instead: 500 MB/s per node, job `min(N*500, 0.33*designed capacity)`; stager halves its rate when 30 s p95 of 16 MiB reads exceeds 3x quiet p95, recovers 10% of cap per 30 s. p99 is a diagnostic.
- **Evidence:** jobs 37308, 37312 (step1-baselines); quiet 16 MiB p50/p95/p99 16.11/26.88/31.67 ms, job 37301.

### 15. 4 Slurm CPUs starving NCCL proxies (1.80x)
- **Symptom:** A concurrent pack copy slowed a 25 MiB all-reduce 1.80x (1.111/1.918/1.973/1.053 ms for quiet/copy/copy/quiet).
- **Cause (inference, never isolated):** 4 CPUs shared by two ranks, NCCL proxy threads and a copy process that read the pack twice, hashed it and fsynced.
- **Fix:** Reserve 2-4 bond1-local physical cores for the stager and pin it; one fused pass. Re-test on full nodes did not reproduce a large slowdown.
- **Evidence:** job 36593 (4 CPUs); step1c 37321 (0.038% dedicated / 0.042% shared, but on the PCIe-limited gpu05+gpu06 pair); healthy pairs: 37567 (1.598% / 3.698%), 40276 (2.76% / 3.03%). Prefer dedicated cores.

### 16. Scratch grant too tight, wrong request for the plan
- **Symptom:** Job rejected after bootstrap; run index and staging did not fit.
- **Cause:** Bootstrap metadata consumes part of the `--tmp` grant; prolog default is 50 GiB when `--tmp` is omitted.
- **Fix:** Size `--tmp` for env + code + weights + `(W+L+S)*p95 pack` + 5-10% prep arrays + checkpoint space + decoder cache + 5% headroom. Pin to the actual grant, not the request.
- **Evidence:** attempts 41121, 41128 (48 GiB pin rejected; 49 GiB used); 41192 passed with 49 GiB.

### 17. Orbax needs a shared directory
- **Symptom:** Orbax finalization expects a directory all writers see; node scratch is not shared.
- **Fix:** Replica-0 indexed shards: each process writes its addressable `replica_id==0` shards plus a per-node index; restore assembles on the target sharding. Publish `tar | zstd -1` per node, upload to an immutable attempt path, commit by manifest rename.
- **Evidence:** step5-jax (Orbax 0.11.24, JAX/jaxlib 0.6.2; recovery PASS_BITWISE, job 39122 vs 39116).

## C. Launch, scheduler and cluster

### 18. torchrun elastic agent and SIGUSR1 / `--signal` B: prefix
- **Symptom:** End-of-allocation signal killed the process or never reached the workers.
- **Cause:** `--signal` with `B:` goes to the batch shell only; without it, to step tasks. The elastic agent handles SIGTERM/INT/HUP/QUIT, not SIGUSR1, whose default action terminates.
- **Fix:** Template supervisor owns signals and starts workers directly. Submit `--signal=USR1@L` without `B:`. L = publication p95 (or 2x for in-flight + final) + update times + 30 s KillWait + margin.
- **Evidence:** job 39117 (USR1 witnessed at 332 s); 41192 (real USR1, exit 0:0). Leads: 240 s from p95 117.376 s (job 37717); 357 s (41223 p95 122.57 s, 41226 147.72 s). Default 600 s warning.

### 19. `--mem` above MemSpecLimit and the 24/14/24/14 core split
- **Symptom:** `--mem=900G` could not be granted; plans assumed 24 usable cores per NUMA domain.
- **Cause:** `MemSpecLimit=262144` MiB leaves 769,456 MiB per node; `CoreSpecCount=20` sits in NUMA 3, leaving 24/14/24/14 physical cores (152 logical CPUs).
- **Fix:** `--mem` at most 740G (examples use 720G), never `--mem=0`. The 14-core domains set input capacity; one producer per domain with its own decode workers.
- **Evidence:** DESIGN revision 4 table; exclusive jobs recorded 152 CPUs (step4-pytorch).

### 20. gpu06 PCIe Gen4 x1 link limiting NCCL
- **Symptom:** 2x8 all-reduce on gpu05+gpu06 at 9.71 GB/s (threshold 100). GDR from GPU A4: 1.76/1.79 GB/s.
- **Cause:** Switch link 0000:a2:00.0 to 0000:9d:10.0 above GPU 0000:a4:00.0 trained at x1 (supports x16).
- **Fix:** Excluding A4 gave 127.79 GB/s with 14 ranks (diagnostic only); provider power cycle did not help; later requalified at x16 (80 of 80 addresses). Check `LnkSta` vs `LnkCap` before any 2x8 benchmark.
- **Evidence:** 37303, 37318, 37344, 37350, 37432; step7a 40269 (x16), 40270 (144.00/138.80 GB/s). gpu04 mlx5_3 runs x8 (not measured).

### 21. Cross-cohort bond1 TCP and rendezvous port
- **Symptom:** gpu04+gpu07 NCCL bootstrap timed out after 210 s; later a 2x8 attempt timed out before timing.
- **Cause:** Provider ingress blocked new TCP connections to gpu05-gpu07 on ephemeral ports 32768-60999 (fixed by rule change); the second attempt used a port below that range.
- **Fix:** Pick the rendezvous port inside 32768-60999, derive it from the job ID, test by binding, and run a peer echo before init.
- **Evidence:** 37071, 37073, 37074 (failed), 37097/37098 (30/30 pass); 6d first attempt, then job 40020.

### 22. Step resources inside an allocation
- **Symptom:** Archive publication step refused after training exited; a dependent job's memory request refused; "Requested nodes are busy" on a targeted step.
- **Fix:** Publish archives in the same step as training. Give bootstrap and training steps explicit memory inside the allocation (6 GiB + 32 GiB inside 40 GiB per node worked). Run reference and scaled measurements as steps of one allocation (7c ran Q1 in the same step as Q3).
- **Evidence:** 37994, 41193 (refused), 41195 (passed), 41183 (diagnostic).

## D. Measurement and gates

### 23. JAX nondeterministic autotuning across hosts
- **Symptom:** Parameter and optimizer digests differed in the first local arm while IDs, masks, PRNG and cursors matched; a node logged an autotune warning and never initialized NCCL.
- **Cause:** Hosts or arms compiled separately with different autotune choices; replay/compare ran without the flags `cold`/`resume` set. `--xla_gpu_deterministic_ops` bypassed fused-GEMM autotuning (200.30 vs 820.09 anchors/s/node). Sharded autotuning conflicted with rank-zero executable sharing.
- **Fix:** Compile once ahead of time with explicit shardings; autotune on the executable producer only; share one cached executable; compare executable fingerprints across hosts and fail before the first collective.
- **Evidence:** 40217, 40237 (open), 40042 (stall, unconfirmed); fixed in 40647 (cold compile 73.30-73.64 s, warm load 15.39-15.96 s); 40279, 40484, 40627.

### 24. Zero-tolerance p95 gate and wait bounds counting queued compute
- **Symptom:** Five comparisons that lost 0.6-2.4% to replay were failed.
- **Cause:** Gate required local p95 <= replay p95 while replay alone varied 3-20 ms between blocks. JAX wait bound summed transfer waits that overlap queued compute (99.05%, 147.16%) while throughput loss was 1.4-2.2%.
- **Fix:** Gate on exposed input cost = 1 - local/replay over matched blocks; p95 within 3% of the paired arm; wait times for attribution only.
- **Evidence:** 6f jobs 40037, 40063, 40203, 40217, 40261; step6.5a (re-scored: 0.59-2.21% mean, p95 ratio 1.008-1.025).

### 25. Pointwise bf16 loss-curve gate
- **Symptom:** Every kernel change failed by 3-7x tolerance: foreach/fused AdamW (+14.6/+15.7%), regional compile (+14.8%), 64x1, cuDNN attention (+25.1%), bf16 LayerNorm (+2.9%), input-stress blend (2.13x).
- **Cause:** Rounding differences grow along the trajectory; no two-seed noise baseline was measured first.
- **Fix:** Require bitwise equality only between arms that run the same trainer program (data path, checkpoint, resume, launch). Model numerics belong to each project.
- **Evidence:** 40470, 40480, 40640, 40822/40877 (3.963x), 40891/40895 (5.299x), 40702/40760 (4.670x); HANDOFF Closure plan; 6.5b rev 6 envelope still rejected most.

### 26. Serial long job lists and 10-15 min tests
- **Symptom:** About 30 jobs of 20-45 min on gpu05-gpu07 while gpu02-gpu04 idled; about 15 more queued after 8 h.
- **Fix:** 2-min paired A-B-B-A blocks with a CI stop rule; W=8 for throughput; one allocation per question set; one job and one retry per item, retry needs a new hypothesis.
- **Evidence:** HANDOFF Closure plan; per-block paired SD 0.23-0.26 pp with 40 s blocks (41061, 41089); sibling nodes in the pool were free.

### 27. GPU-class jobs under 40% utilization are cancelled
- **Symptom/rule:** GPU-class jobs of 30+ min with valid weighted 15-min GPU average below 40% are cancelled.
- **Fix:** Run reader-only and staging-only tests as CPU class (zero GPUs, or one GPU requested on the `lab-submit` command line). A zero-GPU whole-node request needs explicit administrator authorization.
- **Evidence:** CPU-class jobs 40035, 41028 (whole node, 152 CPUs, 0 GPUs); step 3 jobs 37700, 37703, 37706.

### 28. Gains measured alone, never combined; geometry changes judged by bitwise parity
- **Symptom:** Individual gains (+21%, +12.4%, +41%) never merged; 64x1 rejected for not matching 32x2.
- **Cause:** Different microbatch geometry changes summation order, so bitwise equality is impossible by construction.
- **Fix:** Fix the batch geometry per comparison; judge numerics changes with the project's own criterion.
- **Evidence:** step6d-ceilings (64x1 +41.2% input-stress, failed exact parity; retained weights +12.4% to 1,831).
