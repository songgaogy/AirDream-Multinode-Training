# Testing protocol: measuring input-path overhead correctly

Scope: data loading, staging, input pipeline, checkpointing, resume and communication. Model compute efficiency (kernels, attention, MFU) is out of scope; reference profiles are load generators.
Source: HANDOFF "Short steady-state test protocol" (rev 8), Closure plan, step6.5a and 6.5d reports. Evidence for each rule is in pitfalls.md.

## 1. Order of work

| Step | What | Where | Why |
| --- | --- | --- | --- |
| 1 | Correctness on CPU fixtures: sampler, cursors, leases, bitwise parity | gpu01 CPU, or CPU-class job | Cheap; answers correctness questions without whole-node cost |
| 2 | Trainer ceiling: device replay of a few immutable GPU batches, no host sync per update, acquisition drained | 1 x 8, then 2 x 8, GPU class | Replay that syncs every update measures dispatch latency, not the ceiling |
| 3 | Device-feed ceiling: synthetic host rings into a trivial consumer | same allocation | Separates transfer from compute |
| 4 | Host capacity: all NUMA domains at once, null consumers, planner on, paced at the target | whole node, CPU class, zero GPUs (needs administrator authorization) | Reader-only tests must not run as low-utilization GPU jobs |
| 5 | End-to-end paired comparison: replay vs local input, then streaming | 2 x 8 whole nodes, healthy pairs | Only worth the cost if host capacity exceeds the trainer ceiling by the margin |
| 6 | Lifecycle: cold start, resume, 900 s stager pause, checkpoint overlap, USR1, rank kill | one allocation per question set | Durations are the metric, so these are not shortened |

Required margin: slowest NUMA domain sustains at least 1.3 x the highest ceiling, scaled to the node, with the ready-batch queue never empty. In this project: 3,358.119 anchors/s/node (6d), later 1,600.15 for the vision pace.

## 2. Fix the question, pin everything else

- Pin batch profile, `W`, `L`, `S`, `C`, `U`, worker counts, Ceph caps, parallelism and microbatch geometry. Change one variable per comparison.
- Default batch profile: three camera roles, history offsets -4 and 0 ticks at 30 Hz (converted to time for 15 and 20 Hz), state at anchor, 16 future action slots, 224 x 224 uint8.
- Use `W = 8` for throughput comparisons (about a quarter of the staging of `W = 32`; decode cost does not depend on `W`). Use `W = 32` only for startup, resume, pause and stall tests.
- Run on healthy, matched nodes: check PCIe `LnkSta` against `LnkCap` first; 2 x 8 all-reduce at 256 MiB must exceed 100 GB/s with GDRDMA on every rail (see hardware.md for the gpu04 and gpu06 history).

## 3. Warmup

1. Load compiled programs from the staged cache; fill the rings before warmup starts.
2. Warmup ends when the rate over each 10-update window differs from the previous window by less than 2% for three consecutive windows.
3. At least 10 updates; cap at 60 s.
4. Record compilation, startup, first window and checkpoint publication separately, never inside timed blocks.

## 4. Timed blocks

| Rule | Value |
| --- | --- |
| Block length | About 15 s, sized by update count: about 32 updates (vision profile), about 60 (input-stress) |
| Block boundary | Synchronize device completion: CUDA events (PyTorch) or `block_until_ready()` (JAX) |
| Matching | Blocks at the same position in each arm cover the same samples, cache state and RNG; training comparisons also match model and optimizer state |
| Order | A-B-B-A: replay T0, local T1, local T2, replay T3, two blocks per trial (about 2 min of timed work) |
| Timed work | No evidence hashes, fingerprints or host copies of device metrics; run correctness checks in separate untimed runs |
| Attribution | If ambiguous, capture a separate 3-5 update trace on the slowest rank only |

Why short blocks suffice: block rates vary 4.9-5.8% because blocks cover different samples, but the paired difference on the same samples has a standard deviation of only 0.23-0.26 percentage points in 40 s blocks (41061, 41089). Pairing, not block length, gives the precision. At about 15 s, SD rises to about 0.4 pp, about 0.2 pp over four pairs (estimate in the planning session).

## 5. Metrics

| Metric | Definition |
| --- | --- |
| Useful rate | Valid anchors/s per node on the slowest rank (valid action targets/s is secondary; about 417 per default-profile anchor) |
| Update time | p50 and p95, taking the maximum across ranks per update; pool all updates of an arm for p95 (two cycles give at least 120 updates per arm) |
| Exposed input cost | `1 - local rate / paired replay rate` over matched blocks: replay block i (T0) vs local block i (T1), and local (T2) vs replay (T3). This is the gate value |
| Attribution only | Host-ring block time, device-transfer waits. With asynchronous dispatch they overlap queued compute and can exceed wall time (99% and 147% with 1.4-2.2% real loss) |
| Context | Ready-pack, plan and ready-batch queue occupancy; CPU per NUMA domain; GPU utilization; Ceph MB/s; NVMe utilization; RSS, shared memory, page-cache residency of window packs |

## 6. Stop rule

1. Run one A-B-B-A cycle. Compute the mean paired difference and its 95% confidence interval.
2. Stop when the interval lies entirely on one side of the decision threshold, or entirely within +/-1%.
3. Otherwise add one more cycle, only one. A comparison takes about 2 min in the usual case and at most about 4 min.
4. If still ambiguous, report the next discriminating experiment instead of continuing.

## 7. Decision gates

| Gate | Pass | Source value |
| --- | --- | --- |
| Exposed input cost | Below 2% (goal); fails at 5% | 6.5d: 0.312% and 1.251% vision; 2.48% and 2.44% input-stress (accepted under the 5% line) |
| Throughput | At least 95% of paired replay | minimum paired 99.397% (41061), 98.634% (41081) |
| Tail | Worst p95 within 3% of the paired arm's worst p95. Never zero tolerance (replay alone varied 3-20 ms between blocks) | 0.99721, 1.01420 |
| Parity | Arms running the same trainer program are bitwise identical in sample IDs, masks, input values, cursors and updates | 6.5d first and final states exact |
| Host capacity | At least 1.3 x highest ceiling, queue never empty | 41028: 4,890.9 at C=4 vs 1,600.15 |
| Scaling | `Q_N / (N x Q_1)` at fixed work per GPU, at least 0.9 | 93.64% (41186), 97.40% (41187) |
| Resource budget | Stay inside CPU, memory, scratch and Ceph caps | |

- Never compare bf16 loss curves pointwise; rounding differences grow along the trajectory and reject every kernel change. Trainer-numerics changes are out of scope for the template; projects validate them with their own criteria.
- Changes to data path, checkpointing, resume or launch must keep arms bitwise identical.

## 8. Lifecycle test definitions

| Test | Procedure | Gate |
| --- | --- | --- |
| Cold start / resume | W=32; resume restores the committed generation and restages window; prep runs in first-use order parallel to verification | First update within 300 s of verified environment (at least 30 s margin); resumed IDs, masks, first update match the uninterrupted run |
| Stager pause | Prelude fast-forwards the sampler cursor (no training) near a window refill; warm up on real input; stop staging 900 s; record first consumption from lookahead, refill time and bytes, backoff | Zero pack waits, zero requested bytes during pause (914 s, 41163) |
| Streaming | Stager reads at per-node ceiling while lookahead fills, then follows consumption; compare with local A-B-B-A | Ceph within caps, health unchanged, no data stall |
| Checkpoint overlap | A steady state, B starts async save then compress then upload at block start; keep timing until upload ends; report rate cost over the whole publication window | Below 1% at 30-min cadence, no data stall, combined Ceph rate within job cap |
| Signal lead | Set from measured publication p95 and put in launcher defaults | 357 s from p95 147.72 s |
| Failure drills | Bad pack digest, Ceph stall longer than lookahead, pass spanning two allocations, scratch full on one node, rank killed mid-update, failed upload, port collision, restart in a different allocation, JAX executable fingerprint mismatch (fail before first collective) | No partial generation ever eligible; resumed IDs and updates match |
| Stop rules for Ceph tests | Administrator watches `ceph -s` and `ceph osd perf`; stop on service disruption, sustained I/O stalls, new `SLOW_OPS` or an OSD down/out | |

## 9. Job organization

- One allocation per question set: every comparison that shares staged data or a compiled program runs in one allocation, one after another, so staging, NCCL setup and compilation are paid once. Keep each job within 60 min of wall time.
- Each item gets one job and at most one retry, and a retry needs a new hypothesis. Run competing benchmarks sequentially; do not hold idle nodes.
- Use the free nodes: do not queue everything on one cohort while others idle.
- Request the shortest `--time` that fits. Reader-only or staging-only tests: CPU class. GPU-class tests under 30 min avoid the 40% utilization rule.
- Run `lab-submit --test-only` forecasts before expensive allocations (used for 6f, 7b, 7d).
- For JAX, compile once ahead of time, feed replay and local arms the same executable, record its fingerprint and first-input hashes, and compare fingerprints across hosts.
- In CPU tests of JAX transfers, force a copy (the CPU backend aliases shared memory) and poison released slots to prove no later read sees them.
- Compute the loss-noise envelope of the frozen configuration once (two seeds) and reuse it for every candidate, if a project uses a loss criterion at all.

## 10. Report format

Per step: JSON with `step`, `date`, `git_or_package_version`, `job_ids`, `nodes`, `config`, `commands`, `results` (one entry per block), `decision`, `open_issues`, `admin_requests`; plus a summary of 20 lines or fewer. Record command, result and Job ID for every check; confirm Slurm terminal state and exit code, `SUCCESS`, archive checksum and job status. Never put credentials or full environment dumps in archives or logs.
