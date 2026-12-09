# Rust and lab collection performance plan

Measure the installed Windows game and the Linux lab independently. For the game, aim for more completed search trajectories within the existing turn allowance and lower response and frame-time tails. For the lab, aim for **15% less wall time through accepted collection** with 320 PPO games and the current teacher workload. That would be about **92–95 s** against the two g2090 export samples. Then test whether the saved time can support **40 or 48 teacher training games** while collecting the same 320 PPO games.

The speed comparisons keep the model, rules, feature schema, reward, search settings, opening and cotton sampling, and PPO behavior probabilities fixed. Use the committed lab recipe for each comparison. Test a higher teacher table count separately because it changes the pool of training examples.

## Implementation and Windows results

The changes remove the unused ordinary CPU tensor serialization, batch teacher logit checks by candidate width, release teacher CPUs before finalization when the queue is empty, and let ordinary publishers prepare fresh PPO data from the checked family they just sealed. The cold replay path still verifies stored bytes. The Linux CPU allocator now visits physical cores before SMT siblings within the available affinity mask. The lab recipe remains at **32 teacher training games** and four held-outs when due.

| Matched workload | Control | Candidate |
| --- | ---: | ---: |
| Windows fixed-count search, Rust allocation traffic across six roots | 1.676 GB | 1.452 GB |
| Windows fixed-count search, median paired wall-time change across 24 pairs | | Within 0.1% |
| Local mixed collection, median wall time across three runs | 36.12 s | 34.95 s |
| Local ordinary replay read and validation, median summed worker spans | 13.76 s | 0.78 s |
| Local ordinary replay preparation, median summed worker CPU time | 21.55 s | 4.95 s |

The Windows native worker completed 16 searches per arm across the 4/8/10/12-second allowances, three K profiles, and continuation and debt cases. Ten fixed-count taped traces matched. The new Rust path constructs each legal choice once, keeps the same semantic order, and copies ONNX output directly into owned result rows. The Windows build reduced Rust allocation traffic by **13.4%**. The single timed sweep completed 29,975 trajectories in the control and 28,525 in the candidate. The timed sweep ran under varying local load, and the two matched Unity turns per arm gave mixed delivery and frame timings. The candidate stays in the disposable player. [Installed worker baseline](../artifacts/rust-performance-20261113/windows-baseline/windows-native.json), [fixed-work summary](../artifacts/rust-performance-20261113/summary.json), [matched Unity baseline](../artifacts/rust-performance-20261113/windows-baseline/unity-run/unity-matched.json), [matched Unity candidate](../artifacts/rust-performance-20261113/windows-candidate/unity-run/unity-matched.json).

The local collection probe used **12 PPO games, four teacher games, eight CPU slots and 64/24 search quotas**. Each pair admitted 3,374 PPO rows and 117 teacher labels with matching behavior, feature and teacher-label digests. The median paired wall-time improvement was **3.2%**. Two pairs improved and one slowed by 2.3%. All 12 candidate PPO shards used publisher-side preparation. The four teacher tables finished far enough apart to check individually in the mixed runs. A separate probe submitted their 117 real labels together. Across eight comparisons per arm, median verification fell from **182 ms to 137 ms**, and the new path used three policy batches. The mixed probe uses Windows and fixture weights. Linux throughput, GPU verification tails and the 15% target remain unmeasured. [Frozen protocol](../artifacts/rust-performance-20261113/collection/protocol.json), [local comparisons](../artifacts/rust-performance-20261113/summary.json), [clustered logit checks](../artifacts/rust-performance-20261113/clustered-teacher-logits.json), [queue and batching regressions](../tests/RustBackendLab/test_collection_overlap.py).

The benchmark entry points are [profile-rust-windows.py](../scripts/benchmarks/profile-rust-windows.py) and [profile-rust-collection-local.py](../scripts/benchmarks/profile-rust-collection-local.py). The lab continuation rebuilds the detached CPU workers when their pinned sources change. A lab-side rollout can compare the existing 320 PPO and 32 teacher workload before testing alternate scheduling parameters.

## What the current measurements show

### g3140: ordinary games played inside the CPU worker

At g3139 the lane loop cost 1,731 of about 3,150 ordinary core-seconds per iteration: 507 Python↔Rust round trips per game, plus per-decision JSON, hashing and freezing in Python. From g3140 the CPU collector plays each eligible game in one call, using each seat's own Python RNG state. Rows go through the unchanged append path, and the publisher's draw-replay audits are unchanged. On the laptop the lane time per game fell from 2.3–3.2 s to 0.5–0.7 s, with identical rows on all 618 parity decisions. `BRASS_ORDINARY_AUTOPLAY=0` restores the Python loop. Details are in [STEP9_ORDINARY_AUTOPLAY.md](../ai-research/training/performance/STEP9_ORDINARY_AUTOPLAY.md).

### g3270: teacher tables never wait; 40 tables

In g3264–g3269 a teacher table took 54–65 s, of which 10–22 s was blocked writing turns to the trainer. The long waits were simultaneous: all tables stopped for 3–16 s, three or four times per collection, and resumed within half a second of each other. So the trainer process as a whole had paused. Most likely that was a full garbage collection over large long-lived trees.

Four code-only changes take this off the search workers:
- **Output.** A streamed CPU table writes to an unlinked `/dev/shm` file that a thread tails, with an unbounded event queue (`BRASS_TEACHER_SPOOL=0`).
- **GC.** Collection freezes the existing GC heap and times every collector pause in `collection_gc` (`BRASS_COLLECTION_GC_FREEZE=0`).
- **Admission.** Tables are admitted while the last ordinary games finish (`BRASS_TEACHER_TAIL_ADMISSION=0`).
- **Memory.** Label caches drop their views, and value states are cached as float32 arrays.

The recipe part, adopted with `--teacher-revision`, runs 36 + 4 validation tables every iteration. Details are in [G3270_TEACHER_STEPS_2_3.md](../ai-research/training/generation-notes/g3000-g5999/G3270_TEACHER_STEPS_2_3.md).

### g3170: publisher decode and pre-issued shared leases

With autoplay, g3168–g3169 collection was bound by the teacher tables. Ordinary lanes were busy about 11% of the time and waited on publishers, which took about 2.6 s of CPU per game; most of a 0.3–0.9 s shared write was waiting for the parent's allocation reply and a second CPU ticket. The publisher now parses each unchanged history event, board field, player and choice list once and reuses its exact canonical bytes for seals and the replay encoding, with results byte-identical to the plain formulas (1.6 s to 0.3 s per game on the laptop). The parent issues each game's shared lease with the job, and the lane writes it inside its game's CPU ticket. `BRASS_SHARED_ROWS=0` and `BRASS_PREISSUED_LEASES=0` restore the old paths. Details are in [G3170_PUBLISHER_LEASES_RATING.md](../ai-research/training/generation-notes/g3000-g5999/G3170_PUBLISHER_LEASES_RATING.md).

### g2880: search-value lambda .95

From g2880 the search-value head fits λ-returns with λ=.95 (was .8 since the 32-wide head refresh). The change is adopted once with `--update-search-lambda` (`training_revision_g2880`), and the setting persists. The run was at Stage C, w=1, trunk scale 1, and keeps that stage, its head, optimizer, teacher labels and beta. No buffer retires: every fit recomputes each buffered game's targets from its stored per-turn utility, root bootstrap and final utility at the current λ. Dedicated held-out games score realized utility-to-go, which does not depend on λ. With λ=.95, a target leans less on root bootstraps from older heads (weight .05 instead of .2 per step). The stage machine accepts only .8 → .95, and the signature transition refuses a revert. An interrupted iteration at the switch is journalled under `configuration-history/search-lambda-NNNN`. [g2880 export](../results/joint7-v11-2-g1190-restart-3-g2880-20261116T203152003541Z).

### Lab crash at g2832: slow exit of a killed teacher worker

The run stopped while collecting g2832. A teacher table had finished and passed verification. Python then killed its worker process, as it does for every table, and waited 5 s for it to exit. The process was not reaped in time, so `TimeoutExpired` failed that table, the teacher collection, and the cancelled ordinary collection behind it. Nothing in the evidence shows a worker error. Iteration 2830 had `cleanup=75.5s` and a 62 s lane start, which points to lab I/O or memory pressure slowing the kernel's teardown of the killed process. The worker now gets up to 120 s before a table fails (`EXIT_GRACE_SECONDS`). Each table records `worker_exit_seconds`, the teacher phase summary reports p50, max and the count over 5 s, and the log prints a line when any exit took longer than 5 s. [qualification evidence](../results/rust-lab-qualification/20261116T122655870961Z-20261116T070216449130Z-on-training-617ccbc3-ae3d53f7/evidence/qualification.json).

### Lab results through g2682: back to the g2600 PPO code

The rollback was slower. PPO time over iterations 2654–2681 had a median of **58 s** and a mean of 78 s, with 13 of 28 iterations above 60 s and a peak of 136 s. Under the g2600 code (2600–2653) the median was **40 s** and the mean 48 s. Most rollback spikes were not in the teacher term (for example, 2668–2671 took 105–132 s with term 1.1 s). The diagnostics in iterations 2678–2681 point to the restored CPU preparation instead:
- **Worker time:** 35–66 s.
- **Trainer wait on batches:** up to 34 s.
- **Full Python GC:** occasionally 8 s.

The g2600 code avoids this with shared-memory batches and inputs admitted once. At g2682, `ppo_preparation.py`, `teacher_term.py`, `updates.py` and `history.py` return to the exact g2600 code, and the diagnostic-only step timing and GC watch are removed. The g2600 teacher-term spikes (28–42 s in about a third of iterations) are still unexplained. [g2682 export](../results/joint7-v11-2-g1190-restart-3-g2682-20261116T021651992454Z).

### Lab results through g2654: PPO code rolled back to g2280–g2400

The g2600 fixes made typical PPO faster, about **31–35 s**, but not stable. The teacher term still spiked to **28–42 s** in 17 of 48 iterations. In iteration 2653, about 8 of 46 PPO steps each took about **+0.85 s**, while the median step was normal (0.28 s). So a subset of steps is slow, not the whole pass. Ruled out:
- **GPU memory:** peak 2.8 GB.
- **Label width:** decisions have at most 437 legal actions, so a step is at most about 42k cells.
- **General GPU contention:** fixed-work validation and policy passes were unchanged in slow iterations.
- **Chunking:** one forward per step still spiked.

The spikes began with the g2400 PPO code. They were absent in 2280–2399 (teacher term p90 4 s). The separate `freeze_values`/staging bimodality (about 3 vs 12–16 s) dates back to at least g2150 and is unrelated. [g2654 export](../results/joint7-v11-2-g1190-restart-3-g2654-20261115T222935284220Z).

At g2654, `ppo_preparation.py` and `teacher_term.py` return to the exact g2280–g2400 code: RAM-file transport, worker-side admission, and per-row teacher targets. The g2400–g2600 recipe code (cotton network, T1.3 openings, scales, PPG floor) is unchanged. Diagnostic-only additions, which do not change the update:
- `teacher_phase.term.timing` splits each step into: GPU work queued before the term, made explicit by one synchronize the term already waited on; forward; backward with the norm sync; and apply. It also records main-thread CPU, GC pauses and the five slowest steps' rows.
- `actor.gc` records Python cyclic-GC pauses over the whole PPO update.

If spikes continue, these fields show which part they are.

### Lab results through g2600

Mean PPO time rose from **50.2 s** (2280–2399) to **57.1 s** (2470–2599); the median went from **47.1 s** to **52.6 s**. The teacher term explains it: it correlates 0.91 with PPO time and is bimodal, **1.4–3.6 s** in some iterations and **20–31 s** in others (before g2400: median **3.0 s**). The bounded-padding branch (one step over 32,768 cells, about 342 choices for 96 rows) split each step into width-sorted chunks and re-ran the launch-bound encoder forward/backward per chunk. Whether an iteration was fast or slow depended on whether its label pool held wide rows, which is why slow and fast iterations came in runs. The rest of PPO did not get slower: PPO minus the teacher term averaged **46.9 s** before and **45.6 s** after. Batch transport improved, with worker time **36 → 19 s**, wait **8.1 → 1.4 s** and transfer **5.9 → 1.4 s**. Main-thread staging grew **9.6 → 18.9 s** (median), because the new single admission re-hashed every sealed row's actions and re-checked selectors on each value-only view on the main thread. `freeze_values` rose **4.2 → 6.5 s** (median) for the same reason. [g2600 export](../results/joint7-v11-2-g1190-restart-3-g2600-20261115T165747002789Z).

Fixes at g2600:
- The teacher term goes back to one padded forward per step, keeping the single target upload and input audit.
- Staging admits only unsealed rows. Sealed rows, and value-only views of sealed rows, were fully admitted (shapes, finite arrays, selectors) when sealed, so they skip both the re-hash and the per-pass digest.
- Shared result slots, worker-side packing and the disk fallback are unchanged.

Expect PPO near **40 s**, without the 65–80 s iterations.

### Lab results through g2400

The 120 iterations since g2280 have median PPO time **47.11 s**. The largest outlier, iteration 2392, took **136.96 s**: waiting for CPU batches took **55.34 s**, compared with a median **7.78 s**, and the teacher term took **38.95 s**, compared with **3.01 s**. Prepared-batch transfer stayed at **6.34 s**, close to its **5.90 s** median. This isolates the remaining stalls to preparation and teacher work; the earlier disk-transfer stall is absent in this sample. [g2400 export](../results/joint7-v11-2-g1190-restart-3-g2400-20261115T022541658333Z).

Each iteration still generated roughly **28.7 GB** of padded output across 1,156 batches. The RAM path now packs directly into up to four reusable shared result buffers, avoiding intermediate padded tensors and repeated output-file allocation, copying and unlinking. The staging writer admits each input before publication; workers no longer repeat selector scans on these private, immutable bytes. The disk fallback retains its previous transport. Teacher targets now upload in one transfer per batch, and wide long-label batches use bounded padding with the same weighted mean gradient.

A paired Windows benchmark with 64 rows and 12,800 legal candidates measured **47.3 ms → 40.8 ms** median packing time (**1.16×**) with exact output parity. The control copied into `BytesIO` to simulate RAM output and exclude disk speed. Full lab PPO timing and elimination of the outliers remain to be measured; the existing logs cannot identify OS scheduling or allocation stalls separately. [Packing evidence](../artifacts/rust-cotton-g2400/packing-benchmark.json).

The g2400 continuation keeps 32 teacher training games. Their cotton fraction is 15% over time (four or five of 32); every held-out set stays three standard games plus one cotton game. Cotton PPO/teacher seats get a separate one-per-era network allowance to a city with an empty cotton slot, alongside the existing three build/develop allowance. Ordinary PPG caps at two epochs; search-value PPG stays at one. Held-out `main_ev` and `corrected_ev` use the same outcome targets and predictions as the existing MSE; no new forwards are needed. EV is `1 - Var(target - prediction) / Var(target)` over the same rows/seats, with null for a constant target.

### Lab results through g2280

The g2280 export carries compact summaries for iterations 2150–2277 plus full reports for 2278 and 2279. The trainer restarted at 2150, 2240 and 2250 (CPU preparation worker PIDs). [g2280 reports](../results/joint7-v11-2-g1190-restart-3-g2280-20261114T181904011113Z).

**PPO.** Every iteration runs 46 optimizer steps, and the update itself takes 20–25 s. The variable part is `cpu_preparation.transfer_seconds`, the main-thread consumption of prepared batches.

| PPO transfer | Iterations | PPO time |
| --- | --- | ---: |
| 3.2–4.3 s | 2150–2164, 2241–2246, 2263–2264, roughly a third of 2165–2240 | 33–47 s |
| 20–33 s | most iterations since 2165, before and after the revision | 55–79 s |
| 185.5, 189.7, 232.0 s | 2274, 2269, 2273 | 241.9, 240.7, 276.9 s |

Each pass staged 8.3 GB of inputs and wrote 28.7 GB of padded batches as files under `artifacts/` on the lab's data disk. Each consumed batch was then read back, copied, pinned and unlinked. Under writeback, unlinking a file waits for its pages to reach the disk, so consuming 28.7 GB ran at disk speed: about 1 GB/s typically and 120–155 MB/s in the three outliers. Staging doubled from about 9 s to 17–23 s in the same way. The pattern started at 2165, before the collection revision, and the revision didn't change this path.

The fix keeps these transport files in RAM-backed `/dev/shm` when tmpfs and available memory both have at least 32 GiB free, and in the previous folder otherwise. It removes the folders of dead trainers, and copies each batch once straight into pinned memory. The bytes, order and checks are unchanged. The expected PPO time is about 33–37 s with no disk-speed outliers.

**Collection.** Ordinary collection improved: the ordinary pool took 67.3 and 70.9 s at 2278/2279, against 87.2 and 94.6 s at 2238/2239. Replay preparation CPU fell from about 470 to 156–161 worker-seconds. Teacher collection did not: its wall time stayed about 107 s, so ordinary collection plus the teacher wait is still about 107 s (106.0/107.1 s at 2238/2239, 106.9/107.9 s at 2278/2279).

| Per teacher table, median | 2238/2239 | 2278/2279 |
| --- | ---: | ---: |
| Native search | 64–66 s | 38 s |
| ONNX forward | 27–28 s | 15 s |
| After search | 23–28 s | 58–61 s |
| Table | 89–92 s | 97–99 s |

After the native speedup, the tables wait on Python instead of searching. Individual long-search label turns waited 26–36 s after their search, almost all of them 10–80 s into the table, while ordinary collection was also running in the trainer process. A labelled turn costs about 40–100 ms of trainer CPU: row validation, the JSON-schema wire check and feature encoding, plus freezing. With 36 tables those checks hold one interpreter lock for about 55–65 s per iteration, on top of ordinary coordination and table publication.

The fix runs label-row validation, schema checks and encoding for streamed fixed-count tables in four persistent spawned helper processes. Each table always goes to the same helper, so its validation cache stays warm. The trainer keeps its frozen rows, turn, identity and lineage checks, the batched logit parity check and publication. Freezing also copies scalar leaves and all-scalar lists without a call per element, about half the cost. On a local fixture table the helper path produced byte-identical encoded rows, and trainer-side work per labelled turn roughly halved, with the encoding off the interpreter lock entirely. With the lock free, tables should end close to their 38–40 s native search, and the ordinary pool can claim their released CPUs. The combined lab gain is still to be measured.

**PPG.** Matched by optimizer steps, the PPG value phase is not slower: training takes 3.5–4 s at 0 steps, about 8 s at 16 and about 15 s at 58–59, as before the revision. The search-value phase takes 3.2–5.4 s, against 5.2–6.4 s at 2238/2239. The higher recent values come from more scheduled steps (59 at both 2278 and 2279) and from `replay_open_and_index_seconds` spikes. These spikes take 9–15 s instead of about 1 s and hit about one iteration in four both before and after the revision, including 2277–2279. Opening the previous age reads small `role`, `table` and `game` columns across every row of its 1.6 GB `critic.npy`. When that file has left the page cache, this becomes a full disk read. The value phase now asks the kernel to read that age ahead (`posix_fadvise` WILLNEED) from a background thread while PPO runs.

### Lab results through g2250

The g2250 export includes one ordinary iteration and one with four held-outs and periodic maintenance. All 320 ordinary shards in each iteration used publisher-side preparation. Preparation worker CPU fell from roughly 471–473 seconds in the g2240 exports to 156–157 seconds. Combined collection took 90.82 and 108.40 seconds, compared with 107.55 and 108.67 seconds at g2240. The cotton and teacher sampling recipes also changed between exports. [g2240 reports](../results/joint7-v11-2-g1190-restart-3-g2240-20261114T060652073419Z), [g2250 reports](../results/joint7-v11-2-g1190-restart-3-g2250-20261114T075328979389Z).

On iteration 2249, a median teacher game spent 38.2 seconds in native search and 57.1 seconds after search. Native post-search preparation accounted for about 0.8 seconds per game. The remainder mostly reflects the turn handoff and wait for the Python acknowledgement. The ordinary pool finished in 76.3 seconds, and the teacher barrier finished in 106.6 seconds. Cleanup added 78.0 seconds and evaluation added 63.2 seconds. [Teacher collection trace](../results/joint7-v11-2-g1190-restart-3-g2250-20261114T075328979389Z/iteration-2249/teacher-shadow/collection.json), [iteration report](../results/joint7-v11-2-g1190-restart-3-g2250-20261114T075328979389Z/iteration-2249/report.json).

The CPU count worker now streams turns through bounded pipes while Python verifies them in order. Its final frame reports the count of value rows already delivered. A table still needs complete rows and independent logit parity before publication. Live immutable root records reuse their turn validation during return fitting, and recovered tables take the full validation path. Cleanup hashes each file just before quarantining it and again before deletion. The compact diagnostic archive keeps teacher VP and aggregate results and drops per-turn traces duplicated in the collection reports. On the g2250 archive this reduced uncompressed JSON from 398 MB to 135 MB. One matched six-table Windows probe reduced median post-search time per table from 2.02 to 1.80 seconds with identical training data, while total wall time rose from 53.2 to 57.4 seconds as native search took longer. A local 256 MiB cleanup fixture showed no wall-time gain. The net Linux timing remains to be measured. [Local teacher comparison](../artifacts/rust-cotton-g2250/perf-0d07ff16/teacher.json), [cleanup comparison](../artifacts/rust-cotton-g2250/perf-244b0aab/cleanup.json).

### Earlier g2090 baseline

Report numbers refer to the checkpoint entering each iteration. Both iterations collected 320 fresh Rust PPO games on a lab allocation of 64 logical CPUs. This export predates the T2 opening update.

| Measure | Iteration 2088 → g2089 | Iteration 2089 → g2090 |
| --- | ---: | ---: |
| Teacher training + held-out games | 32 + 0 | 32 + 4 |
| Iteration start through collection and replay preparation | 112.00 s | 108.63 s |
| Ordinary pool wall time, including shutdown | 94.45 s | 99.14 s |
| Teacher collection wall time, including admission | 110.28 s | 106.99 s |
| Median native teacher table elapsed time | 97.67 s | 91.72 s |
| Median CPU ONNX forward time per teacher table | 29.05 s | 29.84 s |
| Longest wait for final teacher logit verification | 8.58 s | 3.46 s |
| Ordinary handoff peak with a 6 GiB budget | 2.05 GiB | 1.72 GiB |

The first time row sums `collection_seconds`, `teacher_collection_seconds` and `replay_load_seconds` from the league timer. The ordinary and teacher subsystem times overlap. Teacher admission finished after the ordinary pool in both samples. At iteration 2089 the median sum of native search spans per teacher table was about 72 s, with about 30 s of ONNX forward time nested inside table execution. Profile the remaining rules, search and post-search work alongside inference. [Iteration 2088 report](../results/joint7-v11-2-g1190-restart-3-g2090-20261113T184701653967Z/iteration-2088/report.json), [iteration 2089 report](../results/joint7-v11-2-g1190-restart-3-g2090-20261113T184701653967Z/iteration-2089/report.json), [league timing](../src/brass_ai/recovery/league.py).

Ordinary work still competes for resources during teacher search. At iteration 2089 it made about **160,000 native calls** and received **17.1 GiB** across native pipes, including about **7.0 GiB** of training features. The publisher read and decode spans total about **300 task-seconds** and replay readers used about **464 process CPU-seconds**. The reported final ingress join was **0.49 s**. The dispatch pressure counter was zero, yet the longest actor handoff allocation span was **13.05 s**. That span includes the coordinator round trip and shared-memory creation. Measure those separately from actual budget waits before tuning the 6 GiB cap. The 81 s last-lane-ready timestamp includes deliberately delayed launches, while the first lane was ready in 1.36 s and median per-lane startup was 2.23 s. [Iteration 2089 report](../results/joint7-v11-2-g1190-restart-3-g2090-20261113T184701653967Z/iteration-2089/report.json), [handoff implementation](../src/brass_ai/rust_backend/lab_shared.py), [ordinary pool](../src/brass_ai/rust_backend/lab_pool.py).

The local installation receipt reports **1.4.59-rust-local**. Use that package as the Windows baseline. The earlier L14 fixed-work study measured a 6.9% median improvement and 28.8% fewer Rust allocated bytes from immutable decision-data reuse. Treat those as historical measurements and profile the installed workers and current models. [Installation verification](../artifacts/nn-opening-temperature/1.4.59/installed-verification.json), [L14 study](../ai-research/rust-backend/local-qualification/RUST_BACKEND_L14_REPORT.md).

## 1. Rust performance in the local game and lab

### Measure the actual hot paths

- **Local game.** Reuse the native fixed-count search, allocation and taped-trace harnesses. Pair identical jobs across the installed and candidate binaries. Include wide Canal roots, late Rail, debt, chance, sale and double develop, and second-action replanning. Follow with live Unity runs at 4/8/10/12 seconds across K8/K16/K32. Record cold worker readiness and warm turn latency separately. Measure snapshot/request construction, native search, reply parsing, detached validation, and main-thread commit and frame time. In timed runs count completed trajectories, root coverage and deadline/cancellation tails. Use the same package, model, selected temperature and focus in each pair. [Rust search profiler](../native/brass-ai-inference/examples/search_profile.rs), [local measurement harness](../scripts/benchmarks/l14-smoke.py), [Unity native bridge](../src/BrassLocalAI/Native/NativeProcess.cs).
- **Lab workers.** Profile the actual detached CPU ordinary and teacher builds on Linux. On representative fixed-count turns attribute time and allocations to state sampling, move application and index rebuild, observation/recall materialization, legal choice generation, feature encoding, ONNX input/forward/output, tree expansion/backup, and post-search work. Split long and short searches and record candidate widths and completed quotas. Collect sampled spans or profiler counters in the timed arms and collect detailed traces separately. [Rust work stages](../native/brass-ai-core/src/work.rs), [CPU build entry point](../scripts/prepare-rust-cpu-inference.py).

### Apply and verify the changes in order of measured cost

1. **Remove unnecessary tensor serialization and output copies.** The ordinary CPU `infer` branch calls `feature_arrays`, which builds a full little-endian tensor buffer that the branch discards. Split encoding and binding metadata from serialization. The CPU worker should borrow the encoder tensors directly and return logits, heads and the same decision binding. Keep feature export for durable replay and the existing GPU feature-wire path. On the local Rust evaluator, check whether copying ONNX outputs into intermediate vectors and then into result rows is material. Where it is, validate borrowed output views and copy once into the final owned rows. Profile the CPU teacher separately before changing which outputs it requests. [Ordinary inference overlay](../src/brass_ai/rust_backend/lab_cpu_overlay.py), [feature wire](../lab-native/src/collection_wire.rs), [local ONNX evaluator](../native/brass-ai-inference/src/runtime.rs).
2. **Reduce repeat work in the shared search core.** Profile `ObservationMemory`, `PreparedRoot::sample`, `Brass::information` and `NativeState::after_admitted`. The public projection is already shared within a revision, but constructing an owned observer view clones it. If that copy is hot, let internal encoders and rules consumers borrow public fields plus the correct observer's hand and recall. Materialize the existing owned DTO at transport and durable boundaries. Reuse per-owner scratch for sampled worlds, candidate lists and encoders. Optimize state copies or full index rebuilds only where the profile shows a gain and transactional rules tests establish equivalence. Preserve action order, hidden-zone sampling, chance, reward-ledger and cancellation behavior. [Observation memory](../native/brass-ai-core/src/state/observation.rs), [root sampling](../native/brass-ai-core/src/state/belief.rs), [search adapter](../native/brass-ai-core/src/search/brass.rs), [transactional rules](../native/brass-ai-core/src/state/phases.rs).
3. **Tune Windows delivery separately.** If live spans show bridge cost, reuse the serialized request for hashing and framing and reuse an already detached observation within the same request ownership boundary. Preserve the independent legality check, action-two revalidation, stale-reply guards, original search cutoff and delivery grace. Keep the selected K and clock when assessing the result. Verify the candidate for all shipped NN packages in a disposable installation, including save/load and rollback. [Input construction](../src/BrassLocalAI/Native/NativeInput.cs), [detached validation](../src/BrassLocalAI/Native/NativeValidation.cs), [delivery contract](../ai-research/local-game/releases/NN_SEARCH_DELIVERY_GRACE_GAME_UPDATE.md), [local packaging](../scripts/local-game/nn-opening-temperature/build-nn-opening-temperature.py).

Carry a proven shared-core change into the lab through a reviewed detached CPU build with its own build pins. The lab builds from sealed inputs and overlays. Refreshing the local `native/` tree alone leaves the lab workers on their sealed source. Validate old replay and teacher-label compatibility before promotion. [CPU build entry point](../scripts/prepare-rust-cpu-inference.py), [CPU overlay](../src/brass_ai/rust_backend/lab_cpu_overlay.py), [replay compatibility](../src/brass_ai/rust_backend/lab_replay_compat.py).

## 2. Lab collection and scheduling

### Shorten the teacher tail

1. **Batch the existing independent logit checks across finishing tables.** `TurnVerifier.settle` takes a shared model lock and runs a separate check per table. Send its already-prepared immutable rows to one bounded verifier for the frozen model. Group by legal candidate width and cap both rows and padded cells. Flush on a short bounded delay or immediately when the last table is waiting. Use the existing PyTorch policy path and tolerances, restore row order by job/row identity, and verify every row before sealing its table. Measure enqueue, collate, device forward, device-to-host transfer, and final publication separately. Send one model check failure through the existing cancellation path. [Turn verifier](../src/brass_ai/rust_backend/lab_teacher_finalization.py), [logit checking](../src/brass_ai/recovery/teacher_labels.py), [policy batching](../src/brass_ai/recovery/teacher_term.py).
2. **Stream the remaining teacher finalization where the trace supports it.** Stage verified table output while other games are in search. Preserve deterministic job order and atomic generation sealing for policy labels and search-value rows. Compare cache encoding, gzip, hashing and file writes individually before changing the format. Report separate timestamps for last native search, last logit verification, and teacher policy/value admission. [Teacher collector](../src/brass_ai/rust_backend/lab_teacher.py), [table cache](../src/brass_ai/rust_backend/lab_shadow.py), [teacher admission](../src/brass_ai/recovery/teacher_phase.py).
3. **If ONNX remains a major cost, test batching independent games.** Prototype a bounded CPU batch of two to four leaves with matching model identity and similar candidate widths. Keep each game's search state and decision order private and route outputs by the exact request identity. Measure queue time, padded cells and table tails before increasing batch size. Treat a change to within-tree backup order, inference precision or search quotas as a separate experiment.

### Reduce ordinary PPO collection work

1. **Measure IPC by operation before changing the decision protocol.** Start with the unused tensor serialization fix. Compare the Rust transition timer to the wider `native_step_seconds` span and sample `infer`, `append_compact`, forced acknowledgements and completion export. If round trips remain hot, fuse advancing a confirmed action with preparing the next decision only when its context is already bound. Keep Python sampling, the current forced-action records, the full mixed `behavior.probability`, and second-develop eligibility. Check sampled choices and replay likelihood against the existing path. [Collection loop](../src/brass_ai/rust_backend/lab_collection.py), [ordinary CPU inference](../src/brass_ai/rust_backend/lab_cpu_inference.py), [transport](../src/brass_ai/rust_backend/lab_transport.py).
2. **Reduce the publish-and-read round trip.** The publisher already verifies and assembles each family. For fresh families, prototype handing the replay reader a compact, immutable view of that verified data after durable publication. Reuse exact feature buffers and row bindings through a bounded read-only handoff. Keep independent hash and schema checks at the process boundary and the full cold read for disk recovery. Compare this with the current reader path before taking on a format change. Once reads are cheaper, measure whether economy, cotton and exploration summaries can share a single record traversal and produce identical reports. [Publication and cold admission](../src/brass_ai/rust_backend/lab_admission.py), [feature cache](../src/brass_ai/rust_backend/lab_features.py), [streaming ingress](../src/brass_ai/recovery/ingress.py).
3. **Check model and process locality.** Record cache loads, evictions and initialization by PPO table type. Try routing frozen historical jobs to an available worker that already has their ONNX sessions, using existing model-cohort scheduling where applicable and a stable tie-breaker. Preserve the job-to-opponent assignment and final order. Test a bounded warm-worker pool across iterations only if actual spawn or model loads remain material. Check memory across generations and retire stale bundle identities. [Ready-work queue](../src/brass_ai/recovery/branch_scheduler.py), [CPU worker model cache](../lab-native-cpu/src/cpu_eval.rs).

### Share the CPUs across search, PPO games and replay

Start from the existing `CorePlan`, lazy lane startup and shared CPU admission gate. Measure per-role queue and active times for teacher search, ordinary play, handoff, publishers and replay readers. Record both runnable and blocked time, CPU utilization by socket and physical core, memory and disk throughput, and the last prepared PPO shard on a common clock. Use teacher-only and ordinary-only runs to measure interference, then judge the candidate on mixed collection. Distinguish allocation round trips and CPU-ticket wait from the shared-memory cap. [Core handoff](../src/brass_ai/rust_backend/lab_cpu_runtime.py), [shared CPU admission](../src/brass_ai/recovery/resources.py), [ordinary dispatch](../src/brass_ai/rust_backend/lab_families.py).

- Compare current longest-job-first startup with a bounded teacher lane cap and a small service allowance for publication and ingress. Prefer physical cores before SMT siblings when the lab topology and the A/B result support it. Tune teacher and ordinary lane counts and publisher/reader concurrency together. Use queue age and pending bytes to drain work that frees resources, while preserving forward progress in both game streams.
- Reassign a teacher CPU when its native search process retires. If there is another teacher game queued, start it there. Otherwise let an ordinary worker claim the core when there is work. Keep verifier and publication queues separate from search-lane ownership, including when more tables are queued than there are teacher lanes. The current early logit deferral applies only when all teacher jobs fit in one wave. Exercise both one-wave and queued cases, including cancellation and worker failure.
- Optimize for the time when **both** teacher data and ordinary PPO inputs are ready. Count accepted games and admitted rows, include worker shutdown and durable publication in the collection comparison, and record whole-iteration time separately. Compare normal and held-out iterations separately so the periodic rating phase or a one-off beta measurement does not explain a timing difference.

### Test capacity for more teacher games

| Trial | Teacher train | On a held-out iteration | Initial logical CPUs outside teacher search on a 64-CPU allocation, normal / held-out |
| --- | ---: | ---: | ---: |
| Baseline | 32 | 36 total | 32 / 28 |
| First increase | 40 | 44 total | 24 / 20 |
| Second increase | 48 | 52 total | 16 / 12 |

The last column assumes one live teacher game per CPU and a single wave. Publishers and readers also need CPU time. At the 2089 median native table duration, eight extra tables would occupy about 730 additional search-lane seconds before accounting for any speedup or contention. For each candidate compare one wave against a capped schedule, keep 320 ordinary games and the same per-table search quotas, and freeze the common teacher jobs and four held-outs across the trials. Try 48 if 40 fits within the original 32-table time budget. Promote the largest count whose combined collection median and observed tail fit within the matched baseline, with acceptable full-iteration cost and resource use. Track accepted teacher labels per second and per optimizer step, age mix, gradient share, held-out KL, and cotton/standard VP and action counts. Keep the existing teacher batch size and share target during this trial.

For production, make the training table count an explicit opt-in recipe change at a committed boundary. The g1491 recipe and historical activation receipt bind the current count. Preserve that historical qualification against the table count it measured and record the new count in the active recipe and full-table beta evidence. Use deterministic split-safe seed allocation, bind retries to the same jobs, and preserve the half cotton/half standard split and the one-seat/two-seat cotton balance. Keep four held-outs every fifth iteration and when required by a beta measurement, and preserve the dedicated 16-game early-stop window across 20 iterations. Evaluate one teacher-on beta re-measurement for the new count with the existing evidence path. Retain compatible label/value ages after checking their identity and lineage. [Recipe validation](../src/brass_ai/recovery/training_revision_g1491.py), [teacher job planner](../src/brass_ai/recovery/teacher_phase.py), [activation receipt](../src/brass_ai/rust_backend/lab_teacher_activation.py), [beta measurement](../src/brass_ai/recovery/adaptive_teacher_beta.py), [held-out retention](../src/brass_ai/recovery/search_value_retention.py).

## Implementation and release order

| Order | Deliverable | Evidence to move on |
| --- | --- | --- |
| 1 | Frozen Windows and lab baselines | Build and checkpoint hashes, frozen job digests, matched resource settings, cold and warm timings, and samples with and without four held-outs. |
| 2 | Ordinary tensor fix and teacher logit batching | Replay and search parity plus an end-to-end lab timing comparison at 320 ordinary and 32 teacher training games. |
| 3 | Profile-led Rust, ordinary ingress and scheduling changes | Fixed-work time and allocation improvement on the affected paths, lower accepted-collection wall time, and live Unity timing and correctness checks for any local candidate. |
| 4 | 40- and 48-game capacity trials | Matched throughput and tails, complete held-out evidence, bounded resources, and a clean interrupt/resume at the selected count. |

Extend the existing lab overlap qualification to cover 320 ordinary games, full scheduled teacher train/held-out sets, streaming ingress and durable outputs in an isolated benchmark directory. The current overlap stage runs a smaller, training-only teacher subset. Reuse the collector profiler's frozen-job and accounting helpers for the CPU path. Use at least three paired repetitions for screening and a longer run for the selected candidate. Report sample counts, medians, observed p95 and maximum, including cold starts and held-out runs. [Overlap qualification](../scripts/qualify-rust-cpu-inference.py), [collector profiler](../scripts/benchmarks/profile-rust-collector-performance.py), [scheduler regression tests](../tests/RustBackendLab/test_collection_overlap.py).

For performance-only changes, compare fixed-count search traces, ordered legal choices, completed visits, reward and utility values, teacher targets and admitted row membership. Compare PPO chosen actions and behavior probabilities on the same frozen jobs, including old replay, cotton continuations, and historical-opponent tables. Use existing numerical tolerances at inference boundaries. Exercise a worker failure and Ctrl+C during handoff, verification and publication, then check that valid sealed work resumes and transient memory, processes and handles retire. Keep the prior qualified build available for rollback. [CPU inference regression tests](../tests/RustBackendLab/test_cpu_inference.py), [publication regression tests](../tests/RustBackendLab/test_b07_sealing.py).
