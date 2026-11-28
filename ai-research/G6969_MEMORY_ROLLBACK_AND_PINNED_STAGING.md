# g6969: GPU memory rollback and pinned row staging

Run `joint7-v11-2-g4970-rail025-soft8-beta0.02`, newest export g6969
(`joint7-v11-2-g4970-rail025-soft8-beta0.02-g6969-20261128T184155020088Z`, iterations 6963-6968, process 780964, with
retention summaries back to g6835; the g6547, g6670 and g6752 exports cover g6415-g6751). Code-only: no recipe or
config change, and the same tensors and numbers as before.

## Request (2026-11-28)

1. The g6547 GPU memory fix freed memory but made the iteration slower. Consider letting other datasets (not only PPO's
   two) stage rows on the GPU again, at 12 GiB per store: 60 GB was reserved but little of it used.
2. Consider keeping that memory on the GPU instead of freeing it often, to save reloading it.
3. Then: consider rolling the GPU memory fix back, and keep only the Ctrl-C fix (a stopped trainer exits and frees the GPU).

## What slowed down

Medians from the retention summaries:

| part (s) | g6420-g6546 (n=127, before g6547) | g6836-g6968 (n=127) |
| --- | --- | --- |
| iteration | 147.8 | 157.1 |
| PPO | 21.0 | 30.7 |
| collection | 77.1 | 78.9 |
| value phase | 16.5 | 14.4 |
| ownership-stop setup (in the value phase) | 1.75 | 3.47 |
| teacher term staged rows (in PPO) | 0.36 | 2.03 |

PPO is +9.7 of the +9.3 s. In the full reports it is bimodal, and the slow iterations differ only in host-to-device
staging:

| | fast (g6965, g6750, g6668) | slow (g6963, g6966-g6968, g6748, g6749, g6751) |
| --- | --- | --- |
| PPO | 20.1-20.9 s | 32.6-35.6 s |
| actor device rows build (6.5 GB) | 1.5-1.6 s | 11.1-13.9 s |
| critic device rows build (1.7 GB) | 1.3-1.5 s | 2.4-4.6 s |
| `forward_backward` (GPU compute) | 6.5-7.4 s | 6.5-8.6 s |

- Only pageable copies slow down. In the slow mode they add about 0.6 GB/s worth of time (actor +10.5 s for 6.5 GB,
  critic +2-3 s for 1.7 GB). The teacher term's 1.16 GB of staged rows (pageable) take 2.33 s in slow iterations
  against 0.93 s in fast ones. The value phase's 3.15 GB of pinned transfers per iteration take 0.19 s in both (124 fast,
  185 slow iterations), and its device wait stays at about 20 ms.
- GPU compute is not slowed, and neither is the garbage collector: the young passes total 0.6-0.7 s per iteration in
  both modes. The every-5th-iteration purge isn't the cause either: g6965 purged and was fast. Host memory doesn't
  track the mode: g6965 held 54 GB and was fast, g6967 held 53.6 GB and was slow.
- The slow mode isn't caused by g6547's freeing. Under the g6120 code, which had no release and no `empty_cache`
  (g6120-g6227, one process), PPO ran at 25-48 s with teacher staging at 2-3 s in most iterations, and g6228-g6229 had
  an actor build of 14 s. Only g6228-g6542 was steadily fast (PPO 21.0 s, 8 of 130 iterations over 25 s). From g6547
  the slow mode returned in 60-70% of iterations.

The likeliest cause is the lab's other work. The pageable path pins and maps pages on every copy, while pinned
buffers are mapped once; contention for that (other jobs' DMA, or host memory) would slow only the pageable copies.
This isn't verified: the laptop has no CUDA GPU.

GPU memory per phase from g6668, the first full reports with `gpu_memory.phases`: PPO peaked at 11.6-11.7 GB
allocated (12-15 GB reserved), the value phase at 5.8-6.1 GB, collection at 1.3-1.4 GB, teaching and commit at
1.6-2.2 GB. In process 780964, 5-6.6 GB stayed reserved even after each `empty_cache`.

## Change

1. **Rollback of g6547's GPU memory scoping** (`updates.py`, `gpu_memory.py`), back to the g6120 behavior:
   - every plain CUDA `Dataset` stages device rows again, with its own 12 GiB limit (not one shared budget, not PPO-only);
   - PPO no longer releases its stores when it returns;
   - the phase boundaries no longer return the allocator's cached blocks (no `empty_cache`), so each phase reuses the
     blocks the earlier ones cached.

   `gpu_memory.Phases` still records each phase's peaks (measurement only). The exit guard, the launcher's wait and
   `run_training`'s cleanup stay: Ctrl-C, SIGTERM or SIGHUP stops the trainer, and its exit frees the GPU.
2. **Pinned staging** (`host_stage.fill`, new). DeviceRows and the teacher term's StagedRows build their device tensors
   through two page-locked 128 MiB host buffers kept for the process's life. They pack each chunk of rows straight into
   a buffer, copy it asynchronously while the next chunk is packed, and refill a buffer only after its previous copy
   has finished (a CUDA event). The device tensors hold the same bytes as before: the zero lead rows, then the pieces in
   order, cast as `np.concatenate` casts. A piece wider than a buffer takes the old pageable copy.

On points 1 and 2 of the request:

- **Other datasets.** The teacher-drift probe, the post-teaching drift check, the teacher utility recalibration and
  rehearsal stage their own stores again, each up to 12 GiB. PPO's per-phase peak was 11.7 GB of the card's 96 GB.
- **Keeping memory.** The allocator's cached blocks now stay with the trainer. The device rows themselves can't carry
  over from one iteration to the next: PPO's 106k actor and 124k critic rows are that iteration's new games, and they
  are built from host RAM, not read from disk. The slow builds happened with the rows already in RAM. What the trainer
  does read from disk each iteration is the value phase's replay: replay open is 0.9 s, and the 2.8 s cache stage
  writes the new age, which resume needs. Keeping the replay on the GPU would save at most about 1 s.

## Expected (unverified; the laptop has no CUDA GPU)

- If the slow copy mode continues on the lab: actor build about 1-1.5 s and critic about 1-1.3 s in every iteration,
  and PPO back to about 20-21 s. That saves about 10-15 s in the 60-70% of iterations that are slow, or about 7-10 s
  off the median iteration. Teacher staging should fall from 2.3 s toward 0.4 s.
- The next export's `actor.device_rows.*.seconds` and `teacher_phase.term.staged_rows.seconds` show whether the slow
  mode is gone. `gpu_memory.phases` shows the memory held without `empty_cache`.

## Cost

- 256 MiB of page-locked host RAM per trainer process, from its first staging until it exits.
- GPU memory goes back to the pre-g6547 pattern: more reserved (61 GB at g6546) and the 8.2 GB of PPO rows held until
  their dataset is collected. A stopped trainer still frees all of it by exiting.
- The 60 s exit watchdog stays: a stopped trainer that hangs is ended after 60 s with its thread stacks in the log.

## Checks

97 focused tests pass:

- `test_host_stage_g6969` (new, 6 tests):
  - the buffered fill equals the pageable concatenation across chunk sizes, dtypes, lead rows and an over-wide piece;
  - DeviceRows batches through small buffers equal the collated ones;
  - StagedRows equal the concatenated arrays;
  - each store has its own limit and PPO keeps its stores;
  - `Phases` only measures.
- `test_ppo_speed_g6120`, `test_value_speed_g6547` (its g6547 memory tests removed with the rollback),
  `test_soft_head_revision_g6230`, `test_teacher_revision_g3270`, `test_soft_policy_g3423`, `test_training_g3140`,
  `test_exit_guard_g6547`, `test_ppg_eight`, `test_ppg_dense_eight`.

Four recipe tests (`signature_transition`) failed until the execution identity was re-recorded. They pass at HEAD, and
pass again after the re-record.

## Execution identity

`c556ed7d621c7669fb81bbed859be4788f0c638e7f0a55f2efb03788f9da7529` (after `12294b94…`), entry
`g6969_memory_rollback_and_pinned_staging` in `configs/learning/b07-replay-location-review.json`. There is no Rust
change, so the CPU teacher isn't rebuilt.

## Command

```
python scripts/continue-rust-g4970.py --expected-generation 6969 --iterations 10 --share-target 0.065
```

## Not done

- Ownership-stop setup: +1.7 s since g6547. The λ targets went from 0.89 to 1.66 s and the search-row construction
  from 0.31 to 1.12 s, for the same 13,824 roots and 36k rows; the per-table correction arithmetic is faster at the
  lab's shape on the laptop. Both are the value phase's first GPU allocations after g6547's `empty_cache`, which is
  now gone. If the next export still shows them, profile the setup on the lab.
- `train_before` and `train_after` (value phase): +1.5 s each since g6547. Unexplained.
- Teacher staging in fast iterations: 0.36 s before g6547, 0.93 s after.
- Collection (77-79 s) and the 15 s full GC pass are untouched.
