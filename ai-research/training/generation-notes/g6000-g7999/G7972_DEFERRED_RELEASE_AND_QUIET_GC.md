# g7972: g7765 confirmed; the rows' release off the critical path and a quieter full pass

Run `joint7-v11-2-g6190-soft8-unmasked`, newest export g7972
(`joint7-v11-2-g6190-soft8-unmasked-g7972-20261203T192528684646Z`).
- **Reports:** g7968-g7971.
- **Retention summaries:** g7840-g7967, from one trainer process running the g7765 code with the g7770 PPG recipe.
- **Comparison window:** g7635-g7762 from the g7765 export (the g7536 code).

Code-only: no recipe or config change; the same rows, labels, weights, losses and replay bytes.

## Request (2026-12-03)

Review the newest log (g7970) to see whether the g7765 work (`G7765_GC_CYCLE_AND_TEACHER_NODES.md`) fixed its issues.
Fix what remains or got worse, or roll back to an earlier version if one performed better.

## What g7765 did

Medians, g7840-g7967 against g7635-g7762:

| g7765 issue | Before | After | Verdict |
|---|---|---|---|
| Full GC pass every iteration | 12.1 s every iteration; 3.9M cyclic objects | Every 5th iteration only: 7.0-9.6 s (about 7.4), 26-48k objects per pass | Fixed |
| Teacher tables on the wrong node | Slowest table 71.2 s; trainer's teacher wait 9.2 s | 36.1 s; 1.05 s. 2 processes with 27 tables each; pins 20-70 ms after the request | Fixed |
| Census never reached an export | | No process had high garbage, so no census ran | Nothing to read |
| Iteration | 143.5 s (ordinary iterations 142.1 s) | 127.2 s (ordinary 125.9 s) | -16.3 s, as expected (about 127 s) |

**No rollback.** Medians of ordinary iterations per 64-iteration block over the whole run:
- every block from g6208 to g7807 took 135-155 s;
- the g7765 code's blocks (g7808 onward) take 124.7-126.9 s.

No earlier version was faster.

## What is still slow

Ordinary iterations, g7840-g7967 against g7635-g7762:

| Cost | Before | After | Change |
|---|---|---|---|
| `final_diagnostics_seconds` | 0.76 s | 2.93 s | +2.2 s, every iteration (1) |
| Full pass (every 5th iteration) | | 7.4 s, 5-10k cyclic objects per iteration | 1.47 s per iteration on average (2) |
| `collection_seconds` | 78.3 s | 80.2 s | +2.0 s (3) |
| `replay_load_seconds` | 3.05 s | 3.78 s | +0.7 s (3) |
| `value_phase_seconds` from g7959 | 11-12 s | 15-20 s at equal steps | +4-5 s, not code (4) |

### 1. The rows are freed on the critical path

Since g7765 nothing holds an iteration's PPO Dataset in a cycle. Reference counting now frees the iteration's datasets
and its 125k learner rows (3.9M objects) where the iteration drops them:
- `phases.release()` (the PPO and critic datasets and the snapshot rows), in `finish_training_diagnostics`;
- `del learner_data`;
- both inside `final_diagnostics_seconds`, which rose from a steady 0.7 s to a steady 2.8-2.9 s.

The full pass did this freeing before: `final_diagnostics_seconds` was 0.3 s before g7536, 0.7-0.9 s after g7536 broke
the ingress cycle, and 2.8-3.0 s after g7765 broke the PPO Dataset cycle.

### 2. The full pass walks the heap for almost nothing

On every 5th iteration the pass walks the whole heap for 7-9.6 s and finds 26.5-28.8k cyclic objects (40.7-47.7k on
the rating iterations): 5-10k per iteration.
- The heap is steady between passes: CPython's blocks never grew more than 0.05M from one pass to any later iteration.
- Device memory at an iteration's end is steady at 1.23-1.29 GiB.

### 3. Collection: the teacher's finalization now overlaps the ordinary ingress

All 54 tables now finish together at about 36 s. Their trainer-side finalization (label check 16 s, deferred sealing
6.1 s, up from 3.8 s) then runs from 36 s to 61 s, in the busiest part of the ordinary ingress. The slow tables used
to spread it out, and to keep the trainer waiting after ordinary collection.
- The native ordinary collection is 1.7 s longer (`scheduling.wall_seconds` 74.2 → 75.9 s, r = .97 with
  `collection_seconds`). It is publication-bound (`peak_unfinished_families` = limit = 128).
- The ingress lags more at the end: 285-294 of 320 shards prepared before collection ends at g7968-g7971, against
  297-320 at g7763-g7764. The rest are prepared after the ingress join: `replay_ingress.wall_seconds` 1.85 → 2.65 s,
  which is the `replay_load` increase.
- The teacher's wall time follows collection (r = .68).
- The 4 row-preparation helpers are now a queue: the tables' summed wait is 750-1000 s against 190-230 s. Tables
  publish at 45 s, still well before ordinary collection ends.

The teacher's net gain is still about 8 s per iteration. Not changed here: lowering the teacher's GIL demand during the
ordinary ingress (the label check and the sealing) needs its own design.

### 4. The value phase's slow stretch is the machine, not the code

From g7959 on, inside one process, the value phase's host work ran 2-4 times slower on the same inputs:

| Same work (36k search rows, 5.35k held-out, 31k ownership rows) | g7945-g7958 | g7959-g7971 |
|---|---|---|
| Search λ targets | 0.66 s | 1.2-1.8 s (3.1 and 10.0 s at g7968-g7969) |
| Search-auxiliary rows | 0.31 s | 1.1-1.25 s (2.6, 4.4 s) |
| Ownership measure, per call | 0.14-0.21 s | 0.73-0.99 s |
| Ownership stop setup | 1.4 s | 3.9-4.4 s |

- g7960, in the middle, ran at the fast speed.
- PPO's GPU work was not slower: `ppo.forward_backward` took 5.9-6.6 s, against 7.1-7.2 s before.
- The g7635-g7762 window had the same kind of stretch (g7700-g7749), which ended mid-process at g7750.
- The trainer uses GPU 5 of a shared machine (`cuda_selection.visible_devices`) and 64 of its logical CPUs.

Most likely other work on the machine slowed the trainer's main thread. The reports cannot show it yet, so a
diagnostic is added (change 3).

## Changes

**1. Deferred release (`collection_gc.Deferred`).**
- `TrainingPhases.release()` returns what it dropped. It still drops the datasets' device rows at once, so GPU memory
  is released where it was before.
- `finish_training_diagnostics(..., hold=)` and `del learner_data` hand the datasets and rows to the holder.
- At the next collection, right where the main thread starts waiting on the games (after planning), a daemon thread
  frees them in pieces:
  - lists and dicts 1024 entries at a time;
  - the project's own objects (a Dataset, its audit and mixture) one attribute at a time;
  - with a 0.5 ms pause between pieces, so the collection's threads get the GIL.
- An object that something else still references only loses the holder's reference and is never changed.
- The report adds `deferred_release`: objects, pieces, attributes, shared, seconds, cpu_seconds, complete.

**2. Quiet full-pass cadence (`collection_gc.Window`).**
- After a pass that found fewer than 50,000 cyclic objects per iteration (`QUIET_GARBAGE_PER_ITERATION`), the next pass
  waits 20 iterations instead of 5 (`QUIET_EVERY`, `BRASS_GC_QUIET_EVERY`).
- It runs at once (`reason: heap_growth`, with `growth`) when either has grown past that pass:
  - CPython blocks by 2M (`GROWTH_BLOCKS`; 40 times the largest growth seen);
  - device bytes by 2 GiB (`GROWTH_DEVICE_BYTES`; `finish(device_bytes=)` reads `torch.cuda.memory_allocated`).

  A cycle the size of g7765's (3.9M objects per iteration) runs the pass after one iteration.
- An explicit `BRASS_GC_FULL_EVERY` keeps its fixed cadence. The every-iteration rule (over 500k per iteration) and the
  census are unchanged.
- `full_collection` adds `cadence` and `quiet`.

**3. Diagnostics.**
- `host_usage.value_phase` covers the main thread over the value phase (getrusage `RUSAGE_THREAD`):
  - CPU seconds and `cpu_share` (CPU seconds per wall second);
  - major and minor faults;
  - voluntary and involuntary switches;
  - the machine's CPU pressure (`/proc/pressure/cpu` "some").
- `iteration_gc.process.rusage` gives the same counters for the process, cumulative, so the retention summaries can
  show per-iteration differences.
- `history.compact` keeps `deferred_release` and `host_usage` in the retention summaries, so an export shows them for
  all of its ~130 iterations.

## Cost

- **Compute:** none extra.
- **Memory:**
  - The datasets' host objects and the rows live about 15-20 s longer: through the commit, evaluation and planning,
    into the first seconds of the next collection.
  - They are alive anyway through PPO and the value phase, which set the peak.
  - Device memory is unchanged.
  - Cyclic garbage can wait up to 20 iterations: about 100-200k objects, tens of MB.
- **Collection start:** the release thread takes the GIL for about 2-3 s in total, about 10 ms at a time, while the
  tables search and the first games play. If that shows up in `collection_seconds`, change 1 should come back out.
- **Full pass:** a pass that runs after a quiet stretch also walks the held rows, about +1-1.5 s once every 20
  iterations. A process's first pass is unchanged (its 5th iteration).

## Expected (unverified)

- `final_diagnostics_seconds` back to about 0.8 s: -2.1 s per iteration.
- The full pass every 20 iterations instead of 5: -1.1 s per iteration on average, and -7.4 s on the 5th-iteration
  cleanup iterations without a pass.
- Iteration median about 124 s, against 127.2 s.

## Checks

- **`test_iteration_speed_g7972` (new, 11 tests):**
  - held datasets and rows are freed on the thread, in pieces, and only after `start()`;
  - an object held elsewhere is never changed;
  - nothing held starts nothing;
  - `release()` returns what it dropped and drops device rows at once, also when the critic dataset is the PPO
    dataset;
  - final diagnostics hands the datasets to the holder;
  - a quiet pass waits `quiet_every()` iterations;
  - garbage above the quiet bound keeps the cadence of 5;
  - heap growth and device growth each run the pass at once, and a failing device reading never fails an iteration;
  - an explicit `BRASS_GC_FULL_EVERY` keeps its cadence, and the bounds are checked;
  - `usage_since` arithmetic.
- **Fixture probes (`tmp/g7972-perf/deferred_probe*.py`):** one PPO iteration with the opening objective plus the value
  phase, freed directly (g7765) and through `Deferred`.
  - Both free the same objects (3,431 and 3,430 tracked; the one left is the holder).
  - Every row's state array is alive while held and dead after the release.
  - No cyclic garbage either way.
- **Existing suites pass:**
  - the GC tests g3658, g5466, g7258, g7536 and g7765;
  - `test_local_scoring_lifecycle`, `test_diagnostics_cleanup` and `test_b07_ppg_paths`.
- **Failures:** `test_fresh_neutral_selfplay`, `test_trained_startup`, `test_latest_model_recipe`,
  `test_gae_value_phase` and `test_training_g1120` fail exactly as at HEAD, and all are on the known list.
  `test_compact_widths` (3 tests, none reaching `history.compact`) also fails as at HEAD; it was added to the list today.
- **Not run locally:** the lab's GIL timing at the start of collection.

## Execution identity

`9eb093d721efa2b36e1352e87cbdd0db77338845cc466671938e545acfa591b1` (after `5e2fae2b…`), entry
`g7972_deferred_release_and_quiet_gc` in `configs/learning/b07-replay-location-review.json`. No native change, so no
rebuild and no recalibration.

## Command

Stop the trainer, then continue from the generation it committed last (g7972 in this export):

```
python scripts/continue-rust-g6190.py --expected-generation 7972 --iterations 10 --share-target 0.065
```

**In the next export:**
- `timings.final_diagnostics_seconds` about 0.8 s.
- `deferred_release`: `complete` true, `objects` about 5, a small `shared`, `seconds` about 2-3.
- `timings.collection_seconds` not higher than about 80 s. The release runs inside it.
- `iteration_gc.full_collection`:
  - the first pass at a process's 5th iteration, then `quiet` true, `cadence` 20 and passes every 20 iterations;
  - no `heap_growth`.
- `host_usage.value_phase` when the value phase is slow again:
  - `cpu_share` near 1 with few involuntary switches: a slower CPU (a busy sibling thread or memory);
  - many involuntary switches or high `cpu_pressure`: other tasks took the CPU;
  - major faults: the replay was read from disk.
- `timings.iteration_seconds` about 124 s.
