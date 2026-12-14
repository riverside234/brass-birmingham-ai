# g12002: the teacher's turn checks overlap its search

Run `joint7-v11-2-g6190-soft8-unmasked`, export g12002 (`joint7-v11-2-g6190-soft8-unmasked-g12002-20261214T034954612422Z`).

Code-only: no recipe or config change. The same checks run in the same order, so the labels do not change. This is
a trainer-only Python change: the CPU teacher is not rebuilt.

## Request (2026-12-13)

The g12002 performance review proposed this fix, and the user asked for it: overlap the checks. Each table hands a
labelled turn to the row helpers as soon as it arrives, keeps reading, and finishes the checks in order when it ends.

## Why (g12002 review)

The g9385 teacher waves halved the table search, from 33 s to 16.5 s. But the collection gained only about 2.5 s.

- **Serial checks.** Each table's lane (`Worker.collect` in `lab_teacher.py`) checked its 16 labelled turns one at a
  time (`TurnVerifier.verify` → `RowSession.prepare`). It read the next turn only after the last check ended.
- **Cost per turn.** `row_preparation.wait_seconds / turns` was about 1.8 s per turn, both before and after the
  waves. The helper work itself is about 44 ms per turn.
- **Queue delay.** Simulating the 4-helper queue with the real turn arrival times gives about 0.7 s of wait per turn.
  The rest is round-trip delay in the trainer.
- **Late tables.** So a table ended about 37 s into the collection (`finalization.last_search_seconds`), while its
  search ended at about 18 s.
- **Held CPUs.** The lane holds its CPU ticket and core until the checks end. So the ordinary workers on the 54
  teacher CPUs started late: `native_backend.collection.actor_startup_seconds` was about 35 s.

The native search never waited for these checks: a streamed (fixed-count) table writes its turns to a spool file
and needs no acknowledgement. Only the lane waited.

## Change

- **`lab_teacher_rows.py`:** `RowSession.prepare` is split in two.
  - `submit` hands a turn to its table's helper and returns at once. A helper is one process, so it takes a table's
    turns in order.
  - `collect` takes the rows back.
  - `ready` and `discard` are new.
  - `prepare` is still `collect(submit(...))`.
  - Metrics:
    - `wait_seconds` is now the time a lane was blocked on the helpers;
    - the new `turn_seconds` runs from each submission until its rows are back. That is what `wait_seconds` used
      to measure.
- **`lab_teacher_finalization.py`:** `TurnVerifier.verify` is split the same way.
  - `submit` does the turn's own checks (identity, timing, profile, root value row), freezes its rows and hands them
    to the helpers.
  - `finish` does everything that admits or publishes, exactly as before: the order check, the in-process fallback,
    the model binding, `check_turn` and the cache record.
  - `verify` is `finish(submit(...))`. The acknowledged paths (older binaries and timed tables) still use it.
  - The clock is still read only for the sampled turns. A sampled timing now counts from the submission, so it
    includes time queued behind earlier turns.
- **`lab_teacher.py`:** `Worker.collect`, for streamed tables with such a verifier.
  - It submits each turn on arrival.
  - Between events, it finishes the head turn once that turn's rows are back. So turns publish in arrival order
    while the table still searches.
  - Before the table's next non-turn event (`finished`), it finishes the remaining turns in order. A refused turn
    therefore still ends the table before its result is read.
  - The excess-label bound counts the unfinished turns.
  - As before, time spent checking counts toward neither watchdog.
  - A failed or cancelled table drops the turns no helper has started.

**Unchanged:**
- which checks run, and in what order;
- the in-process fallback when a helper dies (identical rows);
- the batched logit parity at the table's end;
- the native teacher, the GPU binaries, the replay and the recipe.

## Expected on the lab (estimates)

**Helper load.** The 4 helpers serve 54 tables. Each does about 13-14 tables × 16 turns × 44 ms, about 10 s of work
spread over the 18 s of search. So most turns are back soon after they arrive.

**Table end.** A table should end about 1-2 s after its search, around 20-24 s instead of about 37 s. The 54 teacher
CPUs then free up about 13 s sooner.

**Collection.**
- It should be 4-8 s shorter, about 3-5% of an iteration.
- It cannot be pinned down better: publishing the ordinary games also limits when collection ends.
- The finishing work per turn still runs on the trainer's lane threads (row objects and turn checks). It now runs
  during the search instead of after it.

**What to read:**
- `finalization.last_search_seconds`, against each table's search time;
- `native_backend.collection.actor_startup_seconds`;
- `timings.collection_seconds`;
- `finalization.row_preparation`:
  - `wait_seconds / turns` should fall well below the old 1.8 s;
  - `turn_seconds / turns` is comparable with the old `wait_seconds`.

**Cost.** No extra compute or data, and no CPU teacher rebuild.

## Checks

New `tests/RustBackendLab/test_teacher_turn_overlap_g12002.py`, 7 of 7:
- **Lane, with a stub verifier:**
  - turns are submitted on arrival and published in order before the result;
  - a turn whose rows are back is published while the table still searches, and a later turn waits for an earlier
    one;
  - a refused turn ends the table and drops the turns behind it;
  - the excess-label bound counts the unfinished turns.
- **Real `TurnVerifier` and helper pool:**
  - `submit` then `finish` admits exactly what `verify` admits, and nothing publishes before `finish`;
  - turns finish only in order;
  - without helpers, a turn is prepared in process at `finish`.

**Updated:** `test_shadow_verification.FailureLogs.test_streamed_worker_rejects_a_bad_turn_before_accepting_finished`.
Its streamed verifier now refuses at `finish` and not at `verify`. The table still ends before it reads the
`finished` frame.

**Existing tests that pass:**
- `test_teacher_rows`, `test_teacher_turn_ack`, `test_shadow_verification`, `test_gc_and_teacher_seal_g7258`,
  `test_collection_overlap`, `test_b07_sealing`: pass apart from 2 listed known failures.
- `test_g370_lab`, `test_g1490_restart`, `test_cpu_inference`: pass (the native `test_cpu_inference` tests skip
  locally).
- `test_b045`: passes apart from one failure that also fails on HEAD. It is now listed in
  `docs/KNOWN_TEST_FAILURES/KNOWN_TEST_FAILURES.md`.

**On the lab only:** the streamed CPU tables themselves. `test_cpu_inference.NativeWorkers` runs them through
`ensure_cpu`'s focused regressions. With no overlay change, the CPU teacher is not rebuilt, so run them there by hand
if wanted.

## Execution identity

`4607cd02dc34ad1bbaec54b6cc79137d647cd59e9f2036261f841649008499af` (after `96f396a2…`, the bounded-history change),
entry `g12002_teacher_turn_overlap` in `configs/learning/b07-replay-location-review.json`.

## Command

The change ships together with the g12002 bounded-history change (`G12002_BOUNDED_HISTORY.md`). Continue from the
committed generation N with the call's usual arguments, for example:

```
python scripts/continue-rust-g6190.py --expected-generation N --iterations 120 --share-target 0.065
```

Keep `--gpu-memory-cap-gib` if the call uses it.

**Roll back.** Revert the change, then continue the same way. Nothing persisted depends on it.
