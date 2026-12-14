# g12002: the pool refresh and the cleanup stop growing with the run

Run `joint7-v11-2-g6190-soft8-unmasked`, export g12002 (`joint7-v11-2-g6190-soft8-unmasked-g12002-20261214T034954612422Z`).

Code-only: no recipe or config change, and nothing the trainer trains on changes. The committed buffers, the reports
and the compact history stop carrying lists that grow with the run.

## Request (2026-12-13)

Find why the pool refresh and the cleanup grow with the run, and make their cost flat. The g12002 performance
review found both growing.

## What grew

**Pool admission refresh** (every 25 iterations):

| | g9274 | g9574 | g9874 | g10299 | g10899 | g11974 |
| --- | --- | --- | --- | --- | --- | --- |
| refresh | 13.5 s | 18 s | 21 s | 29 s | 36 s | 50 s |

Its member loop (`member_seconds`) went from 14.4 s (g9399) to 47.8 s (g11999). Both runs scored the same 16 members
on 2,060 positions.

**Cleanup** (every 5 iterations): 11 s → 20-24 s.

| part | g9399 | g10999 | g11999 |
| --- | --- | --- | --- |
| plan | 7.04 s | 10.46 s | 12.02 s |
| of which references | 4.14 s | 5.74 s | 6.01 s |
| archive and move | 3.17 s | 6.49 s | 8.07 s |
| of which history (`compact_history`) | 1.99 s | 5.08 s | 6.89 s |

**Also growing:**
- Registering one exported bundle in a rating slot: 0.72 s at g9390, 2.64 s at g11990.
- Every iteration, g9384 → g12001:
  - the checkpoint, 1.09 → 2.68 s;
  - the commit's search-value check (`commit_timings.owner_cleanup_parts.SearchValueIteration`), 0.20 → 0.64 s;
  - the report write, 0.15 → 0.38 s.

## Cause

Two append-only lists of retired shard receipts, and one dict that lives as long as the trainer process.

1. **`ValueBuffer.retired`** (`search_value_rows.py`).
   - Each teacher table publishes one value shard. The shard retires 16 generations later (train) or 20 (held-out),
     and its receipt was then kept in `retired` for good.
   - That is 54 receipts a generation since the g8136 restart, about 209,000 at g12002. The g8770 test export's
     population file already held 33,356.
   - The list is in the search-value payload of every checkpoint's `training`. `slim_checkpoint` keeps it in every
     population, pool and rated file made from a checkpoint.
2. **`TeacherBuffer.retired`** (`teacher_buffer.py`).
   - 2 receipts a generation: 7,715 at g12002, 3.7 MB of JSON.
   - It is in `state.json` three times: `teacher_phase`, and the two `recent_training` reports.
   - It is also in every report, in each of the 128 summaries in `retention-history.json`, and in every checkpoint.
3. **`search_value.vp_payments_per_table`** (`search_value_phase.py`).
   - The search-value phase creates its report once per trainer process, and this dict kept every table since then.
   - At g12001 it held 54,000 tables: 20.6 MB of the report's 31.3 MB.

Nothing read the old receipts or the old payments.

**How each job pays for them.**
- **Pool refresh and ratings.** Each member or rated opponent is loaded with `torch.load(weights_only=True)`. Its
  unpickler is pure Python, so the time follows the number of objects in `training`, not the file size. On the
  laptop (median of 3):

  | file | size | load |
  | --- | --- | --- |
  | without the retired lists | 38.2 MB | 0.18 s |
  | g8770's lists (33,356 value + 1,251 teacher) | 49.4 MB | 3.44 s |
  | g12002-sized lists (about 209,000 + 7,715) | 64.6 MB | 10.27 s |

  The same files load in 0.19-0.25 s with `weights_only=False`. The trainer must keep the strict loader.
- **Cleanup.** It reads these files, all of which carry the lists:
  - The reference scan reads `state.json`: 16.7 MB at g9385, 26.2 MB at g12002.
  - The plan reads each expiring report: 13.7 MB at g9384, 31.3 MB at g12001.
  - `compact_history` reads, re-compacts and rewrites the whole `retention-history.json` at every cleanup. Each
    summary grew from 1.42 MB (g9385) to 3.93 MB (g12002), and 3.6 MB of that is the teacher list. The file is about
    500 MB in all.
- **Every iteration.** Laptop timings with about 208,000 value receipts:
  - `ValueBuffer.retire` tested each of the 54 retiring receipts against the whole list: 0.93 s.
  - The payload deep-copied the list: 1.82 s.
  - `bundle_id` hashed the list value by value, three times (checkpoint, state, commit check): 2.27 s each.
  - The search-value report was deep-copied (1.42 s) and encoded (0.66 s) with its 54,000 payments.

  With the roughly 500 receipts the list now holds, all of this takes about 0.01 s.

## Change

- **`teacher_buffer.py`:** `RETIRED_GENERATIONS = 24`. `window()` keeps only retired receipts that are at most 24
  generations old. The receipts retiring now are always kept, so `committed()` still releases their rows.
- **`search_value_rows.py`:**
  - The same rule in `retire()`. 24 is above both windows (train 16, held-out 20), and above the held-out ages that
    `search_head_refresh` reads back from the list (under 20).
  - The resume's directory check accepts a shard whose name (`NNNNNN-split[-digest].json.gz`) has a generation below
    every listed receipt. Such a shard retired before the horizon.
  - Still refused: an unfinished publication (it is never older than a committed receipt) and any other unknown name.
- **`search_value_phase.py`:** `vp_payments_per_table` holds the current iteration's tables only. `teacher_vp` reads
  each report's own tables, and only for reports without `collection.vp`.
- **`history.py`:** a summary keeps `teacher_phase.buffer.retired_count` instead of the receipts.
  - `compact_history` re-compacts every summary it keeps, so the history shrinks at the first cleanup.
  - None of the history's readers uses the buffer: the VP history, the g5466 and g5685 norm searches, and the
    snapshot baseline.

**Compatibility.** A buffer saved before the change, with the full lists, resumes as before. It is trimmed at its first
retirement.

**Files.** Every shard stays on disk. Retention never deleted from `teacher-labels/` or `search-values/`, and still
does not.

**Unchanged:** the buffers' windows (what each iteration trains on), the labels, the rows, the recipe, the replay and
the native code.

## What it does not reach

- **Existing population, pool and rated files.**
  - They keep their large `training` payloads: they are immutable and identified by their hashes. New files are small.
  - So the pool refresh and the rating registration fall gradually: as old members are replaced, and as the 80 rated
    checkpoints roll over (about 1,600 iterations, at one rated checkpoint per 20 iterations).
- **The run's file count.**
  - `search-values/` gains 54 shards an iteration and `teacher-labels/` 4 files, and neither is pruned.
  - Retention walks the whole run twice per cleanup: `controls(run)` and the profile-trace scan.
  - This is a slow growth: an estimated few tenths of a second per cleanup for every 50,000 files. The shards also
    take disk space.
  - Bounding it would mean deleting retired shards, which this change does not do.

## Expected on the lab (estimates)

- **Files:**
  - `state.json`: 26 → about 15 MB from the first commit.
  - A report: 31 → about 7 MB.
  - `retention-history.json`: about 500 → about 40 MB at the first cleanup. That cleanup still reads the old file
    once.
  - New checkpoints and population files: about 39 MB instead of 65. On the laptop that is a weights-only load of
    about 0.2 s instead of 10 s.
- **Every iteration:** about 2-3 s less than at g12001, in the checkpoint, the commit check and the report write.
- **Cleanup:**
  - The history part falls under 1 s after the first cleanup.
  - The plan and the reference scan read the smaller reports and state.
  - Expect about 11 s again, as at g9399.
- **Pool refresh and rating registration:** they fall gradually, as described above.
- **What to read:**
  - `timings.checkpoint_seconds`;
  - `commit_timings.owner_cleanup_parts.SearchValueIteration`;
  - the cleanup's `timings` (`plan_seconds`, `references_seconds`, `history_seconds`);
  - `timings.pool_admission_seconds` and the probe's `member_seconds`.

**Cost.** No extra compute or data.

## Checks

New `tests/Recovery/test_bounded_history_g12002.py`, 4 of 4:
- **Teacher:** only recent retirements stay listed, and the ones retiring now are released at the commit.
- **Value buffer:**
  - Recent retirements stay listed, and older shards pass the resume check.
  - A buffer saved before the change resumes and is trimmed.
  - Still refused: an unknown shard of a listed generation, an unfinished newer shard, and a foreign name.
- **History:** a summary keeps the count, and a cleanup that archives nothing trims older summaries.
- **Payments:** each report carries only its own tables.

Existing tests:
- `test_iteration_speed_g5466.TeacherCommit`, `test_ppo_speed_g6120.ValueRows`, `test_diagnostics_cleanup`: pass.
- `test_search_auxiliary_g3423`, `test_search_rows_g3471`: pass.
- `test_search_head_refresh`: passes, apart from 3 known failures with stale encoded fixtures, listed in
  `docs/KNOWN_TEST_FAILURES/KNOWN_TEST_FAILURES.md`.

## Execution identity

`96f396a2a0c700c43de0fc9837e07106ded7c62b383ad94c62453b547ceeb65d` (after `f807c125…`), entry
`g12002_bounded_history` in `configs/learning/b07-replay-location-review.json`.

## Command

The change applies from the next continuation, at its committed generation N, with the call's usual arguments. For
example:

```
python scripts/continue-rust-g6190.py --expected-generation N --iterations 120 --share-target 0.065
```

- Keep `--gpu-memory-cap-gib` if the call uses it.
- If the g12002 call with `--soft-policy-weight 4` has not started yet, it can carry this change too.

**Roll back.** Revert the change, then continue the same way. The old code refuses a `search-values/` folder that holds
shards missing from the list. So first move the shards older than the oldest listed receipt out of that folder.
Nothing reads them.
