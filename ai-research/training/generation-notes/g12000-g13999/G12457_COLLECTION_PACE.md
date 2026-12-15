# g12457: ordinary games skip the trainer's second pass, and the teacher keeps pace

Run `joint7-v11-2-g6190-soft8-unmasked`, export g12457 (`joint7-v11-2-g6190-soft8-unmasked-g12457-20261215T000244670173Z`).

Code-only: no recipe or config change. This is a trainer-only Python change: the CPU teacher is not rebuilt. Rows,
labels and the admission checks do not change, except one repeated check: the trainer no longer re-runs the
numeric checks on ordinary feature arrays that the publisher has just run (see "Ordinary games" below).

## Request (2026-12-14)

The g12457 review found that the g12002 turn overlap was correct but gained nothing. The user asked for these:

1. **Release CPU tickets early.** Each table gives its CPU ticket and core back when its native search reports
   finished. Its remaining turn checks don't need a ticket.
2. **Speed up ordinary collection.** Find where ordinary game collection is held back, and implement the speed-up.
3. **Even the helpers out.** Assign tables to the 4 row helpers by order (14/14/13/13), and give the helper queues
   1 MB pipes on Linux.
4. **Read the spool in chunks.** One read takes every frame that has arrived.
5. **Record timings.** Store each table's times (request, `finished` received, ticket released, lane end) and how
   long releasing the ticket takes, so that the next export locates the unexplained 10 s.

## Why (g12457 review)

### Ordinary games wait for the trainer's interpreter lock

- **Fixed end.** The ordinary collection ended about 80 s after the teacher started, however late it began. In the
  fast iterations (64 lanes at peak, about 20 s of planning first), `timings.collection_seconds` was about 86 s
  against 82.7 s.
- **One busy trainer.** The trainer process ran about 1.32 cores during collection. Its threads share one
  interpreter lock.
- **Every game crossed it twice.** A publisher process decodes a game's features from a shared-memory lease,
  prepares its rows and checks them: a finiteness pass and the action-selector check on every row
  (`replay_binding.seal_encoded`). It then pickled the rows, arrays included (about 390 rows and 22 MB per game),
  to the trainer. The trainer unpickled them and ran the same checks again (`ingress._seal_part`).
- **Cost per game,** measured on a captured lab game (299 rows, 14.2 MB of features): 34 ms to unpickle and 39 ms
  to seal again, about 73 ms of the trainer's interpreter time per game. The publisher spent 83 ms pickling.
- **The queue.** Per-game setup in the trainer had a median of 60 ms but a p90 of 1.07 s (115 s summed per
  iteration). Unfinished families peaked at 128, the cap, and 291 of 320 games were prepared before the collection
  ended. After the teacher lanes ended, 64 ordinary lanes with free tickets ran only about 6.3 games/s.
- **Switch interval.** Threads that wait on I/O (pipes, sockets, the spool) must take the lock back from the
  CPU-bound threads. At Python's default 5 ms switch interval, each such retake can wait up to 5 ms.

### The teacher

- **Uneven helpers.** The row helpers prepared about 10 turns/s each. A hash of the job id routed 16-18 tables to the
  busiest helper and 8-9 to the least busy (g12453-g12456; by order it would be 14/14/13/13).
- **64 KB pipes.** A turn's frame (a few hundred KB) went to its helper, and its rows came back, through 64 KB pipes.
  Each message took several writes and reads, and between them the helper waited for the trainer's queue threads
  to take the interpreter lock.
- **Held tickets.** A lane held its CPU ticket and core about 20 s past its native search, for the turn checks.
- **Unexplained 10 s.** About 10 s passed between the native tables' end and the last lane's end
  (`finalization.last_search_seconds` 39-44 s). Nothing in the export says where.

## Change

1. **Tickets at the native end** (`lab_teacher.py`).
   - `Worker.collect` takes `on_native_end`. It is called once, as the table's `finished` frame arrives and before
     the table's pending turns are checked.
   - `TeacherCollector` gives the CPU ticket back there. It also claims the lane's next table; without one, it frees
     the lane's core.
   - A table that fails, or never reports `finished`, still releases once, as its lane ends.
2. **Ordinary games by page** (`lab_shared.py`, `lab_pool.py`, `lab_transport.py`).
   - A fresh publisher knows where each decoded feature array lies in the lease: `read` records each feature
     page's offset. `lab_shared.by_page` replaces each prepared row's arrays with a `Page(part, offset, choice_ids)`.
     So the pickled result is about 1.2 MB instead of 15-22 MB.
   - The trainer copies each part's span of the lease once (`Registry.attach`), while the lease is still held. It
     rebuilds every row as read-only views of that copy (`lab_transport.page_arrays`, with its structure check).
     Each row is sealed without the second numeric pass (`seal_encoded(..., _checked=True)`), since the
     publisher's seal just ran it on the same bytes.
   - The trainer releases the lease only after the attach: the publication no longer releases it early.
   - Rows whose arrays are not views of a decoded page (an in-process publisher, cold-recovered families) travel
     as before.
   - `shared_buffers.pages` counts the families, rows, rows with arrays, bytes copied and seconds.
3. **1 ms switch interval** (`collection_gc.py`).
   - The collection window sets `sys.setswitchinterval(0.001)` and restores the previous value when it closes. The
     window covers both the ordinary collection and the teacher phase.
   - `collection_gc.switch_interval_seconds` records it.
4. **Helpers by order, 1 MB pipes** (`lab_teacher_rows.py`, `lab_teacher_finalization.py`).
   - `RowSession(order=...)`: table i of the collection always goes to helper i % 4, so 54 tables split
     14/14/13/13. A table outside the order (none in a collection) still goes by its hash.
   - On Linux, each helper's call and result pipes are set to 1 MB (`fcntl F_SETPIPE_SZ`, `PIPE_BYTES`). That is
     the default maximum for an unprivileged process. A refused size keeps 64 KB, and the report shows it.
   - `row_preparation` gains `helper_tables`, `helper_turns`, `helper_seconds` and `pipe_bytes`.
5. **Chunked spool reads** (`lab_teacher.py`).
   - `Frames` replaces the per-frame reads. One read fills a buffer (4 MB for a group reader, 1 MB for a single
     table's) with every byte that has arrived. The frames in it are cut from memory before the next read. A larger
     frame grows the buffer.
   - The same frame bounds, end-of-output and stop checks apply.
   - `table_group.readers` counts each group process's reads, frames and bytes.
6. **Per-table times** (`lab_teacher.py`).
   - Each table's `collection_metrics` entry gains trainer-clock times from the collection start:
     - `lane_began_seconds`, `requested_seconds`;
     - `finished_received_seconds` (the reader got the frame) and `finished_taken_seconds` (the lane took it up);
     - `ticket_released_seconds` and `ticket_release_spent_seconds` (how long the release itself took);
     - `core_released_seconds` and `core_release_spent_seconds`;
     - `lane_end_seconds`.
   - `finalization.table_times` reduces them to spans (median and max over the tables):
     - `ticket_and_bootstrap`;
     - `native_and_reader`, with `reader_lag` = that minus the native `elapsed_ns`;
     - `lane_pickup`;
     - `release`, `release_spent` and `core_release_spent`;
     - `turn_checks`.
   - `last_table` gives the whole timeline of the table whose lane ended last.
   - `finalization.ticket_release` reports when the tickets went back (median, last, how many at the native end).

**Unchanged:**
- which rows and labels are admitted, and every other check (identity, structure, legality, receipts, turn order,
  logit parity);
- the native teacher, the GPU binaries, the replay and the recipe.

## Benchmarks (local scratch, `tmp/g12457-perf/`, not the lab)

**Ordinary handoff, one captured lab game (Windows, `attach_bench2.py`, medians):**

| Step | Now | By page |
|---|---|---|
| Publisher pickles the result | 83 ms (15.5 MB) | 28 ms (1.18 MB) |
| Trainer unpickles | 34 ms | 16 ms |
| Trainer seals or attaches | 39 ms (full seal) | 10 ms (copy and views) |
| Trainer total per game | about 73 ms | about 27 ms |

**Ordinary handoff, 24 publishers into one trainer (WSL, `handoff_bench.py`, games/s):**

| Trainer load | Now, 5 ms | Now, 1 ms | By page, 5 ms | By page, 1 ms |
|---|---|---|---|---|
| No busy threads | 5.4 | 5.9 | 69.0 | 63.1 |
| 2 busy threads | 1.3 | 3.0 | 46.1 | 53.1 |

**Row helpers, 4 helpers, 46 ms of work per turn (WSL, `pipeline_bench.py`, turns/s per helper; at most 21.7):**

| Trainer load | 64 KB, 5 ms (now) | 64 KB, 1 ms | 1 MB, 5 ms | 1 MB, 1 ms |
|---|---|---|---|---|
| 2 busy threads | 10.3 | 16.1 | 15.2 | 18.9 |
| 4 busy threads | 6.9 | 13.5 | 9.3 | 15.8 |

The busy threads themselves ran about 8-12% fewer loops at 1 ms (CPU-bound Python threads hand the lock over more
often).

**Spool reader, 27 tables × 64 turns written over 20 s into one reader (WSL, `pump_bench.py`).** How far behind the
reader was over the last 2 s, and when it read the last `finished` frame:

| Trainer load | Per-frame reads, 5 ms (now) | Per-frame reads, 1 ms | One read per arrival, 5 ms | One read per arrival, 1 ms |
|---|---|---|---|---|
| 2 busy threads | 0.37 s behind, last at 20.5 s | 0.08 s, 20.3 s | 0.06 s, 20.2 s | 0.04 s, 20.2 s |
| 4 busy threads | **10.56 s behind, last at 30.7 s** | 0.27 s, 20.5 s | 0.14 s, 20.3 s | 0.10 s, 20.2 s |

With 4 busy threads at the 5 ms interval, the per-frame reader fell about 10 s behind. That is the size of the
unexplained gap, so the reader is the likely cause. `table_times.reader_lag` will confirm it or rule it out on the
lab.

## Expected on the lab (estimates)

- **Ordinary collection.** The trainer's interpreter time per game falls from about 73 ms to about 27 ms. The
  games should then stop queueing for the trainer, and the collection could end close to the teacher's end instead
  of about 80 s after the teacher's start. That could save up to about 20 s per iteration. It cannot be pinned down
  locally: the lab's real mix of lanes, publishers and trainer threads decides it.
- **Teacher.** The busiest helper gets 14 tables instead of 16-18, and each helper should prepare about 1.5-2 times
  as many turns per second. So the turn checks should end soon after the searches. Tickets and cores go back at
  the native end, so the ordinary lanes on the 54 teacher CPUs start about 20 s sooner.
- **Unexplained 10 s.** The reader benchmark suggests the group reader fell behind its tables. Both the chunked
  reads and the 1 ms interval each kept it within 0.3 s there. `finalization.table_times` will show which span holds
  any time left: the reader (`reader_lag`), the lane (`lane_pickup`), the release (`release_spent`) or the checks
  (`turn_checks`).

**Costs.**
- No extra compute or data, and no CPU teacher rebuild.
- An ordinary lease is held until the trainer has copied its pages, about 10 ms longer per game.
- The trainer copies each game's features once (about 14-22 MB, under the lock for under 10 ms).
- The trainer no longer repeats the publisher's finiteness and selector checks on ordinary features. Structure
  (shapes, dtypes, choice ids) is still checked on the trainer's own copy.
- At the 1 ms switch interval, CPU-bound Python threads ran about 8-12% slower in the benchmark.
- 8 MB of pipe buffers for the 4 helpers; a 4 MB buffer per group reader.

## What to read

- `timings.collection_seconds`, and when the ordinary collection ends against the teacher.
- `native_backend.collection.shared_buffers.pages`: `rows_with_arrays` should be nearly all of `rows`.
- `collection_gc.switch_interval_seconds`: 0.001.
- `teacher_phase.collection.finalization`:
  - `ticket_release`: `at_native_end` should equal the table count, with `median_seconds` near the searches' end;
  - `table_times`: the spans and `last_table`, to locate the 10 s;
  - `row_preparation`: `helper_tables` [14, 14, 13, 13], `helper_turns`, `helper_seconds` and `pipe_bytes` (1 MB
    each on the lab);
  - `table_group.readers`: frames per read above 1 means the reader is batching;
  - `last_search_seconds` against the tables' native `elapsed_ns`.
- `native_backend.collection.actor_startup_seconds`.

## Checks

**New tests** (in `tests/RustBackendLab/`; all pass):

- **`test_shared_pages_g12457.py`, 8 tests:**
  - `read` names each feature page by its offset in the lease;
  - rows by page come back as sealed read-only views, without the second numeric pass;
  - only a decoded page's own views are named;
  - a page outside its lease, or after release, is refused;
  - a fresh publisher names every page, and the trainer rebuilds the rows exactly; an in-process publisher keeps
    its arrays;
  - real spawned publishers in a `NativePool` send pages, and the pool attaches them before it releases the lease
    (no lease left active);
  - collection runs at the 1 ms switch interval and restores the previous one.
- **`test_teacher_ticket_release_g12457.py`, 10 tests:**
  - the `finished` signal comes once, before the pending turns are checked;
  - a turn refused during the search ends the table without the signal;
  - with the real `TeacherCollector`:
    - the ticket and core return at the native end while the checks still run;
    - a following table keeps the core and takes a ticket again;
    - a failing check releases once and fails the collection;
    - a table that never signals releases as its lane ends;
  - the recorded times come in order, and `table_times` computes its spans and names the last table.
- **`test_teacher_pace_g12457.py`, 11 tests:**
  - `Frames`:
    - one read takes every arrived frame;
    - a frame cut by the writer waits for its rest;
    - a larger frame grows the buffer;
    - frame bounds, an exited writer, a stop and a closed pipe are all handled;
  - a real `TableGroup` routes a scripted group process's tagged frames to their tables, through the spool and
    through a pipe;
  - 54 tables go to the helpers 14/14/13/13 by order, and each table always goes to the same helper; a table outside
    the order goes by its hash; helper turn counts;
  - 1 MB pipes on Linux and an unchanged pipe elsewhere. The Linux case skips on Windows; it was run in WSL
    (`tmp/g12457-perf/widen_check.py`: both pipes 1,048,576 bytes, and a 768 KB round trip).

**Updated:** `test_collection_overlap.py`, whose fake `Worker.collect` now takes `on_native_end`.

**Regression:** 22 modules, 314 tests. Modules:
- teacher rows, turn overlap, turn ack, shadow verification, g7258 seal, collection overlap and the spool;
- publisher decode, collector performance, B07, B07 sealing, B07 recovery speed;
- iteration speed g3658, exit thaw g9114, CPU inference, ordinary autoplay;
- the identity-bound `test_g1490_restart`, `test_g370_lab` and `test_soft_policy_g3423.Recipe`.

All pass except 9 failures, all in `docs/KNOWN_TEST_FAILURES/KNOWN_TEST_FAILURES.md`:
- the 6 errors were listed before;
- the 3 failures fail the same way with HEAD's files and are now listed (they expect own-data hash checks that g6120
  removed).

39 tests skip locally (native, GPU and Linux-only). After the re-record, the B07 adoption and predecessor-resume
tests pass.

**On the lab only:** the real CPU teacher group and the real ordinary actors at full scale.

## Execution identity

`65aa005f8851a919508b09d18dbb184be651a8424501f988f7855b3bb26d4eaf` (after `4607cd02…`, the g12002 turn overlap),
entry `g12457_collection_pace` in `configs/learning/b07-replay-location-review.json`.

That file's `changes` entry for `lab_transport.py` had a stale `after` hash: later "Update repository files" commits
changed the file without recording it there. The identity has covered HEAD's file since. The entry keeps its first
`before` and now records this change's `after`.

## Command

Continue from the committed generation N with the call's usual arguments, for example:

```
python scripts/continue-rust-g6190.py --expected-generation N --iterations 120 --share-target 0.065
```

Keep `--gpu-memory-cap-gib` if the call uses it.

**Roll back.** Revert the change, then continue the same way. Nothing persisted depends on it.
