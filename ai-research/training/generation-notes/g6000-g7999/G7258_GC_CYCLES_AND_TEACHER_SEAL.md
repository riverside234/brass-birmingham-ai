# g7258: cycle-free sealed games, the full GC pass, and teacher label sealing

Run `joint7-v11-2-g6190-soft8-unmasked`, newest export g7258
(`joint7-v11-2-g6190-soft8-unmasked-g7258-20261202T065518341469Z`, iterations 7253-7257 in process 2277568, retention
summaries back to g6999; the g7118, g7160 and g7170 exports cover the restarts at g7119, g7160 and g7170). Code-only:
no recipe or config change; the same rows, labels, shard bytes and weights.

## Request (2026-12-02)

1. The g6969 memory rollback fixed the slowdown. Review the export for remaining performance problems and fix them;
   check whether the slow pageable copies are gone.
2. Speed up the full GC pass after each commit (about 15 s per iteration, walking about 14M objects).
3. Speed up the teacher finalization's trainer-side work during collection (label check 18-25 s, deferred sealing
   5-8 s).

No long benchmarks or tests on the laptop.

## Where an iteration goes (g7000-g7252, medians)

| part | seconds |
| --- | --- |
| iteration | 140.5 |
| collection (82.1 in the current process) | 80.5 |
| PPO | 19.5 |
| full GC pass | 14.6 (every iteration) |
| value phase | 12.4 |
| replay load | 2.9 |
| teacher tail after ordinary collection | 2.5 (p90 13.5) |

Periodic costs, averaged per iteration:

| cost | how often | per iteration |
| --- | --- | --- |
| rating slot | 47 s every 20 iterations (128 games on 64 workers) | 2.4 s |
| cleanup | 15.5 s every 5 iterations (8.5 s of it the reference scan) | 3.1 s |
| pool-probe refresh | 13.7 s every 25 iterations (11.1 s loading and scoring members) | 0.6 s |

### The slow copies are gone

Teacher staged rows take 0.31 s (median; p90 0.41 s) against 2.03 s in the slow mode at g6969. PPO device rows take
1.3-1.5 s (actor) and 1.2-1.4 s (critic), and PPO is 19.5 s (p90 21.1 s).

## 1. The full GC pass

### What it walked and why it ran every iteration

`iteration_gc.full_collection` freed 3.66-3.73M cyclic objects every iteration. Above 500k per iteration, the g5466
cadence runs the pass every iteration instead of every 5th, and it took 12 s after a restart, rising to 16 s. Each
process starts with 9.7M frozen objects and settles at 13.7-14.0M. Its first pass, at iteration 5, freed 18.9M objects
in 28-29 s (g7164, g7174).

The cause is one reference cycle per sealed game. Every ordinary game is sealed with an `OwnedTree`, in both the
live-publication and the replay-read paths. Its cache, `id -> (source, frozen)`, kept every frozen child, and every
child (`OwnedDict` / `OwnedList`) pointed back at the tree through `_owner`. When a game was dropped, its rows, views
and choices (all of its decoded JSON) became cyclic garbage that only the full pass could free.

On the b03 fixture (one published game, read back and its rows read), a dropped game left about 907 cyclic objects
per row before the fix and none after. NumPy's `.npy` header parser leaves 44 objects per read.

A second fault: at g7254 the pass "ran" in 2 µs and found nothing. CPython's `gc.collect()` returns 0 without a pass
while another thread is inside a collection (that thread's finalizers can release the GIL). The policy read that as
no garbage, skipped four passes, and frozen objects grew 13.9M → 18.7M → 23.4M, which a later pass would have to free.

### Change

- **`admitted_inputs`:** each owned container caches its own frozen children (`_children`, by dict key or list index,
  negative indices normalized), and nothing points back up. Repeated access through the same container returns the
  same child; immutability, copying, pickling and JSON output are unchanged. A dropped game is freed by reference
  counting.
- **`collection_gc._full_pass`:** a pass counts as run only if this thread saw its own generation-2 collection end
  (`gc.callbacks` run in the collecting thread). It retries every 20 ms for up to 1 s. If it still cannot run,
  `finish()` reports `ran: false, reason: collector_busy` and stays due for the next iteration. The report gains
  `attempts`.

Expected (unverified on the lab): little cyclic garbage per iteration, so the existing cadence runs the pass every
5th iteration. That saves about 11-12 s on the average iteration. The pass itself still walks about 14M live objects
when it runs, and the 28-29 s first pass after a restart goes away.

## 2. Teacher finalization on the trainer

### The label check is mostly waiting

| | |
| --- | --- |
| rows checked (8 per table) | 432 |
| batches | 16 |
| thread time | 20.5 s |
| collation | 10.6 s (24 ms per row; about 0.05 ms of checks per row uncontended) |
| forward dispatch | 9.2 s (0.58 s per batch) |

Each pageable copy and each preempted forward waits its turn for the GIL among the trainer's collection threads.

A table releases its CPU ticket when its search ends, before its check is queued. Detrended over g7171-g7252, the
check's correlation with collection time is +0.18, so it is not on the critical path, and it is unchanged.

### Deferred sealing is on the critical path

Over g7171-g7252, with process age removed, deferred sealing (median 6.9 s) correlates with collection time at
r = +0.81. Most of it is the train shard's `TeacherBuffer.publish`: 1,548 rows with full views, about 6 s while
ordinary games finish and 2.5 s when they already had (g7257). The ordinary tail is publication-bound (unfinished
families at the 128 limit), so trainer GIL work there delays the draining of finished games.

Per row on a real teacher shard (89 KB rows, 110 history events, uncontended):

| step | per row |
| --- | --- |
| canonical JSON | 0.93 ms |
| gzip (releases the GIL) | 0.53 ms |
| array sealing | 0.084 ms |

The trainer also re-encoded every turn's rows as JSON (about 1 ms per row, 1,672 rows) only to send them to the row
helpers.

### Change

- **Raw frames to the helpers:** both teacher readers keep each turn's metadata frame bytes (`lab_teacher`), and the
  verifier hands those bytes to the row helper, which parses exactly what the trainer parsed (`raw=`). The trainer no
  longer encodes the rows for the helpers.
- **Lines back from the helpers:** before validation the helper encodes every row with the shard's formula
  (`json.dumps(sort_keys=True, separators=(',', ':'), allow_nan=False)`) and returns each accepted row's line. The
  trainer attaches it to its own frozen row (`canonical_inputs.attach_row`, bound to that object).
- **Shard writer:** `teacher_buffer.shard_content` joins the carried lines, encodes any row without one as before,
  and checks the first carried line of each shard against the trainer's own encoding. The shard's bytes and sha256
  are unchanged.

Expected (unverified): about 1.5 s of uncontended JSON encoding leaves the train-shard seal (several seconds under
contention), and about 1.7 s leaves the teacher phase. How much that shortens collection depends on the tail; the
next export's `deferred_sealing_seconds` and `collection_seconds` will show it.

## Cost

- **GC:** cyclic garbage from other sources waits up to 5 iterations for the pass, as designed at g5466.
- **Owned containers:** one empty dict each for the child cache (allocated untracked). The tree no longer keeps every
  source container alive.
- **Teacher helpers:**
  - about 1 ms of CPU per row in the 4 helper processes (about 25% busy before);
  - each accepted row's line (about 89 KB) comes back over the pipe and stays with the row until the shard is
    written: roughly 150 MB of trainer memory during collection.

## Not changed (candidates)

- **Cleanup reference scan** (8.5 s every 5 iterations): it re-reads every `state.json` under `artifacts/`, and the
  code forbids caching across passes because it fails closed before deleting files.
- **Rating slot** (47 s every 20 iterations): the rating protocol's 128 games.
- **Pool-probe refresh** (about 0.7 s per member every 25 iterations): it could keep member weights loaded.
- **Ordinary publication**, which bounds the collection tail. Per game across 320 games:

  | step | per game |
  | --- | --- |
  | part read | 422 ms |
  | feature cache | 132 ms |
  | replay write and hash | 99 ms |
  | validation | 52 ms |
  | JSON | 26 ms |
  | seal | 17 ms |

- **Process-age drift:** within one trainer process, collection grows by about 7.8 s and the GC pass by about 3.9 s
  per 100 iterations, and frozen objects grow by about 2.7k per iteration. The GC change removes most allocation
  churn; whether the drift stops is unverified.

## Checks

- **`test_gc_and_teacher_seal_g7258` (new, 7 tests):**
  - a dropped sealed fixture game leaves no owned containers for the full pass (before: about 7,300 cyclic objects
    for 8 rows);
  - owned children stay stable and immutable through access, copying and pickling;
  - with another thread's collection held open by a blocking finalizer (the g7254 case), the pass waits and then
    runs; if it cannot run it reports `collector_busy` and runs next iteration;
  - helper lines equal the trainer's encoding of the same frame, including tricky floats and escapes, and a shard
    joins them byte for byte like the old formula. A wrong line is refused;
  - a raw frame sent to a real helper process comes back with lines, and its rows match in-process admission.
- **Focused existing suites:** `test_teacher_rows`, `test_teacher_turn_ack`, `test_iteration_speed_g5466`,
  `test_iteration_speed_g3658`, `test_b03`, `test_collector_performance_tail`, `test_b07_sealing`,
  `test_collection_overlap`, `test_ppo_speed_g6120`: 139 tests, 130 pass and 5 skip.
  - 7 errors were the execution-identity check before the re-record; they pass after it.
  - 4 fail identically at HEAD with these changes stashed: one was already listed, and three are added to
    `docs/KNOWN_TEST_FAILURES/KNOWN_TEST_FAILURES.md`.
  - After the last edit (one copy per teacher frame) the new tests, `test_teacher_turn_ack`, and `test_teacher_rows`'
    `RowPreparation` and `Freeze` tests were re-run: 19 tests, all pass.

## Execution identity

`df940ca78f3d1b1ef4ec8e967d94ec58215905c4113e7d4ab86da867f49cb345` (after `fd3f1b72…`), entry
`g7258_gc_cycles_and_teacher_seal` in `configs/learning/b07-replay-location-review.json`. The teacher producer
fingerprint covers `lab_teacher_overlay.py` and the Rust sources only, so it is unchanged. There is no Rust change
and no rebuild.

## Command

```
python scripts/continue-rust-g6190.py --expected-generation 7258 --iterations 10 --share-target 0.065
```
