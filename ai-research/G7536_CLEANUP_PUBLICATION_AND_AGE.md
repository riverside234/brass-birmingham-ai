# g7536: the real GC cycle, a run-local cleanup, the publisher's per-game work, and process-age drift

Run `joint7-v11-2-g6190-soft8-unmasked`, newest export g7536
(`joint7-v11-2-g6190-soft8-unmasked-g7536-20261202T195126444708Z`: reports for g7533-g7535 in process 2651154,
retention summaries back to g7405; the g7258 and g7272 exports cover g7258-g7271). Code-only: no recipe or config
change; the same rows, labels, weights and replay bytes.

## Request (2026-12-02)

1. Cleanup takes 15.5 s every 5 iterations, mostly a reference scan that reads other runs' files. Move the files
   the run trains with into its own folder at continue, so the scan does not need other folders.
2. Ordinary game publication bounds the end of collection; reading each game's parts is the largest step (422 ms).
3. Explain why the trainer slows with process age, and fix it.

No long benchmarks or tests on the laptop.

## What the g7258 changes did

- The slow copies stay gone. Deferred teacher sealing fell from 6.9 s to about 5 s (median, g7405-g7532).
- The full GC pass did not change: it still freed 3.70-3.74M cyclic objects every iteration, so it still ran every
  iteration (median 15.0 s). The new `attempts` field shows the g7258 code ran. The first pass after the g7258
  restart freed 18.9M objects in 35 s, as before. The owned-tree cycle was real on the fixture but was not the
  lab's source.

Where an iteration goes (g7405-g7532, medians): iteration 140.0 s, collection 78.9, full GC pass 15.0, PPO 19.9,
value phase 12.8, replay load 3.0.

## 1. The cycle that held every iteration's PPO rows

The replay ingress (`ingress.StreamingCollection`) seals each published game's prepared rows on a thread pool. It
kept every sealing future in `self.sealed`, and each future's done-callback was `lambda _: self.retire_source(path)`,
a closure over the collection. A future keeps its callbacks after it finishes, so the collection, its futures and
their results (every prepared row of the iteration) formed one reference cycle.

- 124,710 prepared rows per iteration at about 30 GC-tracked objects each (dicts of plain strings are untracked)
  make the 3.7M.
- The cycle forms only when sealing finishes after the callback is added. On the lab it always does; in the
  fixtures sealing was already done, so the callback ran at once and was never stored. That is why the g5466 and
  g7258 fixture censuses missed it.
- The rows outlived PPO and the value phase. The collection object lived on as a local until the next iteration,
  so the rows (with their feature arrays) were still in memory during the next collection. Only the next full pass
  freed them, which kept that pass at every iteration.

Reproduced on a fixture whose sealing outlasts the callback registration: before the change every row of a dropped
collection is cyclic garbage; after it, none.

**Change:**
- The callback is a `partial` over the futures dict, lock and slot semaphore it updates, not over the collection.
- `__exit__` drops the futures, so after the collection closes the rows live only in the trainer's own references
  (its learner data and the value phase's snapshot rows), and reference counting frees them when those go.
- `collection_gc`: if a process's full pass still finds more than 500k cyclic objects per iteration, its next pass
  runs once with `DEBUG_SAVEALL` and reports a type census (`full_collection.census`). Those objects are released
  and freed by the following pass. This is so a remaining source can be named from the next export instead of
  guessed a third time.

Expected (unverified): little cyclic garbage per iteration, so the existing cadence runs the full pass every 5th
iteration. That is about −12 s on the average iteration. The first pass after a restart frees little.

## 2. Cleanup

At g7534 cleanup took 16.7 s:

| part | seconds |
| --- | --- |
| plan | 13.8 (reference scan 8.7) |
| move to quarantine | 2.9 |
| report history | 1.6 |

The final purge then took 21.6 s in a background thread beside the next iteration.

### What the scan read

Every pass walked all of `artifacts/`, then read every run's `state.json` and every JSON file those name. That
included each run's rating archive: this run's alone is a 60 MB JSON of game outcomes with no file path in it, which
took 0.9 s to parse and 1.1 s to walk on the laptop. The scan reads other runs to find their references into this
run, because a cleanup may only delete files nothing pins.

Moving this run's own dependencies into its folder does not by itself remove that need, so both halves are done.

### Change: run-local scan

`retention.references(scope=...)`:
- `'all'` (as before) reads every control file.
- `'run'` reads only the run's own control files, plus what other runs pinned inside it.
- `'outside'` reads only the control files outside the run.

Each scope follows every manifest its control files name, so `'run'` and `'outside'` together pin exactly what
`'all'` pins. A test checks this.

The trainer's scheduled cleanup uses `'run'`. Its first cleanup in each trainer process runs the `'outside'` scan
once and records the result in `.retention/outside-pins.json`, bound to that process. Manual cleanups keep `'all'`.

**Rule this adds:** a run or experiment that starts using a file of this run while the trainer runs is not seen
until the trainer's next start. It should copy the file, or add a `pins.json` naming it inside this run; pins files
inside the run are read at every cleanup.

### Change: other plan costs

- A referenced manifest whose bytes contain no `.pt"`, `.json"`, `.jsonl"`, `.jsonl.gz"`, `.npz"` or `.svg"` names
  nothing the scan pins or follows, so it is not parsed. The rating archive is the large case. A truncated file is
  still refused.
- The history names all 7,537 generation checkpoints, almost all deleted long ago. One listing of the run folder
  now skips those not on disk; before, each one got a path resolution and link checks.
- A size-verified (automatic) cleanup journals its moves and its purge in one batch, not batches of 512. That cuts
  the move from 28 rewrites of the whole 2 MB manifest to 4, and the background purge's similarly. The crash
  recovery already handles a partly moved batch.

Expected (unverified):
- references 8.7 s → about 1-2 s (this run's 12 MB state, its slot reports and the 6.6 MB IL-KL manifest);
- cleanup about 16.7 s → 6-8 s every 5 iterations, about −2 s per iteration on average;
- a shorter background purge beside the next collection.

The first cleanup of each process still pays the outside scan once (about 8 s).

### Run imports (`run_imports`)

At g7536 the live state named 20 weights files in two other runs:
- the 18 rated checkpoints carried over from the g6190 restart's source run (`…g4970-rail025-soft8-beta0.02/population`);
- the generation-0 rating agent (`…g1190-restart-3/population`);
- the trained-start baseline, which is also the origin seed (`…g1190-restart-3/seed`).

Rating slots load them every 20 iterations.

At each start, after the startup rating slots (so no slot is open), the trainer:
1. places each one in this run's `population/` under its own name, as a hard link (no extra disk) or else a copy,
   with its sha256 checked. Three are already there with identical bytes and are reused, so 17 are placed;
2. backs up the state once (`configuration-history/run-imports-g7536/state-before.json`);
3. points every live reference at the in-run copy, and writes a receipt (`.retention/imported-dependencies.json`).

The origin seed and the trained-start baseline keep naming one file, because `rating_coverage.seed_reference`
requires them equal. Records keep their old paths: history, resume, source transitions, the signature, the pool's
events, the native backend's adoption record, `imitation` and `recent_training`. Source files are not touched.

In `population/` the imported files follow the rule for the run's own rated weights: the cleanup removes one once a
retired agent no longer names it.

Not moved:
- the shared Rust backend build receipts (absolute paths under `artifacts/rust-backend`);
- the `training/opponents` v4 bank;
- the legacy v4 runtime.

These are infrastructure, not run data. Other runs' folders may still be read for records (for example the g6190
restart source named in the signature), so do not delete them on the strength of this change alone.

## 3. Ordinary publication

Each game is published in one of 24 publisher processes while it holds a CPU ticket. Per game (median, g7535):

| step | ms |
| --- | --- |
| part read (decode) | 294 |
| feature cache | 96 |
| replay write and hash | 80 |
| validation | 16 |
| JSON encoding | 14 |
| family seal | 14 |
| preparation for PPO: read and validate | 29 |
| preparation: diagnostics | 21 |
| preparation: prepare | 34 |
| preparation: compact copy | 108 |

That is about 0.7 CPU-seconds per game, against about 1 s of native play. Unfinished families reach the 128 limit,
so publication bounds the ordinary tail.

**Profile:** one real 310-row game from a local smoke run, re-encoded to the current delta wire.
- Half of the decode was canonical re-encoding of each row's view: one memo lookup per history event per row, about
  48k calls per game.
- Most of the rest is parsing and freezing the fields that changed.

**Changes:**
- **Decoder (`lab_delta.SharedRows._view`):** each history event's canonical bytes are kept beside the event as it
  is parsed, and a row's history bytes join them. Only `players` is encoded per child. Any other field is either
  the previous row's object (one memo hit) or parsed afresh as a whole, so it is encoded in one call. Bytes and
  digests are the same: a test checks every row against the plain formula, and an A/B on the real game matched all
  310 rows. Decode time −6% here (0.419 → 0.395 s); calls 486k → 264k.
- **Preparation (`ingress._prepare_inner(detach=False)`):** a publisher's or reader process's result crosses a
  pickle to the learner. The pickle already turns frozen and owned containers into plain ones and keeps shared
  values shared, which is all `compact_metadata` did, so that copy is skipped there. The in-process reader path
  keeps it. Local A/B on the real game, copy and pickle 61 ms → pickle alone 26 ms. The values and container types
  after the pickle are identical (test).
- **Feature cache (`lab_features._savez`):** numpy's archive with the same members and `.npy` bytes, at zlib level 1
  instead of 6. Locally 209 → 143 ms for a 15 MB archive; its size goes from 0.22 to 0.59 MB per game.

Expected (unverified): about 110-130 ms less publisher CPU per game (−16-18%), about 35-40 CPU-seconds per iteration
off the ticketed pool. At the 24-publisher throughput that is about 1.5 s off the publication-bound stretch of the
tail, not more.

## 4. Process-age drift

**How much:** across the run's nine long trainer processes (g6240-g7532), comparing the 30 iterations after the first
six with the last 30:
- collection +0 to +3.8 s;
- the full pass +0.2 to +1.4 s;
- the iteration +1.5 to +7.3 s.

Robust slopes are +2 to +10 s per 100 iterations for the iteration, spread over collection, the value phase, PPO and
the GC pass. The 7.8 s figure at g7258 came from a single process's regression.

**Where it shows most:** the teacher row helpers' trainer-side wait (summed over tables).
- About 120-350 s per iteration early in a process, 230-800 s at g7405-g7412.
- The helpers' own CPU stays at 45-51 s, so a labelled turn's 54 ms of helper work waits about 1 s on the trainer.
- The full pass grew from 12.3 to 15-16 s while the frozen objects grew only 2% (13.7M → 14.0M).

Both say the trainer's own Python work gets slower as its process ages, not that it does more.

**Most likely cause:** heap aging.
- Every iteration about 4M objects (the prepared rows above) were allocated during collection, interleaved with
  long-lived ones, survived into the next iteration, and were freed in bulk by the full pass.
- That leaves long-lived objects spread over more memory, and every walk of them gets slower: the GC pass, and the
  GIL-bound trainer threads during collection.

**Fix:** the cycle fix removes most of that churn. The rows are freed by reference counting once the trainer drops
them, not in bulk by a full pass a whole iteration later, and the full pass runs every 5th iteration. This is the
likely cause, not a proven one; the telemetry below is there to settle it.

To confirm or refute it, every iteration reports `iteration_gc.process`:
- threads, child processes, open files;
- resident memory and its peak;
- CPython's allocated blocks;
- glibc's heap bytes in use and free.

This tells heap growth apart from leaked threads or processes.

## Cost

- **GC census:** at most once per process, and only if garbage stays high. One pass runs with `DEBUG_SAVEALL` plus
  about 0.5 s of counting; those objects then live one more iteration.
- **Process snapshot:** about 1 ms plus a child-process scan (tens of ms) per iteration.
- **Cleanup:**
  - the outside scan once per trainer process (about 8 s, at the first cleanup);
  - outside references created while the trainer runs are seen at the next start (rule above).
- **Run imports:** once, about 3-5 s at the next start (two hashes of about 1 GB of weights), no extra disk with
  hard links, and a 12 MB state backup.
- **Feature caches:** about 2.7 times larger (well under 1 MB per game; about 0.4 GB over two replay rounds).

## Not changed (candidates)

- **More publishers:** `publisher_workers` caps them at 24; the CPU tickets bound them anyway.
- **The replay write's `fsync`** per game.
- **Freezing in the decoder:** now the largest decode step.

## Checks

- **`test_iteration_speed_g7536` (new, 8 tests):**
  - a fixture whose sealing outlasts the callback leaves no cyclic rows; the HEAD code leaves all of them;
  - the census runs once, names the garbage type, and is freed by the next pass; the process snapshot is reported;
  - the `'run'` and `'outside'` scopes pin exactly what `'all'` pins, and `'run'` reads nothing in the other run;
  - the trainer cleanup scans outside once, then only its run, and keeps what the other run pins;
  - missing history checkpoints get no path check;
  - a size-verified cleanup writes its journal 4 times for 554 files;
  - a no-path manifest is not parsed, and a truncated one is refused;
  - run imports: links, reuse, a clash left in place, records unchanged, the seed baseline still equal to the
    origin, and a second start that changes nothing; a new run (no state.json yet) is rewritten in memory only.
- **`test_publication_speed_g7536` (new, 4 tests):** decoder bytes equal the plain formula on a long game and on the
  synthetic rewrite/fallback rows; pickled preparation equals detached preparation; the level-1 archive has
  numpy's members and arrays.
- **`test_iteration_speed_g3658`:** the scan-count assertion now expects the outside scan at a process's first
  cleanup.
- **Focused suites on the final tree:**
  - RustBackendLab (`test_publication_speed_g7536`, `test_publisher_decode`, `test_gc_and_teacher_seal_g7258`,
    `test_b03`, `test_collector_performance_tail`, `test_b07_sealing`, `test_collection_overlap`, `test_teacher_rows`,
    `test_teacher_turn_ack`): 130 tests, 121 pass, 5 skip, and 4 fail as at HEAD (already listed).
  - Recovery (`test_iteration_speed_g7536`, `_g3658`, `_g5466`, `test_ppo_speed_g6120`, `test_host_stage_g6969`, the
    retention, rating-retention, diagnostics-cleanup, collection-throughput, g6670, g7160, value-buffer,
    anchor-group, critic-descriptor and interrupted-iteration suites): 139 tests, 134 pass, and 5 fail identically at
    HEAD 795eda47 with these changes stashed. One was already listed; four are added to
    `docs/KNOWN_TEST_FAILURES/KNOWN_TEST_FAILURES.md`.
  - `test_collection_overlap` needs the repo root as its working directory.

## Execution identity

`5bca8255f5eb9164dec414ce1342f88bb119e13f4602980e1bc78bc619654cfc` (after `8649512d…`), entry
`g7536_cleanup_publication_and_gc` in `configs/learning/b07-replay-location-review.json`. There is no Rust change
and no rebuild.

## Command

```
python scripts/continue-rust-g6190.py --expected-generation 7536 --iterations 10 --share-target 0.065
```

**At start, the console should print:** `Run imports: 17 weights files placed in population/, 3 already there, 0 left
in place`.

**In the next export:**
- `iteration_gc.full_collection`: `ran` on every 5th iteration only, small `unreachable`, no `census`. If a census
  appears, its types name the remaining source.
- `iteration_gc.process`: trends over the process.
- `cleanup`:
  - `reference_scope: run`;
  - `timings.references_seconds` about 1-2 s;
  - the first cleanup's `outside_pins`;
  - `previous_cleanup_purge.seconds`.
- `utilization.replay_ingress.compact_seconds` near 0.
- `execution[*].publication_phases.part_read_seconds` and `feature_cache_seconds`.
- `timings.collection_seconds`.
- `teacher_phase.collection.finalization.row_preparation.wait_seconds` across the process.
