# g7765: the PPO dataset cycle, teacher tables on the wrong node, and a census that could see neither

Run `joint7-v11-2-g6190-soft8-unmasked`, newest export g7765
(`joint7-v11-2-g6190-soft8-unmasked-g7765-20261203T062402822775Z`).
- **Reports:** g7763 and g7764.
- **Retention summaries:** g7635-g7762, all from one trainer process running the g7536 code.
- **Comparison window:** g7405-g7532 from the g7536 export.

Code-only: no recipe or config change; the same rows, labels, weights, losses and replay bytes.

## Request (2026-12-03)

Review the newest log to see whether the g7536 work (`G7536_CLEANUP_PUBLICATION_AND_AGE.md`) fixed its issues; fix
what remains.

## What g7536 did

Medians, g7635-g7762 against g7405-g7532:

| g7536 issue | Before | After | Verdict |
|---|---|---|---|
| Full GC pass every iteration | 15.3 s; 3.70M cyclic objects | 12.1 s; 3.88-3.94M objects, still every iteration | Not fixed: a second cycle (1) |
| Cleanup, every 5th iteration | 15.5-16.7 s | 10.2-11.3 s; reference scan 4.0-4.5 s | Partly: 6-8 s was expected |
| Publication | Ingress compaction 39.1 s; ingress worker CPU 59.7 s; feature cache 96-98 ms per game | 1.0 s; 29.0 s; 51-53 ms per game | Fixed; collection unchanged at 78.3 s, because the games bound it |
| Process age | Iteration +2.7 s per 100 iterations | Collection flat (+0.3); full pass +1.3 and PPO +1.4 per 100 iterations | Collection drift gone; the rest follows the full pass |

A new cost appeared: the trainer's wait for the teacher tables rose from 2.5 s to 9.2 s (section 2). Iteration time
went from 140.4 s to 143.5 s: the teacher wait (+6.7 s) outweighed the shorter full pass (-3.2 s).

## 1. Every PPO Dataset was a reference cycle

With the opening objective (`opening-ppo-objective/5.0.0`, on in this run), `updates._ppo_nonforced` sets
`ds.opening_reference = Reference(ds, ...)`. `Reference.__init__` kept `self.dataset = ds`, so every PPO dataset
pointed to its reference and back. The dataset holds the iteration's learner rows, their encodings, exploration
mixture, audit and batch cache: about 31 objects per row, for about 125k rows per iteration. Reference counting
could never free them. They outlived PPO into the commit, the full pass found 3.9M objects every iteration, and the
cadence rule (more than 500k objects) kept that 11-18 s pass running every iteration. The g7536 ingress fix was real
but did not touch this cycle.

**Local probes (`tmp/g7765-perf`, fixtures only):**
- `phase_cycles.py --opening`: two iterations of PPO with the opening objective plus the value phase, through one
  `TrainingPhases`, as the trainer runs them. The HEAD code leaves every learner row in the garbage: 36 of 36, and
  48 across two iterations.
- `opening_cycles.py`: the opening-objective PPO alone; the HEAD code leaves its Dataset and Reference in the
  garbage.
- With the fix, both probes leave nothing.
- Without the opening objective, no rows reach the garbage. That is why the g7536 fixtures never showed it.

**Fix (`opening_objective.Reference`):**
- The reference holds its dataset through `weakref.ref`.
- `capture`, `loss` and `report` read it through a `dataset` property.
- That property refuses to run once the dataset is gone (`Opening reference outlived its PPO dataset`). The
  reference lives on the dataset, so this cannot happen in the trainer.

**Expected (unverified):**
- Cyclic garbage per iteration falls far below 500k, so the full pass runs every 5th iteration.
- That saves about 9.5 s per iteration on average (12 s × 4/5).
- The rows are freed when PPO's dataset is released, not at the end of the iteration.

## 2. Teacher tables placed their memory on the wrong node

Every iteration, 15-16 of the 54 fixed-count tables took about twice as long as the rest. In each iteration they
were all on one socket (even table indices at g7763, odd at g7764; `core_allocation` alternates sockets by
index). They were tables 16-47 of that socket's parity.

Split of table time (`teacher_phase.collection.collection_metrics`):

| | Slow tables | Other tables |
|---|---|---|
| g7763 elapsed | 71.5 s (16 tables) | 38.7 s (38) |
| g7763 forward per position | 3.98 ms | 1.93 ms |
| g7763 tree search per simulation, excluding forwards | 294 µs | 303 µs |
| g7764 elapsed | 65.0 s (15) | 36.7 s (39) |
| g7764 forward per position | 3.61 ms | 1.85 ms |
| g7764 tree search per simulation | 292 µs | 292 µs |

Only the network forward pass was slow, so the slowdown is in memory placement rather than CPU time. A CPU
shared with another process slows search and forward alike. The unpinned publishers also average only about 2 cores
(170 CPU-seconds over 76 s).

The slowest table sets `last_search_seconds`. Across g7635-g7762 its median was 71.2 s, and its 10th percentile
was 67.1 s, so nearly every iteration had slow tables. Earlier processes from g6240 show a median of 59-67 s with a
10th percentile near 46 s: the same problem in about half of their iterations. It was mostly hidden while ordinary
collection ran longer. In this process the slowest tables ended after ordinary collection (78 s), and the trainer
waited 9.2 s instead of 2.5 s.

**Mechanism (`lab_teacher.TableGroup`, g4288; inferred from this pattern, and the new `pin_seconds` field will show
the pin delay):**
- All tables are threads of one native process started without an affinity mask.
- Each table thread starts work at once. The trainer's reader thread pins it to its CPU only when it reads that
  table's `thread` event.
- A table pinned after its first forwards has already allocated its ONNX Runtime working memory on the node it
  happened to start on. New threads start near the process, so in one iteration the late tables all land on one
  node.
- Once pinned to the other socket, every forward of such a table reads remote memory. Linux does not migrate that
  memory back fast enough to matter.

**Fix (`lab_teacher.NodeGroups`):**
- A collection's grouped tables run in one process per NUMA node.
- Each process is confined to its node's CPUs (`lab_cpu_runtime.confine`, every thread of the process) right after
  it starts, before its first table, so every thread it creates inherits the node mask.
- A table's memory, its node's session loader and that node's prepacked weights are then local, however late the
  exact pin comes. The trainer still pins each thread to its own CPU.
- Nodes come from `/sys/devices/system/node/node*/cpulist`, intersected with the trainer's allowed CPUs
  (`numa_masks`).
- Without node topology (Windows, unpinned lanes) there is one unconfined group, as before.

**New fields in `teacher_phase.collection.finalization.table_group`:** `processes`, `nodes` (tables per node) and
`pin_seconds` (median and maximum from a table's request to its exact pin).

**Not chosen:** a native self-pin in `lab-native-cpu/src/cpu_group.rs`. The CPU build keeps
`unsafe_code = "forbid"`, so a table thread cannot call `sched_setaffinity` itself. The per-node process needs no
native change and no rebuild, and also gives each node its own weight copy.

**Cost:** no extra compute. There is one group process and one prepacked weight copy per node (two on a two-socket
lab) instead of one: tens of MB.

**Expected (unverified):**
- Every table at the healthy 37-44 s, so the slowest table at about 45 s.
- Trainer teacher wait back to about 2.5 s: about -6.7 s per iteration, most of it from the collection window.

## 3. Why the census missed both

The g7536 census runs once per process, at the second full pass with high garbage (about g7636 here). It reports the
25 most common types. Two things hid this cycle:
- Retention compacts that iteration's report into a summary without the census, so it never reached an export.
- A cycle anchored by one Dataset and one Reference never shows among the 25 most common types; the rows' dicts,
  lists and tensors fill that list.

The census now also lists the project's own types (`brass_ai.*`), rarest first (`project_types`, up to 40). It is
written to `<run>/profile-gc/gc-census-gNNNN-profile.json` (`collection_gc.persist_census`, called from the
iteration end in `league.py`). The export carries `profile-*` folders as run-level performance reports, and
retention leaves them alone.

## Not changed

- **Cleanup remainder.** 10.2-11.3 s every 5 iterations, about 0.7 s per iteration above the 6-8 s target:
  - the run's reference scan, 4.0-4.5 s (1-2 s was expected);
  - the rest of planning, about 3 s;
  - the 102 MB history rewrite, 1.8-2.3 s;
  - the moves of about 6,400 files, about 1.1 s.

  All four sit in the deletion rules (`retention.plan`, `prune`). A change there needs its own review.
- **The end of ordinary collection.** It is bounded by the games, not by publication.

## Checks

- **`test_iteration_speed_g7765` (new, 4 tests):**
  - a dataset and its opening reference are freed by reference counting, with nothing left for the collector; the
    same test fails with the HEAD (strong) reference;
  - a reference reads its live dataset and refuses after it;
  - the census names a rare project type beside the common ones;
  - a census file lands in `profile-gc/` under a name the export selects, and a report without a census writes
    nothing.
- **`test_collection_overlap` (4 new tests):**
  - CPUs map to their node masks from a sysfs fixture, and to none without topology;
  - `confine` reaches every thread of the process and skips ended threads;
  - `NodeGroups` routes tables to their node's process, reports processes, tables per node and pin delays, and
    closes every process even when one fails;
  - without topology it keeps one unconfined group.
- **Focused suites on the final tree:** `test_opening_ppo`, `test_training_g1120`, `test_iteration_speed_g7536`,
  `test_iteration_speed_g7765`, `test_gae_value_phase` and `test_collection_overlap`. All pass except 5 that fail
  identically at HEAD:
  - four were already listed;
  - `test_training_g1120 ... test_helper_is_generation_bound_narrow_and_read_only` is added to
    `docs/KNOWN_TEST_FAILURES/KNOWN_TEST_FAILURES.md`.
- **Not run locally:** the grouped native tables themselves, which need Linux affinity and the lab's two sockets.

## Execution identity

`7c506915671299101c916c868bf9ed81bdf7c886b4519a57aafc94e50d7f023c` (after `5bca8255…`), entry
`g7765_ppo_cycle_and_teacher_nodes` in `configs/learning/b07-replay-location-review.json`. There is no native
change, and the teacher producer fingerprint (`lab-native` only) is unchanged, so no rebuild and no recalibration.

## Command

```
python scripts/continue-rust-g6190.py --expected-generation 7765 --iterations 10 --share-target 0.065
```

**In the next export:**
- `iteration_gc.full_collection`:
  - `ran` on every 5th iteration only;
  - `unreachable_per_iteration` far below 500k;
  - no census.

  If a census still runs, `profile-gc/gc-census-g*-profile.json` names its project types.
- `teacher_phase.collection.finalization.table_group`:
  - `processes` equal to the lab's NUMA nodes (2 expected);
  - `nodes`;
  - `pin_seconds`.
- `teacher_phase.collection.collection_metrics[*].cpu_inference`: `forward_ns / positions` equal across sockets,
  about 1.9 ms.
- `teacher_phase.collection.finalization.last_search_seconds` near 45 s, and `timings.teacher_collection_seconds`
  near 2.5 s.
- `timings.iteration_seconds`: about 127 s expected, against 143.5 s.
- `timings.ppo_seconds` and `iteration_gc.process` trends over the process.
