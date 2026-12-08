# g9385: root-distinct leaf waves in the CPU teacher

Run `joint7-v11-2-g6190-soft8-unmasked`, export g9385 (`joint7-v11-2-g6190-soft8-unmasked-g9385-20261208T072108119735Z`).

Code-only: no recipe or config change. The CPU teacher scores the leaves of each search in batches, the way local
release 1.4.64 does (`LOCAL_SEARCH_SPEED_1464.md`). Every label, value row and search row is the same up to float
rounding, and each table still repeats exactly.

## Request (2026-12-08)

Port the local game's root-distinct leaf waves to the CPU teacher.

## Where the teacher's time goes (g9383–g9384)

Per teacher table, median of 54 (`teacher_phase.collection.collection_metrics[*]`):

| part | g9383 | g9384 |
| --- | --- | --- |
| search | 33.3 s | 33.2 s |
| network forward | 28.1 s (1.76 ms per position, one position per call) | 28.1 s |
| tree work per simulation | 209 µs | 206 µs |
| last search ends (`finalization.last_search_seconds`) | 45.2 s | 43.6 s |
| collection | 86.7 s | 88.9 s |

- The forward is 85% of a table's search.
- Each table runs 16 full searches (640 simulations, k 8) and 49 short ones (128, k 8). That is 16,384 simulations.
- The ordinary games' actors start only at 40.7 s (`native_backend.collection.actor_startup_seconds`), about when
  the teacher tables release their CPU tickets. So the teacher tables are on the collection's critical path.
- g4287 found that the one-position forward is memory-bound when all tables run: every call reads the whole
  17.1 MB of weights again. A batch reads them once for all its positions.

## Change

A fixed-count CPU teacher search now runs through the shared core's cooperative scheduler, in root-distinct waves
of up to four leaves. Each wave's leaves are scored in one ONNX forward.

**Why the search is unchanged.** The argument is the same as for 1.4.64:
- A wave never holds two trajectories under the same root edge.
- Trajectories under different root edges sit in disjoint subtrees, so none can see another's pending visit.
- They take their random draws in launch order and publish in launch order.
- So the wave reproduces the one-at-a-time search, except for the forward's own rounding when rows share a batch.

At k 8, the halving rounds give waves of four, four, then two.

**Untimed waves.** The local game also closes a wave after 2 ms, which would make a table's batches depend on the
machine's load. The teacher's waves are untimed: a wave closes only at four leaves, at the root-distinct rule or at
the budget. So a table forms the same waves on any machine, and grouped tables still equal single tables.

**What stays a single forward.**
- Each search's root, so the root logits that the trainer checks against the GPU (tolerance 2e-4) come from the
  same call as before.
- One-leaf waves.

### Files

- **`native/brass-ai-core/src/evaluation.rs`:** `BatchPolicy.untimed`. It is serde-default false and not
  serialized when false, so the local policy files and the local ready message keep their bytes.
- **`native/brass-ai-core/src/search/session/cooperative.rs`:** an untimed wave ignores `flush_us`.
  `validate_policy` accepts `untimed` only with `flush_us` 0 and `distinct_roots`.
- **`src/brass_ai/rust_backend/lab_cpu_overlay.py`:**
  - `TEACHER_CORE_FILES` adds `evaluation.rs`, `search/session/clock.rs` and `search/session/cooperative.rs`. The
    teacher's copies of these lacked only the 1.4.64 wave code.
  - `TEACHER_CORE_PATCHES` are exact patches on the teacher's own `halving.rs` and `session/mod.rs`, which also
    carry the cotton and teacher overlays. The first adds `peek` and `next_is_pending`, as in `native/`. The second
    adds `Session::set_teacher_batch`: with a batch policy set, `decide` runs `cooperative::run` with the
    session's own root evaluation and draws. An anchor that drifts fails the build.
  - The fingerprint includes the new patches.
  - Patches to the sealed `lab-native/src/teacher.rs`:
    - `Peer::evaluate_batch` (`evaluate_wave`) encodes each leaf as `evaluate_inner` does, then scores the wave in
      one forward.
    - After `enable_teacher_exports`, a CPU count table sets the batch policy (`cpu_eval::teacher_batch_policy`).
- **`lab-native-cpu/src/cpu_eval.rs`:**
  - `Wave` packs two to four leaves, padded to the widest leaf, with the padded candidates masked. The table's
    thread reuses its buffers, and every element a forward reads is rewritten for each wave.
  - `Model::run_wave` runs the batched forward. It checks that every padded logit is -inf and every real one is
    finite.
  - `teacher_wave_start`, `teacher_wave_push` and `teacher_wave_evaluate` drive it.
  - The receipt adds `forward_calls`.

Unchanged:
- the GPU binaries and the sealed `lab-native/` tree;
- the ordinary collector;
- timed teacher searches (`teacher_batch_policy` returns None outside count mode);
- the replay and the recipe;
- the local game: `untimed` defaults to false, so installed 1.4.64 needs no rebuild.

## Local measurement

`tmp/teacher-waves/compare_teacher.py` runs one all-seat table at the live budget on the fixture model, on two CPU
teachers built as `compile_worker` builds them: HEAD (`tmp/teacher-waves/teacher-head`) and the change
(`teacher-new`). The runs were interleaved, head, new, head, new. The budget was full 640 at k 8 with C .2, short
128 at k 8 with C .6, and the live job revision.

| per table | HEAD | waves |
| --- | --- | --- |
| table | 34.3 s, 34.0 s | 23.5 s, 23.2 s (-32%) |
| network forward | 26.0 s, 25.8 s | 16.6 s, 16.4 s |
| positions | 20,419 in 20,419 calls | 20,419 in 7,296 calls (2.80 per call) |
| forward per position | 1.27 ms | 0.81 ms (-36%) |
| other search work per simulation | 265-275 µs | 212-219 µs |

**Outputs.**
- Each build repeated its own table exactly.
- Against HEAD, these were equal: the game result, the final spending, the decisions, the label counts, all 32
  played moves and the search rows.
- The per-search records (completions, rounds, provenance) were equal too, apart from timing fields.
- The label rows differed by at most 8.9e-8, and the value rows by at most 2.4e-6. That is float rounding.

## Expected on the lab

These are estimates, not measured.
- **Forward:** at the laptop's ratio, a table's forward falls from 28 s to about 18 s, and its search from about
  33 s to 23 s.
  - On the lab the gain may be larger: the one-position forward there is memory-bound, and a wave reads the
    weights once for up to four positions.
- **Collection:** the last search should end near 33 s instead of 44-45 s. If the ordinary actors keep starting
  when the tables release their tickets, collection drops by about as much, from about 89 s to 79 s. The iteration
  would then take about 140 s instead of 150 s.
- **What to read:**
  - per table, `cpu_inference.forward_calls` (positions / calls about 2.8) and `forward_ns / positions`;
  - `finalization.last_search_seconds`;
  - `native_backend.collection.actor_startup_seconds`;
  - `timings.collection_seconds`.

**Cost.**
- The next continuation rebuilds the CPU teacher once by itself (`ensure_cpu` → `prepare-rust-cpu-inference.py
  --focused-regressions`). That takes a few minutes, as for any overlay change.
- No extra compute or data. Teacher labels change only by float rounding.

## Checks

- **Core:**
  - cooperative tests 13 of 13. These include
    `untimed_waves_repeat_whatever_the_clock_and_equal_the_one_at_a_time_search`: under a clock that moves 0.7 ms
    at every read, untimed waves form the same waves as under a still clock and equal the one-at-a-time search,
    while a 2 ms timer would have split them.
  - sessions tests 21 of 21.
- **Local worker:** library tests 29 of 29.
- **CPU teacher build:** with every overlay applied, `cpu_` passes 47 of 47 and `search::session::cotton` 4 of 4.
  The new tests are:
  - `cpu_waves_pad_each_leaf_and_reuse_leaves_nothing_behind`;
  - `the_teacher_batches_only_fixed_count_searches_in_untimed_root_distinct_waves`.
- **Overlay anchors:** `test_cpu_inference.Overlay` passes 3 of 3; each anchor matches the sealed source once.
- **Ordinary collector:** `compile_worker(teacher=False)` builds it and passes its `cpu_` tests, 43 of 43. It
  compiles `cpu_eval.rs` against the sealed core, so `teacher_batch_policy` and its test exist only with the
  `teacher` feature.
- **On the lab only:** `test_cpu_inference.NativeWorkers.test_grouped_tables_equal_single_tables` is in the
  focused regressions, so `ensure_cpu` runs it there. It was not run here: on this MinGW build, a table on a
  spawned thread can differ from the main thread in a last digit (`local-native-toolchain` notes).

## Execution identity

`22992b3855d73619c4725f89395f56a4fcc85e3297b0f7764be1fe9985c4b05f` (after `f9567fd6…`), entry
`g9385_teacher_waves` in `configs/learning/b07-replay-location-review.json`.

## Command

The trainer was still running at the g9385 export (`run_lock_present`), and its call can finish as planned. Then
continue from its committed generation N with the call's usual arguments, for example (g9114's); the first
continuation rebuilds the CPU teacher:

```
python scripts/continue-rust-g6190.py --expected-generation N --iterations 120 --share-target 0.07 --gpu-memory-cap-gib 20
```

**Roll back:** revert the change, then continue the same way. The overlay fingerprint returns to the old teacher,
which is rebuilt once.
