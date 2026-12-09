# g8031: restart from generation-007570

The user's request of 2026-12-03, at g8030 of `joint7-v11-2-g6190-soft8-unmasked`:

- Continue training from the run's own `generation-007570` checkpoint. To keep it simple, the restart is the next generation of g8030.
- Keep every current setting except the PPG beta floor, which goes to .25.
- Teacher beta: .01 in the first restart iteration (a warm-up), then .015 in the second.
- Clean this run's PPO search buffers, PPG buffers and the rest, and rebuild them.

Evidence: `results/joint7-v11-2-g6190-soft8-unmasked-g8030-20261203T232459293912Z` (state, the g8030 PL report).

## Why g7570

The g8030 PL fit (latest 64 checkpoints, 40,960 games):

| Checkpoint | Points |
|---|---|
| g7450 | 254.1 |
| **g7570** | **251.3** |
| g7590 | 237.6 |
| g7770 | 214.1 |
| g7970 | 201.1 |
| g7990 | 157.8 |
| g8010 | 135.6 |
| g8030 | 104.3 |

g7570 is the second-best checkpoint since g7400. The learner has lost about 150 points since then.

## How the restart works

The run stays the same run. One call at committed g8030 does the following (`scripts/continue-rust-g6190.py --restart-g7570`, `recovery/restart_g8031.py`):
1. Writes `generation-8031.pt` and a new `state.json`.
2. Keeps the old state as `state-before-restart-g8031.json`.
3. Deletes the old buffers' files.

Training then continues from g8031: iteration 8031 commits g8032. History, games, seeds, ratings and the run's evidence go on as before. It is the same recipe as the g7119 restart ([G7119_RESTART.md](../g6000-g7999/G7119_RESTART.md)) and reuses its checks.

| | g8031 |
|---|---|
| Weights | g7570's (model `7efdd14b…`), from its rating snapshot in the run's `population/` folder (the same file as its pool member) |
| Soft head | g7570's, with its small Adam, moved to g8031. Its settings stamp must match the soft block (weight 4 since g7119; checked) |
| Era heads | g7570's local-scoring companion with its Adams, moved to g8031 with both warm-up records (`restart_g7119.move_companion`). Its config, origin and seed must equal the run's |
| Utility calibration | g7570's |
| PPO Adam | new. The 100-step warm-up from 0.1x restarts. The LR controller keeps the committed multiplier 1.25, which was also in force at g7570 (every export from g7405 to g8029; the rollback rule of `branch_restart`) |
| PPG Adam | new, with PPG beta at its new .25 floor. No floor migration runs at the first resume. The GAE table activations stay on |
| One-time Adam rescales | g5466, g5685, g6230, g6670 and g7770 find their receipts in the new groups and do nothing (`training_revision_g6190.fresh_adam_receipts`) |
| PPG replay, critic data | empty |
| Teacher labels | empty. The buffer identity is unchanged |
| Search-value games and label ages | empty, including the era heads' search-table pool |
| Teacher beta | 0.0243 → .010. The adaptive EMAs, the gradient qualification and the seed cursor are kept |
| Exploration, IL-KL limit, v4 share gate | the run's own, with their generation stamps moved to g8031 |
| Backend record | the run's, rebound to the new recipe digest |
| `recent_training` | empty |

Before it writes anything, `restart_g7119.verify` runs the resume's own checks on what it built. These cover the pool and its digest, exploration, the IL-KL limit, the teacher payload and soft head, the search-value stamp, the era heads with their initialization receipt, and the backend binding. If any check fails, the run stays at g8030 untouched.

## Recipe (`training_revision_g8031`, block `g8031_restart`)

| | g8030 | g8031 |
|---|---|---|
| `value_phase.beta_clone_min` (PPG floor) | .1875 (g7979) | .25 |
| Teacher beta | adaptive, .0243 | .010 in iteration 8031, .015 in iteration 8032, then adaptive |
| Everything else: soft weight 4 on visited actions, no teacher cotton tables (g7272), PPO clip 5.9, PPG clip 2.4, the 16-member pool at PFSP power 3, share target .065, every rate | | unchanged |

How the recipe is held:
- **PPG floor:**
  - config.py's g6670 check accepts .25 with the block, and the block needs g7979.
  - The g3658 floor lineage stays on at .25 (as at g6670 and g7010).
  - `lab_shadow_config` peels the block innermost, which restores the g8030 recipe exactly.
  - The transition projection keeps the block unchanged and never adopts or drops it. The preparation writes the recipe with its own commit.
- **Teacher beta warm-up:**
  - `teacher_phase.prepare` writes .010, then .015, over the adaptive controller's value at the start of those two iterations.
  - It refuses to train if the term does not use that value.
  - The report records it as `teacher_phase.collection.restart_beta_warmup`.
  - The controller's norm averages keep updating. From iteration 8033 it moves beta from .015 by its unchanged rule (10% of the gap per iteration) toward the .065 share.

## History pool (`pool_distinctness.restart`, label `g8031`)

1. g7570 leaves the pool (event `g8031_restart`). It is recorded as evicted, so the strength route never re-admits it. Its rating and file stay.
2. The pool then has 15 of 16 members, so nothing is trimmed. It grows again by admission.
3. Every PFSP rate restarts from the prior (S 5, C 10), and the learner health window empties, because the learner changed.
4. **Second lineage break:** `distinctness.lineage_break` becomes `[7119, 8031]`.
   - Own checkpoints after g8031 descend from g7570, not from g8030, so they form their own line (`own-from-g8031`).
   - Without the break, pairs like g8040 and g8030 would read 470 iterations of branch difference as 10 iterations of drift.
   - `lineage` puts each own checkpoint on the line of the latest restart before it. A single int still means one break.

## Buffers (`restart_g8031.clean_buffers`)

This runs once, after the new state is written and before the first iteration. It deletes the files of `teacher-labels`, `search-values`, `.ppg-eight-cache` and `.ppg-value-cache`:
- a file pinned by another run's control file, or by a `pins.json` (the run's own included), is kept;
- the empty folders stay for the trainer;
- the receipt is `.retention/buffers-removed-g8031.json`.

If the run has already trained when the cleanup runs, it removes nothing and records why. The `.rehearsal-cache` is scratch that is deleted after every update, so it is not one of these buffers.

## Dry run on the g8030 export

`prepare` ran end to end on the export's real `state.json`, with fake checkpoints, a small fixture model and stand-in probe values. The lab-only parts of `verify` were stubbed: the soft head, the companion and the backend build.

- **Recipe:** only `value_phase.beta_clone_min` (.1875 → .25) and the block change. `previous` gives back the g8030 recipe exactly, and the teacher is on. With the real signature, the transition is True when the block is kept and False forward and back.
- **State:** iteration 8031, history ...8030, 8031, resume [8030, 8031].
  - Teacher beta .0243 → .010, in both `weight.beta` and `adaptive_beta.beta`, with the EMAs and the 3,058 updates kept. The teacher buffer is empty.
  - The soft head is at 8031 with a matching stamp. Exploration, IL-KL and search are at 8031. The backend is rebound, and there is no switch receipt.
- **Pool:**
  - g7570 leaves; nothing is trimmed; 15 members remain at the prior;
  - the plan is N 15, every member at p .0667;
  - the breaks are `[7119, 8031]`, and g7450 is protected.
- **Checkpoint:**
  - step 8031 with g7570's model id, no evidence, and g7570's calibration and parent;
  - the pool digest and the teacher payload equal the state's;
  - the companion is at 8031;
  - PPO: multiplier 1.25, the warm-up and the g5685 receipt;
  - PPG: beta .25, options floor .25, the g5466/g5685/g6230/g6670/g7770 receipts, and cache origin 8031;
  - `load_checkpoint` accepts it.
- **Repeat:** a second call is refused. The cleanup removed the four folders' files once, then did nothing.
- **Warm-up:** with the real teacher options and the prepared weight, `TeacherTerm` uses .010 at 8031, .015 at 8032 (over a controller value of .0114), and the controller's value at 8033.

## Cost

- **Training:**
  - the learner leaves the g7570–g8030 line (460 iterations), but those checkpoints stay as pool members and rated opponents;
  - the first 100 PPO steps run at the warm-up rate.
- **Empty buffers:**
  - the first iteration's teacher term and soft head see only that iteration's labels (1 of 4 ages), and the window is full again after 4 iterations;
  - the era heads get no search rows until the search games refill;
  - PPG replay refills from scratch.
- **Deleted buffer files** cannot be restored. The old state backup names them, so going back to g8030 would also need fresh buffers.
- **Teacher beta:**
  - the teacher term starts at about 41% of today's weight, then 62% in the second iteration;
  - after that it climbs back about 10% of the gap per iteration: to about .021 by g8043 and .023 by g8053, if the gradient norms stay where they are.
- **PPG floor .25:** at the floor, the cloning term weighs 4/3 of what it did at .1875, so value phases move the policy less. The new PPG phase starts at .25, where the old one was at .1875.
- **Pool:**
  - 15 opponents until the next admission;
  - all rates start at the prior, so sampling is uniform for the first iterations;
  - the empty health window needs five healthy iterations, so the first admission is probably at the g8040 boundary.
- **Ratings:** g8040's required "previous rated checkpoint" is g8030, from the old line, once.
- **Disk:** `state-before-restart-g8031.json`, about 24 MB.
- **Compute:** no change. There is no CPU-worker rebuild.

## Command

Stop the trainer first; the preparation refuses while the run is active.

```
python scripts/continue-rust-g6190.py --expected-generation 8030 --iterations 10 --share-target 0.065 --restart-g7570
```

Later continuations leave out `--restart-g7570` and use the committed generation, for example `--expected-generation 8041`. If the call stops after the preparation but before training, rerunning the same command continues from g8031.

## What to watch

- **The preparation lines:**
  - `Prepared the g8031 restart ...` with the model `7efdd14b…`, LR multiplier 1.25, PPG beta .25, teacher beta 0.0243 → 0.01, and 15 pool members (source removed, 0 trimmed);
  - `Removed the replay buffers ... before the g8031 restart's first iteration`;
  - the continuation's `g8031 restart (from generation-007570 at g8031)` line.
- **g8032 report:**
  - `teacher_phase.collection.restart_beta_warmup` with beta .01;
  - `teacher_phase.term.beta` .01;
  - `value_phase.beta_clone` .25 with no floor migration;
  - the LR in warm-up;
  - the PFSP plan at N 15.
- **g8033 report:** `restart_beta_warmup` .015, and `beta_next` around .016.
- **g8040:** the first possible admission and the first rating slot after the restart.

## Checks

- `tests/Recovery/test_g8031_restart.py` (9 tests):
  - **Recipe:** only the floor and the block change; `previous` is exact; the g3658 lineage stays; the warm-up values by generation; refusals; the transitions keep the block and never adopt or drop it.
  - **Warm-up:** through `TeacherPhase.prepare`, .010 and .015 in the first two iterations, then the controller's value. The committed weight is not edited in place, the controller advances, and the warm-up is refused without the adaptive controller.
  - **Pool:** a second restart adds a second lineage break; each label restarts once; lines by the latest break; invalid break lists are refused.
  - **Buffers:** cleaned once; another run's pin and a `pins.json` pin are kept; nothing is removed after training.
- `tests/Reports/test_export_training_reports.py`: the export skips both restarts' checkpoint-only transitions (g7118 and g8030) and marks both.
- **With the nearby tests** (g7979, g7770, g7272, g7160, g7119, g7010, g6806, g6690, g6670, g6430, g6370, g6190, the g6230 soft head and teacher cotton): 119 tests, OK.
- **Pool, teacher-phase and export modules:** 121 tests. The 5 failures are all already listed in `docs/KNOWN_TEST_FAILURES/KNOWN_TEST_FAILURES.md`: `DistinctUsageTests` x3, the `test_pfsp_pool` message and the `test_quality_pool` epsilon.

Execution identity `60648c7a2af8cccf768fdd356285a2a87af72a45e86bd937d9fcc2b6372cc251` (predecessor `9d947c91…`), entry `g8031_restart`.

## Fix after the first lab call (2026-12-03)

The first `--restart-g7570` call stopped in `restart_g7119.verify` with "Teacher stage schedule activation receipt changed", before anything was written. The run stayed at g8030, and no buffer was deleted.
- **Cause:** the backend record's teacher activation receipt holds the PPG floor (`ppg_beta_floor` .1875), and `lab_teacher_activation.validate_backend` checks it against `value_phase.beta_clone_min`. The restart moved the floor to .25 but rebound only the record's config digest (`restart_g6190.bound_backend`). The local dry run had stubbed the whole backend check, so it missed this.
- **Fix:** `restart_g8031.bound_backend` also rebinds the receipt's `stage_schedule` and `ppg_beta_floor` to the restart recipe, as a reviewed transition does (`lab_shadow_config.rebind_backend`; `teacher_search_retune` does the same in place). The rest of the receipt (qualification, beta, tables, generation) stays. The prepare record gains `backend_ppg_floor` (.1875 → .25).
- **Checks:**
  - the dry run now runs the real backend check, stubbing only the lab files (build, qualification and rollback pins);
  - with the old binding it stops with the lab's error, and with the fix it passes;
  - test `Recipe.test_the_backend_teacher_receipt_follows_the_new_ppg_floor`;
  - 43 restart, floor, cotton and readmission tests pass.
- **Share target 0.05:** the lab call used `--share-target 0.05` (the run had .065). The continuation changes it at g8031 through the reviewed transition. With the new target, `TeacherTerm` still uses .010 and .015 in the warm-up iterations. The controller's goal at today's gradient norms is then about .019 instead of .024.
- **Cost:** none beyond the first attempt; the same command runs the preparation again.

Execution identity `9a8345fe87c61aecec744048cfc528f700386dc3c97fb13e1dc36d0ed283873e` (predecessor `60648c7a…`, the committed version that made the first call), entry `g8031_restart_backend`.
