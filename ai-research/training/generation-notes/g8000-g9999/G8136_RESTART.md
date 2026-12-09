# g8136: restart from generation-007570 again

The user's request of 2026-12-04, at g8135 of `joint7-v11-2-g6190-soft8-unmasked`:

- Continue training from the run's own `generation-007570` checkpoint again. To keep it simple, the restart is the next generation of g8135.
- Keep every current setting except:
  1. put the original g7570 checkpoint into the history pool, and take g8110 out;
  2. PPG `grad_clip` 3.1;
  3. soft policy head weight 3.
- Teacher beta: .024 in the first restart iteration (a warm-up), then .03 in the second.
- Clean this run's PPO search buffers, PPG buffers and the rest, and rebuild them.

"Teacher share target beta" is read as the teacher beta itself, as at g8031. The share target stays at the run's current .05.

Evidence: `results/joint7-v11-2-g6190-soft8-unmasked-g8135-20261204T050407936171Z` (state, the g8130 PL report, iterations 8133–8134).

## Where the run is

The g8130 PL fit:

| Checkpoint | Points | Rank |
|---|---|---|
| g7450 | 254.6 | 1 |
| **g7570** | **251.8** | **2** |
| g7490 | 241.5 | 3 |
| g8130 | 173.2 | 113 |
| g8110 | 113.5 | 283 |

The line restarted at g8031 from g7570 has not come back above 175 points by g8130.

## How the restart works

This is the g8031 restart ([G8031_RESTART.md](G8031_RESTART.md)) again, with a different recipe and pool step. Its preparation is now shared: `restart_g8031._prepare` takes a spec, and `restart_g8136.prepare` passes the g8136 one.

One call at committed g8135 (`scripts/continue-rust-g6190.py --restart-g8136`) does the following:
1. Writes `generation-8136.pt` and a new `state.json`.
2. Keeps the old state as `state-before-restart-g8136.json`.
3. Deletes the old buffers' files.

Iteration 8136 then commits g8137.

| | g8136 |
|---|---|
| Weights, soft head, era heads, utility calibration | g7570's (model `7efdd14b…`), from its rating snapshot in `population/`, as at g8031 |
| Soft head stamp | stamped under weight 4. The soft block records the change 4 → 3 at g8136, so the head is taken at that change (the stamp is checked against the block before the change) |
| PPO Adam | new. The 100-step warm-up restarts. The LR multiplier stays at the committed 1.25 |
| PPG Adam | new, beta at the .25 floor. The one-time rescale receipts (g5466–g7770) are written with clip 3.1, so nothing is rescaled |
| PPG replay, critic data, teacher labels, search-value games and label ages | empty |
| Teacher beta | .0180 → .024. The adaptive EMAs, the qualification and the seed cursor are kept |
| Exploration, IL-KL limit, backend record | the run's own, moved to g8136. The backend record is rebound to the new recipe; its teacher receipt floor stays .25 |

Before it writes anything, `restart_g7119.verify` runs the resume's own checks on what it built. If any check fails, the run stays at g8135.

## Recipe (`training_revision_g8136`, block `g8136_restart`)

| | g8135 | g8136 |
|---|---|---|
| PPG grad clip | 2.4 (g7770) | 3.1 |
| Soft head weight (× beta) | 4 | 3 |
| Teacher beta | adaptive, .0180 | .024 in iteration 8136, .030 in 8137, then adaptive |
| Everything else: PPG floor .25 (g8031), soft head on visited actions, no teacher cotton tables, PPO clip 5.9, 16-member pool at PFSP power 3, share target .05, every rate | | unchanged |

How the recipe is held:
- **PPG clip:**
  - the block holds 3.1;
  - `ppg_g210.fit` and `fresh_adam_receipts` read `training_revision_g8136.ppg_grad_clip`, which falls back to g7770's;
  - the g7770 block keeps its 2.4, unchanged.
- **Soft weight:**
  - `training_revision_g3423.set_weight` records 4 → 3 as the latest weight change, at g8136;
  - 3 is added to the reviewed weights (`WEIGHTS`) and to the wrapper flags' choices (g1491, g4970, g6190). The g6190 wrapper passes `--soft-policy-weight 3` to the child from then on;
  - the g7119 check (weight 4 at g7119) still holds, because `soft_block_at` undoes later changes.
- **Teacher beta warm-up:** `teacher_phase.prepare` reads either restart's warm-up (`restart_teacher_beta`: g8136's, else g8031's) and writes it over the controller's value, as at g8031.
- **Validation and transitions:**
  - config.py validates the block after the g8031 block, with the soft weight 3 at g8136;
  - `lab_shadow_config` peels the block innermost, which restores the g8135 recipe exactly;
  - the transition projection keeps the block unchanged and never adopts or drops it.

## History pool (`pool_distinctness.restart_swap`, label `g8136`)

1. g8110 leaves the pool (event `g8136_restart`, reason `user_request`). It is recorded as evicted, so the strength route never re-admits it.
2. g7570 joins (event `g8136_readmission`, route `user`), built as the g7160 readmission builds a member. Its probabilities on the committed probe are computed first if they are not stored: one load and forward pass on the lab GPU (`pool_readmission.store_values`).
3. No gate and no eviction rule apply. The pool stays at 16.
4. Every PFSP rate restarts from the prior (S 5, C 10), and the learner health window empties, because the learner changed.
5. **Third lineage break:** `[7119, 8031, 8136]`. Own checkpoints after g8136 form their own line.

## Buffers (`restart_g8136.clean_buffers`)

As at g8031: once, after the state is written and before the first iteration, the files of `teacher-labels`, `search-values`, `.ppg-eight-cache` and `.ppg-value-cache` are deleted. Pinned files are kept, and the receipt is `.retention/buffers-removed-g8136.json`. The g7119 and g8031 cleanups find their done receipts and do nothing.

## Dry run on the g8135 export

`prepare` ran end to end on the export's real `state.json`, with fake checkpoints, a small fixture model and stand-in probe values. Stubbed: the soft head, the companion, the probe forward pass, and the lab files of the backend check (build, qualification and rollback pins). The backend check itself was real, since the g8031 dry run missed a backend error by stubbing all of it.

- **Recipe:** only `soft_policy` (weight 3, change at 8136, before 4) and the block change. The PPG clip is 3.1, the floor .25 and the share .05. `previous` gives back the g8135 recipe exactly.
- **State:**
  - iteration 8136, history ...8135, 8136;
  - teacher beta .0180 → .024 in both fields, with 3,162 updates kept;
  - empty buffers;
  - the soft head at 8136, its stamp equal to the block before the change;
  - the backend rebound, with floor .25.
- **Pool:**
  - g7570 in (PL rank 2, 251.8 points) and g8110 out (x̂ .534, C 135, not protected);
  - 16 members at the prior, plan N 16 at p .0625;
  - breaks `[7119, 8031, 8136]`.
- **Checkpoint:**
  - step 8136 with g7570's model id;
  - PPO multiplier 1.25 with the warm-up;
  - PPG beta .25 with every receipt at clip 3.1;
  - `load_checkpoint` accepts it.
- **Repeat:** a second call is refused. The cleanup removed the four folders' files once.
- **Warm-up:** with the real teacher options, `TeacherTerm` uses .024 at 8136, .030 at 8137, and the controller's value at 8138.
- **g8031 unchanged:** the g8031 dry run on the g8030 export gives the same results through the shared `_prepare`.

## Cost

- **Training:**
  - the learner leaves the g8031–g8135 line (105 iterations). Those checkpoints stay as opponents and rated checkpoints;
  - the first 100 PPO steps run at the warm-up rate.
- **Empty buffers:**
  - the first iteration's teacher term and soft head see only that iteration's labels, and the window is full again after 4 iterations;
  - PPG replay and the era heads' search rows refill from scratch.
- **Deleted buffer files** cannot be restored.
- **Teacher beta:**
  - .024 is 1.33× today's .018, and .030 is 1.67×;
  - after that the controller closes about 10% of the gap per iteration toward its goal (about .019 at today's norms): about .023 by g8148 and .020 by g8158;
  - the learner's norms after the restart may differ.
- **Soft weight 3:** the soft term is 3 × beta. In iteration 8136 that is .072, the same as today's 4 × .018. In 8137 it is .090, then it falls with beta to about .057 at .019, which is 80% of today's.
- **PPG clip 3.1:** fewer PPG steps are clipped (1 of 86 at 2.4 in iterations 8133–8134), so the rare high-norm batches take larger steps. The new PPG Adam needs no rescale.
- **Pool:**
  - g7570 is the learner's own starting point. At first, about 1 in 16 history seats plays an identical copy, which teaches little;
  - new own checkpoints are measured against g7570 for distinctness, so the first admission may wait longer, up to the 30-iteration relaxed rule;
  - every rate starts at the prior.
- **Ratings:** g8140's "previous rated checkpoint" is g8130, from the old line, once.
- **Disk and compute:** the state backup is the size of `state.json` (12 MB in the export). The probe pass is one forward pass. There is no CPU-worker rebuild.

## Command

Stop the trainer first; the preparation refuses while the run is active.

```
python scripts/continue-rust-g6190.py --expected-generation 8135 --iterations 10 --share-target 0.05 --restart-g8136
```

Later continuations leave out `--restart-g8136`, for example `--expected-generation 8146`. If the call stops after the preparation but before training, the same command continues from g8136.

## What to watch

- **The preparation lines:**
  - `Prepared the g8136 restart ...` with the model `7efdd14b…`, LR multiplier 1.25, PPG beta .25 and clip 2.4 → 3.1, soft weight 4 → 3, teacher beta 0.018 → 0.024, and 16 pool members (g7570 in, g8110 out);
  - `Removed the replay buffers ... before the g8136 restart's first iteration`;
  - the continuation's `g8136 restart (from generation-007570 at g8136)` line.
- **g8137 report:**
  - `teacher_phase.collection.restart_beta_warmup` beta .024;
  - `teacher_phase.term.soft.weight` 3;
  - `value_phase.gradient_clipping.max_norm` 3.1;
  - the LR in warm-up;
  - the PFSP plan at N 16.
- **g8138 report:** the warm-up beta .030.
- **g8140:** the first possible admission and the first rating slot after the restart.

## Checks

- `tests/Recovery/test_g8136_restart.py` (12 tests):
  - **Recipe:** only the soft block and the block change; `previous` is exact; the clip reader and the Adam receipts; warm-up values; the g7570 head taken at the weight change and refused a generation later; refusals; transitions; the wrapper's weight choices.
  - **Warm-up:** .024 and .030 through `TeacherPhase.prepare` with both blocks, then the controller.
  - **Pool:** the swap, prior rates, the third break, and replay from files; refusals (once, generation, already a member, not a member, not rated, values not stored).
  - **Buffers:** cleaned once; the g8031 cleanup stays done.
- **With the neighbouring tests** (g8031, g7979, g7770, g7160, g7119, g6690, g6430, g6370, g6230, g6190, g6547, g3528, pool, quality pool, teacher phase, export): 232 tests. The 5 failures are the known ones in `docs/KNOWN_TEST_FAILURES/KNOWN_TEST_FAILURES.md`: `DistinctUsageTests` x3, the `test_pfsp_pool` message and the `test_quality_pool` defaults.

Execution identity `052b6eb63950e762f1ab0c3a918bb49acee21366149482d1ae6da8d37a12bc30` (predecessor `9a8345fe…`), entry `g8136_restart`.
