# g7119: restart from source-generation-006890

The user's request of 2026-12-01, at g7118 of `joint7-v11-2-g6190-soft8-unmasked`:

- Restart training from the `source-generation-006890` checkpoint (g6890 of the g4970 run, which this run imported as a rated checkpoint and a history-pool member). To keep it simple, the restart is the next generation of g7118.
- Keep every current setting except:
  1. **Soft head**: use the source generation's settings:
     - mask both the teacher target and the soft head's output, normalized over the legal actions with visits > 0;
     - give a sample with at most one visited legal action weight 0 and no loss;
     - soft weight 4.
  2. **Other settings**:
     - cotton exploration tables at about 10% of the search tables, and held-out cotton tables at about 10% of the held-out search tables;
     - cotton exploration probability 15% (was 30%);
     - PPO `grad_clip` 5.9;
     - history pool cap 16 and PFSP `weighting.power` 3, removing the source checkpoint from the pool first;
     - initial teacher beta about 0.020.
  3. **Buffers**: clean this run's PPO search buffers, PPG buffers and the rest, and rebuild them.

Evidence: `results/joint7-v11-2-g6190-soft8-unmasked-g7118-20261130T234424942617Z` (state, the g7110 PL report). For the soft settings: `results/joint7-v11-2-g4970-rail025-soft8-beta0.02-g6969-20261128T184155020088Z`, the source run.

## How the restart works

The run stays the same run. One call at committed g7118 does the following (`scripts/continue-rust-g6190.py --restart-g6890`, `recovery/restart_g7119.py`):
1. Writes `generation-7119.pt` and a new `state.json`.
2. Keeps the old state as `state-before-restart-g7119.json`.
3. Deletes the old buffers' files.

Training then continues from g7119: iteration 7119 commits g7120. History, games, seeds, ratings and the run's evidence go on as before.

| | g7119 |
|---|---|
| Weights | the source snapshot's (model `d6e42ff4…`), loaded from its rating receipt, or from this run's pool copy if that receipt's file is gone |
| Soft head | the source's, with its small Adam, moved to g7119. Its settings stamp matches the new soft block (checked) |
| Era heads | the source's local-scoring companion with its Adams, moved to g7119 with both warm-up records (`restart_g7119.move_companion`). Its config, origin and seed must equal the run's |
| Utility calibration | the source's |
| PPO Adam | new. The 100-step warm-up from 0.1x restarts, and the LR controller starts at multiplier 1 (the 4.8e-6 base) |
| PPG Adam | new; PPG beta at its .25 floor; the GAE table activations stay on (as at g6190) |
| One-time Adam rescales | g5466, g5685, g6230 and g6670 find their receipts in the new groups and do nothing (`training_revision_g6190.fresh_adam_receipts`) |
| PPG replay, critic data | empty |
| Teacher labels | empty. The buffer identity includes the new cotton settings |
| Search-value games and label ages | empty. This includes the era heads' search-table pool and the rotating held-out set |
| Teacher beta | 0.0237 -> 0.020 (both `weight.beta` and `adaptive_beta.beta`). The adaptive EMAs, the gradient qualification and the seed cursor are kept |
| Exploration, IL-KL limit, v4 share gate | the run's own, with their generation stamps moved to g7119 |
| Backend record | the run's, rebound to the new recipe digest (`restart_g6190.bound_backend`; the g6190 lesson) |
| `recent_training` | empty, as at g6190 |

Before it writes anything, `restart_g7119.verify` runs the resume's own checks on what it built:
- the PFSP pool and its digest;
- `exploration.restore`;
- the IL-KL limit;
- the teacher payload and `SoftPolicy` (stamp, shapes, generation);
- the search-value stamp;
- `Companion` and its initialization receipt;
- `lab_backend.validate_state`.

If any check fails, the run stays at g7118 untouched.

**Buffers** (`restart_g7119.clean_buffers`): this runs after the new state is written and before the first iteration, once. It deletes the files of `teacher-labels`, `search-values`, `.ppg-eight-cache` and `.ppg-value-cache`:
- a file that another run's control file pins is kept;
- the empty folders stay for the trainer;
- the receipt is `.retention/buffers-removed-g7119.json`.

If the run has already trained when the cleanup runs, it removes nothing and records why.

## Recipe (`training_revision_g7119`, block `g7119_restart`)

| | g7118 | g7119 |
|---|---|---|
| `soft_policy` | weight 8 (the g6190 restart) | weight 4: the source run's g3423 block, with its own 8 -> 4 change at g6547. It equals the g4970 run's block, and its digest is the source head's settings stamp |
| Soft target and output | all legal actions (the g6190 rollback) | visited actions only (both normalized there); a row with at most one visited action has weight 0 and no loss (g6230 items 1 and 2) |
| Soft rate, held-out check | PPO step rate; visited-only, before and after PPO | unchanged |
| Teacher cotton tables | 3 in 20 training tables (7.5 of 50), 1 of the 4 held-out tables every iteration | 1 in 10 training tables (5 of 50 every iteration), 1 in 10 held-out tables over consecutive iterations (2 of every 20, that is 2 cotton tables in 5 iterations) |
| Cotton exploration rate | .3 (contract 10.0.0) | .15: contract `teacher-cotton-exploration/11.0.0`, otherwise the g3528 recipe (timing, levels, caps, network rule) |
| `update.grad_clip` | 6.5 | 5.9 |
| `opponent_pool.max_scored_members` | 18 / 24 | 16 / 16 |
| `opponent_pool.weighting.power` | 2 | 3 (hard: weight (1 - x)^3) |
| `population` | 2 + 22 | 2 + 14 |

How the recipe is held:
- **Cotton**: the g1491 teacher marker keeps the g3528 settings, so recipe recognition and every earlier revision's checks are unchanged. The teacher reads the block when it builds jobs:
  - `job_block` substitutes the block's cotton settings;
  - `plan_jobs` uses `training_revision_g7119.cotton_table`.
- **CPU teacher**: a new mode `RetimedNetwork15` (`lab-native-cpu/src/cpu_cotton.rs`, parsed in `cpu_eval.rs`). It has trigger rate 3/20 and mixture .15 on the same keyed stream, so every .15 trigger is also a .3 trigger, and the g3528 gate.
  - A worker that lacks the mode refuses the job with "unreviewed seated cotton exploration", so the old rate cannot run silently.
  - `continue-rust-g1491.ensure_cpu` rebuilds the CPU workers once, because the overlay fingerprint changed.
- **PPO clip**: config.py's g5402 and g5685 checks accept 5.9 with the block. The new PPO Adam starts under it, so nothing is rescaled.
- **Soft mask**: `training_revision_g6190.unmasked_soft_head` is False with the block, so g6230's masked training is on again. The 1e-4 window (g6230-g6329) is long past.
- **Validation and recognition**:
  - config.py validates the block: soft weight 4 at g7119, a 16 cap in both rows, power 3, population 2 + 14, and it follows g6190 and g6690;
  - `lab_shadow_config` peels it innermost, restoring the g7118 recipe exactly;
  - the transition projection keeps it unchanged and never adopts or drops it. The preparation writes the recipe with its own commit, so no source transition is involved.
- **Later soft weight changes**: a later reviewed soft weight change (`--soft-policy-weight`) is still allowed.

## History pool (`pool_distinctness.restart`, contract `self-play-pool-restart/1.0.0`)

1. The source checkpoint leaves (event `g7119_restart`). It is recorded as evicted, so the strength route never re-admits it.
2. The pool takes the new config (capacity 16, power 3).
3. The unchanged eviction rule then removes one member at a time on the committed probe's stored probabilities until 16 remain (events `g7119_trim`). The PL top 3 of the g7110 fit are protected: source g6630, g6930 and g6530 in the export.
4. Every PFSP rate restarts from the prior (S 5, C 10), and the learner health window empties, because the learner changed.

Which 7 members are trimmed depends on the probe values, which exist only on the lab. The receipt is in `state.json` -> `g7119_restart.opponent_pool.trimmed`, and the preparation prints them.

**Lineage break** (`distinctness.lineage_break` = 7119). The admission threshold is calibrated on member pairs of one line, 5 to 40 iterations apart. Own checkpoints after g7119 descend from g6890, not from g7118, so they now form their own line (`own-from-g7119`). Without the break, pairs like g7125 and g7105 would read a 230-iteration branch difference as 20 iterations of drift and raise the bar for about 40 iterations.

## Dry runs

**On the g7118 export** (real state and recipe; stand-in probe values):
- The recipe changes only `soft_policy`, `update`, `opponent_pool`, `population` and the block.
- `previous` gives back the g7118 recipe exactly, and `is_on` holds.
- The soft block equals the g4970 run's committed block, and its digest equals that run's soft-head stamp (`33095c30…`).
- Masked training goes from off to on; the held-out check stays masked; the soft rate follows the PPO step rate.
- Teacher tables (50 training + 4 held-out): over g7119-g7128 there are 50 of 500 training cotton tables and 4 of 40 held-out ones. The jobs carry contract 11.0.0 at .15.
- Pool:
  - the source leaves (x-hat .554);
  - source g6630, g6930 and g6530 are protected;
  - 7 members are trimmed (by stand-in KL, so not the real list) and 16 are kept;
  - the plan has N 16, every member at p .0625;
  - console: `PFSP=members:16 effective:16.0 KL-threshold:0.0498 alarms:0 v4=removed`.
- Beta 0.0237 -> 0.020, and 0.0204 after one iteration with unchanged gradient norms (the controller moves 10% of the gap per iteration).

**`prepare` end to end on the export's state**, with fake checkpoints, a small fixture model and stand-in probe values. The lab-only parts of `verify` were stubbed: the soft head, the companion and the backend build.
- Results: iteration 7119, history ...7118, 7119, resume [7118, 7119], population 16, beta .02, teacher buffer empty.
- Soft-head generation 7119 with a matching stamp. Exploration, IL-KL and search are at 7119; the backend is rebound; there is no switch receipt.
- The checkpoint:
  - step 7119, the source model id, and the g5685 PPO receipt;
  - no evidence, and the source's utility calibration;
  - its pool digest and teacher payload equal the state's;
  - companion at 7119, PPG cache origin 7119;
  - `load_checkpoint` accepts its model id.
- A second call is refused. The cleanup removed the four folders' files once, then did nothing.

## Cost

- **Training**:
  - the learner leaves the g6190-g7118 line, but its checkpoints stay as pool members and rated opponents;
  - the first PPO steps run at the warm-up rate, and the LR controller starts again at the base 4.8e-6;
  - PPG beta starts at its .25 floor.
- **Empty buffers**:
  - the first iteration's teacher term and soft head see only that iteration's labels (1 of 8 ages), and the window is full again after 8 iterations;
  - the era heads get no search rows until the search games refill;
  - PPG replay refills from scratch.
- **Deleted buffer files** cannot be restored: the old state backup names them, so going back to g7118 would also need fresh buffers. At g6190 the same four folders of the g4970 run held 115,954 files (77.55 GiB).
- **Cotton**: 5 cotton training tables per iteration instead of 7.5, and 0.4 held-out cotton tables per iteration instead of 1.
  - Each held-out set now has 0 or 1 cotton table of 4, so the held-out measures' mix varies between iterations.
  - At .15 a cotton table explores about half as often. Fewer labels come from cotton-explored decisions (roughly a third of today's).
- **CPU workers**: one rebuild on the lab (about a minute).
- **PPO clip 5.9**: more PPO steps are clipped. The clip rate is not measured locally.
- **Pool**:
  - 16 opponents instead of 24, so less opponent variety;
  - power 3 weights hard opponents more: at x-hat .40 against .55, the weight ratio is 2.4 instead of 1.8, with the .2 uniform floor unchanged;
  - all rates start at the prior, so sampling is uniform for the first iterations (half-life 5);
  - the empty health window means no admission before the g7125 boundary;
  - members need C >= 15 to be evictable, which they reach within an iteration or two.
- **Refreshes**: they load 16 checkpoints, about 17 s every 25 iterations instead of about 25 s.
- **Beta 0.020**: the teacher term starts at about 84% of today's weight, then adapts as before. With today's norms it climbs back about 10% of the gap per iteration, to about 0.0224 by g7130. Holding it at 0.020 would need a controller change, which was not made.
- **Ratings**: g7120's required "previous rated checkpoint" is g7110, from the old line, once; the progress plot goes on through the restart.
- **Disk**: `state-before-restart-g7119.json`, about 14 MB.

## What to watch

- **The preparation lines**:
  - `Prepared the g7119 restart ...`, giving the model, beta 0.0237 -> 0.02, soft weight 4, 16 members and the 7 trimmed members;
  - `Removed the replay buffers ...`.
- **The CPU worker rebuild**: then the first teacher tables run with contract `teacher-cotton-exploration/11.0.0`, 5 cotton training tables, and 0 or 1 held-out cotton table.
- **g7120 report**:
  - `teacher_phase.term.soft.masked_targets` is present again;
  - `heldout.soft` has `before`, `after_ppo` and `ppo_delta`;
  - the PPO clip is 5.9;
  - the LR is in warm-up, and PPG beta is .25;
  - the PFSP plan has N 16 at power 3;
  - teacher beta is about 0.0204.
- **g7125**:
  - the first possible admission;
  - the refresh's calibration pairs are old-line only (`line` in `shortest_pairs`);
  - the threshold stays near .05.
- **The g7120 rating slot.**

## Command

Stop the trainer first; the preparation refuses while the run is active.

```
python scripts/continue-rust-g6190.py --expected-generation 7118 --iterations 10 --share-target 0.065 --restart-g6890
```

Later continuations leave out `--restart-g6890` and use the committed generation, for example `--expected-generation 7129`. If the call stops after the preparation but before training, rerunning the same command continues from g7119.

## Checks

`tests/Recovery/test_g7119_restart.py` (11 tests):
- **Recipe**: the changes; `previous` is exact; a later soft weight change is allowed; refusals; the transitions keep the block and never adopt or drop it.
- **Cotton**: 1 in 10 training and held-out tables; the 11.0.0 settings equal 10.0.0's with contract and probability changed; the jobs pass `validate_job`; the buffer identity changes.
- **Teacher phase**: masked soft training again (with weight-0 rows), held-out checks before and after PPO, no g6230 rate.
- **Pool restart**:
  - the source leaves, the rule trims with the protected member kept, rates and the health window reset;
  - the source is never re-admitted;
  - the replay from JSON is equal;
  - the next boundary runs;
  - the lineage break keeps calibration pairs on one line;
  - refusals.
- **Era heads**: both warm-up stamps move to g7119 and nothing else changes; the old move reproduces the lab's error.
- **Buffer cleanup**: once, pinned files kept, nothing removed after training.

Other checks:
- The same tests with g7010, g6806, g6690, g6430, g6370, g6190, g6670, g6230 and g3423: 88 tests, OK.
- Cotton, teacher and pool modules (g3528, g3471, teacher cotton, teacher phase revision, g3270, g2654, g1491, PFSP, quality pool, g3471 search rows): 137 tests. The 5 failures are all already listed in `docs/KNOWN_TEST_FAILURES/KNOWN_TEST_FAILURES.md`: `DistinctUsageTests` x3, the `test_pfsp_pool` message and the `test_quality_pool` epsilon.
- CPU teacher (`cargo test --lib cpu_`, `--features teacher`, on a copy of the current overlay build): 45 passed, including the new `g7119_retimed_recipe_at_fifteen_percent`.

Execution identity `af916309b35dbbcf759f5b45ba4118201e7b8f67c2e6144b41c2c19022a5fae2` (predecessor `21e5e8bf…`), entry `g7119_restart`.

## Fix after the first lab call (2026-12-01)

The first `--restart-g6890` call stopped in `restart_g7119.verify` with "Invalid auxiliary fitting counters", before anything was written: the run stayed at g7118 and no buffer was deleted.
- **Cause**: the source's era heads (the v3 local-scoring companion) carry two warm-up records: their own `warmup` and, from g4770, `rail_end_warmup` for the restored Rail-end heads. `branch_restart.rollback_companion`, which the preparation borrowed, moves only `warmup`. So `rail_end_warmup` kept generation 6890, and `CompanionV3` refused it at g7119.
- **Fix**: `restart_g7119.move_companion` moves the generation, the age and both warm-up stamps, with no fitting in between. Heads, Adams, counters and the replacement record are unchanged. Test: `EraHeads` in `tests/Recovery/test_g7119_restart.py`, which also reproduces the lab error with the old move.
- **Cost**: none beyond the first attempt; the same command runs the preparation again.

Execution identity `7f3d8980a8379a715efa2b0702a6e1fe12b52c46549da2b547e833a3a4996df2` (predecessor `af916309…`, the committed version that made the first call), entry `g7119_restart_companion`.
