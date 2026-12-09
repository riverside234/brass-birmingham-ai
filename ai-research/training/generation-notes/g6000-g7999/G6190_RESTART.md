# g6190 restart

A separate lab run, `artifacts/step5/joint7-v11-2-g6190-soft8-unmasked`, starts from g6190 of
`joint7-v11-2-g4970-rail025-soft8-beta0.02`. It is built like the g4970 restart (`scripts/continue-rust-g4970.py`):
- the script is `scripts/continue-rust-g6190.py`;
- the preparation is `src/brass_ai/recovery/restart_g6190.py`;
- the recipe block is `src/brass_ai/recovery/training_revision_g6190.py` (key `g6190_restart`).

The source run will not be continued. After the new run is prepared, the source's own replay buffers are deleted,
and `continue-rust-g4970.py` then refuses to continue it. Its weights, states, ratings and evidence stay on disk.

## Request (2026-11-28)

1. Continue training from g6190, from the checkpoint at
   `.../joint7-v11-2-g4970-rail025-soft8-beta0.02/population/weights-aa7c4d33...-aux-e811f852274b1d85.pt`.
2. Make the restart like the last one: reset the Adam state.
3. Keep every other setting as it is now, but roll back the soft policy head:
   - set the soft policy weight back to 8;
   - remove g6230 items 1 and 2: the visited-only mask of the target and of the head's output, and weight 0 for
     rows with at most one visited action.
4. Keep the teacher beta at its g6190 value (about 0.023).
5. Clean the buffers and rebuild them.

Follow-ups, the same day, before any lab use:
1. The held-out soft KL keeps the check method used at g6969.
2. Delete the g4970 run's own label, search-value and replay files; it will not be continued.
3. The history opponent pool keeps all 25 existing members (no cut back).
4. The PL rating keeps the 64 rated checkpoints that exist now, and still uses the most recent 64.
5. Hot fix: add the g6630 checkpoint to the history opponent pool.

## What the preparation does

It runs once, on the first call (`--expected-generation 6190` while the new run has no `state.json`). It refuses if
the source run is active, if g6190 is not a kept rated checkpoint at that path, or if the new run's folder already
exists. If it fails partway, it removes the new folder, which holds only copies and files it wrote.

The weights come from the g6190 rating snapshot. That file is the committed checkpoint without the optimizer, the PPG
phase and two diagnostic payloads. Its model id is checked against the rating registry.

| | new run at g6190 |
| --- | --- |
| PPO Adam | new; the 100-step warm-up from 0.1x restarts; the LR controller starts at multiplier 1 (1.25 at g6969), so the rate is the 4.8e-6 base |
| PPG Adam | new; PPG beta at the .25 floor |
| PPG replay, critic data | empty |
| Teacher labels | empty; g6191 trains on its own tables' labels only, and the 8-iteration window is full again about g6198 |
| Search-value games | empty, with their label ages; this includes the rotating held-out set and the era heads' search-table pool (4 of the last 8 iterations) |
| Teacher beta | as committed at g6190 (about 0.023), with its adaptive state; no re-measurement |
| Soft head | as committed at g6190, with its own small Adam (the g4970 restart kept it too) |
| Era heads | the companion as committed at g6190, with its own Adams (as at g4970) |
| Search-value head | in the snapshot; cut at g6191's PPG boundary by g6670, as at g6670 |
| History, VP histories | entries up to g6190, moved to the new run's paths |
| Opponent pool | all 25 members of g6969, plus g6630 (26: 25 models and the v4 bot); files and probes copied; PFSP rates reset to the prior, as at g4970 |
| PL ratings | all 64 rated checkpoints of g6969 plus the references, and the 442 retired names; the 38 rated after g6190 are imported under new names |
| IL-KL probe | copied |

### Adam rescales

The source recipe has one-time Adam rescales, each run once on its adoption generation's checkpoint:
- g5466, g5685, g6230 and g6670 on the PPG Adam;
- g5685 on the PPO Adam.

New Adams made under today's clips (PPO 6.5, PPG 3.0) need none of them. Without a receipt, though, each rescale
refuses to run on a later generation. So the preparation writes one receipt per rescale into the new Adam's group
(`fresh_adam_receipts`). Each receipt has:
- the revision's adoption generation, which is what the rescale code checks;
- factors 1, and the restart generation.

Every rescale then finds its receipt and does nothing. g5402's PPO rebase already does nothing, because the new
warm-up's base is the cut rate.

### Opponent pool

The pool must not hold members from a later generation than its own (g6190). The 18 members admitted after g6190 are
therefore brought in the way a fresh run imports another run's pool (`fresh_selfplay`):
- local generation `source_generation - 6969 - 1` (g6955 becomes -15);
- an `imported_from` record (source run, source generation, model id, history through g6969);
- admitted at g6190.

The 6 members admitted by g6190 (g0, g5555, g5780, g6000, g6085, g6175) and the v4 bot keep their generations.

g6630 was never a member: its own admission at g6630 was refused for KL distinctness (0.0198 < 0.02). It is now the
top-rated kept checkpoint (246.7 points in the restart fit). The preparation:
- copies its rating snapshot into the new run;
- computes its novelty probe on the run's fixed IL-KL probe, as an admission does (one CPU pass over 2,048
  positions);
- adds it as an imported member admitted at g6190 (`add_pool_member`);
- prints its smallest KL to the other members.

The pool contract allows 23 scored members (24 with generation-0), and the 25 kept members already fill it. To keep
all of them and add g6630, the new run's recipe raises `opponent_pool.max_scored_members` from 23 to 24 and
`population.anchors` from 22 to 23, so the population still matches the pool's size. `quality_config.validate_pool`
now allows 24. Nothing else reads the cap: the model cache allows 72 models.

### Ratings

The registry is kept as at g6969. The new run will rate its own g6210, g6230, ... under the usual names
`generation-NNNNNN`, and the source has checkpoints under those same names. So the source's 38 checkpoints rated after
g6190 are renamed `source-generation-NNNNNN`, with an `imported_from` record. Their weights stay in the source run.

These imported checkpoints are:
- opponents in the new run's rating slots, and fit parameters;
- not this run's "previous rated checkpoint" (`rating_coverage.lineups`), so the candidate's estimate and its required
  opponent are its own lineage;
- not the alerts' candidate;
- not points on the progress plot;
- never policy-anchor candidates.

The latest-64 rule goes on by checkpoint generation. The lineage checkpoints g5690-g6190 retire first, then both
branches in generation order.

The rating slot timeline must stay increasing, so the source's slots after g6190 are not kept as slots. Their games
(38 slots x 128 on the lab) join the archive under the g6190 slot, each keeping its `source_slot`, with the agent
names mapped. The archive's other slots are those up to g6190. The g6190 slot report was already compacted, so, as in
the g4970 restart, the first slot's opponent choice uses PL points fitted from the archive
(`ratings/restart-points.json`). That fit is the slots' own: the latest 40,960 rated games and every agent in them.

The new run's first slot is g6210. Its one-time cleanup of retired checkpoints in other runs (g6670) finds that the
source already retired them itself, so it removes nothing there. `rating_parent_cleanup` now backs up another run's
`state.json` only when it retires names there, so this pass writes nothing into the source run.

### Source buffers

After the new run's `state.json` is written, and again on any later call until it is done, `clean_source_buffers`
deletes the source run's four replay-buffer folders under its run lock. These are the same folders `transfer_resume`
calls replay buffers:
- `teacher-labels`;
- `search-values`;
- `.ppg-eight-cache`;
- `.ppg-value-cache`.

A file that another run's control file still pins is kept. The new run pins none of them, because its buffers are
empty. The receipt `.retention/source-buffers-removed-g6190.json` in the source run lists what was removed, and
`continue-rust-g4970.py` refuses to continue the source once it exists. Nothing else in the source is touched:
- weights;
- states and configuration history;
- ratings;
- iteration folders and evidence.

The new run's preparation needs none of the deleted files, so it can be redone from the source if needed.

## Recipe

This is the source run's latest committed recipe with these changes:

| | g4970 run at g6969 | new run |
| --- | --- | --- |
| `soft_policy` | weight 4 (8 -> 4 at g6547) | weight 8, the block as at g6190 (latest change 12 -> 8 at g4970), so the head's settings stamp matches |
| `opponent_pool.max_scored_members` | 23 | 24 (the g6630 hot fix) |
| `population` | recent 2, anchors 22 | recent 2, anchors 23 |
| `g6190_restart` | - | the block: source run, generation, model id and checkpoint path |

The g6230 block stays, and the code reads the restart block for its soft-head training parts:

| | g6230 to g6969 | new run |
| --- | --- | --- |
| Soft target | `softmax((current logits + bonus) / 4)` over the visited legal actions | the same over all legal actions (as g3423 to g6229) |
| Soft head output | log-softmax over the visited actions | over all legal actions |
| Rows with at most 1 visited action | weight 0, no loss | trained like the others |
| Soft rate | PPO step rate (1e-4 for g6230-g6329) | PPO step rate; the 1e-4 window does not run |
| Soft held-out | before and after PPO, visited-only targets from the current logits | unchanged: the same check, so the numbers stay comparable with g6230-g6969 |

The code changes are:
- `training_revision_g6230.masked_soft_targets` and `soft_rate`;
- a separate `masked_soft_heldout` that the teacher phase reads for its held-out checks (`soft_check_masked`).

The held-out check therefore measures the head over the visited actions while it trains over all legal actions.

These do not change:
- g6230's PPG clip (2.5), which g6670's 3.0 replaces;
- every other revision through g6670 as adopted: search-value head cut, PL 64 checkpoints x 40,960 games, PPG floor
  .25, PPG clip 3.0, PPO clip 6.5, the teacher tables and rows, the era heads, cotton timing;
- the share target (0.065) and the rail-end weight (0.25);
- the g6969 code changes (rolled-back GPU memory scoping, pinned PPO row staging).

`config.py` validates the block. It needs g6670, the soft weight in force at the restart generation must be 8, and the
pool must hold the 24-member cap. A later reviewed soft weight change on the new run is still allowed.
`lab_shadow_config` peels the block in recipe recognition (restoring the 23-member pool and 22 anchors) and keeps it
unchanged in transitions. Adding the block to a run, or dropping it, is not a transition.

## Dry run

The dry run used the g6969 export's state only; the weights are on the lab.
- Only `soft_policy`, `opponent_pool`, `population` and `g6190_restart` change.
- Training mask on -> off, held-out check masked -> masked, and the soft rate at g6250 1e-4 -> none.
- `is_on` holds. Transitions: new -> new True, current -> new False, new -> current False.
- The stamped PPG and PPO Adams pass every rescale at g6190, g6191 and g6700. An unstamped new Adam is refused.
- Pool:
  - 25 members kept, 18 of them imported (g6955 -> -15);
  - with g6630 added (model and probe stubbed), 26 entries validate against the new recipe.
- Ratings:
  - 64 rated checkpoints kept (38 imported) and 442 retired;
  - 4,352 imported games: the export lacks the slot game files of g6870-g6930; on the lab there are 4,864.
- Restart fit: 40,960 games from slots g1830-g6190 plus the imported ones, 375 agents, 7 s.
  - g6190 is at 220.2 points, and source g6950 at 203.1.
  - The top kept checkpoints are source g6630 (246.7), g6070 (231.4) and g5970 (230.5).
- The first new slot's lineup:
  - its previous checkpoint is g6190;
  - 5 of its 8 nearest opponents are imported.
- Source buffer cleanup on placeholder files: the four folders go, a second call does nothing, and the g4970 wrapper
  then refuses.
- `games_done` goes from 2,230,080 to 1,980,800 (779 iterations x 320 games).

## Cost

- Training: the 779 iterations after g6190 in the g4970 run are not continued, and its replay buffers are deleted.
- New Adams: the first PPO steps run at the warm-up rate, and the PPO rate starts at the base 4.8e-6 instead of 6e-6.
  PPG beta starts at the .25 floor.
- Empty buffers:
  - the first iteration's teacher term and soft head see only that iteration's labels (1 age of 8);
  - the label buffer is full again after 8 iterations;
  - the era heads get no search rows until the search games refill.
- Pool:
  - one opponent more (24 scored), so each is drawn a little less often;
  - all PFSP rates restart from the prior;
  - the critic's opponent-age input saturates for the 19 imported members, whose local generations are negative,
    so they read as old (lag at least 256). At g6969 the newest of them had lags 14-249.
- Ratings:
  - the new run's candidates are rated against both branches;
  - the imported games stay in the 40,960-game window until about 320 slots later, together with the g6190 slot.
- The soft head's trunk gradient doubles back to 8 x beta, and it covers all legal actions again.
- Compute: the preparation is one PL fit (about 7-20 s), one probe pass for g6630 and a few copies:
  - 25 pool weights and probes;
  - the IL-KL cache;
  - the rating archive.

## Checks after the first iterations

- The preparation prints `Prepared artifacts/step5/joint7-v11-2-g6190-soft8-unmasked from the g6190 rating
  snapshot ...`. Look for:
  - beta about 0.023 and soft weight 8;
  - a pool of 25 models, 18 imported, g6630 added with its minimum KL;
  - 64 rated checkpoints, 38 imported, with about 4,864 games.
- Then it prints `Removed the replay buffers of artifacts/step5/joint7-v11-2-g4970-rail025-soft8-beta0.02: ...`.
- Each continuation prints the `g6190 restart (from g6190 of ...)` line.
- g6191:
  - `report.search_value.cut` is present, and from g6192 the checkpoint has no `search_value_head`;
  - the log has no `PPG clip ... -> ...` rescale line (every rescale found its receipt).
- From g6192:
  - `teacher_phase.term.soft` has no `masked_targets`;
  - `teacher_phase.heldout.soft` has `before`, `after_ppo` and `ppo_delta`, as at g6969.
- The soft learning rate's source is the PPO step rate (no `g6230-fixed`).
- The first rating slot is g6210:
  - its spec's `coverage.previous_rated_checkpoint` is `generation-006190`;
  - its nearest opponents include `source-generation-...` checkpoints;
  - `timing.fit_window.games` is 40,960.
- The new run's `.retention/parent-rating-cleanup-g6670.json` shows 0 removed in the source run, and the source run
  gets no `configuration-history/g6670-rating-cleanup/` backup.

## Tests

`tests/Recovery/test_g6190_restart.py` (9 tests):
- the recipe:
  - only the soft block, the pool cap, the population and the block change;
  - the soft block is as at g6190, the training mask and soft rate are off, and the held-out check is still masked;
  - refusals, and a later weight change is allowed;
- transitions keep the block;
- the fresh-Adam receipts: one per rescale, and every rescale chain (including `resume.apply_optimizer_config`) does
  nothing at g6190, g6191 and g6700;
- the teacher phase: unmasked training, and the two masked soft checks of g6969 (before and after PPO);
- imported checkpoints are never the alerts' candidate;
- the source buffer cleanup: four folders removed, a file pinned by another run kept, once, then the refusal marker;
- the restart's rating cleanup over a source that already retired the names: nothing planned or written there.

17 modules were run (162 tests), and 158 pass:
- this file and g6670;
- the soft head: g6230, the g6547 soft weight, the g3423 soft policy;
- g5685, g5466, g4475 teacher training and the g3658 floor;
- rating retention, strength rating, rating plot and rating cadence;
- the PFSP pool, the quality pool and the policy anchor;
- the g6969 host staging.

The other 4 are already listed in `docs/KNOWN_TEST_FAILURES/KNOWN_TEST_FAILURES.md`:
- `test_pfsp_pool` (an old message);
- `test_quality_pool` and `test_policy_anchor` epsilon (the `latest_model_config` 0.02/0.05 difference);
- `test_policy_anchor` g270 (the export is missing).

## Backend record fix (after the first lab call)

The first lab call prepared the run and removed the g4970 buffers (115,954 files, 77.55 GiB). The continuation then
stopped in `lab_backend.validate_state` with "Backend source/config binding changed". The preparation had copied the
g6190 snapshot's `native_backend` record. That record is bound to the g6190 recipe digest and carries the teacher
receipt from before g6670 (PPG floor .25). The g4970 restart got away with this because it kept its recipe; this
restart changes the recipe (soft head, pool cap). The g6969 memory and staging change did not touch the backend.

- `restart_g6190.bound_backend`: the run takes the g4970 run's latest record (the one its g6969 iteration ran under)
  with `config_sha256` of the restart recipe. It goes in `state.json` and in the generation checkpoint, with the
  current `native_backend_execution`. On the g6969 export, the rebound record passes the binding and teacher-receipt
  checks for the restart recipe. The old record fails the digest.
- `restart_g6190.rebind_backend`: the run already prepared on the lab is repaired once by the next
  `continue-rust-g6190.py` call. The repair rewrites the checkpoint's backend record and execution and updates the
  history and resume receipts. It refuses a run that has trained. Nothing is prepared again and nothing is deleted.
- Cost: one checkpoint load and save on the next call (seconds). No change to training.
- Test: `Backend` in `tests/Recovery/test_g6190_restart.py` (10/10 pass).

## Execution identity

`de70c6e4d7eb274c7c67f56b420aff8d6cd8d9fdcdb668bb3a989bfd5e186c06` (the backend record fix), with predecessor
`5627dcae...` (committed g6190 restart, the code that prepared the lab run), entry `g6190_restart_backend`. Before
that: `5627dcae...` with predecessor `c556ed7d...`. The intermediate `76130bdc...` was never run. Entries are in
`configs/learning/b07-replay-location-review.json`.

## Command

Stop the g4970 run first. The preparation refuses while that run is active.

```
python scripts/continue-rust-g6190.py --expected-generation 6190 --iterations 10 --share-target 0.065
```

The same command continues the already-prepared run after the backend record fix. It prints
"Rebound the backend record ..." once.

Later continuations use the new run's committed generation in `--expected-generation`.
