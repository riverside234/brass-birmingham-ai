# g7272: no teacher cotton tables

The user's request of 2026-12-02, at g7272 of `joint7-v11-2-g6190-soft8-unmasked`: when training continues, no teacher search table plays with cotton exploration — neither the training tables nor the held-out tables. This ends the g7119 restart's 1 in 10 of each at .15 ([G7119_RESTART.md](G7119_RESTART.md)).

## What g7268–g7271 did

From the reports in the g7272 export:

| Iteration | Cotton tables (train / held-out) | Cotton triggers | Labels | Train mean VP, cotton / standard |
|---|---|---|---|---|
| 7268 | 5 / 0 | 7 | 1668 | 139.7 / 139.8 |
| 7269 | 5 / 1 | 8 | 1681 | 143.8 / 138.9 |
| 7270 | 5 / 0 | 3 | 1665 | 140.4 / 137.7 |
| 7271 | 5 / 0 | 8 | 1680 | 139.4 / 140.3 |

- At .15 the cotton tables steered 3–8 decisions per iteration, out of about 1,670 labels.
- The PPO self-play has had no cotton tables since g4551 (0 of 224 in g7271). This revision doesn't touch it.

## Change (`--teacher-cotton-off`, `training_revision_g7272`)

| Setting | Before | After |
|---|---|---|
| Teacher training tables with cotton exploration | 5 of 50 per iteration | 0 |
| Teacher held-out tables with cotton exploration | 2 in every 20 (0 or 1 of 4 per iteration) | 0 |
| Everything else | | unchanged |

- **How it works:**
  - `teacher_phase.plan_jobs` plans no cotton table when the block `g7272_teacher_cotton_off` is in the recipe.
  - Each former cotton table gets the standard job block that the other 9 in 10 already had: no cotton settings and no cotton seats.
  - The seeds, the seed cursor and every other job stay exactly the same.
  - The CPU workers need no change and no rebuild.
- **Kept:**
  - the g7119 block, with its cotton settings (now unused);
  - the teacher buffer identity, which covers those settings;
  - so the labels already in the buffer and the teacher beta, with its adaptive state, stay.

  The last cotton tables' labels (g7268–g7271) age out within the buffer's 4 iterations.
- **Adoption:** once, at the committed generation given by `--expected-generation`, through the reviewed transition (`lab_shadow_config.signature_transition`, forward only). Later calls leave the flag out.

## Cost

- No compute change: a cotton table runs the same search as a standard one.
- The teacher no longer produces labels from decisions steered toward cotton. At .15 that was 3–8 decisions per iteration, so the policy target loses that small push toward under-explored cotton lines.
- The held-out teacher KL now always comes from 4 standard tables. Before, about 1 iteration in 10 included a cotton held-out table, so there is a small break in that series at g7272.
- The buffer's identity still names the g7119 cotton settings. This is deliberate: changing it would retire the labels and the teacher beta.

## Checks

- `tests/Recovery/test_g7272_teacher_cotton_off.py` (4 tests):
  - the recipe: only the block changes, the buffer identity is unchanged, `previous` is exact, the teacher stays on, and refusals (it needs the g7119 restart; a tampered block fails);
  - the transition: adopted forward only, kept, never moved or dropped;
  - the planned tables over g7272–g7281: no cotton job; every former non-cotton job is identical; same counts and seed cursor.
- With the g7119, g7160, g7010, g6806, g6690, g6670, g6430, g6370, g6230, g6190, g3528, g3471 and g3270 tests and `test_teacher_cotton`: 127 tests, all pass.
- Dry run on the g7272 export:
  - the real recipe changes only the block;
  - `previous` is exact, and the teacher is on;
  - the buffer identity is unchanged;
  - the real signature transition is True forward and False back.
  - The g7272 plan has 50 + 4 tables with 0 cotton (was 5 + 1). The 48 other jobs are identical, and all 54 pass job review.
- Execution identity re-recorded: `8649512d279180bd331ed7a1755d82d63e18bb3e45112faf6f9ac6124ddc07dd` (predecessor `df940ca7…`).

## Command

Stop the trainer first, then on the lab:

```
python scripts/continue-rust-g6190.py --expected-generation 7272 --iterations 10 --share-target 0.065 --teacher-cotton-off
```

Later calls leave the flag out (for example `--expected-generation 7282`).

**What to watch:**
- the continuation prints `g7272 teacher cotton revision (from g7272): teacher cotton tables 0 training and 0 held-out`;
- in the g7272 → g7273 report:
  - `teacher_phase.collection.cotton_exploration` is absent;
  - `vp.by_split.*.cotton_exploration.tables` is 0;
  - `teacher_actions.per_table[*].cotton_exploration` is all false;
  - no `Preparing the updated CPU teacher` rebuild.
