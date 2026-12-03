# g7979: PPG beta floor .1875

The user's request of 2026-12-03, at g7979 of `joint7-v11-2-g6190-soft8-unmasked`: set the PPG beta floor to .1875, with a hot fix that sets the PPG beta to .1875 when training continues. This is between the g7770 floor (.125, [G7770_PPG_FLOOR_AND_CLIP.md](G7770_PPG_FLOOR_AND_CLIP.md)) and the g7010 floor (.25).

## What g7845–g7978 did

The 134 iterations in the g7979 export (compact history and iteration reports):

| Beta in force | Phases |
|---|---|
| .125 | 120 |
| .1875 | 14 |

- **Early trips:** 3 phases hit the KL cap early (`kl_trip_with_at_most_16_retained_steps`), each raising beta from .125 to .1875 (×1.5). 3 clean phases halved it back.
- **No step:** 52 phases took no optimizer step.
- **PPG clip 2.4:** 5.6% of steps clipped (245 of 4,404). The g7770 fit had predicted 5.3%.
- **Now:** beta is .125 at g7979.

## Change (`--ppg-floor-1875`, `training_revision_g7979`)

| Setting | Before | After |
|---|---|---|
| `value_phase.beta_clone_min` | .125 | .1875 |
| PPG beta at the first resume | .125 (restored) | set to .1875 once, from any restored value |
| Everything else (PPG clip 2.4, both Adams, KL cap .003, beta maximum 32, the beta rule, every rate) | | unchanged |

**Hot fix at resume.**
- `ppg_g210.initialize` sees the saved .125 options against the .1875 config. It sets beta to .1875 and records migration `ppg-beta-floor-three-sixteenths-g7979/1.0.0` with `beta_before` and `beta_after`.
- No earlier branch matches a .125 → .1875 change, so the receipt names this revision.
- The KL trip history, both Adams, the RNG, the cached replay and the PPG cadence are kept.
- Afterwards beta moves by the unchanged rule, down to .1875:
  - ×2 on a new trip in 3 of 5, so .1875 → .375;
  - ×1.5 on an early trip, so .1875 → .28125;
  - /2 on a clean phase below half the KL cap.

**Code that needed the new value.**
- **PPG option check:** `ppg_g210.validate` now accepts .1875 as a floor. It allowed only .5 and .125 besides the .25 default.
- **Floor lineage:** `training_revision_g3658.applied` also holds at .1875, as it does at g6670's .25. Without this, the reviewed transition would have refused the change. Two checks depend on it:
  - `signature_transition` refuses any recipe change that turns the g3658 lineage off;
  - `search_value_schedule.previous_recipe` needs the floor to project back to .25.

## Cost

- No compute change.
- At the floor, the PPG cloning term weighs 1.5 times as much as at .125 and three quarters as much as at .25. Value phases move the policy less than they did at .125.
- From g7979 on, beta is .1875 where it would have stayed at .125, so the first phases are held back the most.
- The KL cap still stops a phase, and trips still raise beta.

## Checks

- `tests/Recovery/test_g7979_ppg_floor.py` (5 tests):
  - **Recipe:** only `value_phase.beta_clone_min` and the block change; the PPG option check accepts .1875; the clip stays 2.4; `previous` is exact; the g3658 lineage stays on and projects to .25.
  - **Refusals:** it needs g7770's .125 floor; a .1875 floor without the block, a block without g7770, or a changed block fails.
  - **Transitions:** adopted once, kept, never reversed.
  - **Restore:** the first resume sets beta .125 → .1875 with the trips kept, under this revision's migration; nothing changes without the revision; a restored beta of 1.0 also goes to .1875.
  - **Beta rule:** .375 and .28125 halve to .1875, and .1875 is `at_minimum`.
- **With the nearby tests:** 65 tests across g7770, g7010, g6806, g6670, the g3658 floor, g7272, g7119 and g6190, all pass.
- **Wider tests:** 84 tests (`test_ppg_g210`, the g5685 and g5466 clip tests, PPG beta, GAE value phase, value-phase speed, search-head refresh, g3658 iteration speed). The 9 failures are all known:
  - 6 were already on the known list;
  - 3 `test_search_head_refresh` failures (stale encoded fixture rows) fail the same way on a clean HEAD tree, and were added to the list today.
- **Dry run on the g7979 export:**
  - the real recipe changes only `value_phase.beta_clone_min` (.125 → .1875) and the block;
  - `previous` is exact, and the teacher is on;
  - the g3658 lineage is on before and after;
  - the real signature transition is True forward and False back.
- **Execution identity:** re-recorded as `9d947c91b5e1f7396f882ec565b1060711d94126e3792a892a102b43f6b32e71` (predecessor `9eb093d7…`).

## Command

Stop the trainer first, then on the lab:

```
python scripts/continue-rust-g6190.py --expected-generation 7979 --iterations 10 --share-target 0.065 --ppg-floor-1875
```

Later calls leave the flag out (for example `--expected-generation 7989`).

**What to watch:**
- The continuation prints `g7979 PPG floor revision (from g7979)`.
- In the g7979 → g7980 report: the PPG migration `ppg-beta-floor-three-sixteenths-g7979/1.0.0` with `beta_before` .125 and `beta_after` .1875, and `value_phase.beta_clone` .1875.
- Over the next iterations: how often beta leaves .1875, and the KL trips.
