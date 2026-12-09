# g6806: PPG beta floor back to .125

The user's request of 2026-11-30, at g6806 of `joint7-v11-2-g6190-soft8-unmasked`: set the PPG phase's beta floor to .125, with a hot fix that sets the PPG beta to .125 when training continues.

History of the floor:
- g3658 lowered it from .25 to .125, with the same hot fix (beta set to .125 at once).
- g6670 raised it back to .25 ([G6670_SEARCH_HEAD_CUT_AND_PL_WINDOW.md](G6670_SEARCH_HEAD_CUT_AND_PL_WINDOW.md)).

## Evidence at g6806

From the export's retention summaries for g6743–g6802 (60 iterations):

- **Beta never left the floor:** it stayed at .25 throughout, and no phase hit the KL cap (.003).
- **The floor was binding:** in 23 phases the rule wanted to halve beta (`at_minimum`). Those phases had a retained KL of .0009–.0015, below half the cap.
- **Phases with no work:** 32 phases took no optimizer step (`no_accepted_steps`, no trip).
- **The rest:** 5 phases were `no_new_kl_trip`.

So the .25 floor has been the beta in force, and the halving rule would already have taken beta to .125.

## Change (`--ppg-floor-125`, `training_revision_g6806`)

| Setting | Before | After |
|---|---|---|
| `value_phase.beta_clone_min` | .25 | .125 |
| PPG beta at the first resume | .25 (restored) | set to .125 once, from any restored value |
| Everything else (PPG clip 3.0, KL cap .003, beta maximum 32, the beta rule, every rate) | | unchanged |

**Hot fix at resume.**
- `ppg_g210.initialize` sees the saved .25 options against the .125 config (`lowering_eighth`), sets beta to .125, and records migration `ppg-beta-floor-eighth-g6806/1.0.0` with `beta_before` and `beta_after`.
- The KL trip history, both Adams, the RNG, the cached replay and the PPG cadence are kept.
- This branch takes precedence over g3658's identical-looking `.25 → .125` branch, so the receipt names this revision.

**After the hot fix,** beta moves by the unchanged rule:
- ×2 on a new trip in 3 of the last 5 phases;
- ×1.5 on an early trip;
- halved on a clean phase below half the cap, down to .125.

## Cost

- No compute change.
- Effect: the PPG cloning term weighs half as much, so a value phase can move the policy more before the KL cap (.003) stops it.
- The KL cap stop and the beta rises on trips still bound that movement. If trips appear, beta climbs back on its own.

## Checks

- `tests/Recovery/test_g6806_ppg_floor.py` (5 tests):
  - Recipe: only `value_phase.beta_clone_min` and the block change, `previous` is exact, refusals, and transitions.
  - Restore: beta .25 → .125 with the trips kept, the migration receipt, nothing changes without the revision, and a restored beta of 1.0 also goes to .125.
  - Beta halves down to .125.
- With the g6670, g6690, g6430, g6370, g6190 and `test_ppg_g210` tests: 60 tests. The only failures are 2 known `test_ppg_g210.Restored` errors (a missing g660 export).
- Dry run on the g6806 export:
  - The recipe changes only `value_phase.beta_clone_min` (.25 → .125) and the block; `previous` is exact and `is_on` holds.
  - The lab signature transition is True to adopt, True to keep, and False to reverse.

## Command

```powershell
python scripts/continue-rust-g6190.py --expected-generation 6806 --iterations 10 --share-target 0.065 --ppg-floor-125
```

Use `--ppg-floor-125` once, at g6806. Later continuations leave it out.

Execution identity `4720c017d64fd3c3f218d066d4a52516fc1158c5b88a2187c28622ba712b54a5` (predecessor `425a0257…`).
