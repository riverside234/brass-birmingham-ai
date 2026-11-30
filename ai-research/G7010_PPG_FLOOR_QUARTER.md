# g7010: PPG beta floor back to .25

The user's request of 2026-11-30, at g7010 of `joint7-v11-2-g6190-soft8-unmasked`: set the PPG phase's beta floor back to .25, with a hot fix that sets the PPG beta to .25 when training continues. This reverses the g6806 change ([G6806_PPG_FLOOR_EIGHTH.md](G6806_PPG_FLOOR_EIGHTH.md)).

## What g6806–g7009 did

128 iterations of retention summaries in the g7010 export:

| Beta in force | Phases |
|---|---|
| .125 | 95 |
| .140625 | 13 |
| .1875 | 18 |
| .28125 | 2 |

- 5 phases hit the KL cap early (`kl_trip_with_at_most_16_retained_steps`), each raising beta by ×1.5. Clean phases halved it back.
- 54 phases took no optimizer step.
- Beta at g7010 is .125.

## Change (`--ppg-floor-25`, `training_revision_g7010`)

| Setting | Before | After |
|---|---|---|
| `value_phase.beta_clone_min` | .125 | .25 |
| PPG beta at the first resume | .125 (restored) | set to .25 once, from any restored value |
| Everything else (PPG clip 3.0, KL cap .003, beta maximum 32, the beta rule, every rate) | | unchanged |

**Hot fix at resume.**
- `ppg_g210.initialize` sees the saved .125 options against the .25 config (`raising_again`), sets beta to .25, and records migration `ppg-beta-floor-quarter-g7010/1.0.0` with `beta_before` and `beta_after`.
- The KL trip history, both Adams, the RNG, the cached replay and the PPG cadence are kept.
- This branch takes precedence over g6670's matching `.125 → .25` branch (which would raise beta only if below .25), so the receipt names this revision and beta is set exactly as asked.
- After the hot fix, beta moves by the unchanged rule, down to .25.

## Cost

- No compute change.
- The PPG cloning term weighs twice as much as at .125, so value phases move the policy less. That is the state g6670–g6805 trained in.

## Checks

- `tests/Recovery/test_g7010_ppg_floor.py` (5 tests):
  - Recipe: only `value_phase.beta_clone_min` and the block change, `previous` is exact, refusals (it needs g6806 and the .125 floor), and transitions.
  - Restore: beta .125 → .25 with the trips kept, the migration receipt, nothing changes without the revision, and a restored beta of 1.0 also goes to .25.
  - Beta halves only down to .25.
- With the g6806, g6670, g6690, g6430, g6370, g6190 and `test_ppg_g210` tests: 65 tests. The only failures are 2 known `test_ppg_g210.Restored` errors (a missing g660 export).
- Dry run on the g7010 export:
  - The recipe changes only `value_phase.beta_clone_min` (.125 → .25) and the block; `previous` is exact and `is_on` holds.
  - The lab signature transition is True to adopt, True to keep, and False to reverse.

## Command

```powershell
python scripts/continue-rust-g6190.py --expected-generation 7010 --iterations 10 --share-target 0.065 --ppg-floor-25
```

Use `--ppg-floor-25` once, at g7010. Later continuations leave it out.

Execution identity `21e5e8bf1e0f5ff302df60619788f6d264e6e0ef833c6aba888780f8b41646c0` (predecessor `4720c017…`).
