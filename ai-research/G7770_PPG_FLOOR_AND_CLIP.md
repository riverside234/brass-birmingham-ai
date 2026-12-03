# g7770: PPG beta floor .125 and PPG clip 2.4

The user's request of 2026-12-03, at g7770 of `joint7-v11-2-g6190-soft8-unmasked`:
1. Set the PPG beta floor to .125, with a hot fix that sets the PPG beta to .125 when training continues.
2. Set the PPG clip to 2.4 and rescale the Adam state.

The floor change reverses g7010 ([G7010_PPG_FLOOR_QUARTER.md](G7010_PPG_FLOOR_QUARTER.md)) and is the same change g6806 made ([G6806_PPG_FLOOR_EIGHTH.md](G6806_PPG_FLOOR_EIGHTH.md)). The clip goes back to g5685's 2.4, from g6670's 3.0.

## What g7740–g7769 did

From the g7770 export (`value_phase` in the compact history and the two iteration reports):

- **Beta:** at the .25 floor in every iteration.
- **PPG clip 3.0:** 13 of 902 steps (1.44%) clipped. The mean pre-clip norm was 1.41, and P98 was between 1.4 and 3.3 per iteration.
- **PPG Adam:** new since the g7119 restart, so its moments were all built under the 3.0 clip.

## Change (`--ppg-floor-125-clip-24`, `training_revision_g7770`)

| Setting | Before | After |
|---|---|---|
| `value_phase.beta_clone_min` | .25 | .125 |
| PPG beta at the first resume | .25 (restored) | set to .125 once, from any restored value |
| PPG clip (total gradient norm) | 3.0 | 2.4 |
| PPG Adam `exp_avg` / `exp_avg_sq` | | × 0.98929 / × 0.96592, once |
| Everything else (PPO clip 5.9 and PPO Adam, KL cap .003, beta maximum 32, the beta rule, every rate) | | unchanged |

**Hot fix at resume.**
- `ppg_g210.initialize` sees the saved .25 options against the .125 config. It sets beta to .125 and records migration `ppg-beta-floor-eighth-g7770/1.0.0` with `beta_before` and `beta_after`.
- This branch takes precedence over g6806's and g3658's matching .25 → .125 branches, so the receipt names this revision.
- The KL trip history, both Adams' steps, the RNG, the cached replay and the PPG cadence are kept.
- Afterwards beta moves by the unchanged rule: ×2 on a new trip in 3 of 5, ×1.5 on an early trip, /2 on a clean phase below half the KL cap. It goes no lower than .125.

**Adam rescale.**
- **Factors:** fitted at adoption, with g5466's normal fit of the last 30 committed PPG phases' logged mean and P98, pooled by steps.
  - `exp_avg` is multiplied by E[min(n, 2.4)] / E[min(n, 3.0)].
  - `exp_avg_sq` is multiplied by E[min(n, 2.4)²] / E[min(n, 3.0)²].
  - Both factors must be below 1, because the clip goes down.
- **Fit check:** at 3.0 the fit gives 0.85% clipped against the logged 1.44%. The check allows up to 10 points of difference.
- **When:** once, on the g7770 checkpoint, before the first PPG phase.
- **Receipt:** `brass_ppg_adam_rescale_g7770` in the PPG Adam group. A later checkpoint is not rescaled again, and a crashed first attempt reloads g7770 and rescales it the same way.
- **Restart support:** `training_revision_g6190.fresh_adam_receipts` includes this receipt, so a later in-place restart's new Adam is not rescaled.

## Cost

- **Compute:** none.
- **Floor .125:** the cloning term can weigh half as much as at .25, so value phases can move the policy more. The KL cap (.003) still stops a phase, and each trip raises beta. g6806–g7009 trained at this floor: 95 of 128 phases at .125, 5 early trips.
- **Clip 2.4:**
  - The fit predicts about 5.3% of PPG steps clipped, against 1.4% at 3.0. The fit under-predicted at 3.0, so the real rate may be somewhat higher.
  - The clipped steps are the largest ones, so the largest value-phase updates get about 20% smaller.
  - The rescale is small (−1% on `exp_avg`, −3% on `exp_avg_sq`). The first Adam steps after it differ from an unscaled Adam's by about 0.6%, which is within normal noise.
- **Two changes at once:** the clip partly offsets the lower floor on the largest steps. Their separate effects can't be read from the same iterations.

## Checks

- `tests/Recovery/test_g7770_ppg_revision.py` (8 tests):
  - **Recipe:** only `value_phase.beta_clone_min` and the block change; `previous` is exact; refusals (it needs g7010's .25 floor; norms from before the g7119 restart's Adam are refused; tampered settings or factors fail); transitions adopt it once and keep it.
  - **Clip:** the fit on the real g7740–g7769 norms; the norms must have clipped at 3.0; the PPG Adam is rescaled once after the restart's earlier receipts, and a later restart's fresh receipts include g7770.
  - **Floor:** the first resume sets beta from .5 to .125 under this revision's own migration contract, with the trips kept and the g7770 rescale receipt; nothing changes without the revision; beta halves only down to .125.
- **With the nearby tests:** 71 tests across the g7272, g7119, g7010, g6806, g6670, g6230, g6190 and g7160 tests, all pass.
- **Wider PPG tests:** `test_ppg_g210`, the g3658, g5685 and g5466 tests, and the PPG beta, GAE value-phase and value-phase speed tests: 63 tests. The 6 failures are all on the known list. One of them (`test_ppg_beta_feedback`, a missing g0600 export) was added to the list today.
- **Dry run on the g7770 export:**
  - the real recipe changes only `value_phase.beta_clone_min` (.25 → .125) and the block;
  - `previous` is exact, the teacher is on, and the PPO clip stays 5.9;
  - the real signature transition is True forward and False back;
  - the rescale fit on the export's own norms is the one in the tests.
- **Execution identity:** re-recorded as `5e2fae2b1fda9e498ae42bbe3c7a935ed3abc52fbdf48af2325f11d67510d202` (predecessor `7c506915…`).

## Command

Stop the trainer first, then on the lab:

```
python scripts/continue-rust-g6190.py --expected-generation 7770 --iterations 10 --share-target 0.065 --ppg-floor-125-clip-24
```

Later calls leave the flag out (for example `--expected-generation 7780`).

**What to watch:**
- The continuation prints `g7770 PPG revision (from g7770)`, with the two factors and the fit.
- In the g7770 → g7771 report:
  - the PPG migration `ppg-beta-floor-eighth-g7770/1.0.0` with `beta_before` .25 and `beta_after` .125;
  - the PPG Adam rescale receipt (`training-revision-g7770/1.0.0`, 3.0 → 2.4);
  - `value_phase.gradient_clipping.max_norm` 2.4, with its clipped-step share.
- Over the next iterations: the KL trips, and how often beta leaves .125.
