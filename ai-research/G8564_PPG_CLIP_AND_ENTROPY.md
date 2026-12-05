# g8564: PPG clip 3.0 and PPO entropy weight .0008

The user's request of 2026-12-04, at g8564 of `joint7-v11-2-g6190-soft8-unmasked`:

1. PPG `grad_clip` 3.0 (3.1 from the g8136 restart).
2. The entropy regularization coefficient .0008 (it is .001).

Evidence: `results/joint7-v11-2-g6190-soft8-unmasked-g8564-20261204T234236904405Z` (state, iterations 8558–8563, compact history).

## Where the run is

- **PPG clip:** 3.1 since the g8136 restart. In the last 30 committed PPG phases (g8534–g8563), 7 of 1,000 steps clipped (0.7%). The mean pre-clip norm was 1.37, and the largest P98 was 3.58.
- **Entropy weight:** the anneal (.005 → .001 over 100 healthy iterations, started at g571) is complete: progress 100/100, no reward step waiting. Every group (Canal/Rail, action/other) trains at .001. The probe's raw policy entropy is about .50–.52 nats, 14% of the log of the legal count.
- **Share target:** .08 (set at g8503), unchanged here.

## The revision (`training_revision_g8564`, block `g8564_revision`)

Adopted once with `--ppg-clip-30-entropy-0008` at committed g8564, then kept without the flag.

| | g8564 | from the revision |
|---|---|---|
| PPG grad clip | 3.1 (g8136) | 3.0 |
| PPG Adam | trained at 3.1 | kept, no moment rescale |
| PPO entropy weight, every group | .001 (the completed anneal) | .0008 from the iteration that commits g8565 |
| Everything else: PPG floor .25 and beta, both Adams, RNG and replay, PPO clip 5.9, soft weight 3, the teacher, the pool, share target .08, every rate | | unchanged |

How the recipe is held:
- **PPG clip:**
  - the block holds 3.0;
  - `ppg_g210.fit` and `fresh_adam_receipts` read `training_revision_g8564.ppg_grad_clip`, which falls back to g8136's;
  - the g8136 block keeps its 3.1.
- **Entropy weight:**
  - `entropy_schedule` has a new optional field, `coefficient_change` (contract `entropy-coefficient-change/1.0.0`): every group's weight from a start generation. The revision sets it to .0008 from g8565;
  - `weights()` returns it from that generation, so the PPO loss, the collection receipt and the report all use it. Collection receipts from before g8565 still check at .001;
  - `restore()` takes the field only prospectively (start after the committed generation) and only after the completed anneal with no reward step waiting. Removing or moving it later is refused, as for the one-time raise;
  - the anneal itself, its final .001, its progress, held count and reward steps are kept. The `.005` start preset (`entropy_weight`, `fixed_entropy`, `entropy_control.alpha_base`) is unchanged.
- **Validation and transitions:**
  - config.py validates the block after the g8136 restart and requires the matching entropy field;
  - `lab_shadow_config` peels the block innermost (removing the field), which restores the g8564 recipe exactly;
  - the transition projection adopts the block once and then keeps it unchanged.

### Why no PPG Adam rescale

The earlier clip changes (g5466–g7770) rescaled the PPG Adam moments once from a normal fit of the last 30 PPG phases. For 3.1 → 3.0 that fit gives exp_avg × .99975 and exp_avg_sq × .99903, because so few steps reach the clip. Those factors are within .1% of 1, so the revision keeps the Adam as it is and adds no rescale receipt. A later restart's new PPG Adam still gets its receipts at clip 3.0 (`fresh_adam_receipts`).

## Dry run on the g8564 export

The revision was adopted on the export's real `state.json` and committed config:
- **Recipe:** only `update.entropy_schedule` (the new field, start g8565, .0008 in all four groups) and the block change. `previous` gives back the g8564 recipe exactly, and teacher on-mode is kept.
- **Clip:** 3.0 through the new reader, 3.1 through g8136's, and new PPG Adam receipts at 3.0.
- **Transitions:** g8564 → revised is accepted, revised → revised is accepted, and revised → g8564 is refused.
- **Entropy schedule:**
  - the committed schedule (progress 100, held 141, 3 reward steps, nothing waiting) takes the change at the resume with its counters kept, and `applied` is .0008;
  - the exploration restore gives the collection alphas .0008 with a receipt for generation 8565;
  - the next advance reports `effective_alpha` .0008, reason `complete`, `coefficient_change.active` true.
- The state was not changed by any of this.

## Cost

- **Entropy .0008:**
  - the entropy bonus is 20% smaller in every group. At today's .52 nats it is about .00042 per row instead of .00052;
  - the policy is free to get sharper, so its self-play may explore less and its entropy may drift down. The entropy controller is off and the anneal is complete, so nothing pushes it back up. The PPO KL guard, the IL-KL limit and the teacher term are unchanged;
  - a lower-entropy learner makes its self-play decisions more alike, which can delay the history pool's distinctness admissions.
- **PPG clip 3.0:**
  - the fit predicts 0.41% of PPG steps clipped at 3.0 instead of 0.29% at 3.1 (0.7% was logged at 3.1). That is about 4 more clipped steps per 1,000, so the rare high-norm batches take slightly smaller steps;
  - the PPG Adam moments stay as trained at 3.1, which is within .1% of the fitted rescale.
- **Compute and disk:** none. Nothing is rebuilt or deleted; no CPU-worker change.

## Command

Stop the trainer first.

```
python scripts/continue-rust-g6190.py --expected-generation 8564 --iterations 10 --share-target 0.08 --ppg-clip-30-entropy-0008
```

Later continuations leave out `--ppg-clip-30-entropy-0008`, for example `--expected-generation 8574`. If the call stops before the first iteration commits, the same command adopts the same revision again.

## What to watch

- **At the start:** the `g8564 revision (from g8564): PPG grad clip 3 (was 3.1; the PPG Adam is kept, no rescale); PPO entropy weight 0.0008 in every group (was .001) from the iteration that commits g8565.` line.
- **The g8565 report:**
  - `entropy_schedule.effective_alpha` .0008 in all four groups and `entropy_schedule.coefficient_change.active` true;
  - the controller line's `entropy=canal_action:0.00080,...`;
  - `value_phase.gradient_clipping.max_norm` 3.0.
- **Over the next iterations:** `actor.categorical_probe.raw_entropy` (about .52 now) and the PPO KL; a steady fall in entropy is the expected direction.

## Checks

- `tests/Recovery/test_g8564_revision.py` (7 tests):
  - **Recipe:** only the entropy field and the block change; `previous` is exact; kept unchanged afterwards.
  - **Clip:** the PPG phase reads the new clip, no rescale in the PPG Adam restore, and new Adam receipts at 3.0.
  - **Entropy:** .001 at g8564 and .0008 from g8565; the restore keeps the counters; collection receipts before and after; the advance report.
  - **Prospective only:** refused before the anneal is complete, at or after the start, and when removed later.
  - **Refusals:** without the g8136 restart, and for edits to the block or the field.
  - **Transitions:** adopted once, kept, never dropped or moved.
  - **Wrappers:** the flag is passed from the g6190 wrapper through g1491 to the shadow continuation.
- `test_g8136_restart` now checks that the PPG phase reads the clip through g8564's reader.
- **With the neighbouring tests** (g8136, g8031, g7979, g7770, g7160, g7119, g6690, g6430, g6370, g6190, pool, quality pool, teacher phase, entropy schedule, export reports): 223 tests. The 8 failures are all listed in `docs/KNOWN_TEST_FAILURES/KNOWN_TEST_FAILURES.md`: `DistinctUsageTests` x3, the `test_pfsp_pool` message, the `test_quality_pool` defaults, and three new entries. The three `test_entropy_schedule` errors ("This self-play source transition has not been reviewed") fail the same way on HEAD `821639ac` with every change stashed, and are now listed there.

Execution identity `4dd1f5b90478e3f3a9f6039b301c211991f4e85d3fa406d79a11174daf51bb8e` (predecessor `052b6eb6…`), entry `g8564_revision`.
