# g9403: PPO entropy weight .0005 and soft head weight 4.5

The user's request of 2026-12-08, at g9403 of `joint7-v11-2-g6190-soft8-unmasked`:

1. Set the PPO entropy coefficient to .0005 (it is .00064).
2. Set the soft policy head weight to 5 (it is 3); then, before anything ran, revised to 4.5.

Evidence: `results/joint7-v11-2-g6190-soft8-unmasked-g9403-20261208T092600016761Z` (state, iterations 9398–9402).

## Where the run is

- **Entropy weight:** .00064 in every group since g8995 (the g8994 revision's second step). The anneal is complete (100/100, 141 held, 3 reward steps). The probe's raw policy entropy was .49–.52 nats over g9398–g9402, the same band as under .0008.
- **Soft head:** weight 3 × beta since the g8136 restart; teacher beta about .0255, so its effective weight is .0765. Its trunk share (median per iteration) was .030–.037, beside the label term's .059–.084. Held-out soft KL .051–.081, training soft KL median about .052.
- **Share target:** .07, unchanged since g8564 (checked in `source_transitions[*].config_changes`).

## The changes

| | g9403 | from this resume |
|---|---|---|
| PPO entropy weight, every group | .00064 (g8994's step) | .0005 from the iteration that commits g9404 |
| Soft head weight | 3 × beta | 4.5 × beta from the iteration that commits g9404 |

### Entropy: a third coefficient step (`training_revision_g9403`, block `g9403_revision`)

Adopted once with `--entropy-0005` at committed g9403, then kept without the flag.

- `entropy_schedule.coefficient_change` (the 2.0.0 list) gains a third step: .0005 from g9404. The g8564 step (.0008 from g8565) and the g8994 step (.00064 from g8995) stay in the list.
- `restore()` already takes an appended step only when the earlier steps are kept exactly, the new step starts after the committed generation, the anneal is complete and no reward step waits.
- `config.py`: the g8994 check of its exact two-step field now reads the g9403 field when that block is present; the g9403 block requires g8994 and its own three-step field.
- `lab_shadow_config`: `previous` peels the block innermost; `project` adopts it once and keeps it.

### Soft weight: the soft block's own reviewed change

`--soft-policy-weight 4.5` at committed g9403 (`training_revision_g3423.set_weight`), the path used for 8 → 6 → 12 → 4 → 3 before. 4.5 was not one of the reviewed weights, so it is added to `training_revision_g3423.WEIGHTS` and to the wrappers' `--soft-policy-weight` choices (g6190, g1491, g4970). Every reader takes the weight as a float; the soft tag in the recipe file name becomes `soft-t4-w4.5-s1`, inside the hashed long name.

- The block records `weight_change = {generation 9403, before 3}` with the earlier changes nested. The head, its Adam and its warm-up (multiplier 1) carry over; its committed state, stamped under weight 3, is accepted at g9403 by `soft_policy`'s existing weight-change check.
- The g6190 wrapper passes the run's own weight on every call, so later calls keep 4.5 without the flag.
- The g8136 restart's check (`soft_block_at(..., 8136)` is 3) still holds.

## Dry run on the g9403 export

On the export's state and committed config, nothing written (scratch `dry_g9403.py`). It ran with weight 5, before the revision to 4.5; the soft path is the same `set_weight` call with another reviewed value.

- Only `g9403_revision`, `soft_policy` and `update.entropy_schedule` change.
- The change: [8565 .0008, 8995 .00064, 9404 .0005]. `previous` gives back the recipe with the new soft weight exactly; `is_on` holds; the pool and the g8994 readmission are unchanged.
- Soft block: the new weight, change at 9403 from 3; `previous_settings` digests to the committed block (the head's stamp).
- The entropy schedule keeps progress 100, held 141 and 3 reward steps; applied becomes .0005. The exploration restore and the collection receipt give g9404 at .0005; the advance reports complete and the change active with 3 steps.
- Transitions: old → new True, new → new True, new → old False. The state was untouched.

## Cost

- **Entropy .0005:** the bonus is 22% below .00064 and 50% below the .001 of g8136–g8564. Nothing pushes entropy back up if it falls; it has held at .48–.52 nats under both .0008 and .00064, so the effect so far has been small. A lower bonus mostly costs exploration on rare branches, which shows late (fewer distinct pool admissions, narrower self-play).
- **Soft weight 4.5:** the adaptive teacher beta reads only the label term's share (target .07), so beta should stay near .0255 and the soft term's weight rises from .0765 to about .115. Its trunk share should rise roughly 1.5×, from about .033 to .049, so the teacher side's total pull on the shared trunk goes from about .10 to about .12 of the PPO actor norm. That is less room for PPO's own gradient. The soft head learning rate and clip are unchanged. No extra compute.
- **Both at once:** one resume changes two things, so a change in the next iterations can't be attributed to one of them from these reports alone.

## Command

Stop the trainer first, then on the lab:

```
python scripts/continue-rust-g6190.py --expected-generation 9403 --iterations 10 --share-target 0.07 --entropy-0005 --soft-policy-weight 4.5
```

Later calls leave out `--entropy-0005` and `--soft-policy-weight` (the run keeps weight 4.5). Add `--gpu-memory-cap-gib N` to any call that should be capped.

## What to watch

- The start lines: "g9403 revision (from g9403): PPO entropy weight 0.0005 …" and "g3423 soft policy … weight 4.5 x beta".
- g9404 report: `entropy_schedule.effective_alpha` .0005, `coefficient_change.active` with 3 steps; `teacher_phase.term.soft.weight` 4.5 and `beta_weight` about .115.
- `teacher_phase.term.soft.share` (now about .033) and the label `share` (target .07); teacher `beta` near .0255.
- Held-out soft KL (.051–.081 now) and the raw policy entropy (.49–.52 now) over the next 20–40 iterations.

## Checks

- `tests/Recovery/test_g9403_revision.py`: 6 tests (recipe and previous, the third step, prospective-only, refusals, transitions with and without the soft change, wrappers).
- 18 neighbouring modules, 180 tests, run with weight 5: 3 errors, all `test_entropy_schedule.Anneal` entries already in `docs/KNOWN_TEST_FAILURES/KNOWN_TEST_FAILURES.md`. After the change to 4.5 only `test_g9403_revision` was run again (the user's instruction); it passes.
- Execution identity re-recorded: `8206bfbc…` (predecessor `22992b38…`; `g9403_revision` entry in `configs/learning/b07-replay-location-review.json`).
