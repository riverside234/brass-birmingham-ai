# g9966: the adaptive teacher beta steps .05 per iteration

The user's request of 2026-12-10, at g9966 of `joint7-v11-2-g6190-soft8-unmasked`: smaller teacher beta fluctuations, by setting eta to .05 (was .1).

Evidence: `results/joint7-v11-2-g6190-soft8-unmasked-g9966-20261210T063632900398Z` (state, iterations 9963–9965).

## The controller

Each iteration, `adaptive_teacher_beta.advance` smooths the actor and raw teacher gradient norms (rho .9, means over 12 paired steps). From the smoothed norms it computes the desired beta: share target ÷ (teacher ÷ actor). It then sets beta = (1 − eta) · beta + eta · desired.

At g9966:
- **Beta:** .02472.
- **Smoothed norms:** actor 3.04 and teacher 8.00.
- **Share:** smoothed share .0651, against the .065 target.

## rho or eta

The two are smoothing steps in series. For small fluctuations, it makes almost no difference which one is slowed.

The user's replay of 260 iterations, as |Δbeta| per iteration:

| | Average | P95 | Max |
|---|---|---|---|
| Today (rho .9, eta .1) | 3.02e-5 | 7.46e-5 | 1.073e-4 |
| eta .05 | 1.94e-5 (−36%) | 4.44e-5 | 5.53e-5 |
| rho .95 | 1.98e-5 (−35%) | 4.54e-5 | 5.44e-5 |
| Both | 1.33e-5 (−56%) | 2.95e-5 | 3.97e-5 |

**The difference between them:** eta also sets how fast beta follows a share-target edit or leaves a restart's warm-up value. rho does not. With the target fixed at .065, the user chose eta.

## The change (`training_revision_g9966`, block `g9966_revision`)

Adopted once with `--teacher-beta-eta-005` at committed g9966, then kept without the flag.

- **Reviewed controller unchanged:** `teacher_phase.adaptive_beta` stays as reviewed: contract 1.0.0, rho .9, eta .1.
- **New eta:** the block holds eta .05. `teacher_phase` passes it to `TeacherTerm(beta_eta=...)`, and `advance` uses it.
- **Saved state:** the controller's saved state (beta, norm averages, update count, basis) resumes unchanged.
- **Reports:** the report's `adaptive_beta.eta` and the teacher log line's `beta_eta=` show the step.

## Cost

- **Compute:** none.
- **Lag:** beta follows real drift in the norm ratio later, about 28 iterations instead of 18 (about an hour instead of 40 minutes at ~135 s per iteration).
- **Target edits and restart warm-ups:** these close half their gap in about 14 iterations instead of 7.
- **What it doesn't change:** the realized per-iteration teacher share. For example, it was .056–.068 over g9903–g9907. That swing comes from the raw norm ratio, not from beta.

## Command

Stop the trainer first, then on the lab:

```
python scripts/continue-rust-g6190.py --expected-generation 9966 --iterations 10 --share-target 0.065 --teacher-beta-eta-005
```

Later calls leave the flag out.

## What to watch

- **Start line:** "g9966 revision (from g9966): the adaptive teacher beta steps 0.05 …".
- **Teacher log lines** from g9967 on:
  - They show `beta_eta=0.05`.
  - `beta_next` should move about half as far per iteration as before.
  - `ema_share` should stay near .065.

## Checks

- **New tests:** the 6 tests in `tests/Recovery/test_g9966_revision.py` pass. They cover:
  - the block;
  - the half step;
  - the term resuming the saved controller;
  - refusals, transitions and the wrapper flag.
- **Existing tests:** `test_g9680_revision` and the beta tests in `test_search_head_refresh` pass. The 3 listed HEAD failures in that module are unchanged.
- **Dry run on the export's state** (nothing written):
  - Only the block changes, and `previous` is exact.
  - Transitions: old → new True, new → new True, new → old False.
  - The g9967 term resumes the saved controller.
  - On g9965's norms, the first step is +3.55e-6 instead of +7.10e-6.
- **Execution identity:** re-recorded as `fd25389b…`, with predecessor `64877098…`.
