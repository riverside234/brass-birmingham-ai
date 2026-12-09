# g9680: the PL rating keeps 80 checkpoints

The user's request of 2026-12-08, at g9680 of `joint7-v11-2-g6190-soft8-unmasked`: keep the 80 most recent rated checkpoints (now 64), so that more checkpoints can serve as PL rating opponents and the history pool's top 3 is chosen from 80. Review what else the increase touches.

Evidence: `results/joint7-v11-2-g6190-soft8-unmasked-g9680-20261208T203146926381Z` (state, iterations 9678–9679, rating slot g9670).

## Where the run is

- **Kept rated checkpoints:** 64, g8410–g9670, one every 20 generations (`rating_cadence` 20 from g3170). Older ones (616 so far) are in `ratings.retired_agents`; the run's scheduled cleanup has deleted their weights (`retention`: unpinned `population/*.pt`).
- **PL fit (slot g9670):** the latest 40,960 rated games (320 slots of 128), 369 agents, kept or retired.
- **Top 3 among the kept checkpoints:** g9670 (271.7), g8770 (233.3), g8810 (232.8). All three are already pool members.
- **Rating opponents:** the 8 kept checkpoints nearest in theta to the previous rated one (`nearest_opponents` 8). At g9670 that was g9650, g9150, g9370, g9270, g9110, g8950, g8810 and g8790.
- **Policy anchor:** none is active. It needs bootstrap intervals, which have been off since g5466.
- **Share target:** .065. You set it at g9403 (`source_transitions[*].config_changes`: .07 → .065).
- **The g9403 changes hold:** at g9679, `effective_alpha` was .0005 in every group. The soft term had weight 4.5, `beta_weight` .113, share median .046 (.049 predicted) and beta .0252.

## The change (`training_revision_g9680`, block `g9680_revision`)

Adopted once with `--pl-checkpoints-80` at committed g9680, then kept without the flag.

- `training_revision_g6670.rating_window` now reads the checkpoint count through `training_revision_g9680.rating_checkpoints`. That returns 80 with the block and g6670's 64 without it. The games window stays at g6670's 40,960, and g6670's block is unchanged as history.
- The retire rule is unchanged (`ratings.retire_checkpoints`): it keeps the latest N rated history checkpoints; generation-0, v4 and the trained-start baseline stay as references. It runs at the trainer's startup rating pass and after every slot.
- `config.py` validates the block after the g9403 revision; it needs g6670 and an enabled rating.
- `lab_shadow_config` peels the block innermost; `project` adopts it once and keeps it.
- The shadow script's g6670 start line prints the effective count, and a g9680 line prints the kept count.

### How the window grows

Checkpoints retired before g9680 cannot come back: their weights are deleted, and a retired entry has no weights path. Nothing retires until 80 are kept, so the window grows by one per rating slot:

| rating slot | kept | oldest kept |
|---|---|---|
| now (g9680) | 64 | g8410 |
| g9690 | 65 | g8410 |
| g9990 | 80 | g8410 |
| g10010 | 80 | g8430 (g8410 retires) |

Without the revision, g8410 would retire at g9690.

## What else reads the kept checkpoints (review)

| Component | Effect of 80 | Changed? |
|---|---|---|
| PL rating opponents (`rating_coverage.lineups`) | Each slot still picks the 8 nearest-theta kept checkpoints (the previous rated one is required). The pool they are picked from grows to 80. The 16 older ones are picked only when their theta is close. | No; still 8 opponents and 128 main games per slot |
| PL fit (`ratings.schedule`) | It fits the latest 40,960 games and every agent in them, kept or retired (369 now), so keeping 16 more adds no fit parameters. | No |
| Pool strength route (`pool_distinctness._rated`, `strength_candidates`) | Top 3 of the latest fit, among the kept checkpoints, so up to 80. A strong old checkpoint stays eligible for 1,600 generations instead of 1,280. Half-threshold distinctness and g8994's readmission are unchanged. | No |
| Pool eviction protection (`protect_top_rated` 3) | The same top 3 among the kept checkpoints. | No |
| Policy anchor (`policy_anchor.select`) | Candidates are kept checkpoints; no anchor is active (no bootstrap intervals). | No |
| Pool readmission by name (`pool_readmission`) | 16 more names are available. | No |
| Retention (`retention`) | Pins the kept checkpoints' weights, so 16 more files stay on disk. | No |
| Continuation file refs (`lab_continuation`) | Lists the kept checkpoints' files (not required). | No |
| `execution.max_models` 72 | A rating slot registers only the agents in its lineups (candidate, ≤ 8 opponents, references). Training registers the pool. Neither depends on the kept count. | No |
| Restart PL points (`restart_g6190.restart_points`) | Reads only the games window. | No |
| Parent-run cleanup (`rating_parent_cleanup`) | Already done once at g6670. | No |
| Progress plot and alerts | 16 more kept points; retired agents were already plotted. | No |

## Cost

- **Disk:** a rated weights file is about 49 MB (the exported g8770 one is 49,407,047 bytes). 16 more is about 0.8 GB on the lab, reached at g9990.
- **Compute:** none per slot. Rating games (128), opponents (8) and the PL fit size are unchanged. Startup lists 16 more files.
- **Rating:** the older checkpoints are picked as opponents only when their PL theta is near the newest one's, so most slots will look the same. A slot that does pick an older one links the new checkpoint to an older part of the line, which it could not do before.
- **Pool:** a top-3 checkpoint stays eligible longer. With g8994's readmission, an old strong checkpoint evicted before can come back over a longer span. Distinctness still gates it.

## Command

Stop the trainer first, then on the lab:

```
python scripts/continue-rust-g6190.py --expected-generation 9680 --iterations 10 --share-target 0.065 --pl-checkpoints-80
```

Later calls leave out `--pl-checkpoints-80`. The wrapper passes the run's soft weight (4.5) on every call. Add `--gpu-memory-cap-gib N` to any call that should be capped.

## What to watch

- The start lines: "g6670 revision … keeps and uses the latest 80 rated checkpoints" and "g9680 revision (from g9680): the PL rating keeps the latest 80 rated checkpoints (was 64; 64 kept now …)".
- `state.ratings.agents`: 65 history checkpoints after the g9690 slot and g8410 still kept; 80 at g9990.
- Rating slot `timing.fit_window.kept_checkpoints` grows by one per slot.
- `spec.json` `nearest`: whether any checkpoint older than g8410 appears.

## Checks

- **New tests:** 5 in `tests/Recovery/test_g9680_revision.py`, covering the block and the window, the retire rule at 80 (none at 64 kept or 80 kept, the oldest at 81), refusals, transitions and the wrapper flags.
- **Existing modules:** `test_g6670_revision` and `test_g9403_revision` also pass, 18 tests in all; they read `rating_window` and the shadow peel chain.
- **Dry run:** on the export's real state and committed config, with nothing written (scratch `dry_g9680.py`).
  - Only `g9680_revision` changes; `previous` is exact; the window reads 80 checkpoints and 40,960 games.
  - The startup trim retires nothing; the simulated slots retire nothing through g9990 and only g8410 at g10010.
  - Top 3 among the kept checkpoints: g9670, g8770 and g8810, all in the pool.
  - Transitions: old → new True, new → new True, new → old False. The state was untouched.
- **Execution identity:** re-recorded as `309d040c…`, with predecessor `8206bfbc…`, in the `g9680_revision` entry of `configs/learning/b07-replay-location-review.json`.
