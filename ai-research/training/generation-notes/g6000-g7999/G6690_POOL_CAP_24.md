# g6690: history-pool cap back to 24

The user's request of 2026-11-30, at g6690 of `joint7-v11-2-g6190-soft8-unmasked`: raise the history pool's size cap to 24. It has been 18 since the g6430 trim ([G6430_POOL_TRIM.md](G6430_POOL_TRIM.md)).

## State at g6690

Evidence: `results/joint7-v11-2-g6190-soft8-unmasked-g6690-20261130T034306955208Z`.

- The pool holds 18 members.
- Since g6430 a new checkpoint has entered about every 10 iterations, and each admission evicted one member. Every eviction listed the 3 PL top-rated members as protected.
- The threshold is .0464 (calibrated at g6675 from 12 pairs).
- The g6430 trim removed g6340, g6400, g6410, imported source g6745, g6360, g6235 and g6285.

## Change (`--pool-cap-24`, `training_revision_g6690`)

| Setting | Before | After |
|---|---|---|
| `opponent_pool.max_scored_members` | 18 until 100k games, then 18 | 18 until 100k games, then 24 |
| `population` | 2 recent + 16 | 2 recent + 22 |
| Everything else (v4 out, PL top-3 protection, admission, probe, threshold, strength route, PFSP weighting) | | unchanged |

**Adoption.** The reviewed source transition (`pool_distinctness.resize`, contract `self-play-pool-resize/1.0.0`) runs in `resume.prepare_opponent_pool` and is replayed from the backup before the first commit. Only the pool's config changes: no member is added or removed, and the probe and threshold are kept.

**Growth.** The pool then grows by its own admissions, which evict nothing while it is below 24. At one admission per 10 iterations it fills around g6750. While it is filling, the strength route also needs no eviction.

## Cost

- A probe refresh loads 24 checkpoints instead of 18: about +6 s every 25 iterations (~1.05 s each).
- The model cache holds up to 6 more frozen opponents; `max_models` is 72, so they fit.
- The uniform floor per member drops from 1.1% to .83% of history seats.
- No extra games.

## Checks

- `tests/Recovery/test_g6690_pool_cap.py` (5 tests):
  - Recipe: the changes, refusals, and transitions.
  - Resize: membership unchanged, the replay from JSON, an admission below the cap evicts nothing, and refusals (lowering the cap, any other change, a pool without the g6430 revision).
- With the g6430, g6370, g6670 and g6190 tests: 45 tests, OK.
- `test_b07_shadow_resume`, `test_pfsp_pool`, `test_quality_pool`, `test_policy_anchor`: the only failures are the known HEAD failures.
- Dry run on the g6690 export:
  - The recipe changes only `opponent_pool`, `population` and the block; `previous` is exact and `is_on` holds.
  - The lab signature transition is True to adopt, True to keep, and False to reverse.
  - The resize takes capacity 18 to 24 with the same 18 members, and the pool validates.

## Command

```powershell
python scripts/continue-rust-g6190.py --expected-generation 6690 --iterations 10 --share-target 0.065 --pool-cap-24
```

Use `--pool-cap-24` once, at g6690. Later continuations leave it out.

Execution identity `425a02576bfef62d0d6a52ffb4bb9d5cfbe27e0f3d36b3694edd7b213c896d71` (predecessor `2f9a6124…`).
