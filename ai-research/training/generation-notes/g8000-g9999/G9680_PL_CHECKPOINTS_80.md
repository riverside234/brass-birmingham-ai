# g9680: the PL rating keeps 80 checkpoints and plays 192 games per slot

The user's requests of 2026-12-08 and 2026-12-09, at g9680 of `joint7-v11-2-g6190-soft8-unmasked`:

1. Keep the 80 most recent rated checkpoints (now 64), so more of them can be rating opponents and the history pool's top 3 comes from 80.
2. Raise each rating slot to 192 main games (now 128). The g1290 baseline keeps its 32 games; the 64 added games go to history opponents, 16 per slot (now 8).
3. Scale the PL fit window the same way: 40,960 → 61,440 games.
4. (2026-12-09) Reduce the history opponents to 12 per slot.

None of these had run, so all four are one revision and one flag.

Evidence: `results/joint7-v11-2-g6190-soft8-unmasked-g9680-20261208T203146926381Z` (state, iterations 9678–9679, rating slot g9670).

## Where the run is

- **Kept rated checkpoints:** 64, g8410–g9670, one every 20 generations. Older ones (616) are retired, and their weights were deleted by the run's cleanup.
- **Slot g9670:** 128 games (32 setups × 4 seats). The g1290 baseline was in 8 setups (32 games). The 8 nearest-theta opponents were in 11 setups each. The slot took 53.6 s: 28.6 s of games (2 waves on 64 workers), 5.9 s of model registration (6 CPU bundles exported) and a 2.6 s PL fit.
- **PL fit:** the latest 40,960 games, from slot g4050 on, with 369 agents.
- **Top 3 among the kept checkpoints:** g9670 (271.7), g8770 (233.3) and g8810 (232.8). All three are pool members.
- **Share target:** .065 (set by you at g9403).

## The change (`training_revision_g9680`, block `g9680_revision`)

Adopted once with `--pl-80-checkpoints-192-games` at committed g9680, then kept without the flag. `config['rating']` keeps the reviewed protocol (32 setups, 8 nearest), and so does the state's seed list. The block holds the new numbers, and the rating code reads them through small functions. g6670 handles its window the same way.

| Setting | Before | After | Read by |
|---|---|---|---|
| Kept rated checkpoints | 64 | 80 | `g6670.rating_window` → `ratings.retire_checkpoints` |
| Setups per slot (× 4 seats) | 32 (128 games) | 48 (192 games) | `g9680.rating_seeds` → `rating_coverage.lineups` |
| g1290 baseline | 8 setups, 32 games | the same | `G1290_BASELINE` (unchanged) |
| History-only setups | 24 | 40 | (follows) |
| History opponents per slot | 8 | 12 | `g9680.nearest_opponents` → `lineups` |
| PL fit window | 40,960 games | 61,440 games | `g6670.rating_window` → `ratings.schedule`, `restart_g6190.restart_points` |

- **The 16 added setups** are the next 16 validation-partition seeds of the same rating seed (`seeds_for(910517, 48)`). The first 32 are the reviewed ones, and `lineups` checks that.
- **Seat rotation:** the baseline's 8 setups still sit every 4th seat position. They rotate over 48 seeds instead of 32.
- **Spreading the games:** opponents are still spread by the same least-used rule. At g9690 each of the 12 is in 11 or 12 setups (45 games on average), against 11 setups (44 games) each for 8 today. The 12 are today's 8 plus g9550, g9110, g8950 and g8710.
- **Recorded game count:** `coverage.main_games` and the report's `protocol.main_games` record the real count, 192. The progress plot then labels the slot "192 games / 48 setups".

**Kept checkpoints:** nothing retires until 80 are kept, so the window grows by one per rating slot. It reaches 80 at g9990 (oldest still g8410). g8410 retires at g10010. Checkpoints that are already retired cannot come back, because their weights are deleted.

**The PL fit window at the start:** the window counts games, and the slots already played have 128 games each. So 61,440 games first reach back to slot g1970: 442 slots and 542 agents, against 282 slots from g3970 for 40,960 games in the export's archive. The window shrinks back toward 320 slots as 192-game slots replace old ones. It holds only 192-game slots after 320 more slots (about g16080). A local refit on the export's games barely moves the ratings: g9670 goes from 271.1 to 271.2, and the top 3 stay the same.

## Other readers (review)

- **Pool strength route and eviction protection:** both take the top 3 among the kept checkpoints, so now among up to 80. A strong checkpoint stays eligible for 1,600 generations instead of 1,280. Distinctness and g8994's readmission are unchanged.
- **`execution.max_models` (72):** a slot loads only its lineup: the candidate, 12 opponents and the baseline, 14 models (10 before).
- **Policy anchor, readmission by name, retention pins, `lab_continuation` refs:** they read the kept set. There are 16 more names and files, and no code change.
- **Context evaluation (off), v4/IL panels (none with the g1290 baseline), cadence (20):** unaffected.

## Cost

- **Rating time:** about +20 s per slot, every 20 iterations, which is about 1 s per 130–147 s iteration.
  - The games take 3 waves on 64 workers instead of 2, roughly 29 → 43 s.
  - Up to 4 more CPU bundles are exported when new opponents are not cached.
  - The fit takes about 1.7 s longer: 14.0 s against 8.5 s locally, scaled to the lab's 2.6 s.
- **Disk:**
  - **Weights:** 16 more kept rated weights files, about 0.8 GB by g9990 (49 MB each).
  - **Game records:** each slot's record grows from 65 KB to 97 KB. The 71 MB rating archive grows 1.5× faster.
- **What the extra cost buys:** each opponent plays about as many games as today (45 against 44), and 1.5× as many opponents are compared each slot. The new checkpoint is therefore tied to more of the line. Its own rating rests on 192 games instead of 128. 12 rather than 16 opponents keeps each pairing as well measured as today.

## Command

Stop the trainer first, then on the lab:

```
python scripts/continue-rust-g6190.py --expected-generation 9680 --iterations 10 --share-target 0.065 --pl-80-checkpoints-192-games
```

`--pl-checkpoints-80` is gone; this flag replaces it. Later calls leave the flag out. Add `--gpu-memory-cap-gib N` to any call that should be capped.

## What to watch

- **Start lines:**
  - The g6670 line should say "latest 80 rated checkpoints … latest 61440 rated games".
  - The g9680 line should say "64 kept now … 192 main games (48 setups …) against 12 history opponents".
- **Slot g9690:**
  - The log line should read "Rating generation 9690: 192 main + 0 panel games".
  - `spec.json` `coverage.nearest` should hold 12 names.
  - `timing-report.json` should show `fit_window.games` 61440 from slot 1970, `fit_window.kept_checkpoints` one higher, and `games_seconds` / `slot_seconds` against 28.6 s and 53.6 s.

## Checks

- **`tests/Recovery/test_g9680_revision.py`, 6 tests:**
  - The block and the windows.
  - Retirement at 80.
  - A 192-game lineup: the baseline in 8 setups (32 games), 40 history-only setups, 12 opponents at 11–12 setups each, and 128 / 8 without the revision.
  - Refusals, transitions and the wrapper flag.
- **Existing tests:**
  - The g6670 and g9403 modules pass, along with `test_policy_anchor`, `test_training_g570`, `test_strength_rating` and `test_rating_plot`.
  - 4 tests fail, all of them listed HEAD failures in `docs/KNOWN_TEST_FAILURES`.
- **Dry run on the export's state** (nothing written):
  - Only the block changes, and `previous` is exact.
  - The g9690 lineup is as described above, with the new seeds extending the reviewed ones.
  - The fit-window figures are the ones above.
  - Transitions: old → new True, new → new True, new → old False.
- **Execution identity:** re-recorded as `64877098…`, with predecessor `309d040c…`.
