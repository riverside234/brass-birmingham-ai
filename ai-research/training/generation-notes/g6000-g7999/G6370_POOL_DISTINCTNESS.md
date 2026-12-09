# g6370 history-pool admission: self-play distinctness, PL strength, no IL member

Requested 2026-11-29 for `artifacts/step5/joint7-v11-2-g6190-soft8-unmasked` at g6370. The user asked for three things:

1. Replace the IL-probe KL that decides history-pool admission. Training has moved away from IL. The rule must balance
   being too strict (new opponents enter too rarely) against being too loose (they enter too often), with a cap of 25.
2. Let a very strong checkpoint by PL enter even when it is not "different enough". g6630 had the highest PL score
   but was refused (minimum KL .0198 < .02).
3. Remove the IL opponent from the history pool.

A second request the same day:

4. Make the bar consistent across probe refreshes. Replace the probe gradually, draw from several recent iterations,
   and never draw from cotton-exploration tables.
5. Fix the reproduced zero-threshold bug: a median pair KL of 0 wrote a threshold of 0.0, which state validation
   refuses.

Code: `src/brass_ai/recovery/pool_distinctness.py` (the rule) and `training_revision_g6370.py` (the recipe block, flag
`--pool-revision`). Tests: `tests/Recovery/test_g6370_pool_revision.py`.

## What the old rule did (g6370 export)

At every admission boundary (every 5 iterations, after 5 healthy iterations), the new checkpoint was admitted if its
`KL(member || new)`, averaged over the run's fixed 2048 IL validation positions, was at least .02 to every member.

| Since the last admission | Attempts g6195-g6370 | Median minimum KL |
|---|---|---|
| 5 iterations | 17 | .0124 (all refused) |
| 10 iterations | 16 | .0238 (all admitted) |
| 15 iterations | 3 | .0283 |

Between g6190 and g6370 there were 17 admissions in 36 attempts. Every gap was 10 or 15 iterations (mean 10.9). The
g4970 run looked the same before g6190 (mean gap 10.1). The KL roughly doubles from 5 to 10 iterations, so the .02
threshold worked as a fixed "every 10 iterations" timer. It was measured on positions that IL players reach and this
policy no longer does. Its scale also has nothing to do with how fast this run learns. g6630, refused at .0198, was the
top-rated checkpoint of the latest fit (244.6 points).

## The new rule

At most one checkpoint enters per boundary (every 5 iterations, as before), by one of two routes.

### The rolling probe

The probe is about 2048 non-forced learner decisions from the run's own ordinary games, held in 4 chunks.

- **Draws:** every admission boundary draws 103 decisions from that iteration's games. Every 25 iterations the 5
  draws since the last refresh become one chunk (~515 decisions), which replaces the oldest chunk. Each member is
  evaluated on the new chunk only; its probabilities on the kept chunks are reused.
- **Stability:** a refresh changes about a quarter of the probe, and the probe mixes 20 iterations from the last ~100.
  A swing in one iteration's table or phase mix moves the candidate's KL and the calibration pairs together.
- **Strata:** each draw is sampled in proportion to its iteration's table kind × era × phase mixture, by hash rank
  (the training RNG is not touched).
- **Exclusions:** whole games with any cotton-exploration seat are left out (this run's self-play tables have none
  since g4551, so this is a guard), as are exploration branch rows and forced decisions.
- **First probe:** at the first boundary (g6375) it is 2048 decisions of that one iteration, dealt into 4 chunks
  with the same mixture. It becomes multi-iteration over the next four refreshes.
- **Files:** content-addressed under `opponent-pool/self-play-probe/` (`draw-*`, and `chunk-*/members/<model>.npz`
  for member probabilities). A failed, uncommitted attempt's files are never reused. Retention pins the probe's draws
  and the pending draws, and cleans every unreferenced folder.

**Synthetic check of the consistency gain.** Suppose the candidate differs from its nearest member 4× more on one table
type than elsewhere, and that type's share of an iteration's decisions varies 10% ± 4% from iteration to iteration.
The bar ratio (candidate KL / threshold) then moves like this across 25-iteration refreshes:

| Probe | Bar ratio mean | SD | Median jump between refreshes | P95 jump |
|---|---|---|---|---|
| One iteration's 2048, replaced whole (previous version) | 1.30 | .116 | .146 | .326 |
| Rolling, 4 chunks × 5 draws | 1.30 | .028 | .015 | .039 |

The mean is the same: the bar does not get stricter or looser on average, only steadier.

### Distinct route (the boundary's new checkpoint)

- **Health:** five healthy iterations are still required.
- **Divergence:** symmetric KL, ½[KL(p‖q) + KL(q‖p)], over all legal actions (floor 1e-6), averaged over the probe.
  It is symmetric, so "nearest member" and eviction redundancy no longer depend on direction.
- **Admit when** the divergence to the nearest member is at least the threshold.

### Threshold (recalibrated at every refresh, on the same probe)

The threshold is 10 × the median divergence per iteration, taken over pairs of pool members on the same line that are
5–40 iterations apart. Own members form one line, and each imported source run forms another. The g6370 pool has 21
such pairs (13 on the own line).

| Concern | How the rule handles it |
|---|---|
| Target rate | One admission per **10 iterations**. With 25 members the pool then spans about 250 iterations of the current learning speed, close to the old regime but now an explicit choice. |
| Too loose | A policy that moves faster than its recent average passes sooner, at most every boundary (5 iterations). The next refresh measures the faster drift and raises the threshold. A cycling policy that comes back near an older member is refused, because the distance is to the nearest member, not the newest. |
| Too strict | A stalled policy passes later. If nothing has entered by the distinct route for **30 iterations**, the threshold halves. The next refresh recalibrates to the slower drift. |
| Calibration fails | Fewer than 4 usable pairs keeps the previous threshold. So does a measured threshold that is not finite or is below **1e-4**, such as members with identical policies giving a median pair KL of 0 (the reported bug; source `degenerate_previous`). With no previous threshold the source is `degenerate_none` or `too_few_pairs_none`, and the new checkpoint enters every 10 iterations. State validation accepts only None or a threshold of at least 1e-4. |

Each refresh reports `refresh.shift`: the threshold in force before and after, and the candidate's nearest-member KL on
the old and on the new probe. That is the direct measure of how consistent the bar is across refreshes on the lab.

### Strength route (when the boundary admitted nothing)

- **Candidates:** the latest PL fit's top 3 rated model checkpoints by points. IL and the trained-start baseline are
  excluded, and so is any checkpoint already in the pool, any that was ever evicted from it (no churn: the learner beat
  it easily), and any whose weights are gone.
- **Admit when** its divergence to its nearest member is at least half the threshold. That stops a near-copy of a
  member but lets a g6630-like checkpoint in.
- **Timing:** the new checkpoint is not rated yet when it is first tried, so a strong one enters at a later boundary,
  after its rating slot.
- **Pool entry:** it joins at its own generation, with the PFSP prior. An imported `source-` checkpoint uses the
  imported-member convention, and its weights are copied into this run's population at commit.
- **At g6375:** the latest fit's top 3 are source-g6630 (in the pool), g6370 (in the pool) and g6070 (227.7, never in
  the pool). If g6375 does not pass the distinct route, g6070 is the first candidate.

### Eviction and the IL member

**Eviction** is unchanged (an easy and redundant member among the eligible ones). Redundancy is now the new divergence
on the current probe.

**IL removed.**
- The IL member leaves the pool at the adoption, through a reviewed source transition
  (`self-play-distinctness-adoption/1.0.0`), together with the members' old IL-probe receipts.
- At the PFSP uniform floor it drew 0.77% of history seats. Its place becomes a 25th scored member
  (`max_scored_members` 24 → 25; the population stays 25).
- IL is still the PL reference, the evaluation anchor, and the fixed IL-KL probe behind the health signal and the
  entropy measurement. None of those choose opponents.

## Unchanged

- PFSP weighting, its uniform floor, outrank rates, alarms, the five-healthy-iteration window, cadence and eviction.
- Every other recipe setting: teacher, soft head weight 8, PPG/PPO clips and rates, ratings (64 checkpoints).
- The pool keeps its current 24 neural members (the 25 minus IL) plus the v4 bot member, with their PFSP rates.

## Cost

Corrected from the first version, which assumed 0.15 s per checkpoint load (the local time). The lab measured
`register_checkpoint` at about 3.7 s per pool checkpoint (89 s for 24, `RUST_OVERLAP_AND_TRAINING_SPEED_REPORT.md`).

| Item | Cost |
|---|---|
| Refresh, every 25 iterations | One load per member (25) and one forward pass on the new ~515-decision chunk. On the lab that is about 75–90 s, so about 3–3.6 s per iteration (1.3–1.5% of a 238 s iteration). The rolling design keeps the same number of loads as a whole-probe redraw: only the forward passes are smaller. |
| Other boundaries, every 5 iterations | A draw (hash ranks over the iteration's decisions, plus a ~100 KB compressed file), one forward pass of the new checkpoint over the whole probe, and reading 25 × 4 small probability files: about 1 s. The probe stays in memory between boundaries (one copy, about 160 MB at full size, plus the probe's own input cache of at most 256 MiB, as for the IL probe); after a restart it is read once, and at a refresh the kept chunks are read back from their files (1–2 s). |
| First probe, once (g6375) | As a refresh, on 2048 decisions. |
| Strength route | At most 3 loads per boundary, stored per chunk, so usually 0–1. |
| Disk | About 2,060 positions (compressed) in ≤25 draw folders, plus ~0.1 MB of probabilities per member per chunk. The scheduled cleanup deletes superseded draws and chunks and the old IL-probe member files. |
| Games, GPU memory, training data | Unchanged. |

`refresh.member_seconds` and `refresh.seconds` in each report measure the lab cost directly.

## What to watch in the reports

- `quality_pool.admission`:
  - `route` (distinct or strength), `minimum_kl`, `threshold`, `relaxed`, `iterations_since_distinct`.
  - `probe` (positions, chunks, pending draws) and `strength.candidates`.
  - On refreshes, `refresh`: kind, replaced and added chunks, source iterations, `kept_share`, calibration (pairs, KL
    per iteration, quartiles, source), `shift`, and timings.
- `quality_pool.distinctness`: the current threshold, chunks and pending draws.
- The console line reads `PFSP=members:25 … KL-threshold:… admitted:distinct|strength`.
- Expected: about one admission per 10 iterations (2 of every 4 boundaries), occasionally one by strength, and
  `shift.after/before` ratios close to 1.

## Command

At the committed g6370 boundary, once (the flag is kept afterwards without being passed again):

```
python scripts/continue-rust-g6190.py --expected-generation 6370 --iterations 10 --share-target 0.065 --pool-revision
```

Later continuations leave out `--pool-revision`. The adoption is a reviewed source transition: the collection pending
at g6370, if any, is archived, as for other recipe changes.

## Checks

- The recipe on the g6370 export changes only `opponent_pool` and adds `g6370_pool_revision`. `previous()` gives back
  the old recipe exactly, `is_on` holds, and the transition is accepted once and kept. A changed or dropped block is
  refused.
- The pool migration on the g6370 export: 24 neural members (cap 25), IL share 0, effective members 23.8, largest share
  5.2%. In 2000 draws IL never appears. The first boundary (g6375) draws 2048 decisions. A later resume needs no further
  migration.
- The first version's `scripts/continue-rust-g1491.py` did not compile: an unescaped quote in the `--pool-revision`
  help. The command above would have failed at once. It is fixed, and every changed script and module now compiles.
- `test_g6370_pool_revision` (12 tests) passes. It covers:
  - the recipe, refusals and transitions;
  - migration and planning without IL;
  - draws (proportional by table kind × era × phase, deterministic, RNG untouched, cotton tables, branch rows and
    forced decisions excluded);
  - the symmetric divergence;
  - the first probe (one load per member, calibration, distinct admission with eviction);
  - a later boundary (no loads; the same KL after the in-process cache is dropped);
  - a rolling refresh (one chunk replaced, half kept, one load per member, the shift reported);
  - the zero-threshold reproduction (identical members: `degenerate_none`, threshold None, the state validates; with a
    previous threshold, it is kept; a stored 0.0 is refused);
  - a stalled pool relaxing;
  - the strength route (imported member, removed weights, evicted-before);
  - off-boundary iterations and a missing draw refused.
- The focused set (pool, IL-KL, g6670, g6190, retention, panel gates, startup, DOMiNO, critic descriptors, interrupted
  iteration, policy anchor) has only failures that also occur on unmodified HEAD. One of them was newly listed in
  `docs/KNOWN_TEST_FAILURES/KNOWN_TEST_FAILURES.md`.
- Not run locally: a real lab iteration. The first probe (g6375) and the first rolling refresh (g6400) are the first
  times members load on the GPU and the threshold is calibrated on real positions.
- Identity re-recorded: `da3970a89e76f29363621d2d08974f1b97625838af6a6d82ffcecd44bd53cb8f` (predecessor de70c6e4;
  the intermediate 24fb5beb, 9c2c4638 and 50267e25 were never run).
