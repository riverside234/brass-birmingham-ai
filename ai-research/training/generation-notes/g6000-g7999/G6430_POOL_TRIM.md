# g6430: history-pool review, v4 out, 18 members, PL top-3 protection

The user's request of 2026-11-29, at g6430 of `joint7-v11-2-g6190-soft8-unmasked`:

1. Review the training log: does the g6370 history pool and admission bar ([G6370_POOL_DISTINCTNESS.md](G6370_POOL_DISTINCTNESS.md)) work well and correctly? Fix what is wrong.
2. Remove v4 from the history opponent pool.
3. Cap the pool at 18 members (remove 7 when training continues).

Evidence: `results/joint7-v11-2-g6190-soft8-unmasked-g6430-20261129T134340379398Z` (state, iteration reports 6428–6429, retention summaries 6300–6427, the g6430 PL fit). The export has no console log; the pool's events, refresh reports and timings are in `state.json` and the summaries.

## 1. Review of g6370–g6430

### Admissions

| Boundary | Route | Candidate KL to nearest | Threshold | Ratio | Evicted |
|---|---|---|---|---|---|
| 6375 | strength: g6070 (PL 3rd, 227.7, KL .0723 ≥ .0239) | .0333 (g6375 refused) | .0479 (first probe) | .70 | none (24 < 25) |
| 6380 | distinct | .0608 | .0479 | 1.27 | imported source g6345 |
| 6385 | refused | .0453 | .0479 | .95 | |
| 6390 | distinct | .0719 | .0479 | 1.50 | g6085 |
| 6395 | refused | .0293 | .0479 | .61 | |
| 6400 | distinct (refresh) | .0661 | .0511 | 1.29 | **g6370** (age 30) |
| 6405 | refused | .0301 | .0511 | .59 | |
| 6410 | distinct | .0611 | .0511 | 1.20 | imported source g6720 |
| 6415 | refused | .0320 | .0511 | .63 | |
| 6420 | distinct | .0636 | .0511 | 1.25 | g6390 (age 30) |
| 6425 | refused (refresh) | .0376 | .0502 | .75 | |
| 6430 | distinct | .0616 | .0502 | 1.23 | **g6350** |

There were 6 distinct admissions and 1 strength admission in 60 iterations, which is the 10-iteration target. Every new checkpoint's nearest member was the previous own admission. Five-iteration candidates sat at .59–.95 of the bar and ten-iteration ones at 1.20–1.50, so the self-calibrated threshold landed between the 5- and 10-iteration drift, as designed. None of these happened:
- a relaxed admission (30-iteration wait);
- a degenerate calibration (the zero-threshold fix was not needed);
- a refused eviction.

### Probe and threshold consistency

| Refresh | Replaced | Added draws | Positions | Kept | Pairs | Threshold | Bar ratio before → after |
|---|---|---|---|---|---|---|---|
| 6375 first | | 6375 (2048) | 2048 | | 21 | .0479 | |
| 6400 rolling | 006375-0 | 6380–6400 | 2051 | .749 | 29 | .0511 | 1.267 → 1.294 (+2.1%) |
| 6425 rolling | 006375-1 | 6405–6425 | 2054 | .749 | 26 | .0502 | .708 → .749 (+5.8%) |

The chunks rolled oldest-first and every member's receipt is on the current probe (`92ee2ee9…`). The refreshes moved the bar by 2–6%, against a median 15% jump that the old single-iteration probe showed in the synthetic check. The per-iteration drift quartiles were .0046–.0058 at all three calibrations.

### Cost

| | Pool admission time |
|---|---|
| First probe (iteration 6374) | 47.2 s (refresh 44.5 s, 24 members) |
| Rolling refresh (6399, 6424) | 29.8 s, 27.8 s (member loads 26.6 s, 25.5 s: ~1.05 s each) |
| Other boundaries | 0.8–0.95 s |
| Off-boundary iterations | 0.03–0.04 s |

That is about 32 s per 25 iterations, or 1.3 s per ~155 s iteration (0.8%). Checkpoint loads took about 1 s each, not the 3.7 s I had assumed from the RUST_OVERLAP report, so the g6370 estimate of 75–90 s per refresh was about 3x too high. Iteration 6374 also had a 32 s GC pass, against 12 s for its neighbors, probably from the 24 checkpoint loads; it happened once.

### What is not working well

**The eviction can remove the strongest checkpoints, and the strength route can then never bring them back.**
- The rule evicts an easy and redundant member: among eligible members within .05 of the highest learner outrank rate x̂, it takes the one nearest to another member.
- PL strength plays no part in it. g6370 was evicted at g6400 at age 30 and is 4th in the g6430 fit (221.5). g6350 was evicted at g6430 and is 9th (216.2).
- Their x̂ at eviction (.503, .522) differed from the band's top (.544, .551) by less than the noise of a rate built on about 100 decayed comparisons (SE ≈ .05). So "easy" barely separates members; across the whole pool x̂ spans only .40–.55.
- The strength route admits only top-3 checkpoints that were never evicted, so once one of these is evicted it is gone for good.

**v4 holds a slot for nothing.**
- The learner outranks the v4 rule-bot member in 99.9% of its comparisons. Its PFSP weight is about 6e-7, so it draws only the uniform floor's share: .77% of history seats, about 2.4 seats per iteration.
- It also inflates N (26), and with it the floor every neural member gets.

**Not changed (and outside this request):**
- PL does not show the own line improving since the restart. Own checkpoints g6190–g6430 score 177–222 points, and the best rated checkpoint is still the imported g6630 (236.7).
- The pool's x̂ against members from g5780 to g6430 stays near .5.

## 2. Changes (`--pool-trim`, `training_revision_g6430`)

| Setting | Before | After |
|---|---|---|
| v4 member | in the pool (floor share) | removed; its ordinary tables stay retired, and it stays a fixed PL reference |
| `opponent_pool.max_scored_members` | 18 until 100k games, then 25 | 18, 18 |
| `population` | 2 recent + 23 | 2 recent + 16 |
| `opponent_pool.evict.protect_top_rated` | none | 3: members in the latest PL fit's top 3 are never evicted |
| Admission, threshold, probe, strength route, PFSP weighting, floor | | unchanged |

**Trim at adoption.**
- The reviewed source transition (`pool_distinctness.trim`, contract `self-play-pool-trim/1.0.0`) runs in `resume.prepare_opponent_pool` and is replayed from the backup before the first commit.
- Step 1: the v4 member leaves. `v4_history` keeps its activation, so `legacy` tables stay `selfplay`, and it gains a `removed` record (`v4-history-removed/1.0.0`).
- Step 2: the pool's own eviction rule runs one member at a time, on the committed probe's stored probabilities, until 18 scored members remain. That removes 7 of the 25.
- What stays: the newest two, members younger than 20 iterations, and the PL top 3 (today imported g6630, g6070 and imported g6890).
- Each removal is an event (`kind: g6430_trim`) with the rule's shortlist, so the strength route will not re-admit it.
- The trim reads files only: no checkpoint loads, about 1–2 s.
- The resume can't know which 7 go until it runs, because the stored member probabilities live only on the lab. The transition receipt (`state.json` → `source_transitions[-1].opponent_pool_migration.trimmed`) lists them with their x̂ and nearest KL.

**Protection.**
- At every later admission, distinct or strength route, members among the latest fit's top 3 are not eligible for eviction. Events list them under `protected_top_rated`.
- This matches the strength route: a top-3 checkpoint belongs in the pool, and evicting one was final.
- With today's ranking it would not have saved g6370 (4th). A larger `protect_top_rated` (it accepts 1–10) keeps more strong members but leaves fewer evictable ones in an 18-member pool.

**Console.** The PFSP line ends in `v4=removed`. Without that change it would have failed formatting the removed member's probability (None).

## Cost

- The trim takes about 1–2 s, once.
- Protection reads the latest PL report at each admission boundary, about 10 ms.
- A refresh loads 18 checkpoints instead of 25: about 19 s instead of 26 s every 25 iterations.
- The model cache holds 7 fewer frozen opponents.
- v4's ~2.4 history seats per iteration go to neural members. With N = 18 the uniform floor gives each member at least 1.1%, against .77% at N = 26.
- No extra games or evaluation.

Risk: fewer members means less opponent variety. The rule removes the easiest and most redundant ones first, and the KL spread between neighbors after the trim is what to watch.

## What to watch

- **The first resume:** the trim receipt in `state.json` → `source_transitions[-1].opponent_pool_migration`, giving `v4_removed`, `trimmed` (7 members), `protected` (3 members) and `capacity` 18.
- **g6450, the first refresh with 18 members:**
  - `calibration.pairs` should be at least 4. With fewer, the threshold is kept and `source` says `too_few_pairs_previous`.
  - The threshold should stay near .05.
- **Admissions:** should stay about one every 10 iterations, and each eviction event should list `protected_top_rated`.
- **`historical_opponents.generation_seats`:** no v4 seats; `v4_share_gate.history_opponent_seats` should equal the neural seats.

## Command

```powershell
python scripts/continue-rust-g6190.py --expected-generation 6430 --iterations 10 --share-target 0.065 --pool-trim
```

Use `--pool-trim` once, at g6430 (an admission boundary). Later continuations leave it out.

## Checks

- `tests/Recovery/test_g6430_pool_trim.py` (6 tests):
  - Recipe: the changes, refusals, and transitions.
  - Trim: v4 removal, the rule repeated to the cap with the protected member kept, the replay from JSON, the console line, and refusals.
  - Admission: a top-rated member is never evicted.
- `test_g6370_pool_revision`, `test_g6670_revision`, `test_g6190_restart`: 40 tests in all with the new file, OK.
- Wider set (12 modules, 125 tests): the remaining failures are the known HEAD failures. Three new ones (`test_training_g570` ×2, `test_training_g1041` ×1) fail the same way with these changes stashed, and are listed in `docs/KNOWN_TEST_FAILURES/KNOWN_TEST_FAILURES.md`.
- Dry run on the g6430 export:
  - The recipe changes only `opponent_pool`, `population` and the block; `previous` is exact and `is_on` holds.
  - The lab signature transition is True to adopt, True to keep, and False to reverse.
  - Trim with synthetic probabilities (the real ones are on the lab): 18 members, v4 gone, protected = imported g6630, g6070, imported g6890; the pool validates; console `PFSP=members:18 effective:17.8 KL-threshold:0.0502 alarms:0 v4=removed`.

Execution identity `3d87a394a1896a01a5d5a3f95a421c39937a7074b2494bd697b27b47dc3f3654` (predecessor `da3970a8…`).

## Fix after the first attempt (2026-11-29)

The first `--pool-trim` call failed before training: `restart_g6190.rebind_backend` raised "Only a restart run that has not trained yet can rebind its backend record". `continue-rust-g6190.py` calls that one-time repair on every continue. It treated any difference from the source run's backend record as needing repair, but the g6370 transition had rebound the record to its own recipe (its shadow and teacher generation became 6370), so every continue after g6370 would have failed the same way, flag or not. The repair now returns None once the run has trained. Nothing on the lab changed: the call failed before writing anything.

Execution identity `2f9a61240567dfa197fb7cee6090b26e6c9c32971aed04ddddeda5fd4fc82aa5` (predecessor `3d87a394…`).
