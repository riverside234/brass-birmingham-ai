# Local search speed: release 1.4.64 (installed 2026-12-08)

The user's request of 2026-12-07:
- speed up the local game's search and its post-search work, as was done for training (`ENGINE_SEARCH_SPEED.md`),
  removing work that costs time without changing results, such as key or SHA-256 hashing and string rebuilding;
- re-calibrate local search_v1;
- benchmark locally along the way.

**Result.** In the same thinking time, a turn's first search runs 2.1–2.7× the simulations of the installed 1.4.63.
The qualification medians were 2.32× in early Canal, 2.22× in late Canal, 2.07× in early Rail and 2.74× in late
Rail. For a given number of simulations the search makes the same decisions, up to the batched forward's rounding.
After the last simulation, the reply now comes in about 3 ms instead of 41 ms.

The worker now pins itself to the laptop's two performance cores at High QoS, and the game keeps its own threads on
the other ten cores. That made a search's cost repeat within about 1%, so the re-calibrated search_v1 table holds:
3.184, 2.100, 2.299 and 1.590 ms per simulation by stage, down from 7.338, 4.634, 4.736 and 4.339.

The release is built, qualified and installed (2026-12-08). In the game, the worker and the game took the planned
cores.

## Where the time went (HEAD, before the change)

A search spends about 83% of each simulation in the network forward. `gumbel-pair`, 10 L06 positions, 200
simulations per lane, count mode, µs per lane-simulation (median of reps, mean of cases):

| part | installed 1.4.63 engine | HEAD |
| --- | --- | --- |
| **per simulation** | **2,711** | **2,561** |
| network forward (ONNX, batch 1) | 2,104 | 2,125 |
| feature encoding | 104 | 106 |
| leaf information (view, legal set) | 215 | 106 |
| traversal to the leaf | 338 | 179 |
| publication | 30 | 28 |

The installed 1.4.63 workers were built on 2026-11-21. HEAD adds the shared-core speedups of 2026-11-25 and 11-26
(g5781's leaf decisions and borrowed names, g6120's in-place search step), with identical digests on all 10 cases.
A rebuild alone is therefore 5.5% faster per simulation. The forward costs about 1.5 ms at one position plus about 2.4 µs per legal
choice, and batching is where its cost can drop: per position, four positions in one call cost 55–60% less than one,
and eight cost a further 19–25% less than four.

After the last simulation, the real worker took about 41 ms (median of 8 roots, 33–53 ms) before its reply was
written:
- **15–47 ms freeing the search.** Each search's decision cache and tree were dropped inline before the reply. At
  local quotas that is hundreds of thousands of small allocations.
- **One or two Windows timer ticks.** The worker's loop waited with a 1 ms `recv_timeout`. On Windows that sleeps
  to the next system timer tick (15.6 ms by default), and a finished search needs two loop passes (merge, then
  the owners' final replies).
- **About 1 ms adopting the merged plan.** Each owner rebuilds the root from the input and validates the chosen
  plan (`Session::adopt`).

Before the first simulation the worker takes under 1 ms: parse 0.33, input validation including the root's SHA-256
0.32, start 0.24. That was left as it is.

## Changes (all in `native/`)

### 1. Root-distinct leaf waves (search_v1, local only)

`BatchPolicy` gains `distinct_roots` (`native/brass-ai-core/src/evaluation.rs`), and the policy files gain a
`batch` field (`cap` 4, `pending_limit` 4, `max_candidate_cells` 8192, `flush_us` 2000, `distinct_roots` true).
The cooperative scheduler (`search/session/cooperative.rs`) then launches up to four trajectories and scores their
leaves in one network call. A wave never holds two trajectories under the same root edge: it stops when the next
halving reservation would repeat a pending edge (`Tournament::peek` and `next_is_pending` in `search/halving.rs`).

Why the search is unchanged:
- Trajectories under different root edges sit in disjoint subtrees, so none can see another's pending visit.
- They take their random draws in launch order and publish in launch order (FIFO).
- So the wave reproduces the one-at-a-time search exactly, except for the forward's own rounding: a row scored in a
  batch can differ from the same row scored alone by up to 1.9e-5.

`root_distinct_waves_equal_the_one_at_a_time_search` (`native/brass-ai-core/tests/cooperative.rs`) checks this at
three budgets: equal completed counts, gumbels, action IDs, snapshot, actions and eligible plans, with fewer waves
and no expansion followers. On the 10 real positions the batched search chose the same actions, survivors and root
visit counts as cap 1 (L1 difference 0).

A wave is timed as one unit: the clock admits the `n`th trajectory of a wave only if `n` estimates fit
(`Costs::admit_wave`), and each trajectory of a finished wave records the wave's time divided by its size. The
2 ms flush can cut a wave short when one traversal is slow, so two runs of the same batched search can differ in
the forward's last digits. The decisions in every measured case still matched.

| µs per lane-simulation (10 positions) | per simulation | network forward | leaves per call |
| --- | --- | --- | --- |
| HEAD, one leaf per call | 2,435–2,561 | 2,019–2,125 | 1 |
| root-distinct waves of up to 4 | 1,376–1,414 | 1,012–1,042 | about 3 (67 waves per 200 simulations) |

### 2. Exact trims on the leaf path

These produce bit-identical searches (cap 1: identical digests to HEAD on all 10 cases). They touch the encoder,
the inference reply and the worker's wrappers:
- **Semantic-ID check** (`features/mod.rs`). Each candidate's ID was compared with one rebuilt through `format!`,
  with an allocation per candidate. It is now compared piece by piece in place (`semantic_id`), and
  `industry_name` matches the old Debug names.
- **Finite checks.** `all_finite` checks the exponent bits of 256 values at a time instead of `is_finite` per value.
  It is used in the encoder, in manifest validation and on the network reply.
- **Hashing.** The encoder's effect map and opportunity set are never iterated; they now use a multiply-rotate
  hasher (`Fx`) instead of SipHash. The manifest's duplicate-ID check uses a `HashSet` only when the IDs are not
  already ascending, and the label check has an ASCII fast path.
- **Network reply** (`brass-ai-inference`). The search used to receive full reply rows: every candidate ID as a
  string, compared once more per row in `Batched`. `Evaluator::evaluate_leaves` now returns only logits and
  utilities. `CpuEvaluator` checks the IDs once, inside its existing scope, and the temperature wrapper and the
  harness engine pass the call through.

Encoding fell from 92 to 82 µs per position, the output copy from 7.5 to 0.7 µs and post-processing from 6.2 to
0 µs: 1–2% of a batched simulation (1,376 → 1,359 µs; 1,395 → 1,362 µs in an earlier interleaved run). The two encoder files are among the files the training CPU teacher
copies (see Training).

### 3. After the search

- **Reclaimer thread** (`brass-ai-worker/src/pair.rs`, `brass-ai-core/src/search/session/mod.rs`). A search no
  longer drops its decision cache, tree and ledger. It hands them to the session (`spent`), and the lane owner
  passes them to a `brass-reclaim` thread after the final reply (`Finish`). Waiting for `Finish` keeps the frees
  off the adopt step: when the frees overlapped it, the root rebuild took 0.5–4 ms instead of 0.6–1 ms. A focus
  pass's temporary session, a session replaced by a new turn and an unused retained tree (search_v2) go the same
  way. A caller that never takes the state frees it at the next search's start, as before.
- **Wake on reply** (`pair.rs`, `local.rs`). Each owner signals a `wakeup` channel after replying, and the worker
  waits on its control channel and that signal together (`crossbeam_channel::Select`). The 1 ms timeout stays for
  the deadline and focus checks.

| real worker, 8 L06 roots, 4 s, same quotas | HEAD | 1.4.64 |
| --- | --- | --- |
| last simulation → reply written (median) | 40.9 ms | 3.3 ms |
| request → last simulation (median) | 1,551–1,617 ms | 914–946 ms |
| request → reply (median) | 1,590–1,666 ms | 853–958 ms |

The adopt step's root rebuild (about 0.7 ms per owner, in parallel) was kept. It is the check that the merged plan
belongs to the root the owner searched.

### 4. The worker on the performance cores, the game on the others (user's request, 2026-12-07)

The laptop's Core Ultra 5 135U has two performance cores with two threads each: logical processors 0–1 and 10–11,
efficiency class 1. It also has ten efficient cores: 2–9 and 12–13, class 0. Windows chose among them for the
worker, and that choice set most of the search's cost (see "Why the worker places itself" under Calibration).

- **The worker places itself** (`native/brass-ai-worker/src/local_cpu.rs`). It runs at startup, before any search
  thread exists:
  - It reads the cores with `GetLogicalProcessorInformationEx`.
  - It pins its own process to one logical processor of each core in the highest efficiency class
    (`SetProcessAffinityMask`, mask 0x401 here). Each of its two search lanes then has a performance core to itself.
  - It turns Windows' execution-speed throttling off for itself (High QoS, `SetProcessInformation`).

  The ready message reports the placement as `cpu`. On one efficiency class, more than one processor group or
  another platform, the worker leaves its affinity alone and says why. Failures never stop the worker.
- **The game keeps off those cores** (`src/BrassLocalAI/Native/NativeProcess.cs`, class `NativeCpu`). When a
  worker reports that it is pinned, the game restricts its own process to the logical processors outside the
  performance cores: 0x33fc here, which leaves both hyper-threads of each performance core to the worker. It does
  this once and keeps it until the game exits. A worker started later inherits that mask and pins itself again
  (checked).
  An older worker without `cpu`, or a machine that is not hybrid, leaves the game unchanged.
- **Unsafe code.** The workspace forbids `unsafe` code. With the user's approval, `brass-ai-worker` now denies it
  instead, and `local_cpu.rs`'s Windows module alone allows it: five kernel32 calls, all on the worker's own
  process. `NativeCpu` is the game's first direct Windows call (P/Invoke).
- **The managed change** is `BrassLegacyAI.dll` alone. It is built from 1.4.60's pinned sources, which made the
  installed DLL, with the new `NativeProcess.cs` overlaid (`build-search-speed.py managed`). Rebuilt without the
  change, those sources reproduce the installed DLL byte for byte. `Assembly-CSharp.dll` and `BrassPatch.dll` stay as
  installed.

| ms per simulation, 6 early-Canal + 6 late-Rail roots, K 8, median (range) | canal early | rail late |
| --- | --- | --- |
| default QoS, unpinned (the earlier state) | 3.25 (2.83–3.91) | 1.43 (1.33–1.92) |
| High QoS, unpinned | 2.43 (2.39–2.47) | 1.12 (1.08–1.43) |
| High QoS, pinned to the performance cores | 2.42 (2.38–2.51) | 1.11 (1.09–1.43) |
| default QoS, pinned (second probe) | 2.54 (2.46–2.88) | 1.18 (1.16–1.59) |
| EcoQoS, pinned (second probe) | 3.14 (3.04–3.18) | 1.26 (1.22–1.70) |
| High QoS: both threads of both cores / one per core / unpinned (third probe) | 2.51 / 2.43 / 2.47 | 1.11 / 1.11 / 1.12 |

- Pinning removes most of the default's cost and noise. High QoS removes the rest. EcoQoS still lowers the clock
  on the performance cores.
- Pinned, the same root's two runs differed by a median 0.6–1.0% (at most 3.3%), against 1.6–1.9% unpinned at High
  QoS. Pinning also keeps the cost when other threads compete: the game's, or other programs'.
- One logical processor per core was the fastest layout: about 3% faster in early Canal than both threads of
  both cores, where the two lanes sometimes shared a core. The full calibration sweep with both threads per core
  ran 2–5% above the unpinned High-QoS sweep, which points the same way.

## Calibration

**Positions.** The 1.4.63 set: the L06 capture's roots from 20 local-rules games, with each root's settled rounds
replayed at the package's own reward. That gives 138 searching roots per model: 120 action roots at Canal and Rail
rounds 1, 3 and 6, plus continuation and bonus roots. Debt and forced roots are excluded.

**Method** (`scripts/local-game/search-speed/calibrate-search-speed.py`):
- **The workers place themselves**, as in the game: pinned to the performance cores at High QoS (change 4). The
  harness checks each worker's report and refuses one that is not placed.
- `measure`: the 1.4.64 workers with the batch policy, K 8, 4 s, every position on both models, 276 searches. A
  provisional table near the expected result (2.9, 1.8, 2.2 and 1.4 ms) keeps each search near its final quota.
  The sweep ranks the positions and gives a first table, each stage's maximum.
- `verify`: the assembled release packages at the table, on both models. It runs each stage's three costliest
  measured positions and three other action roots at K 8, K 16 and K 32 (4 s), and the three costliest at K 16
  with temperature 1.5. At 12 s (K 16) it runs each stage's costliest and widest action roots. These have the
  largest quotas and the most tree edges per node, and a full tree is an error, not a stop.
- Every search must complete its quota. A stage that overran is raised to the largest cost it showed at its real
  quotas, plus 3%, rounded up to a microsecond. Then that stage is verified again. The fallback (`startup_ns`) is
  the table's maximum.
- Cost = receipt to the lane's last completed simulation / completed.

**Why the margin and the verified maximum.** Pinned, costs repeat closely, which exposed two effects the noise had
hidden:
- **Some roots cost more at K 16 than at K 8.** Against K 8 on the same root, K 16 cost a median 0.99× (at most 1.11×),
  K 32 0.96× (at most 1.04×) and temperature 1.5 1.00× (at most 1.06×). The costliest roots are among those, so
  the verified maximum, not the K 8 sweep, sets the table.
- **A bare maximum is a coin flip.** Pinned, the same search repeats within 3.3% (median about 1%). A table at the
  exact maximum leaves the costliest root about even odds of overrunning on its next run. Hence the 3% margin.

**How the table was reached.** Every attempt's records are kept in `artifacts/search-speed/`.

1. **Default QoS, unpinned** (as 1.4.63 was calibrated; `calibration-default-qos.json`,
   `verification-default-qos.json`). The measured table was 3.883, 2.366, 2.372 and 1.831 ms. Then:
   - verification found early Rail overrunning in 4 of 176 searches, so it was raised to 2.609 ms;
   - the qualification found one late-Rail search at 1.859 ms, so late Rail was raised to 1.860 ms;
   - late Rail's re-verification found 2 of 44 searches at up to 1.948 ms.

   The same root's cost moved by up to 1.9× between runs, so each new sweep found a new maximum. The QoS probe
   (change 4) showed why.
2. **High QoS set by the harness, unpinned** (`calibration-high-qos-unpinned.json`). The measured table was 2.970,
   1.860, 2.404 and 1.413 ms. It was superseded by pinning before verification.
3. **Pinned to both threads of the two performance cores** (0xc03; `calibration-pinned-4lp.json`,
   `verification-pinned-4lp.json`).
   - The measured table was 2.832, 1.978, 2.043 and 1.504 ms.
   - Verification found 14 of 184 searches overrunning, by 0.1–1.1% of their time. All were on the costliest
     roots, at K 16, K 32 or temperature 1.5, where those roots cost up to 9% more than their K 8 measurement.
   - Each stage was raised to its verified maximum plus 3%: 3.184, 2.100, 2.217 and 1.590 ms.

   That sweep's ranking of positions is the one verification uses (`measured_build` in `calibration.json`).
4. **The release layout, one thread per core** (0x401).
   - Verification at that table: 183 of 184 searches completed. The one overrun was a 12 s early-Rail search at
     2.232 ms (game-731014-root-013, Beta-Plus); the same root's nine other runs cost 1.93–2.07 ms.
   - Early Rail was raised to 2.299 ms and verified again.

**Result.** On AC power with Windows' best-performance overlay:

| stage (rounds) | 1.4.63 table | 1.4.64 table | median cost (pinned sweep) | first-search simulations |
| --- | --- | --- | --- | --- |
| canal early (1–4) | 7.338 ms | 3.184 ms | 2.62 ms | 2.30× |
| canal late (5–8) | 4.634 ms | 2.100 ms | 1.45 ms | 2.21× |
| rail early (1–4) | 4.736 ms | 2.299 ms | 1.51 ms | 2.06× |
| rail late (5–8) | 4.339 ms | 1.590 ms | 1.19 ms | 2.73× |

First-search simulations is the old table over the new one: the quota a turn's first search gets in the same time.

- **The models agree.** In the pinned sweep, the two models' costs for the same position differed by a median 1.7%
  (90th percentile 3.9%). At the default QoS that was 7% (18%).
- **The costliest roots are stable.** Each stage's two or three costliest searches were within 0.2–2% of each other,
  except late Canal. There the costliest root, game-731004-root-012, costs 7–16% more on Beta-Plus than on Beta at
  every K, and the next root is 14% below it.
- **Sustained load.** The median relative cost of each sixth of the sweep ran 0.97–1.03.
- **Quota completion.** With the provisional table, 3 of the 276 searches stopped at their work deadline before
  completing their quota. Their cost is still the time per completed simulation.

**In the game.** The worker places itself whatever the state of the game window, and the game keeps its own
threads off the performance cores. A turn's first search therefore runs in the measured state and uses nearly all
of its work window. With 1.4.63's table it finished early and left part of the window unused. Other programs can
still use the performance cores; a busy one can make a search stop at its work deadline before its last halving
round completes. It still answers on time, with every completed simulation used.

**Verification of the final table** (release layout; early Rail re-verified at 2.299 ms, the other stages' rows
kept from the pass before, at unchanged values):
- All 184 searches completed their quota. The largest share of a work window used was 98%, in late Rail.
- At 4 s no search used more than 94% of its window, and none answered later than 2.83 s.
- The 12 s searches used 64–98% of their windows and answered in 7.0–10.7 s. None reached the tree's limits; the
  largest quota was 6,915 simulations per lane (late Rail).

## Qualification against the installed 1.4.63

`qualify-search-speed.py qualify` compared the release with the installed 1.4.63 on the 1.4.63 qualification
sample: six action roots per stage from different games, both models, K 16 and K 8, 4 s, interleaved. The
installed worker ran at the High QoS a focused game gives it; the candidate placed itself. All 96 candidate
searches completed their quota, using at most 95% of their work window.

| stage | simulations per search, median | ratio (range) | reply, median |
| --- | --- | --- | --- |
| canal early | 810 → 1,879 | 2.32× (2.31–2.33) | 1.56 → 2.38 s |
| canal late | 1,284 → 2,850 | 2.22× (2.21–2.23) | 1.68 → 1.88 s |
| rail early | 1,256 → 2,603 | 2.07× (2.06–2.08) | 1.77 → 1.94 s |
| rail late | 1,372 → 3,764 | 2.74× (2.72–2.75) | 1.65 → 2.10 s |

- Both sides completed every quota, so the ratio is the tables' ratio.
- 1.4.63 answered after a median 1.65 s (54% of its work window, at most 1.96 s).
- 1.4.64 answered after a median 2.10 s (70%, at most 2.86 s).
- Both answered well inside the 4 s allowance.
- The sample's roots cost less than each stage's costliest, which sets the table. That is why 1.4.64 typically
  finishes before its window ends.

## Training

`features/mod.rs` and `features/derived.rs` are in `lab_cpu_overlay.TEACHER_CORE_FILES`. The CPU overlay's
fingerprint therefore changes, and the next lab continuation rebuilds the CPU teacher once by itself
(`continue-rust-g1491.py` → `ensure_cpu` → `prepare-rust-cpu-inference.py --focused-regressions`), a few minutes.
The trims are exact, so teacher labels and values are unchanged. The training execution identity
(`implementation_id`) does not cover `native/` and is unchanged. The session, scheduler, halving, inference and
worker changes are not in the teacher core (the teacher keeps its own detached copies of those files). The lab's
CPU teacher builds `brass-ai-core` only, so the worker crate's new lint setting and `local_cpu.rs` do not reach it.
`local_cpu.rs` compiles its Windows calls only on 64-bit Windows.

## Tests

- Core: library 12 (including `fast_path_tests`: semantic IDs against the old formatted check on legal and
  corrupted IDs, Debug names, finite and one-hot fast paths), cooperative 12 (two new), sessions 21.
- Inference 2 + 5 + 1 (one ignored, as at HEAD).
- Worker library 29 for each model. This includes `local_batches_must_be_root_distinct` (a local package may batch
  only in root-distinct waves) and three placement tests: the laptop's core layout gives 0xc03 and 0x401, other
  layouts are left alone, and malformed buffers are refused.
- The release build runs the core and worker suites again on its own copy of `native/`
  (`build-search-speed.py binaries`).
- **Placement in the real worker.** Both release workers were started from a process restricted to the efficient
  cores (0x33fc), as the game is after its first worker. Each pinned itself to 0x401 and reported it. Windows gave
  the same affinity, with execution-speed throttling off (High QoS).
- **Game side** (`tmp/local-perf/native-cpu-test`): `NativeCpu` against the built `BrassLegacyAI.dll` on .NET
  Framework.
  - The laptop's report gives 0x33fc.
  - An older worker without `cpu`, an unpinned worker, a missing mask, a worker on every logical processor and a
    mask outside the system all leave the game unchanged.
  - The real affinity change takes effect (0x3fff → 0x33fc), and it is applied once.
- **In the installed game** (2026-12-08). The game was started from its folder, and a new local game was begun with
  one human and three Beta-Plus seats at up to 12 s. The test game was removed afterwards, which restored the
  existing save exactly.
  - The game ran at 0x3fff until a Beta-Plus seat first had to move.
  - Then the installed 1.4.64 worker (`beta2-g1190`, hash as built) started at 0x401 with execution-speed throttling
    off. The game, inside Unity's runtime, had moved itself to 0x33fc.
  - The AI completed its turn, and play passed to the human seat.
  - The game's log showed no error from the new code. When the game was closed, the worker exited with it.
- **Managed build.** 1.4.60's sources without the change rebuild to the installed `BrassLegacyAI.dll` byte for
  byte, so the new DLL differs only by `NativeProcess.cs`.
- The worker protocol (cancel, shutdown, EOF, delivery reserve, short remainder, idle health) on beta-g1290 with
  HEAD's and 1.4.64's workers (`tmp/local-perf/protocol_check.py`). The l13 alpha suite (`test_local.py`) cannot
  start at HEAD because its package predates `k_by_allowance_ms`; recorded in `docs/KNOWN_TEST_FAILURES`.

## Install and roll back

Installed on 2026-12-08 (recovery backup `artifacts/patch-recovery/search-speed-69ab39c3…`). With the game closed,
the installer replaces 19 files, and keeps the old ones in a recovery backup. It checks every file against the build
manifest before and after, and updates the installation receipt:
- in each of the two packages, nine files: the worker, the source archive, `build.json` and the six policy files;
- `BrassBirminghamUnity_Data/Managed/BrassLegacyAI.dll`.

```
& "scripts/local-game/search-speed/install-search-speed.ps1"
```

Afterwards, `qualify-search-speed.py audit` starts both installed packages and runs one action root per stage. To
restore 1.4.63:

```
& "scripts/local-game/search-speed/install-search-speed.ps1" -Action Rollback
```

**What players see.**
- The AI's first move of a turn comes somewhat later than with 1.4.63: in the qualification, a median 2.1 s against
  1.65 s at the 4 s allowance. It still comes inside the allowance, and with 2–3× the simulations.
- The game itself runs on the ten efficient cores from the moment an NN seat's worker starts until the game exits.
  That is the user's requested split. The in-game check covered one AI turn, so it says nothing yet about the
  game's smoothness over a whole game.

**Power.** The table is the laptop's sustained cost on AC power. The worker requests High QoS on battery too, so
while the AI thinks it uses more power than 1.4.63 did with the game in the background. Battery was not measured.
If the battery overlay still slows the performance cores, a turn's first search may reach its work deadline before
its last halving round completes. It still answers on time, with every completed simulation used.

## Possible next steps (not done)

- **Measure in the game.** A short play session with the worker logging each search's cost would confirm that the
  calibrated cost holds with the game running on the efficient cores.
- **Waves of eight.** About 5% more simulations. Needs the four-leaf limits raised in `validate_policy`,
  `Batched`, `Buffers` and `validate_batch`.
- **Width-aware waves.** Wide early-Canal leaves (about 400 choices) gain least from batching (about 27% against
  about 45% elsewhere), and early Canal sets the largest estimate. Splitting waves by candidate cells could help
  there.
- **A native-state encoder.** The leaf still goes view → legal set → strings → encoder, about 110 µs of a 1,360 µs
  simulation (about 8%). Encoding straight from the native state is a large change in files the teacher copies.
- **Two ONNX threads per lane.** Faster per search, but it uses two more cores during play.
- **A turn's later searches.** A turn's first search usually plans the whole turn, and the next request is answered
  from that plan (`continuation/`). When it is not, the next search in the turn sizes its quota from the lower
  quartile of the last eight costs. With waves, those come from the last halving round: pairs, plus single
  trajectories for the remainder. By the batch timings they cost an estimated 15–30% more per simulation than the
  search's average (not measured), so such a search can finish early. The fix would size it from the previous search's throughput (work time to its last
  completion / completed), the quantity the stage table is calibrated on. Not changed here.
