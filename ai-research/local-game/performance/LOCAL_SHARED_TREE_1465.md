# Local search: one shared tree and fixed simulations, release 1.4.65

The user's request of 2026-12-16: update the local game's search as planned in
[LOCAL_SHARED_TREE_SEARCH_PLAN.md](LOCAL_SHARED_TREE_SEARCH_PLAN.md), and install it. Release 1.4.65 is built on
top of the installed 1.4.64 ([LOCAL_SEARCH_SPEED_1464.md](LOCAL_SEARCH_SPEED_1464.md)).

**Result.**
- An NN seat now searches a fixed number of simulations per turn, in one tree shared by one thread per performance
  core: Easy 3,000, Mid 5,000, Hard 7,000, Max 9,000.
- **Cost per simulation on the laptop.**
  - The shared tree's medians on the 15 Dec 15 positions are 1.02, 0.59, 0.70 and 0.50 ms by stage (canal early,
    canal late, rail early, rail late).
  - 1.4.64's two lanes together cost 1.31, 0.73, 0.76 and 0.60 ms (the medians of its pinned sweep, halved).
  - On the widest early-Canal root the shared tree costs 1.26 ms per simulation. In 12 s, 1.4.64 completed 6,904
    simulations there (about 1.7 ms each).
- Thinking time now varies with the position. Per search it measured 1.5–3.8 s at Easy and 4.0–11.4 s at Max. The
  cap is 12, 20, 28 or 36 s, and no measured search came near it.
- K32 is back as a choice, next to K8 and K16.
- The Q weight is held at the 1.4.64 8 s level, about 123, by a c2 per simulation count and K.

## What changed

### Core (`native/brass-ai-core`)

- **New scheduler, `search/session/shared.rs`** (`Session::decide_shared`):
  - Up to T threads search one tree under one lock.
  - Selection below the root counts in-flight visits. These visits live in the tree (`tree.rs`: `virtual_visits`),
    apart from its statistics (`math.rs`: `Statistics::select_virtual`).
  - The root keeps its Gumbel draws and halving rounds. Backups are published in launch order, so a halving round
    completes only when all its simulations are backed up.
  - Two simulations that reach the same new position share one network reply.
  - A deadline stops the search at its last completed round (`work_deadline`).
- **The lab teacher's files are unchanged** (`lab_cpu_overlay.TEACHER_CORE_FILES`). With one thread and one
  simulation in flight, the shared tree reproduces the one-at-a-time count search exactly (`tests/shared.rs`).
- **`Config::validate`** allows up to 8,000,000 edges, up from 4,000,000. The packages set 6,000,000; 1.4.64's two
  lanes had 2,000,000 each.

### Inference (`native/brass-ai-inference`)

- `CpuEvaluator` is `Send`.
- ONNX sessions can share one prepacked weight copy (`Prepared::build`).
- `service::MAX_BATCH` is 32.

### Worker (`native/brass-ai-worker`)

- **One owner thread, `shared_owner.rs`,** replaces the two `pair.rs` lanes in the local worker.
- **Protocol `brass-local-native/2.0.0`** (`local.rs`):
  - A request names its simulations (3000/5000/7000/9000) and its deadline (4 ms per simulation plus the 1 s
    delivery grace). Startup-estimate sizing (`local_startup.rs`) is gone.
  - Readiness reports the method `shared_tree_v1`, the threads, the in-flight limit, the K, the counts and the c2
    map.

### Game (`BrassLegacyAI.dll`)

- **`DifficultyCatalog.Simulations`:** each NN difficulty key sends its simulation count. The turn clock is the cap
  plus 1 s, and the turn check compares counts.
- **Saves keep their format** (`local-ai-execution/1.2.0`), so a rollback to 1.4.64 reads them.
- **`NativePackage` accepts K 8, 16 and 32.** A K32 choice in setup is kept, no longer mapped to 16.
- **Labels:**
  - difficulty buttons read "Hard · 7k";
  - help reads "Simulations per turn · time varies", and the K help "First moves compared";
  - summaries read "Hard · 7,000 simulations";
  - descriptions read "Searches 7,000 simulations for this AI's turn. Thinking time depends on the position: about
    3–9 s on this laptop."
- **Legacy (non-NN) seats are unchanged:** 4/8/10/12 s.

## Settings, measured on the laptop

Every measurement here was on mains power, with the worker pinned to the two performance cores at High QoS as in the
game. The runs and their summary are in `artifacts/shared-tree/measure/` and `artifacts/shared-tree/measurement.json`.

**Network calls: one per thread.**

| setting | per simulation, median | mean | worst |
| --- | --- | --- | --- |
| per-thread calls | 0.739 ms | 0.808 ms | 1.359 ms |
| one joint call | 0.954 ms | 1.004 ms | 1.999 ms |

The table covers the 10 L06 roots at 3,000 simulations, twice each. Each thread scores its own batch on its own
core.

**In flight: 8 per thread. Virtual loss: the visit alone.**

| in flight (2 threads) | visit | visit + worst return |
| --- | --- | --- |
| 4 | 0.868 ms | 0.888 ms |
| 8 | 0.668 ms | 0.668 ms |
| 12 | 0.591 ms | 0.603 ms |
| 16 | 0.578 ms | 0.576 ms |

- The figures are medians per simulation on the L06 roots at 3,000 simulations.
- 16 in flight was 15% faster than 8, by the geometric mean of the per-root ratios.
- The worst-return virtual loss was no faster than the visit alone.
- All eight settings chose the same first move on all 10 roots.

## Thinking time

Per searched root, from root evaluation to the last backup, on the 15 Dec 15 positions (Beta-Plus, K16):

| simulations | fastest | median | slowest | cap | slowest by stage: canal early / late, rail early / late |
| --- | --- | --- | --- | --- | --- |
| 3,000 (Easy) | 1.5 s | 2.0 s | 3.8 s | 12 s | 3.8 / 1.9 / 2.5 / 2.0 s |
| 5,000 (Mid) | 2.3 s | 2.9 s | 6.3 s | 20 s | 6.3 / 3.3 / 3.9 / 2.5 s |
| 7,000 (Hard) | 3.3 s | 4.1 s | 8.8 s | 28 s | 8.8 / 4.3 / 5.9 / 3.5 s |
| 9,000 (Max) | 4.0 s | 5.2 s | 11.4 s | 36 s | 11.4 / 5.6 / 7.5 / 4.8 s |

- K32 at 9,000 simulations measured the same: median 5.4 s, slowest 11.2 s.
- The second action of a turn comes from the tree's plan, with no new search, unless the position no longer matches
  the plan.
- The game's descriptions quote the fastest and slowest search, rounded out to whole seconds: 1–4, 2–7, 3–9 and
  4–12 s.

## Memory and tree size

- **Tree size.** The widest early-Canal root (413 choices) holds 3.06 million edges at 9,000 simulations, under the
  6,000,000 limit. At 3,000 simulations it holds 1.0 million.
- **Peak memory.** On that root, the worker peaks at 1.47 GB of private memory at 9,000 simulations.
- **The same per simulation as 1.4.64.** The installed 1.4.64 worker reached 6,904 simulations there at 12 s and
  peaked at 1.14 GB. At 4 s it reached 1,880 simulations and 0.41 GB.

## Q weight (decision: held at 123)

- **The rule.** c2 = min(0.1, 123 / (50 + f·S)), where f = (K−1)/(K·log2 K) is a finalist's share of S under
  sequential halving.

  | c2 | 3,000 | 5,000 | 7,000 | 9,000 |
  | --- | --- | --- | --- | --- |
  | K8 | 0.1 | 0.082 | 0.059 | 0.046 |
  | K16 | 0.1 | 0.1 | 0.073 | 0.057 |
  | K32 | 0.1 | 0.1 | 0.087 | 0.069 |

- **Measured weights.** At K16 the final Q weights had medians of 77, 123, 124 and 124 at 3,000, 5,000, 7,000 and
  9,000 simulations.
- **Same first moves as 1.4.64.** Every count chose the same first move as 1.4.64's 4 s and 8 s replies, on all 15
  positions.
  - Both versions draw the root Gumbels from the same seed, so the draw mostly decides the first move, as the Dec 15
    review found.
  - Whether the larger counts are stronger can only be settled by games.

## Build and qualification

`scripts/local-game/shared-tree/build-shared-tree.py`, in three steps:
- **`binaries`** builds both workers from a copy of `native/` and runs the tests.
  - Core: 12 library tests, 13 cooperative, 9 search, 21 session and 6 shared-tree.
  - Worker: 26 library tests per model.
- **`managed`** builds `BrassLegacyAI.dll` from 1.4.64's pinned runtime sources plus the eight changed game files.
  Those eight files in the 1.4.64 runtime equal this repository's HEAD.
- **`release`** assembles the packages. In each package it changes the worker, the source archive, `build.json`,
  `README.txt` and the six policy files. The models, warm-up and ONNX Runtime are unchanged.

`qualify-shared-tree.py qualify` ran 34 searches, and all passed:
- **Coverage.** Both models, with the K16, K8, K32 and K16 T1.5 policies, on one action root per era stage at 3,000
  simulations. K32 also searched the widest early-Canal root at 9,000 simulations.
- **Every search:**
  - completed its count, with no cap stop;
  - answered before its deadline;
  - came from the tree's plan (`search_supported`).
- **Every worker was ready** with its policy's settings and pinned to the performance cores.
- **The 9,000-simulation searches** took 10.8 s (Beta) and 10.4 s (Beta-Plus). They held 2.96M edges and peaked at
  1.45 GB.

## Installation and in-game checks

- **Installed on 2026-12-16** with `install-shared-tree.ps1`. The script keeps a recovery backup of the 1.4.64 files
  under `artifacts/patch-recovery/shared-tree-*`.
- **Worker audit.** `qualify-shared-tree.py audit` started the installed workers: 8 searches, all complete.

`test-installed-shared-tree.ps1` runs the in-game checks:
- **No UI driving.** It starts the game hidden with `-batchmode --brass-local-ai-test`. The game's test runner
  (`LocalAiUnityTests.dll`, built from `tests/` against the installed DLLs) plays one real NN turn through the
  production turn bridge.
- **Checks per turn:**
  - both actions committed;
  - the reply's count, K, method and cap;
  - the worker pinned to the performance cores, and the game's own threads off them;
  - end turn, save and load.
- **The user's data.** The script backs up the user's save folder and the game's registry key first and compares
  them afterwards.

| case | requests | search | turn clock / limit |
| --- | --- | --- | --- |
| Beta-Plus K16 Easy (early Rail turn) | 1 | 1.6 s | 1.9 / 13 s |
| Beta-Plus K16 Mid | 1 | 2.7 s | 3.0 / 21 s |
| Beta-Plus K16 Hard | 1 | 3.8 s | 4.1 / 29 s |
| Beta-Plus K16 Max (early Canal turn) | 1 | 5.8 s | 6.0 / 37 s |
| Beta-Plus K32 Hard | 1 | 3.8 s | 4.0 / 29 s |
| Beta K8 Easy | 1 | 1.6 s | 1.8 / 13 s |

- **Every case passed** its 771 checks, with no exceptions in the Unity log.
- **One request per turn.** Each second action came from the plan.
- **Placement.** The game ran on the 10 efficiency cores (mask 0x33FC); the worker ran on the first logical
  processor of each performance core (0x401).
- **Saves.** The user's save files were unchanged.

**The registry.**
- A batch-mode start rewrites the game's screen settings: a 1418×761 window in place of native fullscreen.
- The script now restores the key from its backup after the run.
- Started from the Claude app, the game writes to the app's private copy of the key. The real key, read from a
  normal terminal, kept the user's native 1920×1200 fullscreen and last-session date throughout.

**Rollback test.**
- **Rollback.** `install-shared-tree.ps1 -Action Rollback` restored 1.4.64: all 242 native files and 3 managed
  files match its manifest byte for byte, and both 1.4.64 workers started and searched.
- **Reinstall.** The release was reassembled, because the test script had changed after the first build. The
  native and managed files were identical. It was then qualified again (34/34), reinstalled and audited, and the
  in-game turn was played again. That turn also checked the label strings in the game's own DLL.

## Costs

- **Thinking time varies.** Easy now takes 1.5–3.8 s, against a fixed 4 s before. Max takes 4–11 s, against 12 s.
  On battery or with the laptop busy, a search may take longer, up to its cap (12–36 s). At the cap it stops at its
  last completed round.
- **Memory.** Max on the widest early-Canal roots peaks at about 1.5 GB in the worker, against 1.1 GB for 1.4.64 at
  12 s. The laptop has 15.5 GB.
- **CPU.** Both performance cores are busy while a search runs, as in 1.4.64.
- **Measurement.** About 25 minutes of laptop time in all: the settings, the 15 Dec 15 positions and two
  qualifications. No games were played.

## Not verified

- **Strength.** Whether 7,000–9,000 simulations at the held Q weight play better than 1.4.64 needs games, for example
  the lab arena with the same positions.
- **The setup screen was not driven.** In-game, only the label strings were checked.
  - `SetupPreferencesUnityTests.cs` and `MixedAiUnityTests.cs` were updated to the 1.4.65 contract: K32 offered,
    one shared tree. They compile against the new DLL but were not run.
  - The three K buttons use the panel's existing per-choice layout.
- **The lab is unaffected.** None of the changed core files is in `lab_cpu_overlay.TEACHER_CORE_FILES`. With one
  thread and one simulation in flight, the single-thread search is unchanged (the shared-tree equivalence test and
  the existing digest tests pass).

## Files

- **Scripts:** `scripts/local-game/shared-tree/`
  - `build-shared-tree.py`, `measure-shared-tree.py`, `qualify-shared-tree.py`;
  - `install-shared-tree.ps1` (Install / Rollback / Recover);
  - `test-installed-shared-tree.ps1` (`-Quick` for one turn).
- **Evidence:** `artifacts/shared-tree/`
  - `measure/`, `measurement.json`, `dec15-probe/`;
  - `native-build-1.4.65/`, `managed-1.4.65/`;
  - `release-1.4.65/` (installed), `release-1.4.65-first-install/` (the first build, before the rollback test);
  - `installed-tests/`.
