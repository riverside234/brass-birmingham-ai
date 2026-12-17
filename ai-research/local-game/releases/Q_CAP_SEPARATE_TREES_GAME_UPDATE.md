# Q-weight cap and separate-trees choice — local release 1.4.69

Built 2026-12-17 on top of 1.4.68 (random search noise, c_scale 0.1). The user asked for two per-seat choices so they
can test them in games:

1. **A Q-weight cap**, first "64, 96 and 123", then 50 as well, with no uncapped choice.
2. **The search**: the older 1.4.64 search ("Separate trees") or the current shared tree, keeping 1.4.68's random seeds.

Both are set for each NN seat in the AI chooser. They are saved with the seat, remembered in the setup preferences and
sent with every search request. V4 seats are unchanged.

## Q-weight cap

At the final root pick the search weighs its value estimates by c2·(c1 + max N), where c1 = 50 and max N is the most
visits any root move has.
- **1.4.65–1.4.67** held that weight near 123: c2 = min(0.1, 123 / (50 + f·S)). Here f = (K−1)/(K·log2 K) is a
  finalist's share of S simulations under sequential halving.
- **1.4.68** set c2 to 0.1 at every count, so the weight grew with the simulations.
- **1.4.69** uses that 1.4.65 rule at the seat's cap: 50, 64, 96 or **123 (the default)**. c_scale 0.1 stays the ceiling.
  Cap 123 gives exactly the 1.4.65–1.4.67 values.

c2 by cap and simulation count (K16; K8 and K32 follow the same rule with their own f):

| Cap | 3,000 | 5,000 | 7,000 | 9,000 | 11,000 |
| --- | --- | --- | --- | --- | --- |
| 50 | 0.066 | 0.041 | 0.030 | 0.023 | 0.019 |
| 64 | 0.085 | 0.052 | 0.038 | 0.030 | 0.024 |
| 96 | 0.1 | 0.079 | 0.057 | 0.044 | 0.037 |
| 123 (default) | 0.1 | 0.1 | 0.073 | 0.057 | 0.047 |
| 1.4.68 (no cap) | 0.1 | 0.1 | 0.1 | 0.1 | 0.1 |

A lower cap keeps the pick closer to the network's policy and its random Gumbel draw.

How the cap is set:
- **Policy data, not code.** Each policy lists `c2_by_q_weight_cap` (the cap → count → c2 maps), and the worker reads
  them. `CAPS` and `C_SCALE` in `build-q-cap-trees.py` set them.
- **The game names the cap** in every request (`q_weight_cap`). The worker refuses a cap its policy lacks, and a turn
  cannot change its cap partway through.
- **The uncapped 1.4.68 map is kept.** `c2_by_simulations` (0.1 everywhere) is still in the policies for a request
  without a cap, but the 1.4.69 game always sends one.
- **Older saves and preferences** have no cap and read as 123.

## Separate trees

`separate_trees_v1` is the 1.4.64 search (`native/brass-ai-worker/src/pair.rs`, still in the worker):
- Each performance core searches its own tree, with its own network copy and decision cache.
- The two trees share the root's Gumbel draws. Their root visit counts are pooled to choose the first move.
- The turn's plan, including the second action, comes from the tree that backed the chosen first move most.
- The leaf batches are 1.4.64's: waves of up to four leaves under distinct root moves.

What is new compared with 1.4.64:
- **Fixed simulations.** Each tree searches **half the difficulty's simulations**, for example 3,500 each at Hard. So a
  difficulty is the same number of simulations, and the same work, in either search. The split is policy data
  (`separate_trees.simulations_per_tree`).
- **Random seeds kept.** The turn's random seed drives both trees' Gumbel draws and hidden-card samples. The second tree
  XORs both with its own constants, as in 1.4.64, so it samples other worlds.
- **The same c2** as the shared tree at each cap and count. Pooled at the root, the two trees' visits add up to S, so
  the final pick's max N is the shared tree's.
- **The same cap and time limit:** 4 ms per simulation plus the 1 s delivery grace.

Worker changes (`native/brass-ai-worker/src/local.rs`):
- **One worker holds both searches.** It runs the shared-tree owner and the two-tree pair, and only one searches at a time.
- **No restarts.** A table that mixes searches or caps needs no worker restart, because both are request fields.
- **Both are checked at startup.** The warm-up searches both separate trees with the network before the worker reports
  ready.
- **Separate-trees replies** report the shared tree's fields where they apply (`completed` adds the two trees). Each
  tree's own counts are under `replay.owners`, the pooled selection under `selection`, and the timing under `timing`.

## The chooser

The NN page's settings rows:
- **Search** (tree · first moves): **Shared** (default) or **Separate**, then K = 8, 16 or 32.
- **Q weight** (cap at the root): **50, 64, 96, 123** (default 123).
- **Opening** temperature, unchanged.

Other places the settings show:
- **Hints.** Hovering or focusing a button explains it in the footer.
- **Selection line.** It now reads, for example, "Selection: NN · Gamma-2 · Hard · 7,000 simulations · Shared tree ·
  K = 16 · Q cap 123 · Opening 1.0".
- **Setup rows.** Each NN seat's row shows its search and cap after the model, for example "Gamma-2 · Separate · Q 64".
- **Help text.** Help beside a row shows only where it fits in full, so on small windows the hints carry it.

## Thinking time

Separate trees, Gamma-2 (the slowest model) on the 15 positions that measured 1.4.65–1.4.68 (K16, cap 123; min–max,
median in parentheses), against 1.4.68's shared tree:

| Difficulty | Separate trees 1.4.69 | Shared tree 1.4.68 | Chooser says |
| --- | --- | --- | --- |
| Easy · 3,000 | 2.05–4.31 (2.81) | 1.83–4.50 (2.59) | 1–5 s |
| Mid · 5,000 | 2.97–6.87 (3.87) | 2.55–6.96 (3.32) | 2–7 s |
| Hard · 7,000 | 4.11–9.66 (5.00) | 3.41–10.22 (4.43) | 3–11 s |
| Max · 9,000 | 5.20–12.63 (6.50) | 4.63–13.17 (6.06) | 4–14 s |
| Ultra · 11,000 | 6.28–15.82 (8.04) | 5.53–16.62 (7.47) | 5–17 s |

- **About the same speed.** Separate trees' medians are 5–15% above the shared tree's, and their slowest searches are a
  little faster. Every separate-trees search fits the chooser's existing ranges, so the quotes did not change.
  `build-q-cap-trees.py release` checks this.
- **Peak memory:** about 1.9 GB at 11,000 simulations (two trees), against 1.77 GB for the shared tree.
- **Caps barely change time.** Only cap 123 was timed; caps change c2, not the work per simulation.

## Files

- **Worker:** `native/brass-ai-worker/src/local.rs`.
  - `Method::SeparateTreesV1`, the `SeparateTrees` settings, `c2_by_q_weight_cap` and the request fields.
  - The pair beside the owner, and the separate-trees reply.
  - New test: `q_weight_caps_and_separate_trees`.
- **Game (BrassLegacyAI.dll):**
  - `NativePackage.cs`: choices and policy admission.
  - `NativeProcess.cs`: readiness checks and the request and reply fields.
  - `NativeGameState.cs` and `MixedGameState.cs`: per-seat save fields `nn_q_weight_cap` and `nn_search_trees`.
  - `LocalSetupPreferences.cs`, `PlayerSelectionDraft.cs` and `LocalMenu.cs`: preferences, drafts and menu selection.
  - `AiSelectionPanel.cs`: the two rows. `AiSetupRow.cs`: the row label.
  - `LocalTurnBridge.cs`: the seat's settings in each request. `DifficultyCatalog.cs`: comment only.
- **Tests:** `tests/BrassLocalAI/Gamma2UiUnityTests.cs` (the chooser) and `tests/RustBackendLocal/SearchV2UnityTests.cs`
  (in-game turns with a chosen search and cap).
- **Scripts:** `scripts/local-game/q-cap-trees/`:
  - `build-q-cap-trees.py`;
  - `qualify-q-cap-trees.py`;
  - `install-q-cap-trees.ps1`;
  - `test-q-cap-trees.ps1`.
- **Evidence:** `artifacts/q-cap-trees/`:
  - `native-build-1.4.69`, `measurement.json` and `managed-1.4.69`;
  - `release-1.4.69/` (manifest and qualification);
  - `tests/`.

## Checks

- **Worker tests:** 28/28 for each of the four models. The new test is `q_weight_caps_and_separate_trees`.
- **Qualification:** 22 searches, 0 failures, on 26 worker starts. They cover every cap on the shared tree, separate
  trees at each K and temperature, 11,000 simulations on every model, and two random separate-trees turns that drew
  different seeds and Gumbels. Peak memory was 1.85 GB.
- **Protocol:** a cap the policy lacks is refused, a search changed partway through a turn is refused, and the worker
  keeps answering after both.
- **Worker start-up:** 0.4 → 0.8 s, and idle memory 162 → 307 MB (three runs each against 1.4.68). The cost is the
  separate trees' two extra network copies and their warm-up, paid even when no seat uses them.
- **Rollback:** back to 1.4.68 was byte-exact (all 280 native files and the DLL), then 1.4.69 was reinstalled. The
  audit of the installed game passed (8 searches).
- **In the game** (`test-q-cap-trees.ps1`, batch mode, saves and registry restored):
  - The chooser passed 1,635 checks with 18 pictures, at every window size and text size.
  - Five real NN turns through the turn bridge, each seat with its own search and cap:

| Seat | Search | Turn clock |
| --- | --- | --- |
| Gamma-2 K16 Easy, shared, cap 123 | 1.63 s | 1.9 s |
| Gamma-2 K16 Ultra, separate, cap 123 | 8.08 s | 8.2 s |
| Gamma-2 K32 Hard, shared, cap 50 | 3.89 s | 4.2 s |
| Gamma-1 K16 Easy, separate, cap 64 | 1.97 s | 2.2 s |
| Gamma-2 K16 Mid, separate, cap 96 | 3.96 s | 4.1 s |

  Each reply used the seat's search and cap, the cap's c2, all its simulations (separate trees: half in each) and a
  random seed.
- **Fixed on the way:** with the tree and cap added, the chooser's selection line no longer fit a 1280×720 window at
  the largest text. It now shrinks to fit there.

## Install, roll back, rebuild

Close the game first.

```powershell
& ./scripts/local-game/q-cap-trees/install-q-cap-trees.ps1
& ./scripts/local-game/q-cap-trees/install-q-cap-trees.ps1 -Action Rollback   # back to 1.4.68
```

After a rollback:
- **Saves still load.** 1.4.68 reads a 1.4.69 save, but ignores the seat fields: every NN seat plays the shared tree
  with c2 0.1.
- **Recovery.** `-Action Recover` finishes or undoes an interrupted install.

Rebuild: `build-q-cap-trees.py binaries | measure | managed | release`, then `qualify-q-cap-trees.py qualify`. After
installing: `qualify-q-cap-trees.py audit` and `test-q-cap-trees.ps1`.

Strength is untested: which cap and which search play better needs games.
