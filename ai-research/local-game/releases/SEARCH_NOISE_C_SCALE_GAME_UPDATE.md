# Random search noise and c_scale 0.1 — local release 1.4.68

Installed 2026-12-17 on top of 1.4.67 (Gamma-2, Ultra). The user asked for two changes that bring the local search in
line with training:

- **Random seeds.** Every NN turn now draws fresh search noise, as training does. Before, the noise was fixed, so the
  same position always got the same noise.
- **c_scale (c2) 0.1** at every simulation count and K. The value lives in the policy files, not in the worker code,
  so it can be changed back without a rebuild.

Both apply to every NN model (Beta, Beta-Plus, Gamma-1, Gamma-2). V4 seats have neither setting and are unchanged.

## Random seeds

Up to 1.4.67 a turn's noise came from two fixed seeds:
- the **Gumbel draws** at the root came from the policy's `config.seed` (7, plus the session's request count);
- the **hidden-card samples** came from the game's `sample_seed` (17, `NativeInput.cs`).

So one position always got the same draws, and usually the same move.

Training draws a random `sampling_seed` for each game and uses that seed plus the decision row for both (`lab-native/src/teacher.rs`).

1.4.68 does the same in the worker (`native/brass-ai-worker/src/local.rs`, `Seeds`):
- A policy field `"seeds": "random"` turns it on.
- At a turn's first request the worker draws a fresh 64-bit seed. It comes from std's `RandomState`, which the operating system seeds, with the clock mixed in. No new crate was added, so `native/Cargo.lock` is unchanged.
- The **Gumbel draws** use that seed, plus the session's request count as before.
- Each request's **hidden-card samples** use the seed plus the request's place in the turn. The game still sends 17, and the worker replaces it after checking the request's fingerprint.
- The worker reports `"seeds"` at startup, and in each reply as `{"mode", "search_seed", "sample_seed"}`, so a turn can be replayed.

`"seeds": "fixed"` restores the 1.4.67 behaviour exactly. The game does not read the field.

## c_scale

Up to 1.4.67, `c2_by_simulations` followed the 1.4.65 hold rule, c2 = min(0.1, 123 / (50 + f·S)). That held the Q
weight near the 1.4.64 8 s weight as simulations grew. 1.4.68 lists 0.1 everywhere:

| Simulations | K8 (was) | K16 (was) | K32 (was) |
| --- | --- | --- | --- |
| 3,000 | 0.1 (0.1) | 0.1 (0.1) | 0.1 (0.1) |
| 5,000 | 0.1 (0.082) | 0.1 (0.1) | 0.1 (0.1) |
| 7,000 | 0.1 (0.059) | 0.1 (0.073) | 0.1 (0.087) |
| 9,000 | 0.1 (0.046) | 0.1 (0.057) | 0.1 (0.069) |
| 11,000 | 0.1 (0.038) | 0.1 (0.047) | 0.1 (0.056) |

So the Q weight now grows with the simulations. At K16 Ultra it is about 2.1× the 1.4.67 weight, at Max 1.75× and at
Hard 1.37×. At K8 Ultra it is about 2.6×. On 2026-12-15 the user reported bad moves only at the 10 s budget, where
c2 0.1 gave a larger weight. That report is why 1.4.65 held the weight.

The value is `C_SCALE` in `build-search-noise.py`; the 1.4.67 map is kept in the build manifest as
`baseC2BySimulations`. The worker still reads the map from the policy and still accepts any c2 in (0, 0.1], so the
1.4.67 map loads unchanged.

## Thinking time

Gamma-2 (the slowest model) on the 15 positions that measured 1.4.65–1.4.67 (K16; min–max, median in parentheses):

| Difficulty | 1.4.67 | 1.4.68 | Chooser now says (was) |
| --- | --- | --- | --- |
| Easy · 3,000 | 2.04–4.15 (2.36) | 1.83–4.50 (2.59) | 1–5 s (1–5) |
| Mid · 5,000 | 2.52–6.74 (3.39) | 2.55–6.96 (3.32) | 2–7 s (2–7) |
| Hard · 7,000 | 3.57–9.29 (4.73) | 3.41–10.22 (4.43) | 3–11 s (3–10) |
| Max · 9,000 | 4.59–12.45 (6.20) | 4.63–13.17 (6.06) | 4–14 s (4–13) |
| Ultra · 11,000 | 5.73–15.36 (7.54) | 5.53–16.62 (7.47) | 5–17 s (5–16) |

The medians barely moved. The slowest search at each count is on a wide early-Canal root, and it went past three of the quoted ranges. `BrassLegacyAI.dll` therefore quotes 3–11, 4–14 and 5–17 s. These are single runs on a laptop whose timings drift, so part of the change may be noise rather than the c2. `build-search-noise.py release` checks the measurement against the compiled ranges. Peak: 3.78M edges, 1.77 GB.

## Files

- **Changed in each package:** `brass-ai-local.exe`, `native-source.zip`, `build.json` and the six policies (36 files in all).
  - Native source fingerprint: `2975ef78456ad12ae5ad32677d36b55d66c444fe70164c467bcd67fe2a04c87f`.
  - The only policy changes are the c2 map and `"seeds": "random"`.
- **Changed managed file:** `BrassLegacyAI.dll` (`DifficultyCatalog.NativeSeconds`).
- **Unchanged:** models, warm-ups, READMEs and the other managed DLLs.
- **Saves:** the format is unchanged, so 1.4.67 and 1.4.68 read each other's saves.

## Checks

| Check | Result |
| --- | --- |
| Worker tests | 27/27 for each of `local-beta`, `local-beta2`, `local-gamma1` and `local-gamma2`, including the new seed test |
| Qualification | 36 searches, 0 failures, 27 workers. Every policy loads with random seeds and c2 0.1. The widest root at Ultra with K32 took 13.8 s, 3.65M edges and 1.75 GB |
| Random noise | Two turns on one early-Canal root (388 moves) got different seeds, different root Gumbels and different first moves |
| The `"fixed"` switch, with the 1.4.67 map | The same Gumbels twice. Gumbels, edge count (978,663) and move all matched the installed 1.4.67 worker |
| Install, rollback | Rollback restored 1.4.67 exactly (0 of 280 native files differ; the 1.4.67 DLL). 1.4.68 was then reinstalled; backup `artifacts/patch-recovery/search-noise-083fecd5dcd64e809f8c4c760a7e7da4` |
| Audit (installed) | 8 searches passed, each with its own random seed |
| In the game (`test-search-noise.ps1`) | Chooser: 1,349 checks with the new ranges. Real NN turns: Gamma-2 Easy 1.66 s, Ultra 7.07 s (cap 45 s), K32 Hard 3.92 s; Gamma-1 Easy 1.67 s. Every worker reported random seeds and c2 0.1, and every reply a random seed |
| User state | Saves unchanged. The test restored its copy of the registry key, and the real key still holds the user's 1920×1200 fullscreen settings |

Strength is not tested; no local games were played.

## Install, rollback, rebuild

- **Rollback** to 1.4.67, with the game closed:
  `& ./scripts/local-game/search-noise/install-search-noise.ps1 -Action Rollback`
- **Seeds only:** set `"seeds": "fixed"` in a package's policies and update its `build.json` hashes. Better, set
  `SEEDS = 'fixed'` in `build-search-noise.py` and rebuild.
- **c_scale only:** change `C_SCALE`, or restore `BASE_C2`, in `build-search-noise.py` and rebuild.
- **Rebuild:** `build-search-noise.py binaries | measure | managed | release | candidate`, then
  `qualify-search-noise.py qualify`, `install-search-noise.ps1`, `qualify-search-noise.py audit` and
  `test-search-noise.ps1`.
