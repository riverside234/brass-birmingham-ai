# Gamma-2 (default) and Ultra — local release 1.4.67

Installed 2026-12-17 on top of 1.4.66 (Gamma-1). Two changes:

- **Gamma-2**, the g11870 checkpoint, is a fourth NN model and the **default**. The chooser lists it first with a
  "Default" badge. A seat that has no installed model remembered starts on it; a seat that already chose a model
  keeps it.
- **Ultra** is a fifth NN difficulty: 11,000 simulations per turn. It is offered for every NN model. V4 seats keep
  their four allowances.

## Gamma-2

| | |
| --- | --- |
| Bundle | `test_nn/joint7-v11-2-g6190-soft8-unmasked-406bab7d-g11870-024f02eb7187-85d727a604f9` |
| Checkpoint sha256 | `024f02eb71874214e88ab84aeae0bde4cd1990ea8d7d0b0669c533970484d641` |
| Training model_id | `c30e3cc8…2730f2`: the same run as Gamma-1 (g12310), 440 generations earlier |
| Local model_id | `144ef8777852ea741f948c31969a323189b5fb95712ecd1db3b7a67f78e03b3c` |
| ONNX export sha256 | `800b003971eeba0d1d5ea252c371e8cc9f00ead727749a5eb79bb43d3eb914f4` |
| Backend / profile | `brass-gumbel-is-mcts/gamma2-g11870-v1` / `gamma2-g11870-neutral/1.0.0` |
| Worker feature | `local-gamma2` |

The export and admission follow Gamma-1 exactly (`build-gamma2.py export` re-runs Gamma-1's export stage on this
bundle):
- The weights are unchanged; every parity error is at most 5e-5.
- g11870 was trained with reward 3.0.0 and is labelled 2.0.0 for the search, with the same coefficients and
  reward_id `49711b4a…`. See [GAMMA1_G12310_GAME_UPDATE.md](GAMMA1_G12310_GAME_UPDATE.md) for why.
- It is admitted mechanically, with no local calibration.

**Strength: not tested locally.** The user chose g11870 as the default. It appears in the recent lab arena lineups,
but no local games were played.

## Ultra

- **Worker.** `native/brass-ai-worker/src/local.rs` `SIMULATIONS` is now 3000/5000/7000/9000/11000. Every package
  gets the rebuilt worker.
- **Policies.** Each policy lists the five counts. Ultra's c2 follows the 1.4.65 hold rule (weight 123): .038 at
  K8, .047 at K16, .056 at K32. The four existing values are unchanged.
- **Cap.** 4 ms per simulation, as before: 44 s plus the 1 s delivery grace.
- **Tree size.** Ultra on the widest early-Canal root holds 3.6–3.8M edges (limit 6M) and peaks at about 1.75 GB of
  worker memory.
- **NN only.** `DifficultyCatalog.NativeKeys` adds `ultra`, and `Allowed(key, neural)` keeps it off V4 seats. A V4
  seat at Ultra cannot start, and the V4 profile clock refuses it. On the V4 page an Ultra draft falls back to Max.
- **Saves.** Saves keep `local-ai-execution/1.2.0`. 1.4.66 and older still read every 1.4.67 save except one with an
  Ultra seat, which they refuse while keeping the file.

## Thinking-time ranges

Gamma-2 thinks longer than the other models on the same 15 positions (K16, seconds):

| Difficulty | Beta-Plus 1.4.65 | Gamma-1 1.4.66 | Gamma-2 | Chooser now says (was) |
| --- | --- | --- | --- | --- |
| Easy · 3,000 | 1.49–3.77 (1.96) | 1.61–3.64 (2.21) | 2.04–4.15 (2.36) | 1–5 s (1–4) |
| Mid · 5,000 | 2.32–6.32 (2.91) | 2.36–6.05 (3.10) | 2.52–6.74 (3.39) | 2–7 s (2–7) |
| Hard · 7,000 | 3.33–8.80 (4.05) | 3.19–8.52 (4.44) | 3.57–9.29 (4.73) | 3–10 s (3–9) |
| Max · 9,000 | 4.03–11.35 (5.21) | 4.17–11.28 (5.78) | 4.59–12.45 (6.20) | 4–13 s (4–12) |
| Ultra · 11,000 | — | — | 5.73–15.36 (7.54) | 5–16 s (new) |

Each cell is min–max (median). The quoted ranges now cover every installed model. `build-gamma2.py release` checks
the measured Gamma-2 ranges against the compiled text (`artifacts/gamma2/measurement.json`).

## Chooser

- **Model cards.** Four cards in one row: Gamma-2 (Default), Gamma-1, Beta-Plus, Beta. The caption reads "default
  first".
- **Card text by width.** Wide cards show the checkpoint and month, then a sentence. Narrower cards show the
  checkpoint over the month. The narrowest drop the word "Checkpoint". The footer always shows the full description.
- **Gamma-1's card** no longer says "newest". It now reads "The latest checkpoint of the current run."
- **Difficulty row.** Five buttons. The detail line adapts to the button width: "11,000 simulations / about 5–16 s",
  "11,000 sims · 5–16 s" or "11k · 5–16 s".

Pictures: `artifacts/gamma2/tests/20261217T084548Z-candidate/chooser/`.

## Checks

- **Worker tests.** 26/26 for each of `local-beta`, `local-beta2`, `local-gamma1` and `local-gamma2`.
- **Qualification** (`artifacts/gamma2/release-1.4.67/qualification.json`). 31 searches, 0 failures; all 24 workers
  ready with five counts:
  - Gamma-2's six policies on four roots at 3,000 simulations;
  - Ultra K32 on the widest root: 14.5 s, 3.65M edges;
  - every other package at Ultra on a late-Rail root: 6.1–7.0 s.
- **Chooser test** (`test-gamma2.ps1 -Ui`). 1,349 checks passed, on the spare copy and then on the installed game:
  - the default model and its badge, and every package admitting the five counts;
  - Gamma-2's admission and rejections;
  - Ultra for NN only, including the fallback on the V4 page and a V4 seat at Ultra blocked from starting;
  - layout at four sizes × three text sizes;
  - a Gamma-2 (Ultra) / Gamma-1 / V4 game through save and load.
- **Installed turns** (one request each; the game stayed on the efficiency cores):

  | Turn | Search time | Cap |
  | --- | --- | --- |
  | Gamma-2 K16 Easy | 1.70 s | |
  | Gamma-2 K16 Ultra (Canal) | 7.45 s | 45 s |
  | Gamma-2 K32 Hard | 4.03 s | |
  | Gamma-1 K16 Easy | 1.74 s | |

- **Audit.** 8 searches after installation.
- **Rollback.** Rollback restored 1.4.66 byte for byte (every native file and the DLL), then 1.4.67 was reinstalled.
- **Saves and settings.** The user's save files were unchanged, and the registry key was restored (checked in the real
  key).
- **Test update.** `tests/RustBackendLocal/SearchV2UnityTests.cs` pinned the old "3–9 s" Hard text; it now expects
  "3–10 s".

## Install, rollback, rebuild

With the game closed:

```powershell
& ./scripts/local-game/gamma2/install-gamma2.ps1 -Action Rollback
```

Rollback restores the replaced files (the DLL, and in the three older packages the worker, source archive,
build.json and six policies) and removes `BrassNative/gamma2-g11870`. `-Action Recover` finishes an interrupted
installation.

To rebuild, run `build-gamma2.py export`, then `binaries`, `measure` (about 6 min), `managed`, `release` and
`candidate`. Then run `qualify-gamma2.py qualify`, `install-gamma2.ps1`, `qualify-gamma2.py audit` and
`test-gamma2.ps1 [-Ui] [-Turns] [-Quick] [-Game <copy>]`.

The lab is unaffected: only `local.rs`, `local_model.rs` and `Cargo.toml` changed on the native side, and none of
them is a lab teacher file.
