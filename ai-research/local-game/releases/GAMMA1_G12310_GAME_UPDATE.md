# Gamma-1 and the redesigned AI chooser — local release 1.4.66

Installed 2026-12-17 on top of 1.4.65 (shared search tree). Two changes:

- **Gamma-1**, the g12310 checkpoint, is a third NN model next to Beta-Plus (g1190) and Beta (g1290). It lives in
  `BrassNative/gamma1-g12310` and uses the same search as the others.
- **The AI chooser's NN page was redesigned.** Model cards come first (newest first), then difficulty, search K and
  opening temperature, each on its own labelled row.

## Gamma-1

| | |
| --- | --- |
| Bundle | `test_nn/joint7-v11-2-g6190-soft8-unmasked-406bab7d-g12310-62010412ba2b-85d727a604f9` |
| Checkpoint sha256 | `62010412ba2b24f9a6ac10cbd69a425445aef1af209bad69971dcdf36fae5ae1` |
| Training model_id | `00c4ab44…07c4407` (brass-four-seat-mlp-resnet/11.2.0, 6,052,488 parameters) |
| Local model_id | `3a8ca40d9ddb7e64556581a486f914fd4544f07c62954781a64e027d93bf0a5d` |
| ONNX export sha256 | `ac74a4e8a6e7e75ce33bf991e51d421d4c6daaa94e4cf9f2acca8eb53231d97a` |
| Backend / profile | `brass-gumbel-is-mcts/gamma1-g12310-v1` / `gamma1-g12310-neutral/1.0.0` |
| Worker feature | `local-gamma1` (`native/brass-ai-worker/src/local_model.rs`) |

The checkpoint was restored with `export-test-nn.py --restore --select g12310` and exported with the weights
unchanged. The export's parity errors against PyTorch were all below 5e-5.

**Reward label.**
- g12310 was trained with `brass-combined-return/3.0.0`, which pays the VP part in two pieces (canal credit plus the
  final delta). Its coefficients are the same as 2.0.0's: win 1, placement .1, vp .001, cap 180, insolvency
  .0025/.025.
- The value head learns the full-game value either way, and the local network reads only the coefficients.
- The Rust core admits only 2.0.0 and 1.0.0, and `reward.rs` is a lab teacher file. The export therefore labels the
  utility 2.0.0, which gives reward_id `49711b4a…` (Beta-Plus's).
- `export-receipt.json` records the relabel and the trained version.

**Admission.** The checkpoint carries a read-only validation receipt (0 steps, weights unchanged). It is admitted
mechanically, like Beta-Plus: no local utility calibration.

**Strength: not tested.** No games or arena were played. g12310 is the newest checkpoint, but it has not been
measured against Beta-Plus locally.

## Chooser

- **Sidebar.** Human, V4 and NN. The placeholder "Gamma · Coming later" page with 16 empty slots is gone from the
  live chooser (it stays in the test fixture), so "Gamma" now names only the NN model.
- **NN page rows.**
  - Model cards: up to three per row, newest first, with a "Newest" badge when more than one model is installed.
    Each card shows the checkpoint, the month and a short line on where it came from.
  - Difficulty: Easy, Mid, Hard and Max, each showing its simulations and measured time.
  - Search K: 8, 16 or 32.
  - Opening temperature: 1.0, 1.3 or 1.5.
  - A short note explains what the settings mean. It is hidden where it does not fit.
- **Default model.** A new NN seat starts on the newest installed model (Gamma-1). A seat that already chose a model
  keeps it.
- **Layout.** On tall windows the cards and difficulty buttons are roomier. On short windows they compact, and narrow
  cards show the checkpoint and month on two lines.
- **Keyboard.** The arrow keys move by row: model cards, then difficulty, K and opening temperature.
- **Selection line.** For example: "Selection: NN · Gamma-1 · Hard · 7,000 simulations · K = 16 · Opening 1.0".

## Checks

- **Worker.** Library tests passed 26/26 for each of `local-beta`, `local-beta2` and `local-gamma1`.
- **Qualification** (`artifacts/gamma1/release-1.4.66/qualification.json`). 77 searches passed, 0 failed:
  - Gamma-1's four policies (K8, K16, K32 and K16 T1.5) on one action root per stage at 3,000 simulations;
  - the widest early-Canal root at 9,000 simulations with K32: 3.09M edges, peak 1.48 GB;
  - 60 timing searches.
- **Thinking time** at K16 on the 15 positions that measured 1.4.65 (seconds):

  | Difficulty | Gamma-1 min–max (median) | Beta-Plus 1.4.65 | Chooser says |
  | --- | --- | --- | --- |
  | Easy · 3,000 | 1.61–3.64 (2.21) | 1.49–3.77 (1.96) | 1–4 s |
  | Mid · 5,000 | 2.36–6.05 (3.10) | 2.32–6.32 (2.91) | 2–7 s |
  | Hard · 7,000 | 3.19–8.52 (4.44) | 3.33–8.80 (4.05) | 3–9 s |
  | Max · 9,000 | 4.17–11.28 (5.78) | 4.03–11.35 (5.21) | 4–12 s |

  Gamma-1's medians are about 10% higher (the trees it grows are shaped differently). The quoted ranges still hold.
- **Chooser test** (`test-gamma1.ps1 -Ui`, batch mode). 1,280 checks passed, on the spare copy and then on the
  installed game:
  - catalog order and the default model;
  - package admission for every K and temperature, and rejection of a wrong reward or checkpoint;
  - navigation, Apply, Cancel and reopen;
  - save and load of a Gamma-1 / Beta-Plus / V4 game, and rejection of a swapped model;
  - layout at 1280×720, 1600×900, 1920×1080 and 1920×1200, at all three text sizes: everything inside the window,
    nothing overlapping, nothing clipped.

  The pictures are in `artifacts/gamma1/tests/20261217T065113Z-installed/chooser/`.
- **Installed turns** (one request each; the game stayed on the efficiency cores):

  | Turn | Search time |
  | --- | --- |
  | Gamma-1 K16 Easy | 1.73 s |
  | Gamma-1 K16 Max | 6.31 s |
  | Gamma-1 K32 Hard | 4.19 s |
  | Beta-Plus K16 Easy | 1.69 s |

- **Rollback.** Rollback restored 1.4.65 exactly: the old DLL came back and the Gamma-1 package was removed. 1.4.66
  was then reinstalled and audited (four Gamma-1 searches).
- **Saves.** The user's save files were unchanged by every run, and the game's registry key was restored.

## Install, rollback, rebuild

With the game closed:

```powershell
& ./scripts/local-game/gamma1/install-gamma1.ps1 -Action Rollback
```

`-Action Recover` finishes an interrupted installation. Games that have a Gamma-1 seat need 1.4.66 to resume
(not tested on 1.4.65). Rollback keeps the saves.

To rebuild:

```powershell
artifacts/p6e/Scripts/python.exe scripts/local-game/gamma1/build-gamma1.py export
```

Then run `binaries`, `managed`, `release`, then `qualify-gamma1.py qualify`, then `install-gamma1.ps1`, then
`qualify-gamma1.py audit`. `test-gamma1.ps1 [-Ui] [-Turns] [-Quick] [-Game <copy>]` runs the in-game checks. The
release manifest pins `build-gamma1.py`, `qualify-gamma1.py`, the worker sources and the five changed C# files.
Editing one of them after `release` makes Install refuse.

The lab is unaffected: no training code, lab teacher file, training tool or execution identity was changed.
