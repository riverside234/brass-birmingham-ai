# Gamma-3, Q-weight cap 50 by default, shared tree only — local release 1.4.70

Installed 2026-12-18 on top of 1.4.69 (Q-weight caps and the separate-trees choice). The user asked for three changes:

1. **Remove the separate-trees search** (the 1.4.64 search) from the chooser.
2. **Make cap 50 the default** for the Q weight (it was 123).
3. **Add g12630 as Gamma-3** (pulled as `cf1eb74 add g12630`).

Random seeds and c_scale 0.1 (1.4.68) are unchanged.

## Gamma-3

Gamma-3 is the exact g12630 checkpoint of `joint7-v11-2-g6190-soft8-unmasked`, the run Gamma-1 (g12310) and Gamma-2
(g11870) came from. It has the same architecture (`model-config.json` is identical to Gamma-2's). It is exported and
admitted like them:
- trained with reward 3.0.0 and labelled 2.0.0 for the search (the same coefficients and full-game value);
- admitted mechanically (no calibration receipt);
- the ONNX parity check passed, with no training steps and the checkpoint unchanged.

| | |
| --- | --- |
| Package | `BrassNative/gamma3-g12630` (worker feature `local-gamma3`) |
| Model ID (2.0.0 label) | `686821119b5b3dc16b366c68a3f2f17ee74e3801737597a0930d821543eba6db` |
| Training model ID | `6b2b34bc929ecd59ff6039df7ec65a53a18ed177b9d816ab5635723d194ab612` |
| Export | `fb3bf48bf351cbbb943c972a8f0eaceffd6c7d200fd42ac59af2eda99e239ccf` |
| Checkpoint | `ae8dba97e4f34c744b5b59111a9ec9a2f43f53bf15fba3da054bfa24828b0569` |

Gamma-2 stays the default model, as the user chose on 2026-12-17; this request did not change it.
- **Chooser order:** Gamma-2 (Default badge), Gamma-3, Gamma-1, Beta-Plus, Beta.
- **Descriptions:** Gamma-3 is "The latest checkpoint of the current run"; Gamma-1 is now "From the current run".
- **Two rows of cards:** five cards take two rows of three, and the arrow keys now follow those rows.

## Separate trees removed

- **Chooser:** the Search row is K alone again ("root moves", as in 1.4.68). The selection line and setup rows no longer
  name a tree. For example: "Selection: NN · Gamma-2 · Hard · 7,000 simulations · K = 16 · Q cap 50 · Opening 1.0" and
  "Gamma-2 · Q 64".
- **Policies:** they drop `separate_trees`. The worker (`native/brass-ai-worker/src/local.rs`) now treats those
  settings as optional. Without them it offers the shared tree only and builds no second search: no extra network copies
  and no extra warm-up, which 1.4.69 paid in every worker. A separate-trees request is refused ("separate trees are not
  offered").
- **The code stays:** `pair.rs` is still in the worker, so a policy that lists the settings would offer it again.
- **Old saves:** a 1.4.69 save that names separate trees for a seat still loads and plays the shared tree. 1.4.70 no
  longer writes the field.

## Q-weight cap 50 by default

- **New seats** start at cap 50 (`NativePackage.DefaultQWeightCap`). The four choices and their c2 maps are unchanged:

  | Cap | 3,000 | 5,000 | 7,000 | 9,000 | 11,000 |
  | --- | --- | --- | --- | --- | --- |
  | 50, K16 c2 | 0.066 | 0.041 | 0.030 | 0.023 | 0.019 |
- **Saves:** a save without a cap still means 123 (`AbsentQWeightCap`). 1.4.69 wrote no cap for 123 on a whole-NN table
  and read older saves as 123. So games in progress keep what they were playing.
- **Setup preferences** move to version 4:
  - 1.4.69's version 3 held 123 (the default then) or no cap; both now read as 50;
  - its 64 and 96 stay, and its saved search is read and dropped;
  - a cap of 123 chosen in 1.4.70 stays 123.

## Thinking time

Not measured again, at the user's direction ("Just use old Gamma-2 data, no new Qualification"):
- **Same architecture:** Gamma-3 has Gamma-2's architecture.
- **Quotes unchanged:** the chooser keeps the ranges 1.4.68 measured on Gamma-2 (`artifacts/search-noise/measurement.json`):
  Easy 1–5 s, Mid 2–7 s, Hard 3–11 s, Max 4–14 s, Ultra 5–17 s.
- **A cap changes c2, not the work per simulation.**

**The laptop was on battery** during the qualification (54%, discharging). Everything was slower than the AC
measurements, Beta and worker start-up included:
- Gamma-3 at 3,000 simulations on the widest early-Canal root took 5.6 s, where Gamma-2 took 3.8 s in 1.4.69.
- Gamma-3 at K32 Ultra on the widest root took 22.2 s, above the quoted 5–17 s but well under the 44 s cap.
- Worker start-up took 0.9 s (median).

Whether any of that is Gamma-3 itself was not checked: the side-by-side run was stopped at the user's request. The
in-game Ultra K32 turn took 11.5 s.

## Files

- **Worker:**
  - `native/brass-ai-worker/src/local.rs`: optional `separate_trees`, `Package::methods`, and no pair unless offered.
  - `native/brass-ai-worker/src/local_model.rs` and `Cargo.toml`: the `local-gamma3` feature.
- **Game (BrassLegacyAI.dll):**
  - `NativeModel.cs`: Gamma-3.
  - `NativePackage.cs`: default 50, `AbsentQWeightCap`, `ValidSavedTrees`, and Gamma-3's admission.
  - `NativeProcess.cs`: shared tree only.
  - `NativeGameState.cs` and `MixedGameState.cs`: saves.
  - `LocalSetupPreferences.cs`: version 4.
  - `PlayerSelectionDraft.cs`, `LocalMenu.cs` and `LocalTurnBridge.cs`: no tree.
  - `AiSelectionPanel.cs`: the K-only search row, cap help, and keyboard rows for the cards.
  - `DifficultyCatalog.cs`: back to 1.4.68's comment.
- **Tests:**
  - `tests/BrassLocalAI/Gamma3UiUnityTests.cs` replaces `Gamma2UiUnityTests.cs` (the driver runs it under
    `BRASS_GAMMA3_UI_TEST`).
  - `tests/RustBackendLocal/SearchV2UnityTests.cs`: no tree.
- **Scripts:** `scripts/local-game/gamma3/`, with `build-gamma3.py` (export, binaries, managed, release, candidate),
  `qualify-gamma3.py`, `install-gamma3.ps1` and `test-gamma3.ps1`.

## Checks

At the user's direction, only one model of each kind searches, because the Gamma models share one structure, as do
Beta and Beta-Plus. Gamma-3 stands for the Gammas and Beta for Beta and Beta-Plus; the others only start.

- **Worker tests:** 28/28 for each of the five features, with no worker warnings. The new case is a policy without
  separate trees (shared tree only, separate refused).
- **Qualification** (`release-1.4.70/qualification.json`): 8 searches, 0 failures.
  - All 32 workers started with the shared tree only, the four caps, random seeds and no second search.
  - Gamma-3 searched each cap, plus K32 at 11,000 (peak 1.75 GB).
  - Two turns drew different seeds and Gumbels.
  - Beta searched at cap 50.
  - Protocol: an unknown cap and separate trees were refused, a turn could not change its cap, and the worker kept
    answering.
- **Rollback:** back to 1.4.69 was exact (all 280 native files and the DLL; the Gamma-3 folder removed), then 1.4.70 was
  reinstalled. The installed-release audit was skipped (no new qualification).
- **In the game** (`test-gamma3.ps1`, batch mode, saves and registry restored):
  - **The chooser** passed 1,521 checks with 14 pictures, at 1600×900, 1920×1080 and 1920×1200 with three text sizes.
    It covered the five cards in two rows, the keyboard rows, cap 50 chosen, no tree buttons, the preferences migration,
    and a game seating Gamma-2 (Ultra, cap 64), Gamma-3 and V4 through save and load, including a 1.4.69 seat that
    names separate trees.
  - **1280×720 is no longer checked** (user's choice). With five cards there, the larger text sizes push the settings
    rows below the footer.
  - **Three real NN turns**, each with its seat's cap and c2, all its simulations and random seeds:

| Seat | Search | Turn clock |
| --- | --- | --- |
| Gamma-3 K16 Easy, cap 50 | 3.65 s | 4.1 s |
| Gamma-3 K32 Ultra, cap 64 | 11.45 s | 11.8 s |
| Beta K16 Mid, cap 123 | 6.39 s | 6.9 s |

## Install, roll back, rebuild

Close the game first.

```powershell
& ./scripts/local-game/gamma3/install-gamma3.ps1
& ./scripts/local-game/gamma3/install-gamma3.ps1 -Action Rollback   # back to 1.4.69
```

After a rollback, 1.4.69 brings back the tree choice and default 123. 1.4.69 cannot read version 4 setup preferences,
so the setup screen starts from its defaults; saves load.

Rebuild: `build-gamma3.py export | binaries | managed | release`, then `qualify-gamma3.py qualify`. After installing:
`test-gamma3.ps1`.

Strength is untested: how Gamma-3 and cap 50 play needs games.
