# g8994: top-3 readmission, PPO entropy weight .00064, and a GPU memory cap

The user's request of 2026-12-06, at g8994 of `joint7-v11-2-g6190-soft8-unmasked`:

1. For the history pool's top-3 admission, always ignore the `evicted_before` status. All of the current top 3 have it, so none of them can enter the pool.
2. Set the entropy regularization coefficient to .00064 (it is .0008).
3. Add a CLI flag that caps the PyTorch reserved GPU memory of training (no limit without the flag), with a floor at the least memory training needs.

Evidence: `results/joint7-v11-2-g6190-soft8-unmasked-g8994-20261205T182353629027Z` (state, iterations 8988–8993).

## Where the run is

- **History pool:**
  - 16 members. The distinct route admits about every 10 iterations (8940, 8950, 8960, 8970, 8980, 8990), at threshold .0547.
  - The strength route runs at the other boundaries. From g8935 to g8985 it found no candidate: every top-3 checkpoint of the latest PL fit had `evicted_before`.
  - The current top 3 are all former pool members:

    | Rank | Checkpoint | Points | Admitted | Evicted |
    |---|---|---|---|---|
    | 1 | generation-007850 | 238.7 | g7850 | g7880 |
    | 2 | generation-008770 | 231.8 | g8770 | g8830 |
    | 3 | generation-008790 | 228.2 | g8790 | g8820 |

- **Entropy weight:**
  - .0008 in every group since g8565 (the g8564 revision); the anneal is complete (100/100, 141 held, 3 reward steps).
  - The probe's raw policy entropy was .48–.52 nats over g8988–g8993.
- **GPU memory:**
  - The trainer holds 71.4 GiB reserved through every phase, while its largest phase peak is 13.6–13.9 GiB allocated (the value phase; PPO 11.7–12.1, teaching and commit 9.3–10.2, collection 1.6–1.9).
  - PPO's device rows are 7.7 GiB (actor 6.1, critic 1.6) and stay allocated through the value phase. The teacher term's staged rows are 1.1 GiB.
  - The cached free blocks are kept by design since g6969: speed first, and a stopped trainer frees the GPU by exiting.
- **Share target:** .07, unchanged.

## The revision (`training_revision_g8994`, block `g8994_revision`)

Adopted once with `--readmit-top3-entropy-00064` at committed g8994, then kept without the flag.

| | g8994 | from the revision |
|---|---|---|
| Strength route, `evicted_before` | refused | eligible again; its row keeps `evicted_before: true` |
| PPO entropy weight, every group | .0008 (g8564's step) | .00064 from the iteration that commits g8995 |
| Everything else: the pool's capacity (16), threshold, probe, eviction rule and its PL top-3 protection, PFSP; PPG clip 3.0 and both Adams; PPG floor and beta; PPO clip 5.9; soft weight 3; teacher; share target .07; every rate | | unchanged |

### Pool: readmitting evicted top-3 checkpoints

- **Where the switch lives:** the block holds `pool_strength.readmit_evicted: true`. `league` passes `training_revision_g8994.readmit_evicted(config)` to `quality_pool.finish`, which passes it to `pool_distinctness.finish` and `strength_candidates`.
  - The pool's own config and state are unchanged, so there is no pool migration or pool transition receipt.
  - Without the block, admission is unchanged.
- **What still applies to a readmission:**
  - It happens only when the distinct route admitted nothing at the boundary, and at most one per boundary.
  - The checkpoint's weights must still be kept (`weights_removed` otherwise). All three are rated checkpoints in `population/`; the lab checks the files.
  - Its divergence to the nearest member must be at least half the threshold (.0273 now).
  - Room comes from the unchanged eviction rule, with the PL top-3 members protected. A readmitted top-3 member is then protected while it stays in the top 3.
- **Reports:** the boundary event's `strength` entry has `readmit_evicted: true`, and each candidate row has `evicted_before`.

### Entropy: a second coefficient step

`entropy_schedule.coefficient_change` held exactly one step, and `restore()` refused any edit to it. The field now also takes a list of steps (contract `entropy-coefficient-changes/2.0.0`, steps oldest first):
- **The g8994 value:** `[{start 8565: .0008}, {start 8995: .00064}]`. The g8564 step is unchanged inside it.
- **`weights()`:** the latest step whose start is at or before the generation. So collection receipts and PPO losses from before g8995 still check at .0008.
- **`restore()`:** takes appended steps only when:
  - the earlier steps are exactly as committed;
  - every new step starts after the committed generation;
  - the anneal is complete with no reward step waiting.

  Dropping, moving or editing a step is refused.
- **`advance()` report:** the step in force (start, final, active) and the list of steps.
- **Recipe recognition:**
  - `previous` puts back g8564's one-step field, and the shadow peel order is g8994 then g8564.
  - config.py validates the block after the g8564 revision and requires a distinctness pool and the exact two-step field.

## The GPU memory cap (`--gpu-memory-cap-gib`, `recovery.gpu_memory`)

An execution setting of each call, not part of the recipe: no transition, and it is not kept. Pass it on every call that should be capped.
- **Flag path:** `continue-rust-g6190.py` → `continue-rust-g1190-restart-2.py` → `continue-rust-g1491.py` (the shadow parser) → `continue-rust-shadow.py` → `step5 train --gpu-memory-cap-gib N`.
- **How the cap works:** before training, `gpu_memory.set_cap` calls `torch.cuda.set_per_process_memory_fraction(N GiB / device total)`.
  - PyTorch's caching allocator then keeps its reserved bytes at most N.
  - When a new block would pass N, the allocator first returns its free cached blocks to the driver and retries.
  - Only when the live tensors themselves would pass N does it raise out-of-memory.
- **Floor:** `FLOOR_GIB` = 8. A smaller request is raised to 8, and the start line says so.
  - Without PPO's device rows (7.7 GiB), the largest phase peak at g8988–g8993 is 5.9 GiB (the value phase: 13.6 less 7.7). 8 GiB leaves about 2 GiB for fragmentation.
  - A cap above the device's memory is refused.
- **The optional GPU stores fit themselves under the cap:**
  - **PPO device rows (`updates.DeviceRows`)** and **the teacher term's staged rows (`teacher_term.StagedRows`):** staged only if `gpu_memory.room` holds them with `HEADROOM_BYTES` = 6.5 GiB left. That headroom covers the 1.5 GiB that PPO adds and keeps through the value phase, plus the value phase's own 4.3 GiB, with .7 GiB to spare. Otherwise they keep the host path, as when they are over their own limits (`failed: memory_cap` in `actor.device_rows`).
  - **The caches sized from free device memory** (the PPG clone-row policy inputs, the calibration cache, the probe cache) read `gpu_memory.free_bytes`. Under the cap that is the cap less what is allocated now.
- **Without the flag:** every check gives exactly what it gave before.
- **Reports:**
  - `gpu_memory.cap` holds the receipt: requested, cap, floor, whether it was raised to the floor, fraction, and headroom.
  - Each phase gains `alloc_retries` (how often the cap made the allocator return cached blocks and retry) and `ooms`.
  - The continuation's `qualification.json` records `gpu_memory_cap_gib`.

What a cap does at this run's sizes:

| Cap | PPO device rows (7.7) | Teacher staged rows (1.1) | Peak allocated | Freed vs today's 71.4 GiB reserved |
|---|---|---|---|---|
| none | all | yes | 13.9 | — |
| 20 | all (needs about 15.5 with headroom) | yes | 13.9 | about 51 GiB |
| 16 | all (about 15.5) | yes | 13.9 | about 55 GiB, more cache returns |
| 12 | critic only (actor 6.1 needs 12.8) | likely not | about 7.8 | about 59 GiB |
| 8 (floor) | none | no | about 5.9 | about 63 GiB |

## Dry run on the g8994 export

The revision was adopted on the export's real `state.json` and committed config:
- **Recipe:**
  - Only `update.entropy_schedule` (the two-step field) and the block change. The pool config is unchanged.
  - `previous` gives back the g8994 recipe exactly, and teacher on-mode is kept. PPG clip 3.0 is unchanged.
- **Transitions:** g8994 → revised is accepted, revised → revised is accepted, and revised → g8994 is refused.
- **Entropy schedule:**
  - The committed schedule (progress 100, held 141, 3 reward steps, nothing waiting, applied .0008) takes the step at the resume with its counters kept, and `applied` is .00064.
  - The exploration restore gives .00064, with a collection receipt for generation 8995.
  - The next advance reports `effective_alpha` .00064, reason `complete`, and the change entry active from 8995 with both steps.
- **Pool:** the latest boundary's rows are the three `evicted_before` candidates above, which the revision makes eligible.
- The state was not changed by any of this. The cap was tested with a mocked CUDA device; it has not run on a GPU.

## Cost

- **Readmission:**
  - Each readmission evicts one member by the unchanged rule (the easiest and most redundant eligible member).
  - The pool moves toward the strongest rated checkpoints. The PFSP weighting (hard, power 3) gives those harder opponents more seats, so learner win rates and the outrank-rate alarm may move down.
  - A readmitted top-3 member is protected from eviction while it stays in the top 3. Once it drops out it can be evicted again and come back later; that churn is limited to one admission per boundary.
  - Each candidate costs one checkpoint load and a forward pass on the 2,048-position probe when its stored probabilities are missing, a few seconds per boundary.
  - The three were evicted as redundant (g8770 and g8790 within 30–60 iterations), so they may still fail the half-threshold distinctness check. The report shows each one's `minimum_kl`.
- **Entropy .00064:**
  - The entropy bonus is 20% smaller again (36% below .001). At about .50 nats it is about .00032 per row instead of .0004.
  - Nothing pushes entropy back up: the controller is off and the anneal is complete. The policy can get sharper, self-play explore less, and distinctness admissions slow.
  - Over the .0008 period, the probe entropy was .48–.52 with no clear fall yet.
- **GPU cap:**
  - At 16–20 GiB every store stays on the GPU. The cost is the allocator returning cached blocks when reserved reaches the cap: a device synchronization and driver calls each time, counted in `alloc_retries`.
  - Below about 15.5 GiB the actor device rows go back to host collation and per-batch copies (the pre-g6120 path), so PPO is slower.
  - Near the floor the teacher staged rows go too, and possibly the PPG clone-row cache.
  - A cap set too tight for an unusual iteration fails that iteration with out-of-memory and nothing commits. Rerun with a higher cap or none.
- **Compute and disk:** none otherwise. Nothing is rebuilt or deleted; no CPU-worker change.

## Command

Stop the trainer first.

```
python scripts/continue-rust-g6190.py --expected-generation 8994 --iterations 10 --share-target 0.07 --readmit-top3-entropy-00064 --gpu-memory-cap-gib 20
```

- Leave out `--gpu-memory-cap-gib 20` for no cap.
- Later continuations leave out `--readmit-top3-entropy-00064`, for example `--expected-generation 9004`. They pass `--gpu-memory-cap-gib` again if the cap should stay.
- If the call stops before the first iteration commits, the same command adopts the same revision again.

## What to watch

- **At the start:**
  - the `g8994 revision (from g8994): ...` line;
  - `GPU memory cap for this call: 20 GiB ...`;
  - in `training.log`, `GPU memory cap: reserved memory at most 20 GiB ...`.
- **The g8995 report:**
  - `entropy_schedule.effective_alpha` .00064 in all four groups, and `coefficient_change.active` true with both steps;
  - the controller line's `entropy=canal_action:0.00064,...`;
  - `gpu_memory.cap`, and each phase's `reserved_bytes` at most 20 GiB, with `alloc_retries` and `ooms` (expected 0);
  - `actor.device_rows` with `failed: null`.
- **Admission boundaries (g8995, g9000, ...):**
  - `strength.readmit_evicted` true;
  - the three candidates' status (`admitted`, `insufficient_distinctness`, `weights_removed`) and `minimum_kl` against `strength.minimum_kl`;
  - which member is evicted.
- **Over the next iterations:** `actor.categorical_probe.raw_entropy` and the PPO KL, and the iteration time compared with g8988–g8993 (to see what the cap costs).

## Checks

- **`tests/Recovery/test_g8994_revision.py` (11 tests):**
  - **Recipe:** only the entropy field and the block change; `previous` is exact; kept unchanged afterwards.
  - **Entropy:** .001, .0008 and .00064 at their generations; the restore keeps the counters; receipts before and after; both advance reports.
  - **Prospective only:** refused at or after the start and before the anneal completes; dropping the step or moving g8564's is refused; a step cannot start before the last one.
  - **Refusals:** without the g8564 revision, and for edits to the block or the field.
  - **Transitions:** adopted once, kept, never dropped or moved.
  - **Wrappers:** both flags reach the shadow continuation and step5, and league passes the switch.
  - **Pool:** an evicted top-rated checkpoint stays out without the revision and enters through `quality_pool.finish` with it.
  - **GPU cap**, on a mocked CUDA device:
    - no cap changes nothing;
    - the allocator fraction, `room` and `free_bytes` under the cap;
    - the floor and refusals;
    - device rows refused without room.
- **With the neighbouring tests:** g8564, g8136, g8031, g7979, g7770, g7160, g7119, g6690, g6430, g6370, g6190, both pool tests, teacher phase, entropy schedule, export reports, and the device-row and cache tests (g6120 PPO speed, g6969 host stage, PPG throughput, input caches, g3140, single-GPU performance). That is 295 tests with 13 failures, all listed in `docs/KNOWN_TEST_FAILURES/KNOWN_TEST_FAILURES.md`:
  - the 8 from g8564;
  - five `test_single_gpu_performance` errors, which fail the same way on HEAD `21dbfa31` with every change stashed and are now listed there.

Execution identity `bffe1afffbc9a6e3293f14fecdc25b84ece17c07230351047e8a82a248d7921d` (predecessor `4dd1f5b9…`), entry `g8994_revision`.
