# g9114: the nanobind "leaked" message at the trainer's exit

Run `joint7-v11-2-g6190-soft8-unmasked`, export g9114 (`joint7-v11-2-g6190-soft8-unmasked-g9114-20261207T203124221921Z`),
qualification evidence `rust-lab-qualification/20261207T121449067317Z-20261207T074447902425Z-on-training-1f00afe3-35ffb101`.

Code-only: no recipe or config change.

## What happened

The g8994 call (`--iterations 120 --gpu-memory-cap-gib 20`) completed:
- all 120 iterations committed, through g9114;
- the trainer printed its summary and exited with code 0;
- the qualification passed.

After the summary, the trainer's interpreter shutdown printed:

```
nanobind: leaked 1 instances!
nanobind: leaked 4 types!
 - leaked type "onnxsim.onnxsim_cpp2py_export.GraphRewriter" ...
nanobind: leaked 11 functions! ...
```

It is a warning printed at exit. Nothing was lost or corrupted.

## Cause

1. Every CPU-bundle export runs `onnxsim.simplify` in the trainer (`lab_cpu_models` → `onnx_tools.simplify_export`).
   This loads onnxsim's nanobind extension. At exit, nanobind checks that its types and instances were freed.
2. The iteration GC policy (`collection_gc`, g3658) freezes the heap with `gc.freeze`. After an iteration without a
   full pass, the heap stays frozen until the next collection start.
3. CPython's shutdown never collects frozen objects. onnxsim's types, its functions and one executor instance are in
   reference cycles, so they were still alive at nanobind's check.

g7972's quiet cadence makes this the usual case:
- Before it, the full pass ran every 5 iterations, so a call of 10 or 120 iterations ended right after a pass, with an
  unfrozen heap.
- Now the passes run at a process's 5th iteration and then every 20 (5, 25, …, 105). The 120-iteration call ended 15
  iterations after its last pass (`iteration-9113/report.json`: `iterations_since_full` 15, `next_full_in` 5).

A stop or failure in the middle of an iteration has always exited with a frozen heap.

The GPU memory cap is not involved:
- g9114's `gpu_memory`: reserved at most 15.1 GiB under the 20 GiB cap;
- `alloc_retries` 0 and `ooms` 0 in every phase.

**Local reproduction** (`tests/Recovery/test_exit_thaw_g9114.py`):
- one `onnxsim.simplify`, then a `collection_gc.Window` iteration that ends without a pass, prints the lab's message
  at exit;
- adding `collection_gc.thaw()` before the exit removes it.

## Change

- `collection_gc.thaw()`: when a policy is still in force, it does three things:
  - settles the policy (thresholds back, collection on);
  - unfreezes the heap;
  - runs one timed full pass.

  It returns `frozen_objects`, `unreachable` and `seconds`, or None when the last iteration ran its pass.
- `scripts/step5.py` calls it once the command has returned, and prints one line:

  ```
  Exit: the iteration GC policy was still in force; unfroze N objects and one full pass freed M cyclic objects in X s
  ```

- It is not called after an exception or a stop. There the traceback still holds the training state, and a pass over
  it would delay the exit, so those exits may still print the message. It is harmless there too.

## Cost

- **Exit time:** one full pass, plus the shutdown's own passes, now over an unfrozen heap.
  - The pass walks only what is still alive once the command has returned. The loop's state should be freed by
    then, but this was not measured on the lab.
  - The training heap was 15.2M frozen objects (`collection_gc.frozen_objects` at g9114). A pass over all of it took
    11-12 s, so the worst case is about 25-35 s at exit.
  - That is within the exit guard's 60 s. The `Exit:` line shows the real number.
- **Training:** none. Iterations, replay, reports and the recipe are unchanged.

## Checks

- `test_exit_thaw_g9114` (3 tests):
  - an iteration without a pass is thawed: heap unfrozen, thresholds restored, collection on, once only;
  - nothing is thawed after a pass or without the policy;
  - the onnxsim subprocess prints the message without the thaw and not with it.
- `test_iteration_speed_g3658`, `g5466`, `g7536`, `g7765`, `g7972` and `test_g8994_revision` pass.

## Execution identity

`f9567fd60032e1af9a868aba14ab7afe2dd588bf6866421f15beaae8140dee06` (after `bffe1aff…`), entry `g9114_exit_thaw` in
`configs/learning/b07-replay-location-review.json`. No native change.

## Command

```
python scripts/continue-rust-g6190.py --expected-generation 9114 --iterations 120 --share-target 0.07 --gpu-memory-cap-gib 20
```

At the end of the call, look for the `Exit:` line in place of the nanobind lines.
