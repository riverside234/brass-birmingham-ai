# Local search revision plan: one shared tree, fixed simulations and K32

Status: **implemented and installed** as release 1.4.65 (2026-12-16), on top of 1.4.64
([LOCAL_SEARCH_SPEED_1464.md](LOCAL_SEARCH_SPEED_1464.md)). Results, measured settings and checks:
[LOCAL_SHARED_TREE_1465.md](LOCAL_SHARED_TREE_1465.md). Measured choices that differ from this plan's starting
points: 8 simulations in flight per thread (16 on this laptop), the visit-only virtual loss, one network call per
thread, and an edge limit of 6,000,000.

## Request

The user's request of 2026-12-16:
1. **One shared tree.** Several threads search one tree. Each thread marks the line it is checking with a temporary
   penalty, a "virtual loss", so the next thread picks a different line. Their positions go to the network together
   in one call. This replaces today's two separate search lanes.
2. **Fixed simulations.** The local NN search runs a fixed number of simulations per turn: 3,000, 5,000, 7,000 or
   9,000, instead of a time allowance (4, 8, 10 or 12 s).
3. **K = 32** as a third K choice, next to today's K8 and K16.
4. **The game's AI setup screens** show the new choices.

## Why

How an NN turn is searched today (1.4.64):
- **Two lanes.** The worker runs two independent searches of the same position, one per performance core
  (`native/brass-ai-worker/src/pair.rs`). Each lane has its own tree, network copy and decision cache, and runs its
  own simulation count.
- **Combined at the root only.** The game adds the two lanes' root visit counts and results to pick the first move
  (`native/brass-ai-core/src/search/session/merge.rs`).
- **Plan from one lane.** The plan for the turn (both actions) comes from the lane that backed the chosen first move
  most. The second action is then played from that plan without a new search.

What the Dec 15 test showed (15 positions × 4, 8 and 10 s, Beta-Plus):
- **The second lane never changed a decision.** Both lanes ended on the same first move in all 45 searches.
- **The plan rests on about a quarter of one lane.** The second action is planned from the simulations that passed
  through the chosen first move: a median of 24% of one lane's count, for example about 460 of 1,740 at 4 s.

What the changes give:
- **One shared tree** puts both cores' simulations into one search. The plan for the turn, including the second
  action, then rests on about twice as many simulations as now, for about the same work.
- **Fixed counts** make each setting mean the same search every time. Today the count depends on the calibration
  table and the time allowance, so a turn gets more or fewer simulations by era stage. With fixed counts the thinking
  time varies instead.

## What players will see

| Difficulty | Today: allowance | Today: simulations in the planning lane, canal early → rail late | After: simulations in the one tree |
| --- | --- | --- | --- |
| Easy | 4 s | 1,256 / 1,904 / 1,739 / 2,515 | **3,000** |
| Mid | 8 s | 2,512 / 3,809 / 3,479 / 5,031 | **5,000** |
| Hard (default) | 10 s | 3,140 / 4,761 / 4,349 / 6,289 | **7,000** |
| Max | 12 s | 3,768 / 5,714 / 5,219 / 7,547 | **9,000** |

Today's figures are one lane's count: the allowance divided by the 1.4.64 stage table (3.184, 2.100, 2.299 and
1.590 ms). The other lane runs the same count again, but only its root statistics are used.

Other changes players will see:
- **K choices:** K8, K16 and K32.
- **Legacy (non-NN) seats** keep their 4/8/10/12-second allowances.

## Part 1: one shared tree

### Threads

- **T search threads, one per performance core.** T is 2 on this laptop. These are the cores the worker already pins
  to (`native/brass-ai-worker/src/local_cpu.rs`, mask 0x401), at High QoS. Where the worker does not pin itself
  (not a hybrid CPU), T is 2.
- **One of everything shared.** One session, one tree, one decision cache and one network session. That means one
  23 MB weight copy instead of two.
- **The game stays off the performance cores** (`NativeCpu`, unchanged).

### One simulation

1. **Select.** Under the tree lock, the halving schedule names the root candidate, as today. Below the root, each
   step uses the existing rule (`Statistics::select` in `search/math.rs`: the improved policy minus the edge's share
   of visits), with in-flight visits counted.
2. **Virtual loss.** Still under the lock, add a virtual loss to every edge on the path: one extra visit, and the
   worst return for the seat choosing at that node. Then release the lock.
3. **Queue.** Encode the new position on this thread and add it to the shared batch.
4. **Evaluate.** When the batch is full, or its 2 ms flush time passes, one network call scores the whole batch.
5. **Back up.** Under the lock, remove the virtual loss, back up the real result and add the new node.

### Rules

- **The root keeps its halving schedule.** Sequential halving already decides which first move each simulation tries,
  in balanced rounds, so virtual loss only acts below the root.
- **Several simulations may share a first move.** The 1.4.64 waves forbid this; the shared tree allows it. That keeps
  batches full in the last two halving rounds, which have only 4 and then 2 candidates.
- **In-flight limit.** Start at 8 simulations in flight (4 per thread), and measure 4, 8, 12 and 16. More in flight
  means bigger batches, but the tree statistics lag further behind.
- **Collisions.** If two simulations reach the same new position, the second one waits for the first one's
  evaluation. Both back up that result, with no second network call.
- **Round barrier.** A halving round completes only when all its simulations are backed up, as today. An unfinished
  round never eliminates candidates.
- **Locking.** First version: one tree lock, held for selection and backup but not during the network call.
  - In 1.4.64, traversal plus backup took about 15% of a batched simulation (about 210 of 1,360 µs). Encoding and
    the network call run outside the lock, so two threads should seldom wait.
  - Finer locking is added only if measured lock waits call for it.
- **Virtual loss strength.** At c2 0.1 the Q term is small while visit counts are low, so most of the spreading comes
  from the extra visit. Measure two settings: the visit alone, and the visit plus the worst return.

### Network calls

- **One call for all threads**, as requested. It runs on T compute threads, so both cores work on it, while the
  searching threads wait.
- **The thread limit has to change.** Today the runtime and the model manifest pin one compute thread
  (`native/brass-ai-inference/src/runtime.rs:73-81`, `manifest.rs:205-206`). This method needs T.
- **The batch limits have to rise.** The four-leaf limits (`validate_policy`, `Batched`, `Buffers`,
  `validate_batch`) rise to the in-flight limit.
- **Compare with a simpler layout.** In the alternative, each thread sends its own batch to the shared session, on
  its own core, so two calls run at once.
  - Measured on one core: 8 positions in one call cost 3.79 ms. Two calls of 4 cost 2.48 ms each, and 7–9% more
    when run together (all at 31 choices).
  - Which layout is faster with two compute threads has to be measured.
  - Keep the shared tree either way, and use the faster layout.

### What stays the same

- **The root.** Same K, same root Gumbel draws, same halving rounds, same final pick (now from one tree, with no
  pooling).
- **The whole-turn plan.** The second action is still played from the tree's plan. `merge.rs` pooling is not used
  by this method.
- **The single-thread search.** With T = 1 and one simulation in flight, the shared tree must reproduce today's
  single-lane count search exactly (the existing digest tests). This keeps the old search available for comparison,
  and keeps the shared core safe for the lab teacher.

### Where the code goes

- **In the shared core (`native/brass-ai-core`).**
  - New scheduler: `search/session/shared.rs`.
  - In-flight visit fields: `search/tree.rs`.
  - Selection that counts in-flight visits: `search/trajectory.rs` and `search/math.rs`.
- **Leave alone the files the lab teacher copies** (`lab_cpu_overlay.TEACHER_CORE_FILES`: `evaluation.rs`,
  `search/session/clock.rs`, `search/session/cooperative.rs` and the state, feature, `brass.rs` and `reward.rs`
  files).
  - If the batch limits force a change to `evaluation.rs`, the lab rebuilds its CPU teacher once at its next
    continuation, with identical outputs, as after 1.4.64.
- **The lab teacher keeps single-threaded searches.** It already fills its cores with 64 tables at once.

## Part 2: fixed simulations

### Counts

- **Easy 3,000, Mid 5,000, Hard 7,000 (the default), Max 9,000.** One tree, per turn. The second action comes from
  the plan, with no extra search.
- **A replan gets the same count.** If the position after action one does not match the plan (rare), the replan uses
  the same count within what is left of the time cap.
- **Count mode already exists.** The core has it (`Mode::Count`, `FrozenQuota::count`), and the lab teacher uses it.
  The stage time table (`startup_ns_by_stage`, `native/brass-ai-worker/src/local_startup.rs`) no longer sizes the
  search.

### Expected thinking time

This table assumes the shared tree matches the two lanes' combined speed today. It uses the median cost per
simulation by stage from the 1.4.64 pinned sweep (2.62, 1.45, 1.51 and 1.19 ms per lane), halved for two cores. Stage
5 replaces it with measured values.

| median thinking time | 3,000 | 5,000 | 7,000 | 9,000 |
| --- | --- | --- | --- | --- |
| canal early (rounds 1–4) | 3.9 s | 6.6 s | 9.2 s | 11.8 s |
| canal late (5–8) | 2.2 s | 3.6 s | 5.1 s | 6.5 s |
| rail early (1–4) | 2.3 s | 3.8 s | 5.3 s | 6.8 s |
| rail late (5–8) | 1.8 s | 3.0 s | 4.2 s | 5.4 s |

The costliest positions in a stage take 1.2–1.5× the median: about 14 s at 9,000 in early Canal.

### Time cap

- **Each count gets a cap of 4 ms per simulation:** 12, 20, 28 and 36 s. The existing 1 s delivery grace stays on
  top.
- **A normal search never reaches it.** The cap is about 2.5× the costliest calibrated rate (1.6 ms per simulation
  for two cores in early Canal).
- **If a search does reach it** (on battery, or with the laptop busy), it stops at its last completed halving round
  and answers on time, as timed searches already do.

### Q weight at the larger counts (decision)

The final pick adds Q with weight c2 × (c1 + the most visits any candidate has). With c1 = 50 and c2 = 0.1, that is
0.1 × (50 + max N). In one tree the two finalists each end with about 23% of the simulations at K16 (19% at K32,
29% at K8):

| K16 | 3,000 | 5,000 | 7,000 | 9,000 |
| --- | --- | --- | --- | --- |
| final Q weight at c2 0.1 | 75 | 122 | 169 | 216 |
| c2 that holds the weight at 123 | 0.1 | 0.1 | 0.073 | 0.057 |

Today's 8 s settings reached weights of 64–123, and 10 s reached up to 152. The Dec 15 review traced the only
10 s-specific bad move to that larger weight: it let a move the policy rates about 12× less likely win on a Q edge
of 0.0034.

The choice:
- **Keep c2 0.1 everywhere.** This is the simplest, but 7,000 and 9,000 then run above any weight played so far.
- **Hold the final weight at the 8 s level (123)** with a local-only `c2_by_simulations` map, per K. This is the
  Dec 15 suggestion carried over.

Recommended: hold the weight. Only games can settle the strength question.

### K32

- **Re-add 32 to the K choices.** `NativePackage.SearchKChoices` is {8, 16} today. 32 is still accepted for old
  saves, and every package already carries `policy-k32.json` and `policy-k32-t15.json`.
- **K32 runs five halving rounds.** At 3,000 simulations, each of the 32 candidates gets about 18 in round one.
- **K32 leaves less for the plan.** The chosen move keeps about 19% of the simulations for planning the rest of the
  turn, against 23% at K16 and 29% at K8.
- **K stays a table-wide setting.**

## Part 3: game changes

### Worker and protocol (`native/brass-ai-worker`)

- **Protocol `brass-local-native/2.0.0`.**
  - The request carries `simulations` (3,000, 5,000, 7,000 or 9,000) and `deadline_ms` (the cap). These replace
    `allowance_ms` and `remaining_ms`; `validate_input` accepts only 4,000, 8,000, 10,000 and 12,000 today
    (`local.rs:264`).
  - The reply adds the completed count, threads, the most simulations in flight, batch sizes, virtual-loss and
    collision counts, and whether the cap stopped the search.
- **Policy method `shared_tree_v1`** (identity `brass-gumbel-is-mcts/shared-tree-v1`) replaces `search_v1` in all
  six policy files.
  - New fields: `threads`, `max_in_flight`, `virtual_loss`, `batch`, the simulation choices,
    `deadline_ms_per_simulation`, and `c2_by_simulations` if chosen.
  - Removed fields: `k_by_allowance_ms` and `startup_ns_by_stage`.
- **One owner with T threads replaces the two lanes.** It replaces `pair.rs`'s two owners and their coordinator for
  this method.
  - The 1.4.64 reclaimer thread stays.
  - Cancel and shutdown retire every thread and network call before the reply, as today.
- **Tree limits.**
  - `max_nodes` (16,384) covers 9,000 simulations, since a simulation adds at most one node.
  - `max_edges` (2,000,000) may not: wide Canal nodes carry about 400 choices each.
  - Measure peak edges at 9,000 and K32 on the widest roots, and raise the limit if needed. A full tree is an
    error, not a stop.

### Game logic (`BrassLegacyAI.dll`)

- **`DifficultyCatalog`.** Keep the keys (easy, mid, hard, max). Add `Simulations(key)` for NN seats. Legacy seats
  keep `Milliseconds(key)`.
- **Saves.** Keep the save format. The difficulty key decides the count for NN seats, so games saved under either
  version load under both, and a rollback is safe.
  - The saved execution record still names the legacy seconds for that key.
  - This follows the rule already used for past retimings: "Named difficulties use the current allowance when play
    resumes".
- **The request and turn clock** (`NativeInput.Request`, `NativeJob`, `LocalTurnBridge`).
  - Send the count and the cap.
  - The turn clock becomes the cap plus 1 s.
  - The consistency check at `LocalTurnBridge.cs:318` compares counts instead of allowances.
- **`NativePackage`.**
  - Accept the new method and fields in place of the `k_by_allowance_ms` and `search_v1` checks.
  - K choices become {8, 16, 32}.
- **Preferences.** The keys stay (`BrassLocalAI.v1.Difficulty.<seat>` and the table K). K32 becomes selectable again.

### UI

- **AI selection panel (`AiSelectionPanel.cs`).**
  - On the NN page, the difficulty buttons read "Easy · 3k", "Mid · 5k", "Hard · 7k" and "Max · 9k". Legacy pages
    keep their seconds.
  - On the NN page, the difficulty help changes from "This seat's thinking time" to "Simulations per turn · time
    varies".
  - The NN search row offers "K = 8", "K = 16" and "K = 32".
  - Its help text, "Search + up to 1s delivery", becomes "First moves compared".
  - Check that the third K button and the shifted help text still fit the panel width.
- **Summaries for NN seats.** The selection summary (`AiSelectionPanel.cs:364`), the setup rows
  (`AiSetupRow.cs:51` and `:55`) and the in-turn label (`LocalTurnBridge.cs:139`) show "Hard · 7,000 simulations".
- **Description.** "Searches 7,000 simulations for this AI's turn. Thinking time depends on the position: about N–M
  s on this laptop." N and M come from stage 5.

## Stages

Each stage ends with its own quick checks.

1. **Core shared tree.** Threads, virtual loss, the in-flight limit, collisions and the round barrier.
   - The T = 1 search equals today's single-lane count search (digests).
   - Invariants: the completed count equals the requested count, no virtual loss is left after the search, visit
     counts are consistent, and plans are legal.
   - Stress runs with forced thread interleavings.
2. **Shared network calls.** The batcher, T compute threads and the higher batch limits.
   - Measure one call for all threads against per-thread calls on the 10 L06 positions of the 1.4.64 study.
   - Pick the faster layout.
3. **Worker.** Protocol 2.0.0, count mode, the cap, the single owner and placement.
   - Worker tests: cancel, shutdown, end of input, cap stop, readiness report.
4. **Game.** Catalog, request, turn clock, package checks and UI.
   - Tests: labels, and loading old saves and preferences, including K32 saves and the 1.x execution records.
5. **Packages and measurements.** Build both models' packages (beta-g1290 and beta2-g1190).
   - On the 15 positions of the Dec 15 test: thinking time by count and stage (median and maximum), peak tree
     edges, and the virtual-loss and in-flight settings.
   - Compare decisions with today's search. This is for information, not a gate.
6. **Install.** Use a recovery backup (`scripts/local-game/shared-tree/`, modelled on
   `scripts/local-game/search-speed/`).
   - Check in the game from the command line: one NN turn per difficulty and with K32, worker placement, the log,
     and the save restored afterwards.
   - Test the rollback to 1.4.64.

## Costs

- **Thinking time.** Hard (7,000) takes a median of about 4–9 s by stage, up to about 11 s on the costliest
  positions. Max (9,000) takes up to about 14 s in early Canal. Today's Hard (10 s) answers after about 70% of its
  window, roughly 7 s, so the default stays close on average.
- **Power.** Unchanged while thinking (both performance cores). Fixed counts mean a slow laptop thinks longer instead
  of searching less, up to the cap.
- **Memory.** One tree of up to 9,000 simulations replaces two of up to 7,547, and one network copy replaces two
  (23 MB less).
- **Engineering.** The shared-tree scheduler and the single worker owner are the large parts. The protocol, UI and
  catalog changes are small.
- **Training.** No change, unless `evaluation.rs` has to change. In that case there is one CPU-teacher rebuild at
  the next lab continuation, with identical outputs.
- **Local runs.** Measurements on 15 and 10 fixed positions only. No game series on the laptop.

## Risks

- **Virtual loss changes the search** compared with search_v1, which the user chose as the default on 2026-10-29.
  With T = 1, the old search stays available for comparison.
- **Runs stop being exactly repeatable with T > 1**, because backups arrive in varying order. Tests check invariants
  and the single-thread path.
- **Slow positions and battery** make turns longer. The cap bounds them.
- **The larger counts raise the Q weight** past anything played so far (see the decision above).
- **Strength is unmeasured.** Only games settle it. The lab arena runs the teacher's single-threaded search, so it
  cannot test this search without porting it.

## Decisions needed

1. **Mapping.** Easy, Mid, Hard and Max become 3,000, 5,000, 7,000 and 9,000, with Hard (7,000) as the default.
2. **Q weight at 7,000 and 9,000.** Keep c2 0.1, or hold the final weight at the 8 s level (recommended).
3. **Time cap.** 4 ms per simulation (12, 20, 28 and 36 s).
4. **Labels.** "Easy · 3k" on the buttons, and "7,000 simulations" in summaries.

## Roll back

`install-shared-tree.ps1 -Action Rollback` restores 1.4.64: the workers, the six policy files per package and
`BrassLegacyAI.dll`. Because the save format does not change, games saved under 1.4.65 continue under 1.4.64 at
their difficulty's seconds.

## Files expected to change

- Core: `native/brass-ai-core/src/search/session/shared.rs` (new), `search/tree.rs`, `search/trajectory.rs`,
  `search/math.rs`, `search/session/mod.rs`, and `evaluation.rs` only if the batch limits require it.
- Inference: `native/brass-ai-inference/src/runtime.rs`, `manifest.rs`.
- Worker: `native/brass-ai-worker/src/local.rs`, a new single-owner module beside `pair.rs`, `local_cpu.rs` (thread
  count), `inference.rs`.
- Game: `src/BrassLocalAI/Policy/DifficultyCatalog.cs`, `Native/NativePackage.cs`, `Native/NativeInput.cs`,
  `Native/NativeProcess.cs`, `Native/NativeGameState.cs`, `Unity/LocalTurnBridge.cs`, `Unity/AiSelectionPanel.cs`,
  `Unity/AiSetupRow.cs`, `Unity/LocalMenu.cs`, `Policy/LocalSetupPreferences.cs`.
- Packages: the six policy files of `beta-g1290` and `beta2-g1190`.
- Tooling: `scripts/local-game/shared-tree/` (build, measure, qualify, install).
