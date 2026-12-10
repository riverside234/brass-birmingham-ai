#!/usr/bin/env python3
"""Continue the second g1190 restart run (prepare-rust-g1190-restart-2.py), in one command.

Like continue-rust-g1190-restart.py, with 256 teacher rows per PPO step and the
insolvency charge kept (.0025, cap .025) in the reward:

1. With --skip-utility-qualification, start the one-iteration beta qualification
   immediately, without waiting for a utility fit. This choice persists across
   iterations and resumes. No teacher gradient is applied and the PPO LR holds.
   Without the flag, utility readiness is required before teacher collection.
2. Teaching switches on through the reviewed transition; the fresh search head
   starts Stage A (50 iterations), then Stage B (50) and Stage C (10).

The defaults are the CPU path with 64 workers and n=96 short searches (K=8);
long searches use n=640, K=16 until retuned. --iterations counts every iteration from
--expected-generation, calibration included. After an interruption, rerun with
--expected-generation set to the last committed generation: the command resumes
whichever step is unfinished.

--upgrade-utility-head applies a one-time same-run conversion at that committed
generation: utility hidden width 32 -> 256, Stage A budget 50 -> 100 (completed
iterations retained), then one fresh beta measurement without waiting for utility
qualification. Interrupted uncommitted work is archived before replaying it.
The learned utility/search weights, PPO/PPG moments, replay and RNG are retained.

--refresh-search-head replaces the 256-wide search head once with a fresh 32-wide
head at the committed generation. It restarts Stage A with w=0 and lambda=.8,
resets PPG beta to .25 and re-measures teacher beta with 96 teacher rows per PPO step while teaching stays on.
--adaptive-teacher-beta enables ongoing adjustment from the accepted beta.
Set --share-target at a committed iteration boundary. Adaptive beta carries
its current weight and running gradient norms into the new target.

--retune-teacher-search adopts long K=8 and C_scale=0.15 with short C_scale=0.5
at a committed Stage A boundary. It re-measures beta with the teacher on, retires
the old teacher labels and search values, and holds Stage A during buffer refill.
Each search-value fit runs for at most one epoch with the existing early stop.
Subsequent continuations use the committed search settings automatically.

--split-teacher-c-scale switches the mixed recipe to long C_scale=0.20 on
standard tables and 0.10 on cotton tables, and sets cotton targeting to 25%.
It retires both search buffers, keeps the committed search-head stage, and
re-measures beta with the teacher on.

--teacher-search-head-weight 0 selects a utility-only teacher override, including
held-outs. Pass 1 for full search-head weight. The override persists across
continuations. The retuned teacher recipe targets cotton in half of each split.

--reset-search-head replaces the current 32-wide head once and restarts Stage A.
Stage B uses its scheduled blend. The teacher-only override takes effect at
Stage C. Teacher cotton tables target one or two fixed random seats at 30%.
Ordinary tables use a 50/20/30 mix, with 15% cotton targeting on selected seats
in the cotton self-play games. Long and short C_scale are .15 and .5.
Ordinary PPG runs at most one epoch with a beta floor of .25 across all stages.

--update-opening-sampling continues the seated run with temperature 2 for each
seat's first three actions in ordinary and teacher games, 10% ordinary cotton
targeting, and a .5 PPG beta floor at every stage. Re-measure teacher beta on
the first iteration with teaching on. The new settings persist.

--update-cotton-sampling adopts the g2240 cotton recipe. Teacher cotton tables
make up 25% of training and held-outs, with normal teacher sampling disabled.
PPO uses 60/10/30 with 20% targeting on the cotton tables. Both use one fixed
random seat, target cotton builds from level two, and cap targeting at three
per era. The new settings persist.

--update-teacher-scales sets long C_scale=.10 and short C_scale=.70 for both
teacher splits. It re-measures beta with teaching on, refills the search
training buffers, and retains the dedicated held-out return games.

--update-cotton-network adds one targeted cotton-city network per era, separate
from the three cotton build/develop allowance, for both PPO and teacher cotton
seats. Teacher training tables use 15% cotton over time (4/5 of 32); each held-out
set stays three standard plus one cotton. Ordinary PPG caps at two epochs;
search-value PPG stays at one. Both keep the current .5 beta floor and buffers.

--update-g2600-recipe (at a committed g2400 cotton-network boundary) uses
temperature 1.3 for each seat's first three actions in PPO games and for the
cotton seat in teacher tables, long C_scale=.20 on standard and cotton teacher
tables (short stays .70), a .25 PPG beta floor in every search-head stage and
at most one ordinary PPG epoch. It retires the teacher label and search-value
buffers (held-out games included), keeps the search-head stage while they
refill, and re-measures beta with teaching on. The new settings persist.

--update-rail-cotton (at a committed g2600 boundary) stops PPO and teacher cotton
exploration from targeting Rail-era cotton builds below level three; level-one
builds stay excluded in both eras. Develop and network targets, allowances,
labels, buffers and the search-head stage are unchanged. The setting persists.

--update-cotton-timing (at a committed boundary, after --update-rail-cotton) times cotton
exploration within each era on PPO and teacher cotton tables by the newest reviewed rule,
by a seat's action in the era (Canal 1-15, Rail 1-16). g3528 (from the g3471 rule or the
g2654 recipe): no cotton exploration at Canal 15 or Rail 1, 2 and 16; no cotton-city
network at Canal 14; only cotton builds (no develop or network) at Rail 15. (g3471 had
also skipped Canal 1 and allowed only builds at Canal 14.) Seats, quotas, rates,
allowances, labels and buffers are kept. The setting persists.

--update-search-lambda (at a committed g2654 boundary) sets the search-value return
lambda to .95 (was .8). Each fit recomputes the buffered games' returns at the new
lambda, so no buffer retires; held-out games still score the realized utility-to-go.
Labels, the search head, its stage and beta are unchanged. The setting persists.

--value-revision ITEMS (at a committed boundary) adopts g3140 value-phase items,
comma-separated; adopted items persist and only move forward
(ai-research/G3140_VALUE_REVISION.md):
  time        full-buffer train scans every tenth iteration; the search-value
              head keeps training.
  validation  the early stop validates on a quarter of the new games, which
              train in the next iteration (no permanent hold-out).
  heads       fresh era-separated local-scoring heads (weight .05).
  targets     win/utility heads train on half outcome, half lambda .95 return.
  weight=0.15, weight=0.5   local-scoring weight ladder (after heads).
  vp          total-VP training weight .1 -> .5.
  rail-end    Canal rows also predict the Rail-end map (after heads), at half the
              Canal weight. With search-rows (g3528) its targets are lambda .95
              returns that run on through the Rail era's chain, ordinary rows half
              actual map, search rows the full return; a fresh head fits the actual
              map for four iterations first (ai-research/G3528_CONTINUATION.md).
  ownership-stop  (g3318, after heads) the era heads' own early stop: every 16
              steps their held-out owner CE on the validation games decides
              whether they keep the steps (an increase keeps 0 and ends their
              fitting); after the utility stop they fit alone with the trunk
              frozen (ai-research/G3318_OWNERSHIP_CE_STOP.md).
  search-aux  (g3423, after ownership-stop and --teacher-revision) completed search-
              teacher tables train the era heads: each table sends its era-end
              scoring maps once with its finish message (CPU teacher rebuilt by the
              continuation). The played roots of the search-value training tables
              of the last four iterations are mixed into every PPG batch the heads
              train on (each root once per epoch, ownership and local-VP losses
              only); the search-value validation tables with maps (4 at first, up
              to 32) are pooled with the ordinary validation rows in the ownership
              stop's criterion (ai-research/G3423_SEARCH_AUXILIARY.md).
  search-rows (g3471, after search-aux and targets) each search-teacher table also
              records the state before every played second main action and, per era,
              a uniform sample of up to 24 other played decisions with two or more
              choices (no new search; CPU teacher rebuilt by the continuation). The
              search-value head trains on all three row types at lambda .95 applied
              once per turn (extra states bootstrap at the next turn start). The era
              heads train on lambda .95 returns of their own frozen predictions:
              ordinary rows half actual map, half return; search rows the full return
              on the turn clock. Held-out checks keep the actual outcomes and maps
              (ai-research/G3471_SEARCH_ROWS.md).
  drop-rail-end (g3528, after heads, Rail-end weight 0) removes the untrained
              Rail-end outputs from the era heads; rail-end is refused afterwards
              (ai-research/G3528_CONTINUATION.md).
The held-out check, PPG cap .003, beta floor .25 and the strict early stop stay.

--rating-every 20 (at a rated generation, a multiple of ten) runs the PL strength
rating every 20 committed iterations from that generation on (was every 10):
from g3170, ratings run at g3190, g3210, ... Committed slots stay; set once.

--teacher-revision (at a committed boundary) adopts build steps 2 and 3
(ai-research/G3270_TEACHER_STEPS_2_3.md); set once, then kept:
  tables       36 train + 4 validation tables every iteration (no held-out tables
               every fifth); validation labels train from the next iteration.
  labels       8 iterations, age weights 8..1, long-search labels only; each use
               rebuilds the target from the current policy at label scale .20.
  batches      128 rows per PPO step, no row repeated inside the PPO update,
               grouped by legal width; logit parity on 8 rows per table.
  search value 16-iteration buffer, at most 32 steps, early stop on the latest 32
               held-out games (4 new per iteration; leaving games train the head).
Teacher beta is re-measured once with teaching on. Code-only in the same change:
teacher workers stream to a memory file (never wait), collection freezes the GC heap,
and tables are admitted while ordinary games finish.

--soft-policy (at a committed boundary, after --teacher-revision) adopts soft policy
step S1 (ai-research/G3423_SOFT_POLICY_S1.md); set once, then kept: a trainer-owned
Linear(192->1) without bias on the policy scorer's hidden layer predicts the rebuilt
label target softened at T=4 on the teacher term's 128 long-label rows per PPO step,
weight 8 x beta, with its own gradient call and Adam. Two head-only iterations, then
the trunk multiplier .2, .4, .6, .8, 1. Not exported; PPO rows join only at step S4.

--soft-policy-weight W (at a committed boundary, after --soft-policy) sets that weight
to W x beta (2, 4, 6, 8, 10, 12 or 16; 6 from g3471); the head, its Adam and warm-up
carry over. Each change is kept until the next.

--ppg-beta-floor 0.125 (at a committed boundary) lowers the PPG beta floor from .25 to
.125, in the value phase and in the search-head Stage C schedule, and sets the PPG beta
to .125 once (hotfix). Trips, both Adams, RNG and replay carry over; the floor persists.

--teacher-search-revision (at a committed boundary, after --teacher-revision) adopts the g4138
teacher search revision (ai-research/G4138_TEACHER_SEARCH.md); set once, then kept:
  tables       44 train + 4 validation teacher tables every iteration (was 36 + 4).
  short search 128 simulations (was 96) at C_scale .6 (was .7), K=8; the recipe sets the CPU
               budget, so --teacher-fast is not needed. The long search (640, K=8, C_scale .2)
               and its labels are unchanged.
  search value the head trains only on games collected from adoption (their returns bootstrap
               from the new short searches), after eight such ages; older games age out.
Long-search labels, teacher beta, the soft head, the search head and its stage, the held-out
games and the era heads' search tables carry over. The continuation rebuilds the CPU teacher.

--teacher-training-revision (at a committed boundary, after --teacher-revision) adopts the g4475
teacher training revision (ai-research/G4475_TEACHER_TRAINING.md); set once, then kept, trainer-only:
  rows         160 teacher label rows per PPO step (was 128), drawn without repeats as before;
               the soft head trains on the same rows; the adaptive beta carries over.
  search value the search-value head's training is paused: no post-PPG pass, no trunk or head
               steps, no stage advance; its head, Adam and stage are kept. The tables still
               publish their value shards, old shards still retire, and the era heads keep
               training on the search tables with the same pool and held-out set.
Code-only in the same change: the soft held-out check also runs once after PPO, before PPG
(teacher_phase.heldout.soft.after_ppo, ppo_delta and ppg_delta).

--table-revision (at a committed boundary, after --teacher-search-revision and
--teacher-training-revision) adopts the g4551 table revision (ai-research/G4551_TABLE_REVISION.md);
set once, then kept:
  self-play    every PPO self-play table is a standard game (no ordinary cotton seats); the
               teacher's cotton tables stay as they are.
  tables       50+4 teacher tables every iteration (was 44+4), one CPU lane each of the 64.
  rows         176 teacher label rows per PPO step (was 160); the adaptive beta carries over.
Code-only in the same change: CPU workers load each model's bundle without the search head unless
a teacher table blends it (w > 0), and --workers is capped at 64.

--era-head-revision (at a committed boundary, after drop-rail-end, search-aux and search-rows) adopts
the g4770 era-head revision (ai-research/G4770_ERA_HEAD_REVISION.md); set once, then kept:
  rail-end     the Rail-end heads come back fresh at weight 0.05, trained only in PPG in the same
               batches and steps as the Canal/Rail heads; no PPO snapshot, transfer or preservation;
               PPO-game Canal rows on the actual game-end map, search rows on lambda .95 returns
               after a four-iteration warm-up; the ownership stop reports their CE, Canal/Rail decide.
  ordinary     every era head trains PPO-game rows on actual maps (lambda 1): no frozen outputs kept,
               no corrections, no local-bootstrap sidecar. Search rows keep lambda .95.
  search pool  a uniform 4-iteration-sized sample of the last 8 iterations' search training tables.
--rail-end-weight 0.25 (any later committed boundary) raises the restored Rail-end weight.

--optimizer-revision (at a committed boundary, with the applied PPO LR controller and its 4e-6
floor) adopts the g5402 optimizer revision (ai-research/G5402_OPTIMIZER_REVISION.md); set once,
then kept:
  grad clip    PPO clips its gradient norm at 5.83 (was 1.0); PPG has its own clip, kept at 1.0.
  PPO LR       the rate in force is cut by 20% (6e-6 -> 4.8e-6) and becomes the base, multiplier 1;
               the controller restarts its KL window and runs its cooldown; the 4e-6 floor stays.
  Adam         the PPO Adam moments are rescaled once to the new clip (exp_avg x E[min(n, 5.83)],
               exp_avg_sq x E[min(n, 5.83)^2] from the committed pre-clip norms), so the first
               steps are 0.8x today's instead of ~2.7x.
  heads        the soft policy head steps at the PPO rate of each PPO step; the era heads at the PPG
               rate of each PPG step (warm-up and decay included), and at the PPO rate in PPO.
Code-only in the same change: every PPG value-phase report carries gradient_clipping (pre-clip
norm mean/median/P95, clipped steps and percent over all attempted steps).

--auxiliary-revision (at a committed boundary, after --optimizer-revision) adopts the g5466
auxiliary revision (ai-research/G5466_AUXILIARY_REVISION.md); set once, then kept:
  Rail-end     the restored Rail-end outputs are frozen and preserved in PPO like Canal/Rail.
  PPG clip     2.2 (was 1.0); PPO keeps 5.83; the era heads' and soft head's own clips stay 1.0.
  Adam         the PPG Adam moments are rescaled once to the new clip, from a normal fit of the last
               30 committed PPG phases' logged pre-clip norms (mean and P95).
  head rates   the era heads step at the PPO rate in PPG too, fixed for the phase (no warm-up or
               decay); PPO-phase rates are unchanged.

--clip-revision (at a committed boundary, after --auxiliary-revision) adopts the g5685 clip
revision (ai-research/G5685_CLIP_REVISION.md); set once, then kept:
  clips        PPO 6.5 (was 5.83), PPG 2.4 (was 2.2); the heads' own clips stay 1.0.
  Adam         both Adams' moments are rescaled once to the new clips, from normal fits of the last
               30 committed iterations' logged pre-clip norms (PPO mean and std, PPG mean and P98).
Code-only in the same change: the era heads' own per-phase norm summary (g5466) is no longer
measured or reported.

--soft-head-revision (at a committed boundary, after --clip-revision) adopts the g6230 soft-head
revision (ai-research/G6230_SOFT_HEAD_REVISION.md); set once, then kept:
  soft target  softmax((current logits + search bonus) / T) over only the legal actions with
               visits > 0, renormalized there; the soft head's output masked the same way.
  weight 0     rows with at most one visited action have no soft loss.
  held-out     the soft KL once per iteration, after PPO, on targets built the same way.
  soft rate    1e-4 for 100 iterations from adoption, then the PPO step rate again.
  PPG clip     2.5 (was 2.4), with the PPG Adam moments rescaled once (mean and P98 fit).

--g6670-revision (at a committed boundary, after --soft-head-revision) adopts the g6670 revision
(ai-research/G6670_SEARCH_HEAD_CUT_AND_PL_WINDOW.md); set once, then kept:
  search head  the paused search-value head and its Adam are removed at the adoption iteration's
               PPG boundary; the value shards and the era heads' search rows go on.
  PL rating    only the latest 64 rated checkpoints are kept and used (older weights go to the
               scheduled cleanup); the fit reads only the latest 40,960 rated games.
  PPG floor    .25 (was .125); beta raised to .25 once if below.
  PPG clip     3.0 (was 2.5), with the PPG Adam moments rescaled once (mean and P98 fit).
  PPO clip     unchanged (6.5).

--pool-revision (at a committed admission boundary, after --g6670-revision) adopts the g6370 pool
revision (ai-research/G6370_POOL_DISTINCTNESS.md); set once, then kept:
  admission    a new checkpoint enters the history pool by its symmetric KL to its nearest member on
               a rolling probe of about 2048 of the run's own learner decisions (a quarter replaced every
               25 iterations by draws from 5 iterations; no cotton-exploration tables), not on the fixed
               IL positions; threshold 10 x the pool's own median KL per iteration (half after 30
               iterations without a new member).
  strength     when nothing enters, a top-3 checkpoint of the latest PL fit (not in the pool, never
               evicted) may enter at half the threshold.
  IL           the IL member leaves the history pool; 25 scored members.

--pool-trim (at a committed admission boundary, after --pool-revision) adopts the g6430 pool
revision (ai-research/G6430_POOL_TRIM.md); set once, then kept:
  v4           the v4 rule-bot member leaves the history pool; its ordinary tables stay retired.
  capacity     18 scored members (population 2 recent + 16); the pool's own eviction rule removes
               the extra members once, at the resume, on the current probe.
  protection   members in the top 3 of the latest PL fit are never evicted.

--pool-cap-24 (at a committed admission boundary, after --pool-trim) adopts the g6690 pool
revision (ai-research/G6690_POOL_CAP_24.md); set once, then kept:
  capacity     up to 24 scored members (population 2 recent + 22); nothing added or removed at
               adoption; the pool grows by its own admissions, evicting nothing until full.

--ppg-floor-125 (at a committed generation, after --g6670-revision) adopts the g6806 PPG floor
revision (ai-research/G6806_PPG_FLOOR_EIGHTH.md); set once, then kept:
  PPG floor    value_phase.beta_clone_min .25 -> .125; the restored beta is set to .125 once (KL
               trips, Adams, RNG, replay and cadence kept).

--ppg-floor-25 (at a committed generation, after --ppg-floor-125) adopts the g7010 PPG floor
revision (ai-research/G7010_PPG_FLOOR_QUARTER.md); set once, then kept:
  PPG floor    value_phase.beta_clone_min .125 -> .25; the restored beta is set to .25 once (KL
               trips, Adams, RNG, replay and cadence kept).

--teacher-cotton-off (at a committed generation, after the g7119 restart) adopts the g7272 teacher
cotton revision (ai-research/G7272_TEACHER_COTTON_OFF.md); set once, then kept:
  cotton       no teacher table, training or held-out, plays with cotton exploration (was 1 in 10
               of each at .15); the teacher buffer, its identity and the teacher beta are kept.

--ppg-floor-125-clip-24 (at a committed generation, after --ppg-floor-25) adopts the g7770 PPG
revision (ai-research/G7770_PPG_FLOOR_AND_CLIP.md); set once, then kept:
  PPG floor    value_phase.beta_clone_min .25 -> .125; the restored beta is set to .125 once (KL
               trips, Adams, RNG, replay and cadence kept).
  PPG clip     3.0 -> 2.4, the PPG Adam moments rescaled once from the last 30 committed PPG
               phases' logged norms.

--ppg-floor-1875 (at a committed generation, after --ppg-floor-125-clip-24) adopts the g7979 PPG
floor revision (ai-research/G7979_PPG_FLOOR_THREE_SIXTEENTHS.md); set once, then kept:
  PPG floor    value_phase.beta_clone_min .125 -> .1875; the restored beta is set to .1875 once (KL
               trips, Adams, RNG, replay and cadence kept).

--ppg-clip-30-entropy-0008 (at a committed generation, after the g8136 restart) adopts the g8564
revision (ai-research/G8564_PPG_CLIP_AND_ENTROPY.md); set once, then kept:
  PPG clip     3.1 -> 3.0; the PPG Adam is kept without a rescale (the fit's factors are .9997
               and .9990).
  Entropy      the PPO entropy weight of every group .001 -> .0008 from the next generation; the
               completed anneal, its progress and reward steps are kept.

--readmit-top3-entropy-00064 (at a committed generation, after the g8564 revision) adopts the g8994
revision (ai-research/G8994_POOL_READMIT_ENTROPY_GPU_CAP.md); set once, then kept:
  Pool         the history pool's strength route admits a PL top-3 checkpoint even if it was
               evicted before; its distinctness check and the eviction rule are unchanged.
  Entropy      the PPO entropy weight of every group .0008 -> .00064 from the next generation (a
               second coefficient step; the g8564 step and the completed anneal are kept).

--entropy-0005 (at a committed generation, after the g8994 revision) adopts the g9403 revision
(ai-research/G9403_ENTROPY_AND_SOFT_WEIGHT.md); set once, then kept:
  Entropy      the PPO entropy weight of every group .00064 -> .0005 from the next generation (a
               third coefficient step; the earlier steps and the completed anneal are kept).
The same request's soft head weight 3 -> 4.5 is --soft-policy-weight 4.5 (4.5 added to the
reviewed weights).

--pl-80-checkpoints-192-games (at a committed generation, after the g9403 revision) adopts the g9680
revision (ai-research/training/generation-notes/g8000-g9999/G9680_PL_CHECKPOINTS_80.md); set once,
then kept:
  PL rating    the latest 80 rated checkpoints are kept and used (was 64); rating opponents and
               the history pool's PL top 3 come from them. Nothing retires until 80 are kept.
  Slot games   192 main games per rating slot (48 setups, was 32): the g1290 baseline keeps its
               32 games, the 64 added go to history opponents, 12 per slot (was 8).
  PL fit       the latest 61,440 rated games (was 40,960).

--teacher-beta-eta-005 (at a committed generation, after the g9680 revision) adopts the g9966
revision (ai-research/training/generation-notes/g8000-g9999/G9966_TEACHER_BETA_ETA.md); set once,
then kept:
  Teacher beta the adaptive teacher beta moves .05 of the way to its desired value per iteration
               (was .1); rho .9, the share target and the saved controller state are kept.

--teacher-beta-rho-095 (at a committed generation, after the g9966 revision) adopts the g10336
revision (the same note, section g10336); set once, then kept:
  Teacher beta the adaptive teacher beta's norm averages keep .95 of their last value per
               iteration (was .9); the saved controller state is kept.

--gpu-memory-cap-gib N (any call; default no cap) caps the trainer's reserved GPU memory at N GiB,
never below the 8 GiB training floor; the optional device rows fit themselves under the cap.
"""
import importlib.util
from pathlib import Path

RUN = 'artifacts/step5/joint7-v11-2-g1190-restart-2'


def main():
    path = Path(__file__).with_name('continue-rust-g1491.py')
    spec = importlib.util.spec_from_file_location('rust_g1491_continuation', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.main(run=RUN, teacher_fast=96, description=__doc__, share_target_required=True)


if __name__ == '__main__':
    main()
