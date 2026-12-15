#!/usr/bin/env python3
"""Start a separate lab run at g6190 of the g4970 run, or continue it from its last commit.

The first call (--expected-generation 6190, no run yet) prepares the run from the g6190 rating snapshot
(brass_ai.recovery.restart_g6190): new PPO and PPG Adam, every buffer empty and rebuilt, the teacher beta as committed
at g6190, the g4970 run's current opponent pool plus g6630 and its rated checkpoints, and its current recipe with the soft head rolled
back to weight 8 over all legal actions (training_revision_g6190). Then the g4970 run's own replay buffers (teacher
labels, search-value games, PPG replay and value caches) are deleted; it will not be continued. Later calls continue
the new run like scripts/continue-rust-g4970.py.

--pool-revision (once, at a committed admission boundary; the user's request at g6370) adopts the g6370 pool
revision (ai-research/G6370_POOL_DISTINCTNESS.md): history-pool admission by self-play distinctness and PL strength
instead of the KL on the fixed IL positions, and no IL member in the pool. It is kept afterwards without the flag.

--pool-trim (once, at a committed admission boundary after --pool-revision; the user's request at g6430) adopts the
g6430 pool revision (ai-research/G6430_POOL_TRIM.md): v4 leaves the history pool, the pool holds 18 scored members
(the extra ones removed once by the pool's eviction rule) and its PL top-3 members are never evicted. Kept afterwards
without the flag.

--pool-cap-24 (once, at a committed admission boundary after --pool-trim; the user's request at g6690) adopts the
g6690 pool revision (ai-research/G6690_POOL_CAP_24.md): the history pool holds up to 24 scored members again and
grows by its own admissions. Kept afterwards without the flag.

--ppg-floor-125 (once; the user's request at g6806) adopts the g6806 PPG floor revision
(ai-research/G6806_PPG_FLOOR_EIGHTH.md): PPG beta floor .25 -> .125 and beta set to .125 at that resume. Kept
afterwards without the flag.

--ppg-floor-25 (once, after --ppg-floor-125; the user's request at g7010) adopts the g7010 PPG floor revision
(ai-research/G7010_PPG_FLOOR_QUARTER.md): PPG beta floor .125 -> .25 and beta set to .25 at that resume. Kept
afterwards without the flag.

--restart-g6890 (once, with --expected-generation 7118; the user's request of 2026-12-01) restarts this run in place
from its imported rated checkpoint source-generation-006890 (ai-research/G7119_RESTART.md,
brass_ai.recovery.restart_g7119): generation 7119 is those weights with new PPO and PPG Adam, empty buffers (their
files deleted), teacher beta 0.020, the source's soft head at weight 4 with its visited-only targets, teacher cotton
tables 1 in 10 at .15, PPO clip 5.9, and a 16-member history pool with PFSP power 3 (training_revision_g7119).
Training then continues from g7119. Later calls leave the flag out.

--readmit-g6890 (once, at the committed generation given by --expected-generation; the user's request at g7160)
re-admits source-generation-006890 to the history pool (ai-research/G7160_SOURCE_READMISSION.md,
brass_ai.recovery.pool_readmission) before the trainer starts: its probabilities on the committed probe are computed
once, it joins at the PFSP prior, and when the pool is full the eviction rule (PL top-3 protected) removes one member,
so the pool stays at 16. Later calls leave the flag out.

--teacher-cotton-off (once, at the committed generation given by --expected-generation; the user's request at g7272)
adopts the g7272 teacher cotton revision (ai-research/G7272_TEACHER_COTTON_OFF.md): no teacher search table, training
or held-out, plays with cotton exploration (the g7119 restart had 1 in 10 of each). The teacher buffer and beta are
kept. Kept afterwards without the flag.

--ppg-floor-125-clip-24 (once, at the committed generation given by --expected-generation; the user's request at
g7770) adopts the g7770 PPG revision (ai-research/G7770_PPG_FLOOR_AND_CLIP.md): PPG beta floor .25 -> .125 with beta
set to .125 at that resume, and PPG clip 3.0 -> 2.4 with the PPG Adam moments rescaled once. Kept afterwards without
the flag.

--ppg-floor-1875 (once, at the committed generation given by --expected-generation; the user's request at g7979)
adopts the g7979 PPG floor revision (ai-research/G7979_PPG_FLOOR_THREE_SIXTEENTHS.md): PPG beta floor .125 -> .1875
with beta set to .1875 at that resume. Kept afterwards without the flag.

--restart-g7570 (once, with --expected-generation 8030; the user's request of 2026-12-03) restarts this run in place
from its own rated checkpoint generation-007570 (ai-research/G8031_RESTART.md, brass_ai.recovery.restart_g8031):
generation 8031 is those weights (with their soft head and era heads) with new PPO Adam (warm-up, the committed LR
multiplier) and new PPG Adam, empty buffers (their files deleted), the PPG beta floor .25 (training_revision_g8031)
and the teacher beta .010 in the first restart iteration and .015 in the second, then the adaptive controller. The
source checkpoint leaves the history pool. Training then continues from g8031. Later calls leave the flag out.

--restart-g8136 (once, with --expected-generation 8135; the user's request of 2026-12-04) restarts this run in place
again from generation-007570 (ai-research/G8136_RESTART.md, brass_ai.recovery.restart_g8136): generation 8136 is those
weights with new PPO and PPG Adam and empty buffers (their files deleted), as at g8031, with the PPG clip 3.1 and the
soft weight 3 (training_revision_g8136), and the teacher beta .024 in the first restart iteration and .030 in the
second, then the adaptive controller. generation-007570 joins the history pool in place of generation-008110. Training
then continues from g8136. Later calls leave the flag out.

--ppg-clip-30-entropy-0008 (once, at the committed generation given by --expected-generation; the user's request at
g8564) adopts the g8564 revision (ai-research/G8564_PPG_CLIP_AND_ENTROPY.md): PPG clip 3.1 -> 3.0 with the PPG Adam
kept (no rescale), and the PPO entropy weight of every group .001 -> .0008 from the next generation. Kept afterwards
without the flag.

--readmit-top3-entropy-00064 (once, at the committed generation given by --expected-generation; the user's request at
g8994) adopts the g8994 revision (ai-research/G8994_POOL_READMIT_ENTROPY_GPU_CAP.md): the history pool's strength
route admits a top-3 checkpoint of the latest PL fit even if it was evicted before, and the PPO entropy weight of
every group .0008 -> .00064 from the next generation. Kept afterwards without the flag.

--entropy-0005 (once, at the committed generation given by --expected-generation; the user's request at g9403) adopts
the g9403 revision (ai-research/G9403_ENTROPY_AND_SOFT_WEIGHT.md): the PPO entropy weight of every group .00064 ->
.0005 from the next generation. Kept afterwards without the flag. The same request's soft head weight 3 -> 4.5 is
--soft-policy-weight 4.5 at that generation; later calls keep the run's weight without it.

--pl-80-checkpoints-192-games (once, at the committed generation given by --expected-generation; the user's request at g9680)
adopts the g9680 revision (ai-research/training/generation-notes/g8000-g9999/G9680_PL_CHECKPOINTS_80.md): the PL
rating keeps the latest 80 rated checkpoints (was 64), so rating opponents and the history pool's PL top 3 come from
up to 80. Nothing retires until 80 are kept; the window fills one rating slot at a time. A rating slot plays 192 main
games (48 setups, was 128): the g1290 baseline keeps its 32 games and the 64 added go to history opponents, 12 per
slot (was 8). The PL fit reads the latest 61,440 rated games (was 40,960). Kept afterwards without the flag.

--teacher-beta-eta-005 (once, at the committed generation given by --expected-generation; the user's request at g9966)
adopts the g9966 revision (ai-research/training/generation-notes/g8000-g9999/G9966_TEACHER_BETA_ETA.md): the adaptive
teacher beta moves .05 of the way to its desired value per iteration (was .1), so its iteration-to-iteration changes
are about a third smaller. rho .9, the share target and the saved controller state are kept. Kept afterwards without
the flag.

--teacher-beta-rho-095 (once, at the committed generation given by --expected-generation; the user's request at g10336)
adopts the g10336 revision (the same note, section g10336): the adaptive teacher beta's norm averages keep .95 of
their last value per iteration (was .9), over the g9966 step .05. The share target and the saved controller state are
kept. Kept afterwards without the flag.

--gpu-memory-cap-gib N (any call; default no cap) caps the trainer's reserved GPU memory at N GiB for that call,
never below the 8 GiB training floor. Pass it on every call that should be capped.
"""

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path('artifacts/step5/joint7-v11-2-g4970-rail025-soft8-beta0.02')
RUN = Path('artifacts/step5/joint7-v11-2-g6190-soft8-unmasked')
GENERATION = 6190
RESTART_AT = 7118  # --restart-g6890: the committed generation the g7119 restart follows
RESTART_G7570_AT = 8030  # --restart-g7570: the committed generation the g8031 restart follows
RESTART_G8136_AT = 8135  # --restart-g8136: the committed generation the g8136 restart follows
CHECKPOINT = (SOURCE / 'population' / 'weights-aa7c4d33aa9c7ad788b021a6d5dddb9340b38d207a8ace37150981805eafc589'
              '-aux-e811f852274b1d85.pt').as_posix()
sys.path.insert(0, str(ROOT / 'src'))


def restart_g6890(args, run, state):
    """--restart-g6890: prepare the g7119 restart at committed g7118 (once), and continue from g7119."""
    from brass_ai.learning.contracts import require
    from brass_ai.recovery import training_revision_g7119 as g7119
    from brass_ai.recovery.restart_g7119 import prepare as prepare_restart
    config = state['signature']['config']
    if g7119.applied(config):
        restarted = config[g7119.KEY]['from_generation']
        require(state['iteration'] == restarted and not state['recent_training'],
                f'The g7119 restart is prepared and has trained; continue with --expected-generation '
                f"{state['iteration']} and without --restart-g6890")
        print(f'The g7119 restart is already prepared; continuing from g{restarted}.', flush=True)
    else:
        require(args.expected_generation == state['iteration'] == RESTART_AT,
                f'--restart-g6890 runs once, at committed g{RESTART_AT} (--expected-generation {RESTART_AT})')
        state, summary = prepare_restart(ROOT, run, args.expected_generation)
        pool = summary['pool']
        print(f"Prepared the g7119 restart of {summary['run']} from {summary['source']['name']} "
              f"(model {summary['source']['model_id'][:12]}, {summary['source']['checkpoint']}): {summary['checkpoint']}; "
              f"new PPO/PPG Adam, empty buffers, teacher beta {summary['beta_before']:.4g} -> {summary['beta']:.4g}, "
              f"soft weight {summary['soft_weight']:g} on visited actions; pool {pool['members']} members "
              f"(source removed, {len(pool['trimmed'])} trimmed, protected {len(pool['protected'])}, PFSP power "
              f"{pool['weighting_power']['after']}, rates from the prior). State backup: {summary['backup']}", flush=True)
        for row in pool['trimmed']:
            print(f"  trimmed g{row['generation']} ({row['model_id'][:12]}): x_hat {row['x_hat']:.3f}, nearest KL "
                  f"{row['nearest_kl']:.4f}", flush=True)
    args.expected_generation = state['iteration']
    return state


def restart_g7570(args, run, state):
    """--restart-g7570: prepare the g8031 restart at committed g8030 (once), and continue from g8031."""
    from brass_ai.learning.contracts import require
    from brass_ai.recovery import training_revision_g8031 as g8031
    from brass_ai.recovery.restart_g8031 import prepare as prepare_restart
    config = state['signature']['config']
    if g8031.applied(config):
        restarted = config[g8031.KEY]['from_generation']
        require(state['iteration'] == restarted and not state['recent_training'],
                f'The g8031 restart is prepared and has trained; continue with --expected-generation '
                f"{state['iteration']} and without --restart-g7570")
        print(f'The g8031 restart is already prepared; continuing from g{restarted}.', flush=True)
    else:
        require(args.expected_generation == state['iteration'] == RESTART_G7570_AT,
                f'--restart-g7570 runs once, at committed g{RESTART_G7570_AT} (--expected-generation {RESTART_G7570_AT})')
        state, summary = prepare_restart(ROOT, run, args.expected_generation)
        pool = summary['pool']
        print(f"Prepared the g8031 restart of {summary['run']} from {summary['source']['name']} "
              f"(model {summary['source']['model_id'][:12]}, {summary['source']['checkpoint']}): {summary['checkpoint']}; "
              f"new PPO Adam (LR multiplier {summary['ppo_lr_multiplier']:g} after the warm-up) and PPG Adam (beta "
              f"{summary['ppg_beta']:g}, floor {summary['ppg_floor']:g}), empty buffers, teacher beta "
              f"{summary['beta_before']:.4g} -> {summary['warmup'][0]:g} (then {summary['warmup'][1]:g} in the second "
              f"iteration); pool {pool['members']} members (source removed, {len(pool['trimmed'])} trimmed, protected "
              f"{len(pool['protected'])}, rates from the prior). State backup: {summary['backup']}", flush=True)
        for row in pool['trimmed']:
            print(f"  trimmed g{row['generation']} ({row['model_id'][:12]}): x_hat {row['x_hat']:.3f}, nearest KL "
                  f"{row['nearest_kl']:.4f}", flush=True)
    args.expected_generation = state['iteration']
    return state


def restart_g8136(args, run, state):
    """--restart-g8136: prepare the g8136 restart at committed g8135 (once), and continue from g8136."""
    from brass_ai.learning.contracts import require
    from brass_ai.recovery import training_revision_g8136 as g8136
    from brass_ai.recovery.restart_g8136 import prepare as prepare_restart
    config = state['signature']['config']
    if g8136.applied(config):
        restarted = config[g8136.KEY]['from_generation']
        require(state['iteration'] == restarted and not state['recent_training'],
                f'The g8136 restart is prepared and has trained; continue with --expected-generation '
                f"{state['iteration']} and without --restart-g8136")
        print(f'The g8136 restart is already prepared; continuing from g{restarted}.', flush=True)
    else:
        require(args.expected_generation == state['iteration'] == RESTART_G8136_AT,
                f'--restart-g8136 runs once, at committed g{RESTART_G8136_AT} (--expected-generation {RESTART_G8136_AT})')
        state, summary = prepare_restart(ROOT, run, args.expected_generation)
        pool = summary['pool']
        print(f"Prepared the g8136 restart of {summary['run']} from {summary['source']['name']} "
              f"(model {summary['source']['model_id'][:12]}, {summary['source']['checkpoint']}): {summary['checkpoint']}; "
              f"new PPO Adam (LR multiplier {summary['ppo_lr_multiplier']:g} after the warm-up) and PPG Adam (beta "
              f"{summary['ppg_beta']:g}, floor {summary['ppg_floor']:g}, clip {summary['ppg_grad_clip']['before']:g} -> "
              f"{summary['ppg_grad_clip']['after']:g}), soft weight {summary['soft_weight']['before']:g} -> "
              f"{summary['soft_weight']['after']:g}, empty buffers, teacher beta {summary['beta_before']:.4g} -> "
              f"{summary['warmup'][0]:g} (then {summary['warmup'][1]:g} in the second iteration); pool {pool['members']} "
              f"members (g{pool['admitted']['generation']} in, minimum KL {pool['admitted']['minimum_kl']:.4f}; "
              f"g{pool['removed']['generation']} out, x_hat {pool['removed']['x_hat']:.3f}; rates from the prior). "
              f"State backup: {summary['backup']}", flush=True)
    args.expected_generation = state['iteration']
    return state


def readmit_g6890(args, run, state):
    """--readmit-g6890: re-admit source-generation-006890 to the history pool at this committed generation (once)."""
    from brass_ai.learning.contracts import require
    from brass_ai.recovery import pool_readmission as readmission
    from brass_ai.recovery import training_revision_g7119 as g7119
    name = g7119.SOURCE_NAME
    done = [r for r in readmission.records(state) if r['name'] == name]
    if done and done[-1]['checkpoint'] == state['history'][-1]:
        print(f"{name} is already re-admitted at g{done[-1]['generation']}; continuing.", flush=True)
        return state
    require(not done, f"{name} was re-admitted at g{done[-1]['generation'] if done else 0}; continue without "
                      '--readmit-g6890')
    require(args.expected_generation == state['iteration'],
            f"--readmit-g6890 runs at the committed generation (--expected-generation {state['iteration']})")
    state, summary = readmission.prepare(ROOT, run, state['iteration'], name=name,
        reason=f"The user's request at g{state['iteration']} (2026-12-01): the g7119 restart's source rejoins the history pool")
    pool = summary['pool']; admitted = pool['admitted']; evicted = pool['evicted']
    print(f"Re-admitted {name} (model {admitted['model_id'][:12]}, pool generation {admitted['generation']}) to the "
          f"history pool at g{summary['generation']}: PFSP prior, nearest member KL {admitted['minimum_kl']:.4f} "
          f"(line {admitted['nearest'][0]}, g{admitted['nearest'][1]}); probe chunks computed "
          f"{summary['probe_chunks_computed']}; " + (
          f"evicted g{evicted['generation']} ({evicted['model_id'][:12]}, x_hat {evicted['x_hat']:.3f}, nearest KL "
          f"{evicted['nearest_kl']:.4f})" if evicted else 'nothing evicted') +
          f"; {pool['members']} members (cap {pool['capacity']}, protected {len(pool['protected'])}). "
          f"State backup: {summary['backup']}", flush=True)
    return state


def main():
    from brass_ai.bank import read
    from brass_ai.recovery.restart_g6190 import clean_source_buffers, prepare, rebind_backend, repair_panel_progress

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--expected-generation', type=int, default=GENERATION)
    parser.add_argument('--iterations', type=int, default=10)
    parser.add_argument('--share-target', type=float, help='Defaults to the current share target in this run')
    parser.add_argument('--workers', type=int, default=64)
    parser.add_argument('--soft-policy-weight', type=float, choices=(2., 3., 4., 4.5, 5., 6., 8., 10., 12., 16.),
                        help="The soft head's weight x beta from this committed generation; defaults to the weight in "
                             'force in this run (8 from the g6190 restart, 4 from the g7119 restart, 3 from the g8136 '
                             'restart, 4.5 from g9403)')
    parser.add_argument('--pool-revision', action='store_true',
                        help='Adopt the g6370 pool revision at this committed admission boundary (set once, then kept)')
    parser.add_argument('--pool-trim', action='store_true',
                        help='Adopt the g6430 pool revision at this committed admission boundary (set once, then kept)')
    parser.add_argument('--pool-cap-24', action='store_true',
                        help='Adopt the g6690 pool revision (history-pool cap 24) at this committed admission boundary')
    parser.add_argument('--ppg-floor-125', action='store_true',
                        help='Adopt the g6806 PPG floor revision (floor .125, beta set to .125 once) at this generation')
    parser.add_argument('--ppg-floor-25', action='store_true',
                        help='Adopt the g7010 PPG floor revision (floor .25, beta set to .25 once) at this generation')
    parser.add_argument('--restart-g6890', action='store_true',
                        help='Restart this run in place from source-generation-006890 as g7119 (once, at committed g7118)')
    parser.add_argument('--restart-g7570', action='store_true',
                        help='Restart this run in place from its own generation-007570 as g8031 (once, at committed g8030)')
    parser.add_argument('--restart-g8136', action='store_true',
                        help='Restart this run in place again from its own generation-007570 as g8136 (once, at '
                             'committed g8135)')
    parser.add_argument('--readmit-g6890', action='store_true',
                        help='Re-admit source-generation-006890 to the history pool at this committed generation (once)')
    parser.add_argument('--teacher-cotton-off', action='store_true',
                        help='Adopt the g7272 teacher cotton revision (no cotton tables, training or held-out) at this '
                             'committed generation (once, then kept)')
    parser.add_argument('--ppg-floor-125-clip-24', action='store_true',
                        help='Adopt the g7770 PPG revision (floor .125 with beta set to .125 once; PPG clip 2.4 with '
                             'the PPG Adam rescaled once) at this committed generation (once, then kept)')
    parser.add_argument('--ppg-floor-1875', action='store_true',
                        help='Adopt the g7979 PPG floor revision (floor .1875, beta set to .1875 once) at this '
                             'committed generation (once, then kept)')
    parser.add_argument('--ppg-clip-30-entropy-0008', action='store_true',
                        help='Adopt the g8564 revision (PPG clip 3.0 with the PPG Adam kept; PPO entropy weight .0008 '
                             'from the next generation) at this committed generation (once, then kept)')
    parser.add_argument('--readmit-top3-entropy-00064', action='store_true',
                        help='Adopt the g8994 revision (the pool readmits evicted top-3 checkpoints; PPO entropy weight '
                             '.00064 from the next generation) at this committed generation (once, then kept)')
    parser.add_argument('--entropy-0005', action='store_true',
                        help='Adopt the g9403 revision (PPO entropy weight .0005 from the next generation) at this '
                             'committed generation (once, then kept)')
    parser.add_argument('--pl-80-checkpoints-192-games', action='store_true',
                        help='Adopt the g9680 revision (the PL rating keeps the latest 80 rated checkpoints, was 64; '
                             '192 main games and 12 history opponents per slot, was 128 and 8; PL fit over the latest '
                             '61,440 games, was 40,960) at this committed generation (once, then kept)')
    parser.add_argument('--teacher-beta-eta-005', action='store_true',
                        help='Adopt the g9966 revision (the adaptive teacher beta step eta .05, was .1) at this '
                             'committed generation (once, then kept)')
    parser.add_argument('--teacher-beta-rho-095', action='store_true',
                        help='Adopt the g10336 revision (the adaptive teacher beta norm averages rho .95, was .9) at '
                             'this committed generation (once, then kept)')
    parser.add_argument('--gpu-memory-cap-gib', type=float,
                        help="Cap the trainer's reserved GPU memory at this many GiB for this call (default: no cap; "
                             'never below the 8 GiB training floor)')
    args = parser.parse_args()
    if args.gpu_memory_cap_gib is not None and not args.gpu_memory_cap_gib > 0:
        parser.error('--gpu-memory-cap-gib expects a positive number of GiB')

    run = ROOT / RUN
    state_path = run / 'state.json'
    if args.expected_generation == GENERATION and not state_path.is_file():
        state, summary = prepare(ROOT, ROOT / SOURCE, run, GENERATION, CHECKPOINT)
        rated = summary['ratings']
        print(f"Prepared {summary['run']} from the g{GENERATION} rating snapshot of {summary['source']} "
              f"(model {summary['model_id'][:12]}): new PPO/PPG Adam, empty buffers, teacher beta "
              f"{summary['beta']:.4g}, soft weight {summary['soft_weight']:g} over all legal actions; pool of "
              f"{summary['pool']} models ({summary['imported_pool_members']} imported from after g{GENERATION}, and "
              f"g{summary['pool_added']['generation']} added, minimum KL {summary['pool_added']['minimum_kl']:.4f}); "
              f"{summary['rated_checkpoints']} rated checkpoints kept ({rated['imported_checkpoints']} imported, with "
              f"{rated['imported_games']} games), {summary['retired_checkpoints']} retired.", flush=True)
    else:
        # A run prepared before the fix carried the g6190 snapshot's backend record (bound to the g6190 recipe).
        rebound = rebind_backend(ROOT, ROOT / SOURCE, run)
        if rebound is not None:
            print(f"Rebound the backend record of {RUN.as_posix()} to its recipe ({rebound['checkpoint']} rewritten).",
                  flush=True)
        state = repair_panel_progress(ROOT, run, read(state_path))
        if args.restart_g6890:
            state = restart_g6890(args, run, state)
        if args.restart_g7570:
            state = restart_g7570(args, run, state)
        if args.restart_g8136:
            state = restart_g8136(args, run, state)
        if args.readmit_g6890:
            state = readmit_g6890(args, run, state)
    # The user's request: the g4970 run will not be continued; its own replay buffers go (once, after preparation).
    cleaned = clean_source_buffers(ROOT, ROOT / SOURCE, run)
    if cleaned is not None:
        folders = ', '.join('%s %d' % (name, item['files']) for name, item in cleaned['folders'].items())
        print(f"Removed the replay buffers of {SOURCE.as_posix()}: {cleaned['removed_files']} files, "
              f"{cleaned['removed_bytes'] / 2**30:.2f} GiB ({folders}); {cleaned['kept_pinned']} kept (pinned by "
              f"another run). Receipt: {cleaned['receipt']}", flush=True)
    # The user's request at g7118: the run's own replay buffers go once the g7119 restart state is written.
    from brass_ai.recovery.restart_g7119 import clean_buffers
    removed = clean_buffers(ROOT, run)
    if removed is not None:
        if removed.get('skipped'):
            print(f"Kept the replay buffers of {RUN.as_posix()}: {removed['skipped']}. Receipt: {removed['receipt']}",
                  flush=True)
        else:
            folders = ', '.join('%s %d' % (name, item['files']) for name, item in removed['folders'].items())
            print(f"Removed the replay buffers of {RUN.as_posix()} before the g7119 restart's first iteration: "
                  f"{removed['removed_files']} files, {removed['removed_bytes'] / 2**30:.2f} GiB ({folders}); "
                  f"{removed['kept_pinned']} kept (pinned by another run). Receipt: {removed['receipt']}", flush=True)
    # The user's request at g8030: the run's own replay buffers go once the g8031 restart state is written.
    from brass_ai.recovery.restart_g8031 import clean_buffers as clean_g8031_buffers
    removed = clean_g8031_buffers(ROOT, run)
    if removed is not None:
        if removed.get('skipped'):
            print(f"Kept the replay buffers of {RUN.as_posix()}: {removed['skipped']}. Receipt: {removed['receipt']}",
                  flush=True)
        else:
            folders = ', '.join('%s %d' % (name, item['files']) for name, item in removed['folders'].items())
            print(f"Removed the replay buffers of {RUN.as_posix()} before the g8031 restart's first iteration: "
                  f"{removed['removed_files']} files, {removed['removed_bytes'] / 2**30:.2f} GiB ({folders}); "
                  f"{removed['kept_pinned']} kept (pinned). Receipt: {removed['receipt']}", flush=True)
    # The user's request at g8135: the run's own replay buffers go once the g8136 restart state is written.
    from brass_ai.recovery.restart_g8136 import clean_buffers as clean_g8136_buffers
    removed = clean_g8136_buffers(ROOT, run)
    if removed is not None:
        if removed.get('skipped'):
            print(f"Kept the replay buffers of {RUN.as_posix()}: {removed['skipped']}. Receipt: {removed['receipt']}",
                  flush=True)
        else:
            folders = ', '.join('%s %d' % (name, item['files']) for name, item in removed['folders'].items())
            print(f"Removed the replay buffers of {RUN.as_posix()} before the g8136 restart's first iteration: "
                  f"{removed['removed_files']} files, {removed['removed_bytes'] / 2**30:.2f} GiB ({folders}); "
                  f"{removed['kept_pinned']} kept (pinned). Receipt: {removed['receipt']}", flush=True)
    config = state['signature']['config']
    share = args.share_target if args.share_target is not None else config['teacher_phase']['term']['share_target']
    weight = args.soft_policy_weight if args.soft_policy_weight is not None else config['soft_policy']['weight']
    # g6547: not subprocess.call, which SIGKILLs the child a quarter second after Ctrl-C and orphans its trainer.
    from brass_ai.step5.exit_guard import call
    return call([
        sys.executable, str(ROOT / 'scripts' / 'continue-rust-g1190-restart-2.py'),
        '--run', RUN.as_posix(), '--expected-generation', str(args.expected_generation),
        '--iterations', str(args.iterations), '--share-target', str(share), '--workers', str(args.workers),
        '--rail-end-weight', '0.25', '--soft-policy-weight', f'{weight:g}',
        *(['--pool-revision'] if args.pool_revision else []),
        *(['--pool-trim'] if args.pool_trim else []),
        *(['--pool-cap-24'] if args.pool_cap_24 else []),
        *(['--ppg-floor-125'] if args.ppg_floor_125 else []),
        *(['--ppg-floor-25'] if args.ppg_floor_25 else []),
        *(['--teacher-cotton-off'] if args.teacher_cotton_off else []),
        *(['--ppg-floor-125-clip-24'] if args.ppg_floor_125_clip_24 else []),
        *(['--ppg-floor-1875'] if args.ppg_floor_1875 else []),
        *(['--ppg-clip-30-entropy-0008'] if args.ppg_clip_30_entropy_0008 else []),
        *(['--readmit-top3-entropy-00064'] if args.readmit_top3_entropy_00064 else []),
        *(['--entropy-0005'] if args.entropy_0005 else []),
        *(['--pl-80-checkpoints-192-games'] if args.pl_80_checkpoints_192_games else []),
        *(['--teacher-beta-eta-005'] if args.teacher_beta_eta_005 else []),
        *(['--teacher-beta-rho-095'] if args.teacher_beta_rho_095 else []),
        *(['--gpu-memory-cap-gib', f'{args.gpu_memory_cap_gib:g}'] if args.gpu_memory_cap_gib is not None else []),
    ], cwd=ROOT)


if __name__ == '__main__':
    sys.exit(main())
