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
"""

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path('artifacts/step5/joint7-v11-2-g4970-rail025-soft8-beta0.02')
RUN = Path('artifacts/step5/joint7-v11-2-g6190-soft8-unmasked')
GENERATION = 6190
CHECKPOINT = (SOURCE / 'population' / 'weights-aa7c4d33aa9c7ad788b021a6d5dddb9340b38d207a8ace37150981805eafc589'
              '-aux-e811f852274b1d85.pt').as_posix()
sys.path.insert(0, str(ROOT / 'src'))


def main():
    from brass_ai.bank import read
    from brass_ai.recovery.restart_g6190 import clean_source_buffers, prepare, rebind_backend, repair_panel_progress

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--expected-generation', type=int, default=GENERATION)
    parser.add_argument('--iterations', type=int, default=10)
    parser.add_argument('--share-target', type=float, help='Defaults to the current share target in this run')
    parser.add_argument('--workers', type=int, default=64)
    parser.add_argument('--soft-policy-weight', type=float, choices=(2., 4., 6., 8., 10., 12., 16.),
                        help="The soft head's weight x beta from this committed generation; defaults to the weight in "
                             'force in this run (8 from the restart)')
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
    args = parser.parse_args()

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
    # The user's request: the g4970 run will not be continued; its own replay buffers go (once, after preparation).
    cleaned = clean_source_buffers(ROOT, ROOT / SOURCE, run)
    if cleaned is not None:
        folders = ', '.join('%s %d' % (name, item['files']) for name, item in cleaned['folders'].items())
        print(f"Removed the replay buffers of {SOURCE.as_posix()}: {cleaned['removed_files']} files, "
              f"{cleaned['removed_bytes'] / 2**30:.2f} GiB ({folders}); {cleaned['kept_pinned']} kept (pinned by "
              f"another run). Receipt: {cleaned['receipt']}", flush=True)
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
    ], cwd=ROOT)


if __name__ == '__main__':
    sys.exit(main())
