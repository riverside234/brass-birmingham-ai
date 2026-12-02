"""g7536: the weights a run trains with, inside its own folder (the user's request of 2026-12-02).

At g7536 the run's live state named 20 weights files in two other runs: the rated checkpoints carried over from the
g6190 restart's source run (joint7-v11-2-g4970-rail025-soft8-beta0.02/population) and the generation-0 and
trained-start baselines with the run's original seed (joint7-v11-2-g1190-restart-3/population, seed). Rating slots
load them every 20 iterations, so the run depended on those folders staying intact.

Each trainer start, after the startup rating slots (so no slot is open) and before the first iteration:

1. find the weights receipts ({path, sha256} of a .pt file) in the live state that name a file under artifacts/ but
   outside this run: the rating agents, the origin seed, the population, the opponent-pool members, the anchors and
   champions. Records of the run's history (history, resume, source transitions, the pool's events, the native
   backend's adoption record, the signature) are never touched;
2. place each one in this run's population/ folder under its own file name: a hard link where the file system
   allows it, else a copy, with its sha256 checked (an identical file already there is reused; a different one
   with that name leaves that reference where it is, reported);
3. back the state up once (configuration-history/run-imports-gNNNN/state-before.json), point every live reference
   to the old path at the new one, and write the state; a receipt lists every move
   (.retention/imported-dependencies.json).

The source files are not changed or removed. In population/, the imported files follow the rule for the run's own
rated weights: the scheduled cleanup removes one once nothing in the state names it (a retired rating agent).
Nothing outside artifacts/ moves: the shared Rust backend builds and receipts, the training/ opponent banks and the
legacy v4 runtime are infrastructure, not run data.
"""
import os
import shutil
import time
from pathlib import Path

from brass_ai.bank import read, sha
from brass_ai.learning.contracts import project_path, require
from brass_ai.step5.league import write_json

CONTRACT = 'run-imports/1.0.0'
RECEIPT = 'imported-dependencies.json'
# Live parts of the state; anything else (history, resume, source_transitions, machine_transfer, signature,
# native_backend, recent_training, imitation, the pool's events) is a record and keeps its paths.
LIVE = ('ratings', 'temperature_ratings', 'origin', 'population', 'evaluation_anchor', 'champion', 'champion_mix',
        'policy_anchor')


def _receipts(value, found):
    if isinstance(value, dict):
        path = value.get('path')
        if type(path) is str and type(value.get('sha256')) is str and path.endswith('.pt'): found.append(value)
        for item in value.values(): _receipts(item, found)
    elif isinstance(value, list):
        for item in value: _receipts(item, found)
    return found


def live_receipts(state):
    """Every weights receipt in the live parts of the state (the pool's members, not its events)."""
    found = []
    for key in LIVE: _receipts(state.get(key), found)
    return _receipts((state.get('quality_pool') or {}).get('members'), found)


def _outside(root, run, path):
    """A weights path under artifacts/ that is not inside the run (a path this project cannot resolve stays put)."""
    try:
        resolved = project_path(root, path)
    except ValueError:
        return False
    return resolved.is_relative_to(root / 'artifacts') and not resolved.is_relative_to(run)


def _rewrite(value, moves):
    if isinstance(value, dict):
        for key, item in value.items():
            if type(item) is str and item in moves: value[key] = moves[item]
            else: _rewrite(item, moves)
    elif isinstance(value, list):
        for index, item in enumerate(value):
            if type(item) is str and item in moves: value[index] = moves[item]
            else: _rewrite(item, moves)


def _place(source, destination, expected):
    """Hard-link (or copy) an immutable file and check its bytes (branch_restart.place); 'linked' or 'copied'."""
    from .branch_restart import place
    place(source, destination, expected)
    try:
        linked = os.path.samefile(source, destination)
    except OSError:
        linked = False
    return 'linked' if linked else 'copied'


def import_dependencies(root, run, state):
    """Steps 1-3 above, on the trainer's in-memory state (also written to state.json); a summary for the console."""
    from .retention import owned, safe
    root, run = owned(root, run); began = time.perf_counter()
    expected = {}
    for receipt in live_receipts(state):
        if not _outside(root, run, receipt['path']): continue
        require(expected.setdefault(receipt['path'], receipt['sha256']) == receipt['sha256'],
                'One weights path with two receipts: ' + receipt['path'])
    summary = dict(contract=CONTRACT, generation=state.get('iteration'), imported=0, reused=0, left=[])
    if not expected: return dict(summary, seconds=time.perf_counter() - began)
    population = run / 'population'; moves = {}; entries = []
    for old, digest in sorted(expected.items()):
        destination = population / Path(old).name
        safe(run, destination)
        if destination.exists():
            if sha(destination) != digest:
                summary['left'].append(dict(path=old, reason='a different file with this name is in population/'))
                continue
            how = 'existing'; summary['reused'] += 1
        else:
            source = project_path(root, old)
            if not source.is_file():
                summary['left'].append(dict(path=old, reason='missing'))
                continue
            population.mkdir(parents=True, exist_ok=True)
            how = _place(source, destination, digest); summary['imported'] += 1
        new = destination.relative_to(root).as_posix(); moves[old] = new
        entries.append(dict(source=old, path=new, sha256=digest, placed=how))
    if moves:
        # A new run has no state.json before its first commit, which then writes the rewritten state.
        committed = (run / 'state.json').is_file()
        backup = run / 'configuration-history' / f'run-imports-g{state["iteration"]}' / 'state-before.json'
        if committed and not backup.exists():
            backup.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(run / 'state.json', backup)
        for key in LIVE: _rewrite(state.get(key), moves)
        _rewrite((state.get('quality_pool') or {}).get('members'), moves)
        if committed: write_json(run / 'state.json', state)
        receipt = safe(run, run / '.retention' / RECEIPT)
        log = read(receipt) if receipt.exists() else dict(contract=CONTRACT, imports=[])
        require(log.get('contract') == CONTRACT, 'Unknown run import receipt')
        log['imports'].append(dict(generation=state['iteration'], created=time.time(), entries=entries,
                                   left=summary['left'], backup=backup.relative_to(root).as_posix() if committed else None))
        write_json(receipt, log)
    return dict(summary, moved=len(moves), seconds=time.perf_counter() - began)
