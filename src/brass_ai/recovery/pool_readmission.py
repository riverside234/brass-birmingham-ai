"""Re-admit a rated checkpoint to the history pool at a committed generation (scripts/continue-rust-g6190.py
--readmit-g6890; doc ai-research/G7160_SOURCE_READMISSION.md).

The user's request of 2026-12-01 at g7160: source-generation-006890, the g7119 restart's source (removed from the pool
then, since the learner started from its weights), joins the history pool again, with the capacity kept at 16. One
call at committed generation G, before the trainer starts:

* the checkpoint's probabilities on the committed distinctness probe are computed once (one load and forward pass)
  and stored beside the members' (store_values; chunks stored during its earlier membership are kept);
* pool_distinctness.readmit admits it at the PFSP prior; when the pool is full, the unchanged eviction rule (PL top-3
  protected) removes one member first;
* state.json gets the new pool, the record (KEY) and the population (the weights copied into this run's population
  as at any admission's commit); the old state is kept as BACKUP.

The committed checkpoint still binds the old pool digest, so a resume replays the readmission from the backup and the
stored files (replayed, called from resume.prepare_opponent_pool) until the next commit binds the new pool.
"""
import copy
import json

from brass_ai.bank import read
from brass_ai.learning.contracts import project_path, require
from brass_ai.step5.league import write_json

CONTRACT = 'pool-readmission/1.0.0'
KEY = 'pool_readmissions'
BACKUP = 'state-before-readmission-g{generation}.json'


def records(state, checkpoint=None):
    """The run's readmission records (only those on committed `checkpoint`, when given)."""
    return [r for r in state.get(KEY, []) if checkpoint is None or r['checkpoint'] == checkpoint]


def store_values(root, pool, checkpoint, update, device=None):
    """`checkpoint`'s probabilities on the pool's committed probe, stored per chunk once. Returns the number of chunks
    that had none stored (0: nothing loaded)."""
    from . import pool_distinctness as D
    chunks = pool['distinctness']['probe']['chunks']; probe = D.probe_for(root, chunks)
    model_id = checkpoint['model_id']
    missing = sum(not (D._chunk_directory(root, c) / 'members' / (model_id + '.npz')).is_file() for c in chunks)
    if not missing: return 0
    if device is None:
        import torch
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    D.save_values(root, chunks, probe, model_id, D.model_values(root, checkpoint, probe, device, update))
    return missing


def prepare(root, run, generation, *, name, reason, device=None):
    """Re-admit rated checkpoint `name` at committed `generation`, once per committed checkpoint. Returns
    (state, summary)."""
    from . import pool_distinctness as D
    from .retention import active, run_lock, update_population
    state_path = run / 'state.json'
    require(not active(run), 'The run is training; stop it before the readmission')
    with run_lock(run):
        state = read(state_path)
        last = state['history'][-1]
        require(state['iteration'] == generation == last['generation'] and state['resume'][-1] == last,
                f'The readmission runs at committed g{generation}')
        require(not records(state, last), f'A readmission is already prepared at committed g{generation}')
        config = state['signature']['config']
        agent = state['ratings']['agents'].get(name)
        require(agent is not None and agent['kind'] == 'model', f'{name} is not a rated model checkpoint of this run')
        require(project_path(root, agent['checkpoint']['path']).is_file(),
                f"The {name} weights are gone ({agent['checkpoint']['path']})")
        computed = store_values(root, state['quality_pool'], agent['checkpoint'], config['update'], device)
        pool, receipt = D.readmit(root, run, state['quality_pool'], generation, state['games_done'], state['ratings'],
                                  name=name, reason=reason)
        backup = run / BACKUP.format(generation=generation)
        if backup.exists(): require(read(backup) == state, f'{backup.name} differs from the committed state')
        else: backup.write_bytes(state_path.read_bytes())
        record = dict(contract=CONTRACT, generation=generation, name=name, reason=reason, checkpoint=copy.deepcopy(last),
                      backup=backup.name, probe_chunks_computed=computed, opponent_pool=receipt)
        state['quality_pool'] = pool
        state[KEY] = state.get(KEY, []) + [record]
        update_population(root, run, state, config['population'])
        write_json(state_path, state, compact=True)
    return state, dict(run=run.relative_to(root).as_posix(), generation=generation, name=name, pool=receipt,
                       probe_chunks_computed=computed, population=len(state['population']),
                       backup=backup.relative_to(root).as_posix())


def replayed(root, run, state, bound, actual):
    """resume.prepare_opponent_pool: True when this run's readmission on the committed checkpoint turns the pool that
    checkpoint binds (`bound`) into the state's pool (`actual`), replayed from its backup and the stored files;
    False when there is none on this checkpoint."""
    from . import pool_distinctness as D
    from .quality_pool import state_digest
    from .retention import safe
    found = records(state, state['history'][-1])
    if not found: return False
    require(len(found) == 1, 'Two readmissions on one committed checkpoint')
    record = found[0]; receipt = record['opponent_pool']
    require(receipt['from_digest'] == bound and receipt['to_digest'] == actual,
            'Opponent pool state differs from the committed checkpoint and its readmission')
    backup = read(safe(run, run / record['backup']))
    require(state_digest(backup['quality_pool']) == bound and backup['history'][-1] == record['checkpoint']
            and (backup['iteration'], backup['games_done']) == (state['iteration'], state['games_done']),
            'Readmission backup differs')
    pool, again = D.readmit(root, run, backup['quality_pool'], record['generation'], backup['games_done'],
                            backup['ratings'], name=record['name'], reason=record['reason'])
    require(json.loads(json.dumps(again)) == receipt and state_digest(pool) == actual,
            'The pool readmission cannot be reproduced')
    return True
