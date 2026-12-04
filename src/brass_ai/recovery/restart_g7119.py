"""Prepare the g7119 restart in place (scripts/continue-rust-g6190.py --restart-g6890; doc ai-research/G7119_RESTART.md).

The user's request of 2026-12-01: the g6190 run continues from its imported rated checkpoint source-generation-006890
(g6890 of the g4970 run), as its next generation g7119. One call at committed g7118 writes generation-7119.pt and
state.json (the old state kept as state-before-restart-g7119.json), then deletes the old buffers' files:

* the weights, the soft head (with its own small Adam) and the era heads (the local-scoring companion, with its
  Adams) are the source checkpoint's, moved to g7119 without training;
* new PPO and PPG Adam, with the moot one-time rescale receipts (training_revision_g6190.fresh_adam_receipts); the
  PPO warm-up and LR controller start again, PPG beta at its floor; the GAE table activations are kept;
* every buffer empty and rebuilt: PPG replay and critic data, the teacher labels, the search-value games and their
  label ages (clean_buffers deletes their files afterwards);
* the teacher beta 0.020 (the user's value), with its adaptive state, qualification and seed cursor kept;
* the run's own state for the rest, moved to g7119: history, games, seeds, ratings, exploration, the IL-KL limit,
  the v4 share gate and the backend record (rebound to the new recipe, as restart_g6190.bound_backend);
* the history pool: the source checkpoint leaves, the eviction rule trims it to 16, PFSP rates restart from the
  prior, and later own checkpoints form a new line for the admission threshold (pool_distinctness.restart);
* the recipe of training_revision_g7119.
"""
import copy

from brass_ai.bank import read
from brass_ai.learning.contracts import digest, project_path, require
from brass_ai.step5.league import write_json

CONTRACT = 'restart-g7119-preparation/1.0.0'
BACKUP = 'state-before-restart-g{generation}.json'
CLEANUP_CONTRACT = 'restart-buffer-cleanup-g7119/1.0.0'
CLEANUP_RECEIPT = 'buffers-removed-g7119.json'
STATE_KEY = 'g7119_restart'


def _snapshot(root, state):
    """The source rating snapshot: its rating receipt and file, or the pool member's copy in this run."""
    import torch
    from . import training_revision_g7119 as g7119
    agent = state['ratings']['agents'].get(g7119.SOURCE_NAME)
    require(agent is not None and agent['kind'] == 'model' and 'imported_from' in agent
            and agent['checkpoint']['generation'] == g7119.SOURCE_GENERATION,
            f'{g7119.SOURCE_NAME} is not a kept imported rated checkpoint of this run')
    ref = agent['checkpoint']
    member = next((m for m in state['quality_pool']['members'] if m['model_id'] == ref['model_id']), None)
    paths = [ref['path']] + ([member['path']] if member is not None and 'path' in member else [])
    path = next((p for p in paths if project_path(root, p).is_file()), None)
    require(path is not None, f'The {g7119.SOURCE_NAME} weights are gone')
    raw = torch.load(project_path(root, path), map_location='cpu', weights_only=True)
    require(raw['model_id'] == ref['model_id'] and raw['optimizer'] is None and raw['step'] == g7119.SOURCE_GENERATION,
            f'{path} is not the {g7119.SOURCE_NAME} rating snapshot')
    return agent, path, raw


WARMUPS = ('warmup', 'rail_end_warmup')  # the era heads' own warm-up and, from g4770, the restored Rail-end heads'


def move_companion(saved, generation, learner):
    """The source's era-head companion moved from its own generation `learner` to `generation` with no fitting in
    between: its generation, age and every warm-up record's generation stamp move (branch_restart.rollback_companion
    moves only `warmup`; the v3 heads also carry `rail_end_warmup`). Heads, Adams, counters and the replacement record
    stay as they are."""
    from . import local_scoring_warmup as warmup
    from .local_scoring_auxiliary import bundle_id
    result = {k: v for k, v in saved.items() if k != 'identity'}
    require(saved['identity'] == bundle_id(result) and saved['generation'] == learner < generation,
            "The era heads are not the source generation's own")
    result.update(generation=generation, age=generation - saved['origin']['generation'])
    for key in WARMUPS:
        if key in result:
            warmup.validate(saved[key], saved['config'], learner)
            result[key] = warmup.validate(dict(saved[key], generation=generation), saved['config'], generation)
    return dict(result, identity=bundle_id(result))


def verify(root, state, raw, model):
    """The resume's own checks of the built checkpoint against the new state, before anything is written: the PFSP
    pool and its digest, exploration, the IL-KL limit, the teacher payload and soft head, the search-value stamp, the
    era heads and their initialization receipt, and the backend binding."""
    from brass_ai.rust_backend.lab_backend import validate_state as validate_backend
    from . import exploration as explore
    from . import quality_pool
    from . import training_revision_g3423 as g3423
    from .il_kl_limit import validate_state as validate_limit
    from .local_scoring_auxiliary import Companion, accepted_warmup, verify_initialization
    from .search_value_iteration import stamp
    from .soft_policy import SoftPolicy
    config = state['signature']['config']; training = raw['training']; generation = state['iteration']
    require(raw['step'] == generation, 'Restart checkpoint step differs')
    pool = state['quality_pool']
    quality_pool.validate_state(pool, pool['config'], generation)
    require(quality_pool.state_digest(pool) == training['quality_pool_digest'], 'Restart pool digest differs')
    explore.restore(config, state, training.get('exploration'))
    validate_limit(state['il_kl_limit'], config['il_kl_limit'], generation)
    require(training['il_kl_limit'] == state['il_kl_limit'], 'Restart IL-KL state differs')
    teacher = training['teacher_phase']
    require(teacher == state['teacher_phase'] and teacher['generation'] == generation
            and teacher['teacher_seed_cursor'] == state['teacher_seed_cursor'], 'Restart teacher payload differs')
    SoftPolicy(model, g3423.settings(config), teacher['soft_policy'], generation=generation)
    require(stamp(training['search_value']) == state['search_value'] and training['search_value']['generation'] == generation,
            'Restart search-value payload differs')
    options = config['local_scoring_auxiliary']
    Companion(model, options, raw=raw, generation=generation)
    if accepted_warmup(options): verify_initialization(state, raw, options)
    validate_backend(state, raw)


def prepare(root, run, generation):
    """Write generation-(generation+1).pt and the new state.json at committed `generation`. Returns (state, summary)."""
    import torch
    from brass_ai.learning.batching import model_id
    from brass_ai.learning.utility_model import UtilityConfig, UtilityNet
    from . import entropy_schedule as anneal
    from . import training_revision_g6190 as g6190
    from . import training_revision_g7119 as g7119
    from .branch_restart import ppg_state, ppo_optimizer
    from .il_kl_limit import validate_state as validate_limit
    from .pool_distinctness import restart as restart_pool
    from .quality_pool import state_digest
    from .ratings import receipt
    from .restart_g6190 import bound_backend, execution, stamp_adam
    from .retention import active, run_lock, update_population
    from .search_value_iteration import stamp
    from .soft_policy import carry
    from .teacher_phase_config import buffer_identity

    state_path = run / 'state.json'
    require(not active(run), 'The run is training; stop it before preparing the restart')
    with run_lock(run):
        state = read(state_path)
        config = state['signature']['config']
        require(state['iteration'] == generation and not g7119.applied(config) and STATE_KEY not in state,
                f'The g7119 restart is prepared once, at committed g{generation}')
        target = generation + 1
        agent, path, snapshot = _snapshot(root, state)
        last = state['history'][-1]
        require(last['generation'] == generation and state['resume'][-1] == last, 'The committed checkpoint differs')
        current = torch.load(project_path(root, last['path']), map_location='cpu', weights_only=True)
        require(current['model_id'] == last['model_id'] and current['step'] == generation,
                f'{last["path"]} is not the committed g{generation} checkpoint')
        require(snapshot['format'] == current['format'] and snapshot['compatibility'] == current['compatibility'],
                'The source checkpoint has another model format or architecture')
        saved, training = snapshot['training'], current['training']
        require(all('search_value_head' not in t for t in (saved, training)), 'A checkpoint still has the search-value head')
        require(training.get('teacher_phase') == state['teacher_phase'] and training.get('exploration') == state['exploration']
                and training.get('il_kl_limit') == state['il_kl_limit']
                and stamp(training['search_value']) == state['search_value'],
                'The committed checkpoint and state.json differ')
        source = dict(run=agent['imported_from']['run'], name=g7119.SOURCE_NAME, generation=g7119.SOURCE_GENERATION,
                      model_id=snapshot['model_id'], checkpoint=path)

        signature = copy.deepcopy(state['signature'])
        new = g7119.configure(config, target, source=source)
        signature['config'] = new
        backend = bound_backend(state, new)
        model = UtilityNet(UtilityConfig.from_dict(snapshot['model_config']))
        model.load_state_dict(snapshot['state_dict'], strict=True)
        require(model_id(model, contracts=snapshot['compatibility']) == snapshot['model_id'],
                'The source weights differ from their model id')

        # New PPO and PPG Adam; the GAE table activations that had qualified stay on (as restart_g6190).
        receipts = g6190.fresh_adam_receipts(new, target)
        phases = ppg_state(new, model, target, gate=None)
        stamp_adam(phases['optimizer'], receipts['ppg'])
        gate = state['recent_training'][-1]['actor']['gae']['gate']
        gae = phases['gae']
        gae['stage_origin'] = min(gate['stage_origin'], target)
        for table, metrics in gate['table_gate'].items():
            if metrics.get('enabled') and metrics['origin'] <= target:
                gae['table_enabled'][table] = True
                gae['table_origins'][table] = metrics['origin']
        optimizer = stamp_adam(ppo_optimizer(new, model), receipts['ppo'])

        # The pool: the source leaves, the eviction rule trims to 16, PFSP rates from the prior.
        pool, pool_receipt = restart_pool(root, state['quality_pool'], new['opponent_pool'], target, state['games_done'],
            state['ratings'], source=snapshot['model_id'],
            reason=f'The learner restarts from {g7119.SOURCE_NAME} at g{target} (user request of 2026-12-01)')

        # Teacher: the source soft head, empty labels, beta 0.020 (adaptive state and qualification kept).
        teacher = copy.deepcopy(state['teacher_phase'])
        soft = saved['teacher_phase']['soft_policy']
        require(soft['settings_sha256'] == digest(new['soft_policy']),
                "The source soft head's settings stamp differs from the restart's soft block")
        teacher['soft_policy'] = carry(soft, target)
        teacher['buffer'] = dict(teacher['buffer'], receipts=[], retired=[], identity=buffer_identity(new))
        weight = teacher['weight']
        beta_before = weight['beta']
        weight['beta'] = g7119.TEACHER_BETA
        if weight.get('adaptive_beta') is not None:
            weight['adaptive_beta']['beta'] = g7119.TEACHER_BETA
        teacher['generation'] = target

        # Search-value games and label ages empty (the head was cut at g6191).
        search = copy.deepcopy(training['search_value'])
        search.update(generation=target, buffer=dict(search['buffer'], receipts=[], retired=[]), label_ages=[])

        # Run-level state moved to the restart generation without an iteration in between.
        exploration = copy.deepcopy(state['exploration'])
        exploration['generation'] = target
        if anneal.KEY in exploration:
            exploration[anneal.KEY]['last_generation'] = target
            anneal.validate_state(anneal.seal(exploration[anneal.KEY]), target)
        limit = copy.deepcopy(state['il_kl_limit'])
        limit['last_generation'] = target
        validate_limit(limit, new['il_kl_limit'], target)
        require(all(saved['local_scoring_auxiliary'][k] == training['local_scoring_auxiliary'][k]
                    for k in ('config', 'origin', 'seed', 'contract', 'head_sha256')),
                'The source era heads have another configuration, origin or seed')
        companion = move_companion(saved['local_scoring_auxiliary'], target, learner=g7119.SOURCE_GENERATION)

        checkpoint = dict(current, model_config=snapshot['model_config'], model_id=snapshot['model_id'],
                          state_dict=snapshot['state_dict'], optimizer=optimizer, step=target)
        payload = {k: v for k, v in training.items() if k not in ('evidence', 'utility_calibration')}
        payload.update(parent=saved.get('parent'), signature=digest(signature), teacher_phase=teacher,
                       search_value=search, exploration=exploration, il_kl_limit=limit, local_scoring_auxiliary=companion,
                       actor_value_phases=phases, quality_pool_digest=state_digest(pool), native_backend=backend,
                       native_backend_execution=execution())
        if saved.get('utility_calibration') is not None: payload['utility_calibration'] = saved['utility_calibration']
        checkpoint['training'] = payload
        preview = dict(state, signature=signature, iteration=target, exploration=exploration, il_kl_limit=limit,
                       native_backend=backend, teacher_phase=teacher, search_value=stamp(search), quality_pool=pool)
        preview.pop('native_backend_switch', None)
        verify(root, preview, checkpoint, model)
        output = run / f'generation-{target:04d}.pt'
        temporary = output.with_suffix('.pt.tmp')
        try:
            torch.save(checkpoint, temporary)
            temporary.replace(output)
        finally:
            temporary.unlink(missing_ok=True)
        entry = dict(receipt(root, output), generation=target, model_id=snapshot['model_id'])

        backup = run / BACKUP.format(generation=target)
        backup.write_bytes(state_path.read_bytes())
        record = dict(contract=CONTRACT, generation=target, source=source, previous_checkpoint=copy.deepcopy(last),
                      backup=backup.relative_to(root).as_posix(), teacher_beta=dict(before=beta_before, after=g7119.TEACHER_BETA),
                      adam_receipts={phase: sorted(r) for phase, r in receipts.items()}, opponent_pool=pool_receipt)
        state.pop('native_backend_switch', None)
        state.update(signature=signature, iteration=target, history=state['history'] + [entry], recent_training=[],
                     exploration=exploration, il_kl_limit=limit, native_backend=backend, teacher_phase=teacher,
                     search_value=stamp(search), quality_pool=pool, **{STATE_KEY: record})
        update_population(root, run, state, new['population'])
        write_json(state_path, state, compact=True)
    summary = dict(run=run.relative_to(root).as_posix(), generation=target, source=source, beta_before=beta_before,
                   beta=g7119.TEACHER_BETA, soft_weight=new['soft_policy']['weight'], pool=pool_receipt,
                   population=len(state['population']), checkpoint=entry['path'], backup=record['backup'])
    return state, summary


def clean_buffers(root, run):
    """The user's request: the run's own replay buffers (teacher labels, search-value games, PPG replay and value
    caches) go once the restart state is written, which references none of them. Only before the first iteration
    after the restart; a file that another run's control file pins is kept. The receipt (.retention/CLEANUP_RECEIPT)
    records what was removed. Returns a summary, or None when there is nothing to do."""
    from . import training_revision_g7119 as g7119
    return clean_restart_buffers(root, run, g7119, CLEANUP_CONTRACT, CLEANUP_RECEIPT)


def clean_restart_buffers(root, run, revision, contract, name):
    """clean_buffers for the restart of recipe module `revision` (g7119, g8031), with its receipt `name` under
    .retention. A file pinned by another run's control file or by an explicit pins.json (the run's own included) is
    kept."""
    import os
    from .restart_g6190 import BUFFERS
    from .retention import references, run_lock, safe
    path = safe(run, run / '.retention' / name)
    if path.exists() and read(path)['status'] == 'done': return None
    with run_lock(run):
        state = read(run / 'state.json')
        config = state['signature']['config']
        if not revision.applied(config): return None
        own = run.relative_to(root).as_posix() + '/'
        if state['iteration'] != config[revision.KEY]['from_generation'] or state['recent_training']:
            # Trained since the restart: its new buffer files are mixed in, so nothing is removed here.
            receipt = dict(contract=contract, run=own[:-1], generation=state['iteration'], status='done',
                           skipped='the run trained after the restart before this cleanup ran', folders={})
            write_json(path, receipt)
            return dict(receipt=path.relative_to(root).as_posix(), skipped=receipt['skipped'], removed_files=0,
                        removed_bytes=0, kept_pinned=0, folders={})
        require(not state['teacher_phase']['buffer']['receipts'] and not state['teacher_phase']['buffer']['retired'],
                'The restart state still references teacher labels')
        pins = {}
        for file, reason in references(root, run).items():
            # Pinned by another run's control file, or by a pins.json (g7536: other tools pin this run's files there).
            if not reason.rsplit(' ', 1)[-1].startswith(own) or reason.startswith('explicit pin '):
                pins[os.path.normcase(str(file))] = reason
        receipt = dict(contract=contract, run=own[:-1], generation=state['iteration'], status='running', folders={})
        write_json(path, receipt)
        for name in BUFFERS:
            folder = safe(run, run / name)
            entry = dict(files=0, bytes=0, kept_pinned={})
            if folder.exists():
                for file in sorted(p for p in folder.rglob('*') if p.is_file() or p.is_symlink()):
                    reason = pins.get(os.path.normcase(str(file)))
                    if reason is not None:
                        entry['kept_pinned'][file.relative_to(root).as_posix()] = reason
                        continue
                    entry['bytes'] += file.lstat().st_size; entry['files'] += 1; file.unlink()
                for directory in sorted((p for p in folder.rglob('*') if p.is_dir()), key=lambda p: -len(p.parts)):
                    if not any(directory.iterdir()): directory.rmdir()
            receipt['folders'][name] = entry
            write_json(path, receipt)
        receipt['status'] = 'done'
        write_json(path, receipt)
    return dict(receipt=path.relative_to(root).as_posix(),
                removed_files=sum(e['files'] for e in receipt['folders'].values()),
                removed_bytes=sum(e['bytes'] for e in receipt['folders'].values()),
                kept_pinned=sum(len(e['kept_pinned']) for e in receipt['folders'].values()),
                folders={n: dict(files=e['files'], bytes=e['bytes'], kept_pinned=len(e['kept_pinned']))
                         for n, e in receipt['folders'].items()})
