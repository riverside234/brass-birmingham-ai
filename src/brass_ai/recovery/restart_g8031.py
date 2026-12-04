"""Prepare the g8031 restart in place (scripts/continue-rust-g6190.py --restart-g7570; doc ai-research/G8031_RESTART.md).

The user's request of 2026-12-03: the g6190 run continues from its own rated checkpoint generation-007570, as its next
generation g8031 after the committed g8030. One call at committed g8030 writes generation-8031.pt and state.json (the
old state kept as state-before-restart-g8031.json), then deletes the old buffers' files (clean_buffers):

* the weights, the soft head (with its own small Adam) and the era heads (the local-scoring companion, with its
  Adams) are the g7570 rating snapshot's, moved to g8031 without training (restart_g7119.move_companion);
* new PPO Adam with the committed PPO LR multiplier (it was also in force at g7570; branch_restart's rollback rule)
  and new PPG Adam at the recipe's .25 floor, with the moot one-time rescale receipts
  (training_revision_g6190.fresh_adam_receipts); the PPO warm-up starts again; the GAE table activations are kept;
* every buffer empty and rebuilt: PPG replay and critic data, the teacher labels, the search-value games and their
  label ages;
* the teacher beta .010 for the first restart iteration (.015 for the second: teacher_phase.prepare), with its
  adaptive state, qualification and seed cursor kept;
* the run's own state for the rest, moved to g8031: history, games, seeds, ratings, exploration, the IL-KL limit,
  the v4 share gate and the backend record (rebound to the new recipe, its teacher receipt to the .25 floor);
* the history pool: the source checkpoint leaves, PFSP rates restart from the prior, and later own checkpoints form
  a new line for the admission threshold (pool_distinctness.restart, label g8031);
* the recipe of training_revision_g8031: the g8030 recipe with the PPG floor .25.
"""
import copy
from types import SimpleNamespace

from brass_ai.bank import read
from brass_ai.learning.contracts import digest, project_path, require
from brass_ai.step5.league import write_json

CONTRACT = 'restart-g8031-preparation/1.0.0'
BACKUP = 'state-before-restart-g{generation}.json'
CLEANUP_CONTRACT = 'restart-buffer-cleanup-g8031/1.0.0'
CLEANUP_RECEIPT = 'buffers-removed-g8031.json'
STATE_KEY = 'g8031_restart'


def _snapshot(root, state, revision):
    """The source rating snapshot of this run named by recipe module `revision` (g8031, g8136: generation-007570): its
    rating receipt and file (also the pool member's file)."""
    import torch
    agent = state['ratings']['agents'].get(revision.SOURCE_NAME)
    require(agent is not None and agent['kind'] == 'model' and 'imported_from' not in agent
            and agent['checkpoint']['generation'] == revision.SOURCE_GENERATION,
            f'{revision.SOURCE_NAME} is not a kept rated checkpoint of this run')
    ref = agent['checkpoint']
    member = next((m for m in state['quality_pool']['members'] if m['model_id'] == ref['model_id']), None)
    paths = [ref['path']] + ([member['path']] if member is not None and 'path' in member else [])
    path = next((p for p in paths if project_path(root, p).is_file()), None)
    require(path is not None, f'The {revision.SOURCE_NAME} weights are gone')
    raw = torch.load(project_path(root, path), map_location='cpu', weights_only=True)
    require(raw['model_id'] == ref['model_id'] and raw['optimizer'] is None and raw['step'] == revision.SOURCE_GENERATION,
            f'{path} is not the {revision.SOURCE_NAME} rating snapshot')
    return agent, path, raw


def bound_backend(state, config):
    """The run's backend record bound to the restart recipe (restart_g6190.bound_backend), with the teacher activation
    receipt's stage schedule and PPG floor rebound as a reviewed transition rebinds them (lab_shadow_config.
    rebind_backend; teacher_search_retune): lab_teacher_activation.validate_backend checks the receipt's floor against
    value_phase.beta_clone_min, which the restart moves .1875 -> .25. The rest of the receipt (qualification, beta,
    tables, generation) stays."""
    from .restart_g6190 import bound_backend as rebound
    backend = rebound(state, config)
    options = config['teacher_phase']['search_value']
    if backend.get('teacher') is not None and 'schedule' in options:
        backend['teacher'] = dict(backend['teacher'], stage_schedule=digest(options['schedule']),
                                  ppg_beta_floor=config['value_phase']['beta_clone_min'])
    return backend


def committed_multiplier(checkpoint):
    """The PPO LR controller multiplier in force at the committed checkpoint."""
    from .lr_controller import KEY, validate_state
    groups = (checkpoint.get('optimizer') or {}).get('param_groups') or []
    require(len(groups) == 1 and KEY in groups[0], 'The committed checkpoint has no PPO LR controller')
    validate_state(groups[0][KEY])
    return float(groups[0][KEY]['multiplier'])


def _restart_pool(root, run, state, config, new, target, source):
    """g8031: the source leaves, the rule trims if over the cap (16), PFSP rates from the prior, a new line."""
    from . import training_revision_g8031 as g8031
    from .pool_distinctness import restart as restart_pool
    return restart_pool(root, state['quality_pool'], new['opponent_pool'], target, state['games_done'],
        state['ratings'], source=source, label='g8031',
        reason=f'The learner restarts from {g8031.SOURCE_NAME} at g{target} (user request of 2026-12-03)')


def _spec():
    from . import training_revision_g8031 as g8031
    return SimpleNamespace(revision=g8031, name='g8031', contract=CONTRACT, state_key=STATE_KEY, pool=_restart_pool,
                           extra=lambda config, new: {})


def prepare(root, run, generation):
    """Write generation-(generation+1).pt and the new state.json at committed `generation`. Returns (state, summary)."""
    return _prepare(root, run, generation, _spec())


def _prepare(root, run, generation, spec):
    """prepare for the in-place restart described by `spec` (g8031 here; restart_g8136): `revision` (its recipe
    module: SOURCE_NAME, SOURCE_GENERATION, TEACHER_BETA_WARMUP, applied, configure, teacher_beta), `name`,
    `contract`, `state_key`, `pool(root, run, state, config, new, target, source model id)` -> (pool, receipt), and
    `extra(config, new)`: more fields for the record and the summary."""
    import torch
    from brass_ai.learning.batching import model_id
    from brass_ai.learning.utility_model import UtilityConfig, UtilityNet
    from . import entropy_schedule as anneal
    from . import training_revision_g6190 as g6190
    from .branch_restart import ppg_state, ppo_optimizer
    from .il_kl_limit import validate_state as validate_limit
    from .quality_pool import state_digest
    from .ratings import receipt
    from .restart_g6190 import execution, stamp_adam
    from .restart_g7119 import move_companion, verify
    from .retention import active, run_lock, update_population
    from .search_value_iteration import stamp
    from .soft_policy import carry
    from .teacher_phase_config import buffer_identity
    from .training_revision_g3423 import previous_settings
    revision = spec.revision

    state_path = run / 'state.json'
    require(not active(run), 'The run is training; stop it before preparing the restart')
    with run_lock(run):
        state = read(state_path)
        config = state['signature']['config']
        require(state['iteration'] == generation and not revision.applied(config) and spec.state_key not in state,
                f'The {spec.name} restart is prepared once, at committed g{generation}')
        target = generation + 1
        agent, path, snapshot = _snapshot(root, state, revision)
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
        source = dict(name=revision.SOURCE_NAME, generation=revision.SOURCE_GENERATION, model_id=snapshot['model_id'],
                      checkpoint=path)

        signature = copy.deepcopy(state['signature'])
        new = revision.configure(config, target, source=source)
        signature['config'] = new
        backend = bound_backend(state, new)
        model = UtilityNet(UtilityConfig.from_dict(snapshot['model_config']))
        model.load_state_dict(snapshot['state_dict'], strict=True)
        require(model_id(model, contracts=snapshot['compatibility']) == snapshot['model_id'],
                'The source weights differ from their model id')

        # New PPO Adam (warm-up again, the committed LR multiplier) and PPG Adam (beta at the .25 floor); the GAE table
        # activations that had qualified stay on (as restart_g6190 and restart_g7119).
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
        multiplier = committed_multiplier(current)
        optimizer = stamp_adam(ppo_optimizer(new, model, multiplier), receipts['ppo'])

        # The pool (spec.pool): g8031, the source leaves; g8136, the user's swap.
        pool, pool_receipt = spec.pool(root, run, state, config, new, target, snapshot['model_id'])

        # Teacher: the source soft head, empty labels, the warm-up beta (adaptive state and qualification kept). A soft
        # weight changed at the restart (g8136) stamps the head under the block before the change, as at any change.
        teacher = copy.deepcopy(state['teacher_phase'])
        soft = saved['teacher_phase']['soft_policy']
        block = new['soft_policy']
        if block.get('weight_change', {}).get('generation') == target: block = previous_settings(block)
        require(soft['settings_sha256'] == digest(block),
                "The source soft head's settings stamp differs from the restart's soft block")
        teacher['soft_policy'] = carry(soft, target)
        teacher['buffer'] = dict(teacher['buffer'], receipts=[], retired=[], identity=buffer_identity(new))
        weight = teacher['weight']
        require(weight.get('adaptive_beta') is not None,
                f'The {spec.name} teacher beta warm-up needs the adaptive teacher beta')
        beta_before = weight['adaptive_beta']['beta']
        first = revision.teacher_beta(new, target)
        weight['beta'] = first; weight['adaptive_beta']['beta'] = first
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
        companion = move_companion(saved['local_scoring_auxiliary'], target, learner=revision.SOURCE_GENERATION)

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
        extra = spec.extra(config, new)
        record = dict(contract=spec.contract, generation=target, source=source, previous_checkpoint=copy.deepcopy(last),
                      backup=backup.relative_to(root).as_posix(),
                      teacher_beta=dict(before=beta_before, after=first, warmup=list(revision.TEACHER_BETA_WARMUP)),
                      ppo_lr_multiplier=multiplier, ppg_beta=phases['beta_clone'],
                      backend_ppg_floor=dict(before=(state['native_backend'].get('teacher') or {}).get('ppg_beta_floor'),
                                             after=(backend.get('teacher') or {}).get('ppg_beta_floor')),
                      adam_receipts={phase: sorted(r) for phase, r in receipts.items()}, opponent_pool=pool_receipt,
                      **extra)
        state.pop('native_backend_switch', None)
        state.update(signature=signature, iteration=target, history=state['history'] + [entry], recent_training=[],
                     exploration=exploration, il_kl_limit=limit, native_backend=backend, teacher_phase=teacher,
                     search_value=stamp(search), quality_pool=pool, **{spec.state_key: record})
        update_population(root, run, state, new['population'])
        write_json(state_path, state, compact=True)
    summary = dict(run=run.relative_to(root).as_posix(), generation=target, source=source, beta_before=beta_before,
                   beta=first, warmup=list(revision.TEACHER_BETA_WARMUP), ppg_floor=new['value_phase']['beta_clone_min'],
                   ppg_beta=phases['beta_clone'], ppo_lr_multiplier=multiplier, pool=pool_receipt,
                   population=len(state['population']), checkpoint=entry['path'], backup=record['backup'], **extra)
    return state, summary


def clean_buffers(root, run):
    """The user's request: the run's own replay buffers (teacher labels, search-value games, PPG replay and value
    caches) go once the g8031 restart state is written, which references none of them; only before the first
    iteration after the restart (restart_g7119.clean_restart_buffers). Returns a summary, or None."""
    from . import training_revision_g8031 as g8031
    from .restart_g7119 import clean_restart_buffers
    return clean_restart_buffers(root, run, g8031, CLEANUP_CONTRACT, CLEANUP_RECEIPT)
