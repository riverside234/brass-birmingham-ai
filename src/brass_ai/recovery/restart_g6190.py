"""Prepare the g6190 restart run (scripts/continue-rust-g6190.py; doc ai-research/G6190_RESTART.md).

Like the g4970 restart (scripts/continue-rust-g4970.py), a separate run starts from one rated generation of the source
run, from its retained rating snapshot (the committed checkpoint without the optimizer, the PPG phase and two
diagnostic payloads):

* new PPO and PPG Adam (the PPO warm-up and LR controller restart at the base rate), with the one-time clip
  rescale receipts of the recipe's revisions in their groups (training_revision_g6190.fresh_adam_receipts);
* every buffer empty, rebuilt from the new run's own iterations: PPG replay and critic data, the teacher labels,
  the search-value games (their rotating held-out set and the era heads' search-table pool) and their label ages;
* the teacher beta, its adaptive state and the teacher seed cursor as committed at that generation (the user kept
  beta at about 0.023);
* history and VP histories cut back to that generation;
* the source's current opponent pool and PL rating registry kept whole (the user's choice): pool members admitted
  later come in as imported members, and checkpoints rated later as source-generation-NNNNNN opponents with their
  games (restore_pool, restore_ratings); the pool members and the IL-KL probe are copied into the new run;
* the g6630 rating snapshot added to the pool (the user's hot fix; add_pool_member, with its probe computed);
* after preparation, the source's own replay buffers deleted (clean_source_buffers; it will not be continued);
* the recipe of the source run's latest commit, with the g6190 restart block (training_revision_g6190.configure).

The soft head (and its own small Adam), the era heads' companion and the paused search-value head come from the
snapshot. The search-value head is cut at the first iteration's PPG boundary (g6670), as at g6670.
"""
import copy
import json
from pathlib import Path
import shutil

from brass_ai.bank import read
from brass_ai.learning.contracts import digest, require
from brass_ai.step5.league import write_json

IMPORTED_CONTRACT = 'rating-import-g6190/1.0.0'


def copy_file(root, source, run, path):
    original = root / path
    destination = run / original.relative_to(source)
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(original, destination)
    return destination.relative_to(root).as_posix()


def restart_points(ratings, archive, config, generation):
    """PL point estimates at the restart, fitted like the slots fit (g6670: the latest 40,960 rated games and every
    agent in them), for the first new slot's opponent choice."""
    from .plackett_luce import IL, V4, fit
    from .rating_coverage import zero_agent
    from .ratings import known_agents, latest_games
    from .training_revision_g6670 import rating_window
    rated = [game for game in archive['games'] if game['kind'] == 'rating']
    window = rating_window(config)
    agents = ratings['agents']
    if window is not None:
        rated = latest_games(rated, window['games'])
        known = known_agents(ratings)
        agents = sorted({a for game in rated for a in game['agents']} | {IL, V4, zero_agent(config)})
        require(all(a in known for a in agents), 'A fitted PL agent is neither kept nor retired')
    fitted = fit(rated, agents, ratings['config'])
    theta = dict(zip(fitted['agents'], fitted['theta']))
    zero = theta[zero_agent(config)]
    scores = {name: dict(theta=value - zero, points=(value - zero) * ratings['config']['elo_scale'])
              for name, value in theta.items()}
    return dict(generation=generation, ratings=scores,
                fit=dict(games=len(rated), first_slot=rated[0]['slot'], last_slot=rated[-1]['slot'], agents=len(agents)))


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]


def restore_ratings(root, state, source, run, generation, config):
    """The source's rating registry as it is (the user kept all its rated checkpoints; the latest-64 rule goes on).
    Its checkpoints rated after `generation` are renamed source-generation-NNNNNN (rating_coverage.imported), so the
    new run's own generation-NNNNNN slots never meet them by name. Their games join the archive under the restart
    slot (each keeping its `source_slot`), so the window and the fit read them while the slot timeline goes on from
    `generation`. Slots up to `generation` stay as they were."""
    from .rating_coverage import IMPORTED
    from .ratings import known_agents, receipt
    ratings = state['ratings']
    source_name = source.relative_to(root).as_posix()
    rename = {name: IMPORTED + name for name, agent in ratings['agents'].items()
              if agent['kind'] == 'model' and agent['checkpoint']['generation'] > generation}
    rename.update({name: IMPORTED + name for name, entry in ratings.get('retired_agents', {}).items()
                   if entry['generation'] > generation})

    def origin(name):
        return dict(contract=IMPORTED_CONTRACT, run=source_name, name=name, history_through=state['iteration'])
    ratings['agents'] = {rename.get(name, name): dict(agent, imported_from=origin(name)) if name in rename else agent
                         for name, agent in ratings['agents'].items()}
    ratings['retired_agents'] = {rename.get(name, name): dict(entry, imported_from=origin(name)) if name in rename
                                 else entry for name, entry in ratings.get('retired_agents', {}).items()}
    archive = read(root / ratings['archive']['path'])
    require(any(slot['generation'] == generation for slot in archive['slots']),
            f'The g{generation} rating slot must be archived in the source run')
    later = [game for game in archive['games'] if game['slot'] > generation]
    for slot in ratings['slots']:
        if slot['generation'] > generation:
            later.extend(read_jsonl(root / slot['records']['path']))
    ratings['slots'] = [slot for slot in ratings['slots'] if slot['generation'] <= generation]
    for slot in ratings['slots']:
        for key in ('spec', 'records', 'report', 'panels', 'bootstrap'):
            slot[key]['path'] = copy_file(root, source, run, slot[key]['path'])
    imported_games = [dict(game, agents=[rename.get(a, a) for a in game['agents']], slot=generation,
                           source_slot=game['slot']) for game in later]
    known = known_agents(ratings)
    require(all(a in known for game in imported_games for a in game['agents']),
            'An imported rating game names an unknown agent')
    archive['slots'] = [slot for slot in archive['slots'] if slot['generation'] <= generation]
    archive['games'] = [game for game in archive['games'] if game['slot'] <= generation] + imported_games
    require(len({game['game_id'] for game in archive['games']}) == len(archive['games']), 'Rating archive repeats a game')
    ratings['panel_gates']['last_generation'] = (ratings['slots'] or archive['slots'])[-1]['generation']
    path = run / 'ratings' / f'history-{digest(archive)}.json'
    write_json(path, archive, compact=True)
    ratings['archive'] = receipt(root, path)
    summary = dict(imported_checkpoints=sum(new in ratings['agents'] for new in rename.values()),
                   imported_games=len(imported_games),
                   imported_slots=sorted({game['source_slot'] for game in imported_games}))
    if ratings['slots']:
        ratings['latest_report'] = ratings['slots'][-1]['report']
        return summary
    # The restart generation's slot report was compacted into the archive.
    points = restart_points(ratings, archive, config, generation)
    path = run / 'ratings' / 'restart-points.json'
    write_json(path, points, compact=True)
    ratings['latest_report'] = receipt(root, path)
    return dict(summary, restart_fit=points['fit'])


def restore_pool(root, state, source, run, generation, games_done, config):
    """Every member of the source's current pool (the user kept all of them). A member admitted after `generation`
    comes in as an imported member (fresh_selfplay's convention: local generation source_generation - history_through
    - 1, with imported_from), admitted at the restart. PFSP rates start from the prior, as in the g4970 restart.
    Returns the pool digest and the number of imported members."""
    from . import pfsp_pool, quality_pool
    from .fresh_selfplay import IMPORTED
    from .v4_history import bot
    pool = state['quality_pool']
    members = copy.deepcopy(pool['members'])
    prior = pfsp_pool.prior(pool['config'])
    through = state['iteration']
    imported = 0
    for member in members:
        member.update(prior)
        if bot(member):
            require(member['admitted_iteration'] <= generation, 'A v4 history member admitted after the restart')
            member['profile_seats'] = 0
            continue
        member['path'] = copy_file(root, source, run, member['path'])
        probe = member['probe']
        probe['path'] = copy_file(root, source, run, probe['path'])
        if member['admitted_iteration'] > generation:
            require('imported_from' not in member and 0 < member['generation'] <= through, 'Cannot import this pool member')
            g = member['generation']
            member.update(generation=g - through - 1, admitted_iteration=generation,
                          imported_from=dict(contract=IMPORTED, source_run=source.relative_to(root).as_posix(),
                                             source_generation=g, source_model_id=member['model_id'],
                                             history_through=through))
            imported += 1
    pool.update(generation=generation, games_done=games_done, members=members, health_window=[], planning=None,
                config=copy.deepcopy(config['opponent_pool']),  # g6190: one member more (the g6630 hot fix)
                events=[event for event in pool['events'] if event['generation'] <= generation])
    pfsp_pool.seal(pool)
    pfsp_pool.validate_state(pool, pool['config'], generation)
    state['population'] = [quality_pool.reference(m) for m in members if not bot(m)]
    state['evaluation_anchor'] = next(m for m in state['population'] if m['generation'] == 0)
    return quality_pool.state_digest(pool), imported


def add_pool_member(root, state, source, run, generation, config, added, probe_manifest):
    """The user's g6630 hot fix: the source's rating snapshot of generation `added` joins the pool as an imported
    member admitted at the restart (training_revision_g6190: the cap is one higher). It was never admitted there, so
    its novelty probe is computed here, on the run's fixed IL-KL probe, as an admission would (one CPU pass)."""
    import numpy as np
    from brass_ai.learning.checkpoint import load_checkpoint
    from . import pfsp_pool, quality_pool
    from .fresh_selfplay import IMPORTED
    from .il_kl_probe import Probe, semantic_hash
    from .rating_coverage import IMPORTED as RENAMED
    from .v4_history import bot
    pool = state['quality_pool']
    agent = state['ratings']['agents'].get(f'{RENAMED}generation-{added:06d}')
    require(agent is not None and agent['kind'] == 'model' and agent['checkpoint']['generation'] == added,
            f'g{added} is not a kept rated checkpoint of the source run')
    entry = copy.deepcopy(agent['checkpoint'])
    require(entry['model_id'] not in {m['model_id'] for m in pool['members']}, f'g{added} is already in the pool')
    entry['path'] = copy_file(root, source, run, entry['path'])
    model, raw = load_checkpoint(root / entry['path'])
    require(raw['model_id'] == entry['model_id'], f'The g{added} rating snapshot is not the rated model')
    metadata = read(probe_manifest)
    with np.load(root / metadata['cache']['path'], allow_pickle=False) as file:
        arrays = {k: file[k] for k in file.files}
    require(metadata['probe_hash'] == semantic_hash(metadata, arrays), 'Fixed IL probe semantic hash differs')
    probe = Probe(metadata, arrays, config['il_kl_limit'])
    values = probe.probabilities(model, config['update'])
    through = state['iteration']
    member = dict(quality_pool.reference(entry), generation=added - through - 1, admitted_iteration=generation,
                  imported_from=dict(contract=IMPORTED, source_run=source.relative_to(root).as_posix(),
                                     source_generation=added, source_model_id=entry['model_id'], history_through=through),
                  probe=quality_pool.cache_candidate(root, run, entry, values, probe),
                  admission_health=dict(ok=True, scope=f"The user's g6190 restart hot fix: g{added} added explicitly (it was "
                                                       "refused at its own admission for KL distinctness); new PFSP prior"),
                  **pfsp_pool.prior(pool['config']))
    pool['members'].append(member)
    pfsp_pool.seal(pool)
    pfsp_pool.validate_state(pool, pool['config'], generation)
    state['population'] = [quality_pool.reference(m) for m in pool['members'] if not bot(m)]
    others = {m['model_id']: quality_pool.cached(root, m, probe) for m in pool['members']
              if not bot(m) and m['model_id'] != entry['model_id']}
    floor = probe.config['probability_floor']
    distances = {m: quality_pool.mean_kl(v, values, probe.arrays['offsets'], floor) for m, v in others.items()}
    return dict(generation=added, model_id=entry['model_id'], minimum_kl=min(distances.values()),
                members=len(pool['members']))


BUFFERS = ('teacher-labels', 'search-values', '.ppg-eight-cache', '.ppg-value-cache')  # transfer_resume's replay buffers
CLEANUP_CONTRACT = 'source-buffer-cleanup-g6190/1.0.0'
CLEANUP_RECEIPT = 'source-buffers-removed-g6190.json'


def clean_source_buffers(root, source, run):
    """The user's request: the source run will not be continued, so its own replay buffers (teacher labels,
    search-value games, PPG replay and value caches) are deleted once the new run is prepared, which copied everything
    it needs. A file that a control file of another run still pins is kept. The receipt (source/.retention/
    CLEANUP_RECEIPT) records what was removed, and continue-rust-g4970.py refuses the source afterwards. Returns a
    summary, or None when it was already done."""
    import os
    from .retention import references, run_lock, safe
    path = safe(source, source / '.retention' / CLEANUP_RECEIPT)
    if path.exists() and read(path)['status'] == 'done': return None
    require((run / 'state.json').is_file(), 'The new run is not prepared yet')
    with run_lock(source):
        own = source.relative_to(root).as_posix() + '/'
        pins = {}
        for file, reason in references(root, source).items():
            if not reason.rsplit(' ', 1)[-1].startswith(own):  # pinned by another run's control file
                pins[os.path.normcase(str(file))] = reason
        receipt = dict(contract=CLEANUP_CONTRACT, run=run.relative_to(root).as_posix(), source=own[:-1],
                       status='running', folders={})
        write_json(path, receipt)
        for name in BUFFERS:
            folder = safe(source, source / name)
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
                if not any(folder.iterdir()): folder.rmdir()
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


def source_buffers_removed(source):
    """True once the g6190 restart deleted the source run's replay buffers (it cannot be continued)."""
    return (Path(source) / '.retention' / CLEANUP_RECEIPT).exists()


def stamp_adam(optimizer_state, receipts):
    """The fresh Adam state dict with the moot rescale receipts in its one group."""
    groups = optimizer_state['param_groups']
    require(len(groups) == 1 and not optimizer_state['state'], 'A restart stamps one new Adam group')
    groups[0].update(copy.deepcopy(receipts))
    return optimizer_state


def bound_backend(state, config):
    """The source's current backend record (the one its latest iteration ran under: qualified build, teacher receipt
    rebound by g6670) bound to the restart recipe. Not the snapshot's own record, which is bound to the g6190 recipe."""
    return dict(copy.deepcopy(state['native_backend']), config_sha256=digest(config))


def execution():
    from brass_ai.rust_backend.lab_replay_compat import execution as current
    return current()


def rebind_backend(root, source, run):
    """Repair a run prepared before bound_backend: rebind its backend record and checkpoint, before its first iteration.

    Returns None when the record is already bound, or once the run has trained: its later reviewed transitions (g6370
    onwards) rebind the record to their own recipe (lab_shadow_config.rebind_backend), so it no longer equals the
    source's and needs no repair."""
    import torch
    from .ratings import receipt
    from .retention import run_lock
    path = run / 'state.json'
    with run_lock(run):
        state = read(path)
        config = state['signature']['config']
        if state['recent_training'] or state['iteration'] != config['g6190_restart']['from_generation']:
            return None
        backend = bound_backend(read(source / 'state.json'), config)
        if state.get('native_backend') == backend:
            return None
        entry = state['history'][-1]
        require(not state['recent_training'] and state['resume'] == [entry] and
                entry['generation'] == state['iteration'] == config['g6190_restart']['from_generation'],
                'Only a restart run that has not trained yet can rebind its backend record')
        output = root / entry['path']
        checkpoint = torch.load(output, weights_only=True, map_location='cpu')
        require(checkpoint['model_id'] == entry['model_id'], 'The restart checkpoint differs from its history entry')
        checkpoint['training'].update(native_backend=backend, native_backend_execution=execution())
        temporary = output.with_suffix('.pt.tmp')
        try:
            torch.save(checkpoint, temporary)
            temporary.replace(output)
        finally:
            temporary.unlink(missing_ok=True)
        entry = dict(receipt(root, output), generation=entry['generation'], model_id=entry['model_id'])
        before = state['native_backend']
        state.update(native_backend=backend, history=[*state['history'][:-1], entry], resume=[entry])
        write_json(path, state, compact=True)
    return dict(checkpoint=entry['path'], config_bound=before['config_sha256'] == backend['config_sha256'],
                teacher_receipt_changed=before.get('teacher') != backend.get('teacher'))


def prepare(root, source, run, generation, checkpoint_path):
    """Write the new run's state.json and generation checkpoint. Returns the state and a summary."""
    import torch
    from brass_ai.learning.utility_model import UtilityConfig, UtilityNet
    from .branch_restart import ppg_state, ppo_optimizer, rewrite
    from .ratings import receipt
    from .retention import active
    from .search_value_iteration import stamp
    from . import training_revision_g6190 as g6190

    require(not run.exists(), f'{run} already exists')
    require(not active(source), 'The source run is training; stop it before preparing the restart')
    state = read(source / 'state.json')
    require(state['iteration'] > generation, 'The source run has not passed the restart generation')
    agent = state['ratings']['agents'].get(f'generation-{generation:06d}')
    require(agent is not None and agent['kind'] == 'model', f'g{generation} is not a kept rated checkpoint')
    ref = agent['checkpoint']
    require(ref['path'] == checkpoint_path and ref['generation'] == generation,
            f'The rated g{generation} checkpoint is {ref["path"]}, not {checkpoint_path}')
    checkpoint = torch.load(root / ref['path'], weights_only=True, map_location='cpu')
    require(checkpoint['model_id'] == ref['model_id'], 'The restart checkpoint is not the rated model')
    saved = checkpoint['training']

    run_name = run.relative_to(root).as_posix()
    source_name = source.relative_to(root).as_posix()
    signature = copy.deepcopy(state['signature'])
    config = g6190.configure(signature['config'], generation,
                             source=dict(run=source_name, generation=generation, model_id=ref['model_id'],
                                         checkpoint=ref['path']))
    signature['config'] = config
    backend = bound_backend(state, config)
    model = UtilityNet(UtilityConfig.from_dict(checkpoint['model_config']))
    receipts = g6190.fresh_adam_receipts(config, generation)
    phases = ppg_state(config, model, generation, gate=None)
    stamp_adam(phases['optimizer'], receipts['ppg'])
    # Keep the GAE table activations that had qualified by the restart generation; the rolling evidence starts over.
    gate = state['recent_training'][-1]['actor']['gae']['gate']
    gae = phases['gae']
    gae['stage_origin'] = min(gate['stage_origin'], generation)
    for table, metrics in gate['table_gate'].items():
        if metrics.get('enabled') and metrics['origin'] <= generation:
            gae['table_enabled'][table] = True
            gae['table_origins'][table] = metrics['origin']
    checkpoint['optimizer'] = stamp_adam(ppo_optimizer(config, model), receipts['ppo'])

    run.mkdir(parents=True)
    try:
        old = source_name + '/'
        history = rewrite([row for row in state['history'] if row['generation'] <= generation], old, run_name + '/')
        require(history and history[-1]['generation'] == generation and history[-1]['model_id'] == ref['model_id'],
                'The source history differs at the restart generation')
        games_done = state['games_done'] - (state['iteration'] - generation) * config['games_per_iteration']
        _, imported_members = restore_pool(root, state, source, run, generation, games_done, config)
        rated = restore_ratings(root, state, source, run, generation, config)

        limit = saved['il_kl_limit']
        probe = read(root / limit['probe']['path'])
        probe['cache']['path'] = copy_file(root, source, run, probe['cache']['path'])
        probe_path = run / 'il-kl' / 'manifest.json'
        write_json(probe_path, probe)
        limit['probe'] = dict(receipt(root, probe_path), probe_hash=probe['probe_hash'])
        from .quality_pool import state_digest
        added = add_pool_member(root, state, source, run, generation, config, g6190.POOL_ADDED, probe_path)
        pool_digest = state_digest(state['quality_pool'])

        # Buffers: empty, rebuilt from this run's own iterations. The teacher beta and its adaptive state are kept.
        teacher = saved['teacher_phase']
        teacher['buffer'].update(receipts=[], retired=[])
        search = saved['search_value']
        search['buffer'].update(receipts=[], retired=[])
        search['label_ages'] = []

        saved.update(fresh_run=run_name, signature=digest(signature), quality_pool_digest=pool_digest,
                     actor_value_phases=phases, native_backend=backend, native_backend_execution=execution())
        output = run / f'generation-{generation:04d}.pt'
        torch.save(checkpoint, output)
        entry = dict(receipt(root, output), generation=generation, model_id=checkpoint['model_id'])
        history[-1] = entry
        state.pop('native_backend_switch', None)
        state.update(signature=signature, iteration=generation, history=history, resume=[entry], games_done=games_done,
                     recent_training=[], source_transitions=[], exploration=saved['exploration'], il_kl_limit=limit,
                     native_backend=backend, teacher_phase=teacher,
                     teacher_seed_cursor=teacher['teacher_seed_cursor'], search_value=stamp(search))

        for name in ('vp-history.json', 'teacher-vp-history.json'):
            source_history = source / 'ratings' / name
            if source_history.is_file():
                vp = rewrite(read(source_history), old, run_name + '/')
                vp.update(committed_generation=generation,
                          iterations=[row for row in vp['iterations'] if row['generation'] <= generation])
                write_json(run / 'ratings' / name, vp, compact=True)
        write_json(run / 'state.json', state, compact=True)
    except BaseException:
        shutil.rmtree(run)  # only the copies and files written here; the source is untouched
        raise
    weight = teacher['weight']
    summary = dict(run=run_name, source=source_name, generation=generation, model_id=ref['model_id'],
                   beta=weight['beta'], soft_weight=config['soft_policy']['weight'],
                   pool=len(state['population']), imported_pool_members=imported_members, pool_added=added,
                   rated_checkpoints=sum(a['kind'] == 'model' for a in state['ratings']['agents'].values()),
                   retired_checkpoints=len(state['ratings']['retired_agents']), ratings=rated,
                   adam_receipts={phase: sorted(r) for phase, r in receipts.items()})
    return state, summary


def repair_panel_progress(root, run, state):
    """As in the g4970 restart: a panel gate ahead of the committed generation goes back to the latest report's."""
    last = state['ratings']['panel_gates']['last_generation']
    if last is None or last <= state['iteration']:
        return state
    from .retention import run_lock
    path = run / 'state.json'
    with run_lock(run):
        state = read(path)
        ratings = state['ratings']
        report = read(root / ratings['latest_report']['path'])
        ratings['panel_gates']['last_generation'] = report['generation']
        write_json(path, state, compact=True)
    return state
