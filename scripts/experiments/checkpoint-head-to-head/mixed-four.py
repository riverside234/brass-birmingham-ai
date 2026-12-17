#!/usr/bin/env python3
"""Play g12690, g11870, g13310 and g12750 in a seat-balanced four-player arena."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from functools import partial
from itertools import permutations
import json
import math
import os
from pathlib import Path
from queue import SimpleQueue
import shutil
from statistics import mean
import sys
from tempfile import TemporaryDirectory
from threading import Event
from time import monotonic

import run as two_checkpoint_arena
from run import ArenaTurns, ROOT, WAVE_FORWARD, WAVE_MODEL, WAVE_SIGNATURE, load_model, replace_hooks

from brass_ai.bank import sha
from brass_ai.learning.contracts import digest, project_path, read_json, require


RUN = 'artifacts/step5/joint7-v11-2-g6190-soft8-unmasked'
FORMAT = 'brass-four-checkpoint-arena/1.0.0'
SIMULATIONS, K, W = 128, 8, 0.0
DEFAULT_C_SCALE = 0.6
ANCHOR_AGENTS = ('generation-007450', 'generation-007570')
# The first fixed agent is the arena PL baseline.
FIXED_AGENTS = ('generation-012690', 'generation-011870', 'generation-013310', 'generation-012750')
TWO_CHECKPOINT_AGENTS = ('generation-008770', 'source-generation-006630')
# Named agents may also come from run history or a test_nn export once their rating retires.
NAMED_AGENTS = frozenset((*ANCHOR_AGENTS, *FIXED_AGENTS, *TWO_CHECKPOINT_AGENTS))
RECENT_ITERATIONS = 550
CLOCKWISE_ORDERS = tuple((0, *order) for order in permutations((1, 2, 3)))


def recent_pl_agents(state, scores):
    ratings = state['ratings']
    end = state['iteration']
    start = max(1, end - RECENT_ITERATIONS + 1)
    ranked = []
    for name, agent in ratings['agents'].items():
        if name in ANCHOR_AGENTS or agent['kind'] != 'model' or agent.get('reference_role'):
            continue
        checkpoint = agent['checkpoint']
        generation = checkpoint['generation']
        points = scores.get(name, {}).get('points')
        if start <= generation <= end and points is not None and math.isfinite(points):
            ranked.append((points, generation, name, checkpoint['model_id']))

    seen = set()
    for name in ANCHOR_AGENTS:
        checkpoint = (ratings['agents'].get(name, {}).get('checkpoint')
                      or ratings.get('retired_agents', {}).get(name, {}))
        if checkpoint.get('model_id'):
            seen.add(checkpoint['model_id'])
    agents = list(ANCHOR_AGENTS)
    for _, _, name, model_id in sorted(ranked, reverse=True):
        if model_id in seen:
            continue
        agents.append(name)
        seen.add(model_id)
        if len(agents) == 4:
            break
    require(len(agents) == 4,
            f'Need two distinct PL-rated opponents from g{start}–g{end}; found {len(agents) - len(ANCHOR_AGENTS)}')
    return agents, dict(mode='recent-top-pl', anchors=list(ANCHOR_AGENTS),
                        first_generation=start, last_generation=end)


def select_agents(state, *, recent_top_pl=False, two_checkpoint_match=False):
    receipt = state['ratings'].get('latest_report')
    report = {}
    if receipt is not None:
        path = project_path(ROOT, receipt['path'])
        verified = path.is_file() and sha(path) == receipt['sha256']
        if recent_top_pl:
            require(verified, f'Missing or changed PL rating report: {path}')
        if verified:
            report = read_json(path)
    scores = report.get('ratings', {})
    if recent_top_pl:
        require(report, 'The run has no committed PL rating report')
        agents, selection = recent_pl_agents(state, scores)
    elif two_checkpoint_match:
        agents, selection = list(TWO_CHECKPOINT_AGENTS), dict(mode='g8770-vs-source-g6630')
    else:
        agents, selection = list(FIXED_AGENTS), dict(mode='fixed')
    selection.update(pl_generation=report.get('generation'), pl_report=receipt if report else None,
                     pl_points={name: scores.get(name, {}).get('points') for name in agents})
    return agents, selection


def exported_checkpoint(agent, generation, model_id):
    """Read an exact test_nn export even after its rating or pool entry retires."""
    directory = ROOT / 'test_nn'
    pointer_path = directory / f'{agent}.json'
    if not pointer_path.is_file():
        return None
    pointer = read_json(pointer_path)
    if (pointer.get('selection'), pointer.get('generation'), pointer.get('model_id')) != (agent, generation, model_id):
        return None
    bundle = project_path(ROOT, pointer['bundle'], base=directory)
    manifest_path = bundle / 'manifest.json'
    require(sha(manifest_path) == pointer['manifest_sha256'], f'Export manifest changed: {manifest_path}')
    manifest = read_json(manifest_path)
    checksum = manifest['checkpoint']['sha256']
    require(checksum == pointer['checkpoint_sha256'], f'Export checkpoint differs: {manifest_path}')
    path = project_path(ROOT, manifest['checkpoint']['path'], base=bundle)
    if not path.is_file() and len(manifest['parts']) == 1:
        path = project_path(ROOT, manifest['parts'][0]['path'], base=bundle)
    if path.is_file():
        return path, dict(generation=generation, model_id=model_id, sha256=checksum)
    return None


def locate_checkpoints(state, agents):
    ratings = state['ratings']
    pool = {row['model_id']: row for row in state['quality_pool']['members']}
    located = []
    missing = []
    for agent in agents:
        generation = int(agent.rsplit('-', 1)[1])
        rated = ratings['agents'].get(agent, {}).get('checkpoint', {})
        retired = ratings.get('retired_agents', {}).get(agent, {})
        model_id = rated.get('model_id') or retired.get('model_id')
        candidates = [rated, pool.get(model_id, {})]
        fixed = agent in NAMED_AGENTS
        if fixed:
            candidates.extend(entry for entry in state.get('history', [])
                              if entry['generation'] == generation and entry['model_id'] == model_id)
        for entry in candidates:
            if not entry.get('path') or (rated and entry['sha256'] != rated['sha256']):
                continue
            path = project_path(ROOT, entry['path'])
            if path.is_file():
                # Imported pool entries have a synthetic negative generation.
                located.append((path, dict(entry, generation=generation)))
                break
        else:
            exported = exported_checkpoint(agent, generation, model_id) if fixed else None
            if exported is not None and (not rated or exported[1]['sha256'] == rated['sha256']):
                located.append(exported)
                continue
            paths = ', '.join(dict.fromkeys(row['path'] for row in candidates if row.get('path')))
            missing.append(f"{agent}: {paths or 'no checkpoint path registered'}")
    if missing:
        raise FileNotFoundError('Missing matching checkpoint weights:\n' + '\n'.join(missing))
    return located


def patch_worker(directory):
    single_model = '''    check(
        job["seats"]
            .as_array()
            .is_some_and(|a| a.len() == 4 && a.iter().all(|v| *v == expected["model_id"])),
        "teacher models differ",
    )?;
'''
    mixed_models = '''    let seat_models: [String; 4] = serde_json::from_value(job["seats"].clone())?;
    let primary = expected["model_id"].as_str().ok_or("arena primary model")?;
    check(
        all_seat && h2h && request["op"] == "run" && job["teacher_revision"].is_null()
            && request["inference"]["contract"] == crate::cpu_eval::CONTRACT
            && job["search_value"]["w"].as_f64() == Some(0.)
            && job["seat_values"].as_array().is_some_and(|values|
                values.iter().all(|value| *value == job["search_value"]))
            && seat_models.iter().any(|id| id.as_str() == primary)
            && seat_models.iter().enumerate().all(|(i, id)| !seat_models[..i].contains(id)),
        "expected one distinct model per seat with zero search blend",
    )?;
'''
    replace_hooks(directory / 'teacher.rs', (
        (single_model, mixed_models),
        ('model_id: expected["model_id"].as_str().ok_or("model")?.into(),',
         'model_id: seat_models[seat].clone(),'),
        ('crate::cpu_eval::teacher_evaluate(tensors, self.search_value.as_ref())?',
         'crate::cpu_eval::teacher_evaluate(tensors, self.search_value.as_ref(), &info.key.context.model_id)?'),
        ('"model_id":expected["model_id"],"reward_id":expected["reward_id"],',
         '"model_id":root.context.model_id,"reward_id":expected["reward_id"],'),
        ('"c_scale":turn_work.c_scale}));',
         '"c_scale":turn_work.c_scale,"model_id":root.context.model_id,\n'
         '                    "w":peer.search_value.as_ref().map(|value| &value["w"])}));'),
        WAVE_MODEL,
    ))
    replace_hooks(directory / 'cpu_eval.rs', (
        ('[DEFAULT_C_SCALE, 0.15, 0.20, 0.5, 0.6, 0.7, 1.0].contains(&c_scale)',
         'c_scale.is_finite() && c_scale > 0.0'),
        ('struct Teacher {\n    model: Model,',
         'struct Teacher {\n    model: Model,\n    arena_models: Vec<(Model, u64)>,\n    primary_positions: u64,'),
        ('    let budget = budget(&block["budget"])?;', '''    let bundles = block["arena_bundles"].as_array().ok_or("arena model bundles")?;
    check(bundles.len() == 3, "expected three additional arena bundles")?;
    let seats = request["job"]["seats"].as_array().ok_or("arena seats")?;
    let mut arena_models = Vec::<(Model, u64)>::with_capacity(bundles.len());
    for bundle in bundles {
        let other = Model::load(bundle)?;
        check(
            other.model_id != model.model_id && other.reward_id == model.reward_id
                && (other.max_cost - max_cost).abs() < 1e-12
                && seats.iter().any(|id| id.as_str() == Some(other.model_id.as_str()))
                && arena_models.iter().all(|(loaded, _)| loaded.model_id != other.model_id),
            "CPU arena bundle model/reward differs from the frozen seats",
        )?;
        arena_models.push((other, 0));
    }
    let budget = budget(&block["budget"])?;'''),
        ('Some(Teacher {\n            model,',
         'Some(Teacher {\n            model,\n            arena_models,\n            primary_positions: 0,'),
        ('    search_value: Option<&Value>,\n) -> Result<(Vec<f64>, [f64; 4])> {',
         '    search_value: Option<&Value>,\n    model_id: &str,\n) -> Result<(Vec<f64>, [f64; 4])> {'),
        ('        let raw = teacher.model.forward(t, &t.remaining)?;', '''        let raw = if teacher.model.model_id == model_id {
            teacher.primary_positions += 1;
            teacher.model.forward(t, &t.remaining)?
        } else {
            let (model, positions) = teacher.arena_models.iter_mut()
                .find(|(model, _)| model.model_id == model_id).ok_or("unknown arena model")?;
            *positions += 1;
            model.forward(t, &t.remaining)?
        };'''),
        WAVE_SIGNATURE,
        (WAVE_FORWARD, '''        let (rows, forward_ns) = if teacher.model.model_id == model_id {
            let scored = teacher.model.run_wave(&teacher.wave)?;
            teacher.primary_positions += scored.0.len() as u64;
            scored
        } else {
            let (model, positions) = teacher.arena_models.iter_mut()
                .find(|(model, _)| model.model_id == model_id).ok_or("unknown arena model")?;
            let scored = model.run_wave(&teacher.wave)?;
            *positions += scored.0.len() as u64;
            scored
        };
'''),
        ('"model":t.model.receipt()}),', '''"model":t.model.receipt(),"primary_positions":t.primary_positions,
            "arena_models":t.arena_models.iter().map(|(model, positions)|
                json!({"model_id":model.model_id,"positions":positions})).collect::<Vec<_>>()}),'''),
    ))


def build_worker(build, scratch, toolchain):
    from brass_ai.rust_backend.lab_contract import native_fingerprint
    from brass_ai.rust_backend.lab_paths import runtime_path

    sys.path.insert(0, str(ROOT / 'scripts/experiments/policy-c-scale'))
    from _study import build_binary

    checkout = runtime_path(build['teacher']['path']).parents[3] / 'checkout'
    core = build['teacher_execution_core']
    require((checkout / 'lab-native/src/cpu_eval.rs').is_file() and native_fingerprint(checkout / 'native') == core,
            f'Missing or changed pinned CPU teacher checkout: {checkout}')
    for name in ('native', 'lab-native'):
        shutil.copytree(checkout / name, scratch / name,
                        ignore=shutil.ignore_patterns('target', '.git', '__pycache__'))
    patch_worker(scratch / 'lab-native/src')
    return build_binary(scratch / 'lab-native/Cargo.toml', scratch / 'target',
                        'brass-lab-teacher', toolchain, teacher=True)


def plan_jobs(entries, reward, games, seed, budget):
    from brass_ai.learning.search_value import binding
    from brass_ai.recovery.search_value_config import fast_profile
    from brass_ai.recovery.teacher_phase import readiness, reserved_rounds
    from brass_ai.recovery.teacher_phase_config import defaults
    from brass_ai.rust_backend.lab_teacher import source_fingerprint
    from brass_ai.step5.league import seeds_for

    primary = entries[0]
    reward_id = digest(reward)
    expected = dict(generation=primary['generation'], model_id=primary['model_id'], export_hash=primary['sha256'],
                    reward_id=reward_id, source_fingerprint=source_fingerprint(), epoch=primary['generation'])
    config = defaults(reward)
    value = binding(W)
    ready, _ = readiness(None, None, reward_id, skip=True)
    template = dict(kind='teacher_phase', split='heldout', ordinary_training=False, h2h=True,
                    seating='all-seat-search', search=config['search'], fast_search=fast_profile(config['search']),
                    unsearched=config['unsearched'], schedule=config['schedule'], readiness=ready,
                    search_value=value, seat_values=[value] * 4)
    seeds, _ = seeds_for(seed, games // 4, partition='validation')
    jobs = []
    for i, setup in enumerate(seeds):
        sampling_seed = int(digest([FORMAT, seed, setup])[:16], 16)
        reservations = {str(seat): reserved_rounds(setup, sampling_seed, seat) for seat in range(4)}
        order = CLOCKWISE_ORDERS[(i + seed) % len(CLOCKWISE_ORDERS)]
        for rotation in range(4):
            seats = order[rotation:] + order[:rotation]
            lineup = [entries[side] for side in seats]
            job_id = digest([FORMAT, setup, sampling_seed, [entry['sha256'] for entry in lineup], budget, W])
            jobs.append(dict(template, expected=dict(expected, job_id=job_id, game_id=f'arena/{job_id}'),
                             seed=setup, sampling_seed=sampling_seed, reservations=reservations,
                             seats=[entry['model_id'] for entry in lineup]))
    return jobs


def score_game(job, result, budget):
    metrics = result['metrics']
    inference = metrics['cpu_inference']
    positions = {row['model_id']: row['positions'] for row in inference['arena_models']}
    positions[inference['model']['model_id']] = inference['primary_positions']
    require(inference['budget'] == budget and inference['model']['model_id'] == job['expected']['model_id']
            and set(positions) == set(job['seats']) and min(positions.values()) > 0
            and sum(positions.values()) == inference['positions'], 'Mixed arena CPU model binding differs')
    searches = metrics['searches']
    require(searches and all(s['profile'] == 'full' and 1 <= s['effective_k'] <= K and not s['deadline_hit']
                            and s['completed'] == s['frozen_n'] == SIMULATIONS
                            and s['c_scale'] == budget['c_scale'] and s['w'] == W
                            and s['model_id'] == job['seats'][s['seat']]
                            for s in searches), f"Search settings or quota differ in game {job['expected']['job_id']}")
    terminal = result['result']
    seats = terminal['seats']
    require(terminal['objective'] == 'win-share/1.0.0' and [s['seat'] for s in seats] == list(range(4))
            and math.isclose(sum(s['utility'] for s in seats), 1.), 'Missing or invalid final scores')
    return dict(job_id=job['expected']['job_id'], seed=job['seed'], sampling_seed=job['sampling_seed'],
                model_ids=job['seats'], seats=seats, quota_searches=len(searches),
                inference_positions=positions, seconds=metrics['elapsed_ns'] / 1e9)


def play(job, *, binary, core, bootstrap, inference, timing, cancel):
    from brass_ai.rust_backend import lab_teacher
    from brass_ai.rust_backend.lab_transport import Pipe

    require(not cancel.is_set(), 'Mixed checkpoint arena cancelled')
    with Pipe(bootstrap, binary=False, timeout=30) as pipe:
        origin = pipe.call('init', seed=job['seed'])
    request = dict(contract=lab_teacher.CONTRACT, op='run', job=job, origin=origin, core_source=core,
                   inference=inference, turn_handoff=lab_teacher.STREAM_TURNS, **timing)
    worker = lab_teacher.Worker(binary, request, None, cancel)
    return score_game(job, worker.collect(job['expected'], core, verifier=ArenaTurns(job)), inference['budget'])


def fit_arena_pl(games, entries, config):
    import numpy as np

    from brass_ai.recovery.plackett_luce import fit_encoded

    model_indices = {entry['model_id']: index for index, entry in enumerate(entries)}
    seat_orders = tuple(permutations(range(4)))
    ordered_models, ordered_seats, weights = [], [], []
    for game in sorted(games, key=lambda game: game['job_id']):
        ranks = tuple(seat['rank'] for seat in game['seats'])
        ranked = tuple(sorted(ranks))
        orders = [order for order in seat_orders if tuple(ranks[seat] for seat in order) == ranked]
        models = [model_indices[model_id] for model_id in game['model_ids']]
        # A tied game carries one game's weight across all compatible orders.
        ordered_models.extend(tuple(models[seat] for seat in order) for order in orders)
        ordered_seats.extend(orders)
        weights.extend([1. / len(orders)] * len(orders))
    theta, _, _ = fit_encoded(np.asarray(ordered_models), np.asarray(ordered_seats),
                             len(entries), config, weights=weights)
    points = {entry['agent']: float(value * config['elo_scale']) for entry, value in zip(entries, theta, strict=True)}
    return dict(baseline=entries[0]['agent'], points=points)


def checkpoint_statistics(games, entries, win_shares, bounds):
    by_game = []
    for game in games:
        seats_by_model = {}
        for model, seat in zip(game['model_ids'], game['seats'], strict=True):
            seats_by_model.setdefault(model, []).append(seat)
        by_game.append(seats_by_model)
    # The terminal result uses competition ranks, so a shared last place can have rank 3.
    last_ranks = [max(seat['rank'] for seat in game['seats']) for game in games]
    rows, outranks = [], {}
    for entry in entries:
        model = entry['model_id']
        sides = [game[model] for game in by_game]
        seats = [seat for side in sides for seat in side]
        # In 2v2, compare the best seat of each checkpoint on the table.
        margins = [max(seat['vp'] for seat in side)
                   - max(seat['vp'] for other, opponents in game.items() if other != model for seat in opponents)
                   for game, side in zip(by_game, sides, strict=True)]
        won = [any(seat['utility'] > 0 for seat in side) for side in sides]
        win_leads = [margin for margin, win in zip(margins, won, strict=True) if win]
        loss_gaps = [-margin for margin, win in zip(margins, won, strict=True) if not win]
        seat_win_shares = [mean(seat['utility'] for seat in seats if seat['seat'] == position)
                           for position in range(4)]
        rows.append(dict(checkpoint=entry, win_share=win_shares[model], win_share_ci95=bounds.get(model),
                         mean_vp=mean(seat['vp'] for seat in seats), mean_rank=mean(seat['rank'] for seat in seats),
                         top_two_rate=mean(seat['rank'] <= 2 for seat in seats),
                         last_place_rate=mean(seat['rank'] == last
                                              for side, last in zip(sides, last_ranks, strict=True) for seat in side),
                         mean_win_vp_lead=mean(win_leads) if win_leads else None,
                         mean_loss_vp_gap=mean(loss_gaps) if loss_gaps else None,
                         seat_win_shares=seat_win_shares))
        outranks[entry['agent']] = {
            other['agent']: mean(.5 if seat['rank'] == opponent['rank'] else float(seat['rank'] < opponent['rank'])
                                 for game, side in zip(by_game, sides, strict=True)
                                 for seat in side for opponent in game[other['model_id']])
            for other in entries if other['model_id'] != model
        }
    rows.sort(key=lambda row: (-row['win_share'], row['mean_rank'], -row['mean_vp']))
    return rows, outranks


def summarize(games, entries, seed, rating_config):
    import numpy as np

    ids = [entry['model_id'] for entry in entries]
    groups = {}
    for game in games:
        groups.setdefault(game['seed'], []).append(game)
    require(groups and all(len(group) == 4 and
                           all(set(occupants) == set(ids) for occupants in zip(*(g['model_ids'] for g in group)))
                           for group in groups.values()), 'Each setup needs four balanced seat rotations')

    wins = {model: [] for model in ids}
    for _, group in sorted(groups.items()):
        for model in ids:
            wins[model].append(mean(game['seats'][game['model_ids'].index(model)]['utility'] for game in group))

    bounds, draws = {}, None
    if len(groups) > 1:
        setup_wins = np.array([wins[model] for model in ids]).T
        rng = np.random.default_rng(seed)
        draws = np.empty((10_000, len(ids)))
        for start in range(0, len(draws), 128):
            batch = draws[start:start+128]
            choices = rng.integers(len(groups), size=(len(batch), len(groups)))
            batch[:] = setup_wins[choices].mean(axis=1)
        bounds = dict(zip(ids, np.quantile(draws, (.025, .975), axis=0).T.tolist(), strict=True))

    rows, outranks = checkpoint_statistics(games, entries, {model: mean(wins[model]) for model in ids}, bounds)
    leader = rows[0]['checkpoint']['agent']
    lead_interval = None
    if draws is not None:
        first = ids.index(rows[0]['checkpoint']['model_id'])
        gap = draws[:, first] - np.delete(draws, first, axis=1).max(axis=1)
        lead_interval = np.quantile(gap, (.025, .975)).tolist()
    return dict(games=len(games), setup_seeds=len(groups), standings=rows, pairwise_outrank=outranks,
                arena_pl=fit_arena_pl(games, entries, rating_config),
                point_leader=leader, leader_vs_best_other_win_share_ci95=lead_interval,
                winner=leader if lead_interval is not None and lead_interval[0] > 0 else None,
                interval_method='10,000 bootstrap resamples of four-seat setup groups' if draws is not None else None)


def summarize_two_checkpoints(games, entries, seed, *, rating_config, selection):
    report = two_checkpoint_arena.summarize(games, entries, seed)
    a, b = (entry['model_id'] for entry in entries)
    a_interval = report['win_share_a_ci95']
    bounds = {a: a_interval, b: [1. - a_interval[1], 1. - a_interval[0]] if a_interval is not None else None}
    rows, outranks = checkpoint_statistics(games, entries, {a: report['win_share_a'], b: report['win_share_b']}, bounds)
    leader = rows[0]['checkpoint']['agent']
    interval = rows[0]['win_share_ci95']
    winner_side = report['winner_side']
    report.update(standings=rows, pairwise_outrank=outranks, selection=selection,
                  arena_pl=fit_arena_pl(games, entries, rating_config), point_leader=leader,
                  leader_vs_best_other_win_share_ci95=[2. * end - 1. for end in interval] if interval else None,
                  winner={'a': entries[0]['agent'], 'b': entries[1]['agent']}.get(winner_side))
    return report


def run_games(args, state, models, entries, reward, selection):
    from brass_ai.rust_backend import lab_cpu_models, lab_cpu_runtime, lab_teacher
    from brass_ai.rust_backend.lab_paths import runtime_path
    from brass_ai.rust_backend.lab_shadow import teacher_build
    from brass_ai.step5.league import write_json

    build = lab_cpu_runtime.resolve(ROOT)
    core = build['teacher_execution_core']
    bootstrap = [str(runtime_path(teacher_build(state)['bootstrap']['binary']['path']))]
    if os.name != 'nt':
        bootstrap.insert(0, args.mono)
    budget = dict(mode='count', full=SIMULATIONS, full_k=K, fast=SIMULATIONS, fast_k=K, c_scale=args.c_scale)
    jobs = plan_jobs(entries, reward, args.games, args.seed, budget)
    workers = min(args.workers, len(jobs))
    if hasattr(os, 'sched_getaffinity'):
        workers = min(workers, len(os.sched_getaffinity(0)))
    lab_cpu_runtime.raise_open_file_limit()
    cores = lab_cpu_runtime.core_allocation(workers)
    core_queue = SimpleQueue()
    for cpu_id in cores:
        core_queue.put(cpu_id)
    pin = (lambda: lab_cpu_runtime.pin_process(core_queue.get_nowait())) if cores else None

    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    output = ROOT / 'artifacts/experiments/checkpoint-head-to-head' / f'mixed-four-{stamp}'
    output.mkdir(parents=True)
    report = dict(format=FORMAT, checkpoints=entries, selection=selection,
                  requested_games=args.games, workers=workers, seed=args.seed,
                  training_generation=state['iteration'], search=dict(budget, w=W), reward=reward,
                  core_sha256=core, status='incomplete')
    write_json(output / 'plan.json', dict(report, jobs=[dict(job_id=j['expected']['job_id'], seed=j['seed'],
               sampling_seed=j['sampling_seed'], model_ids=j['seats']) for j in jobs]))
    print(f'{len(jobs)} games | {workers} workers | N={SIMULATIONS} C_scale={args.c_scale:g} K={K} w={W:g}', flush=True)
    print(f'Results: {output}', flush=True)

    games = []
    cancel = Event()
    began = monotonic()
    try:
        with TemporaryDirectory(prefix='mixed-arena-', dir=ROOT / 'artifacts',
                                ignore_cleanup_errors=os.name == 'nt') as directory:
            scratch = Path(directory)
            binary = build_worker(build, scratch, args.toolchain)
            report['worker_sha256'] = sha(binary)
            bundles = []
            reward_id = digest(reward)
            for model, entry in zip(models, entries, strict=True):
                destination = scratch / entry['agent']
                manifest = lab_cpu_models.export_bundle(model, destination, search_delta=False)
                require(manifest['model_id'] == entry['model_id'] and manifest['reward_id'] == reward_id,
                        f"Exported checkpoint identity differs for {entry['agent']}")
                path = destination / 'manifest.json'
                bundles.append(dict(manifest=str(path), sha256=sha(path)))
            inference = dict(contract=lab_cpu_runtime.CONTRACT,
                             runtime=dict(path=str(runtime_path(build['runtime']['path'])), sha256=build['runtime']['sha256']),
                             bundle=bundles[0], arena_bundles=bundles[1:], budget=budget)
            calibration = lab_teacher.count_calibration(core, jobs[0])
            timing = dict(estimate_ns=calibration['estimate_ns'], calibration_id=digest(calibration))
            one = partial(play, binary=binary, core=core, bootstrap=bootstrap, inference=inference, timing=timing, cancel=cancel)
            with (output / 'games.jsonl').open('w', encoding='utf-8') as log, \
                    ThreadPoolExecutor(max_workers=workers, initializer=pin) as pool:
                futures = [pool.submit(one, job) for job in jobs]
                try:
                    for task in as_completed(futures):
                        game = task.result()
                        games.append(game)
                        log.write(json.dumps(game, allow_nan=False, separators=(',', ':')) + '\n')
                        log.flush()
                        if len(games) % 10 == 0 or len(games) == len(jobs):
                            print(f'{len(games)}/{len(jobs)} games complete', flush=True)
                except BaseException:
                    cancel.set()
                    for task in futures:
                        task.cancel()
                    raise
        report.update(summarize(games, entries, args.seed, state['ratings']['config']), status='complete')
    except BaseException as error:
        report.update(error=str(error), games=len(games))
        raise
    finally:
        write_json(output / 'report.json', dict(report, wall_seconds=monotonic() - began))

    print_results(report, output)


def format_score(value):
    return f'{value:.2f}' if value is not None else 'n/a'


def print_results(report, output):
    rows = report['standings']
    print(f"\n{'Checkpoint':<26} {'Win share (95% CI)':<25} {'Mean VP':>7} {'Mean rank':>9}"
          f" {'Top 2':>7} {'Last':>7} {'Win VP lead':>11} {'Loss VP gap':>11}")
    for row in rows:
        interval = row['win_share_ci95']
        confidence = f'[{interval[0]:.1%}, {interval[1]:.1%}]' if interval is not None else '-'
        win_share = f"{row['win_share']:.1%} {confidence}"
        print(f"{row['checkpoint']['agent']:<26} {win_share:<25} {row['mean_vp']:>7.2f} {row['mean_rank']:>9.3f}"
              f" {row['top_two_rate']:>7.1%} {row['last_place_rate']:>7.1%}"
              f" {format_score(row['mean_win_vp_lead']):>11} {format_score(row['mean_loss_vp_gap']):>11}")

    agents = [row['checkpoint']['agent'] for row in rows]
    labels = [f"g{row['checkpoint']['generation']}" for row in rows]
    for i, agent in enumerate(agents):
        if agent.startswith('source-generation-'):
            labels[i] = f'source-{labels[i]}'
    width = max(9, 1 + max(map(len, labels)))
    print('\nPairwise outrank rate by opponent (ties count as half)')
    print(f"{'Checkpoint':<26}" + ''.join(f'{label:>{width}}' for label in labels))
    for agent in agents:
        rates = report['pairwise_outrank'][agent]
        cells = [f'{rates[opponent]:.1%}' if opponent != agent else '-' for opponent in agents]
        print(f'{agent:<26}' + ''.join(f'{cell:>{width}}' for cell in cells))

    selection = report['selection']
    arena = report['arena_pl']
    training_slot = selection['pl_generation']
    training_label = f'Train PL g{training_slot}' if training_slot is not None else 'Train PL'
    print(f"\nWin share by seat and PL (arena baseline {arena['baseline']} = 0)")
    print(f"{'Checkpoint':<26} {'Seat 0':>8} {'Seat 1':>8} {'Seat 2':>8} {'Seat 3':>8}"
          f" {'Arena PL':>10} {training_label:>15}")
    for row, agent in zip(rows, agents, strict=True):
        seats = ' '.join(f'{share:>8.1%}' for share in row['seat_win_shares'])
        print(f"{agent:<26} {seats} {format_score(arena['points'][agent]):>10}"
              f" {format_score(selection['pl_points'][agent]):>15}")

    winner = report['winner'] or 'inconclusive'
    print(f"Point leader: {report['point_leader']} | Win-share result: {winner}")
    print(f'Report: {output / "report.json"}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', default=RUN, help='Run containing the checkpoint receipts and committed PL ratings')
    matchup = parser.add_mutually_exclusive_group()
    matchup.add_argument('--recent-top-pl', action='store_true',
                         help=f'Use g7450 and g7570 plus the two highest-PL opponents in the last {RECENT_ITERATIONS} iterations')
    matchup.add_argument('--g8770-vs-source-g6630', action='store_true',
                         help='Play g8770 against the imported source g6630, with two seats per checkpoint')
    parser.add_argument('--games', type=int, default=120,
                        help='Positive multiple of four for a four-model lineup or six for the 2v2 matchup (default: 120)')
    parser.add_argument('--c-scale', type=float, default=DEFAULT_C_SCALE, help='Positive search C_scale (default: 0.6)')
    parser.add_argument('--workers', type=int, default=16, help='Concurrent games (default: 16)')
    parser.add_argument('--seed', type=int, default=45_510_128)
    parser.add_argument('--mono', default='mono')
    parser.add_argument('--toolchain', default='1.99.1')
    args = parser.parse_args()
    two_checkpoint_match = args.g8770_vs_source_g6630
    rotations = len(two_checkpoint_arena.A_SEAT_PAIRS) if two_checkpoint_match else 4
    if args.games <= 0 or args.games % rotations or args.workers <= 0:
        parser.error(f'Use a positive multiple of {rotations} games and at least one worker.')
    if not math.isfinite(args.c_scale) or args.c_scale <= 0:
        parser.error('C_scale must be positive and finite.')
    if not 0 <= args.seed < 2**31:
        parser.error('Use a setup seed in [0, 2^31).')

    os.environ.setdefault('OMP_NUM_THREADS', '1')
    import torch

    torch.set_num_threads(1)
    try:
        from brass_ai.recovery.plackett_luce import check_dependencies

        path = project_path(ROOT, args.run) / 'state.json'
        state = read_json(path)
        agents, selection = select_agents(state, recent_top_pl=args.recent_top_pl,
                                         two_checkpoint_match=two_checkpoint_match)
        check_dependencies()
        if args.recent_top_pl:
            print(f"Recent PL g{selection['pl_generation']} | opponent window g{selection['first_generation']}"
                  f"–g{selection['last_generation']}", flush=True)
        elif two_checkpoint_match:
            print('Fixed 2v2 matchup', flush=True)
        else:
            print('Fixed checkpoint lineup', flush=True)
        for agent in agents:
            print(f"  {agent}  Training PL {format_score(selection['pl_points'][agent])}", flush=True)
        located = locate_checkpoints(state, agents)
        models, entries = zip(*(load_model(path, receipt) for path, receipt in located), strict=True)
        require(len({entry['model_id'] for entry in entries}) == len(agents),
                f'Expected {len(agents)} distinct checkpoints')
        reward = models[0].config.utility
        require(all(model.config.utility == reward for model in models),
                'All checkpoints must use the same search utility reward contract')
    except (FileNotFoundError, ValueError) as error:
        parser.error(str(error))
    entries = [dict(entry, agent=agent) for entry, agent in zip(entries, agents, strict=True)]
    if two_checkpoint_match:
        budget = dict(two_checkpoint_arena.BUDGET, c_scale=args.c_scale)
        summarize_results = partial(summarize_two_checkpoints, rating_config=state['ratings']['config'],
                                    selection=selection)
        two_checkpoint_arena.run_games(args, state, models, entries, reward, budget=budget,
                                       summarize_results=summarize_results, result_printer=print_results)
    else:
        run_games(args, state, models, entries, reward, selection)


if __name__ == '__main__':
    main()
