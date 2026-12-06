"""g6370 history-pool admission (the user's requests of 2026-11-29; doc ai-research/G6370_POOL_DISTINCTNESS.md).

The PFSP pool used to admit a checkpoint when its KL to every member, on the run's fixed 2048 IL validation
positions, was at least .02. The training has moved away from IL, so those positions are no longer where the learner
and its opponents play. With the g6370 revision (opponent_pool['distinctness']) the pool has no IL member and
admits by two routes, at most one checkpoint per admission boundary (every 5 iterations):

Distinct route  the boundary's new checkpoint, after five healthy iterations as before, when its divergence to its
                nearest member is at least the threshold. The divergence is the symmetric KL
                1/2 [KL(p||q) + KL(q||p)] over all legal actions (floor 1e-6), averaged over the probe.
Probe           about 2048 non-forced learner decisions of the run's own ordinary games, in 4 chunks. Every
                admission boundary draws 103 decisions from its iteration, in proportion to table kind x era x
                phase (hash ranks, no RNG), from tables with no cotton-exploration seat and without exploration
                branch rows. Every 25 iterations the 5 draws since the last refresh become a new chunk that replaces
                the oldest one, and every member is evaluated on the new chunk only (one checkpoint load each).
                So a refresh changes a quarter of the probe, and the probe mixes 20 iterations of the last ~100:
                the candidate's divergence and the calibration pairs move together, and one iteration's table or
                phase mix cannot swing them. The first probe is 2048 decisions of one iteration in 4 chunks.
Threshold       recalibrated at every refresh on the new probe: 10 x the median divergence per iteration between
                members of one lineage 5 to 40 iterations apart. 10 iterations is the target interval: with 25
                members the pool then spans about 250 iterations at the current speed of learning. A faster-moving
                policy enters more often (down to every boundary), a stalled one less often; a pool that took
                nothing new for 30 iterations admits at half the threshold. A calibration with too few pairs, or
                whose threshold is not finite or is below 1e-4 (members with identical policies), keeps the previous
                threshold; with none yet, the new checkpoint enters every 10 iterations.
Strength route  when the boundary admitted nothing: a rated checkpoint among the top 3 of the latest Plackett-Luce
                fit (by points, among all rated model checkpoints), not in the pool and never evicted from it, whose
                weights are still kept, enters if its divergence to its nearest member is at least half the threshold.
                Its pool generation is its own (an imported 'source-' checkpoint keeps fresh_selfplay's imported
                convention); it is admitted at the boundary, with the PFSP prior. g8994 (training_revision_g8994):
                with readmit_evicted, a top-3 checkpoint evicted before is eligible again (its rows keep
                evicted_before=True); the half-threshold distinctness and the kept weights still apply.
Eviction        unchanged (an easy and redundant member among the eligible ones), with redundancy measured by the
                same divergence on the current probe.
Files           content-addressed under opponent-pool/self-play-probe (draw-*, chunk-*/members), so an
                uncommitted attempt's files are never reused; retention cleans the ones no longer referenced.
"""
import copy
import hashlib
import math
import time
from collections import defaultdict

import numpy as np

from brass_ai.bank import read
from brass_ai.learning.contracts import digest, keys, project_path, require

CONTRACT = 'self-play-distinctness/1.0.0'
MIGRATION = 'self-play-distinctness-adoption/1.0.0'
DRAW_FORMAT = 'self-play-distinctness-draw/1.0.0'
DIRECTORY = 'self-play-probe'
SETTINGS = dict(
    contract=CONTRACT,
    positions=2048,
    chunks=4,
    draw_positions=103,
    refresh_every_iterations=25,
    sample_seed=637001,
    strata='table kind x era x phase, in proportion within each draw',
    excluded=['cotton-exploration tables', 'exploration branch rows', 'forced decisions'],
    divergence='symmetric-kl',
    probability_floor=1e-6,
    target_interval_iterations=10,
    calibration=dict(min_gap=5, max_gap=40, min_pairs=4, min_threshold=1e-4),
    max_wait_iterations=30,
    relaxed_factor=.5,
    strength=dict(top_k=3, min_distinctness_factor=.5),
)
STATE_FIELDS = ('contract', 'probe', 'pending', 'threshold', 'calibration', 'last_distinct_admission')
# g7119: the generation at which the run's own learner restarted from another line (pool_distinctness.restart);
# from the second restart (g8031) a list of those generations, oldest first (lineage_breaks).
LINEAGE_BREAK = 'lineage_break'
DRAW_FIELDS = ('generation', 'index', 'path', 'cache', 'probe_hash', 'positions')
CHUNK_FIELDS = ('id', 'generation', 'draws', 'probe_hash', 'positions')


def configured(config): return 'distinctness' in (config or {})


def lineage_breaks(value):
    """The restart generations, oldest first: None (no restart), one int (g7119) or a list of two or more (g8031)."""
    if value is None: return ()
    return (value,) if type(value) is int else tuple(value)


def validate_settings(settings):
    require(settings == SETTINGS, 'Invalid self-play distinctness settings')
    return settings


def initial_state(pool):
    """No probe yet: the first admission boundary draws one. The newest admission so far starts the wait clock."""
    from .v4_history import bot
    last = max((m['admitted_iteration'] for m in pool['members'] if not bot(m) and m['generation'] != 0), default=0)
    return dict(contract=CONTRACT, probe=None, pending=[], threshold=None, calibration=None, last_distinct_admission=last)


def chunk_hash(draws): return digest([d['probe_hash'] for d in draws])


def probe_hash(chunks): return digest([c['probe_hash'] for c in chunks])


def valid_threshold(value, settings):
    return type(value) is float and math.isfinite(value) and value >= settings['calibration']['min_threshold']


def _draw_ok(draw, generation):
    keys(draw, DRAW_FIELDS)
    require(type(draw['generation']) is int and draw['generation'] <= generation and type(draw['positions']) is int
            and draw['positions'] > 0, 'Invalid distinctness draw')


def validate_state(pool):
    from .v4_history import bot
    state = pool.get('distinctness'); settings = pool['config']['distinctness']; g = pool['generation']
    require(type(state) is dict and set(state) - {LINEAGE_BREAK} == set(STATE_FIELDS) and state['contract'] == CONTRACT,
            'Invalid self-play distinctness state')
    value = state.get(LINEAGE_BREAK)
    breaks = lineage_breaks(value) if type(value) is int or type(value) is list and len(value) >= 2 else None
    require(LINEAGE_BREAK not in state or breaks is not None and all(type(b) is int and 0 < b <= g for b in breaks)
            and all(a < b for a, b in zip(breaks, breaks[1:])), 'Invalid distinctness lineage break')
    require(type(state['last_distinct_admission']) is int and 0 <= state['last_distinct_admission'] <= g,
            'Invalid distinct-admission clock')
    require(state['threshold'] is None or valid_threshold(state['threshold'], settings),
            'Invalid distinctness threshold')
    require(type(state['pending']) is list, 'Invalid pending distinctness draws')
    for draw in state['pending']: _draw_ok(draw, g)
    probe = state['probe']
    if probe is None:
        require(state['threshold'] is None and state['calibration'] is None and not state['pending'],
                'A distinctness threshold or draw without a probe')
        return pool
    keys(probe, ('probe_hash', 'chunks'))
    chunks = probe['chunks']
    require(type(chunks) is list and 1 <= len(chunks) <= settings['chunks'] and probe['probe_hash'] == probe_hash(chunks),
            'Invalid distinctness probe')
    for chunk in chunks:
        keys(chunk, CHUNK_FIELDS)
        for draw in chunk['draws']: _draw_ok(draw, g)
        require(chunk['probe_hash'] == chunk_hash(chunk['draws']) and
                chunk['positions'] == sum(d['positions'] for d in chunk['draws']), 'Invalid distinctness chunk')
    for member in pool['members']:
        if bot(member): continue
        receipt = member.get('probe')
        require(type(receipt) is dict and receipt.get('probe_hash') == probe['probe_hash'],
                'A pool member has no probabilities on the current distinctness probe')
    return pool


# ---- drawing positions --------------------------------------------------------------------------

def draw_due(pool, generation):
    """True when the admission at committed `generation` draws learner decisions (every admission boundary)."""
    if not configured((pool or {}).get('config')): return False
    return generation % pool['config']['admit_every_iterations'] == 0


def draw_size(pool):
    """The first probe takes all its positions at once; later boundaries take one draw each."""
    s = pool['config']['distinctness']
    return s['positions'] if pool['distinctness']['probe'] is None else s['draw_positions']


def refresh_due(pool, generation):
    """True when the admission at committed `generation` builds the first probe or rolls in a new chunk."""
    return draw_due(pool, generation) and (pool['distinctness']['probe'] is None or
                                           generation % pool['config']['distinctness']['refresh_every_iterations'] == 0)


def _rank(seed, generation, identity):
    return hashlib.sha256(f'{seed}/{generation}/{identity!r}'.encode()).digest()


def sample_positions(data, settings, generation, count):
    """Up to `count` non-forced learner decisions of this iteration's ordinary games, in proportion to their table
    kind x era x phase mixture, the lowest hash ranks in each (no global RNG). Games with any cotton-exploration seat
    and exploration branch rows are left out. `data` holds the collection's (row, targets, identity, encoded) tuples;
    returns (row, identity, encoded) tuples, ordered by stratum and rank."""
    from brass_ai.step5.policy import COTTON_EXPLORATION
    from .il_kl_probe import group_for
    cotton = {d[2][0] for d in data if COTTON_EXPLORATION in (d[0].get('behavior') or {})}
    strata = defaultdict(list)
    for i, d in enumerate(data):
        row = d[0]
        if row.get('_branch') or len(row['choices']) < 2 or d[2][0] in cotton: continue
        context = row['view']['context']; group_for(context)
        key = (row.get('_table_kind', 'selfplay'), context['era'], context['phase'])
        strata[key].append((_rank(settings['sample_seed'], generation, d[2]), i))
    total = sum(map(len, strata.values())); size = min(count, total)
    require(size >= 1, 'No eligible learner decisions for the distinctness probe')
    quota = {key: size * len(rows) // total for key, rows in strata.items()}
    order = sorted(strata, key=lambda key: (-(size * len(strata[key]) % total), key))
    for key in order[:size - sum(quota.values())]: quota[key] += 1
    selected = [i for key in sorted(strata) for _, i in sorted(strata[key])[:quota[key]]]
    return [(data[i][0], data[i][2], data[i][3]) for i in selected]


def _identity(value):
    return [str(v) for v in value] if isinstance(value, (list, tuple)) else str(value)


def probe_config(settings):
    return dict(probe_positions=settings['positions'], probability_floor=settings['probability_floor'])


def write_draw(root, run, generation, index, positions, settings):
    """One draw's positions (uniform reference), content-addressed. Returns its receipt."""
    from brass_ai.step5.league import write_json
    from .il_kl_probe import group_for, semantic_hash
    rows = []; offsets = [0]
    for row, identity, encoded in positions:
        context = row['view']['context']
        require(len(row['choices']) == len(encoded.actions) >= 2, 'Distinctness probe row and encoding differ')
        rows.append(dict(identity=_identity(identity), generation=generation, era=context['era'], phase=context['phase'],
                         group=group_for(context), kinds=[c.get('kind') for c in row['choices']],
                         industries=[c.get('industry') for c in row['choices']], chosen=row['chosen'],
                         choice_ids=list(encoded.choice_ids), table=row.get('_table_kind', 'selfplay')))
        offsets.append(offsets[-1] + len(encoded.actions))
    encoded = [p[2] for p in positions]
    arrays = dict(states=np.stack([e.state for e in encoded]), actions=np.concatenate([e.actions for e in encoded]),
                  seats=np.stack([e.stable_to_relative for e in encoded]), offsets=np.asarray(offsets, dtype=np.int64),
                  reference=np.concatenate([np.full(len(e.actions), 1 / len(e.actions), dtype=np.float32) for e in encoded]))
    metadata = dict(format=DRAW_FORMAT, generation=generation, index=index, config=probe_config(settings), rows=rows)
    metadata['probe_hash'] = semantic_hash(metadata, arrays)
    directory = run / 'opponent-pool' / DIRECTORY / f"draw-{generation:06d}-{index}-{metadata['probe_hash'][:16]}"
    directory.mkdir(parents=True, exist_ok=True)
    cache = directory / 'positions.npz'
    if not cache.exists():
        temporary = directory / 'positions.npz.tmp'
        # Compressed: the encoded states and legal actions are mostly zeros.
        with temporary.open('wb') as handle: np.savez_compressed(handle, **arrays)
        temporary.replace(cache)
    metadata['cache'] = dict(path=cache.relative_to(root).as_posix())
    manifest = directory / 'manifest.json'; write_json(manifest, metadata)
    _DRAWS[metadata['probe_hash']] = (metadata, arrays)
    return dict(generation=generation, index=index, path=manifest.relative_to(root).as_posix(),
                cache=metadata['cache']['path'], probe_hash=metadata['probe_hash'], positions=len(rows))


# Kept between admission boundaries of one trainer process (g6120: the run's own data, bound by the receipts'
# content hashes; not re-hashed on reading).
_DRAWS = {}
_PROBES = {}


def _read_draw(root, receipt):
    if receipt['probe_hash'] not in _DRAWS:
        metadata = read(project_path(root, receipt['path']))
        require(metadata['format'] == DRAW_FORMAT and metadata['probe_hash'] == receipt['probe_hash']
                and metadata['cache']['path'] == receipt['cache'] and len(metadata['rows']) == receipt['positions'],
                'Distinctness draw differs from its receipt')
        with np.load(project_path(root, receipt['cache']), allow_pickle=False) as file:
            _DRAWS[receipt['probe_hash']] = (metadata, {k: file[k] for k in file.files})
    return _DRAWS[receipt['probe_hash']]


def probe_for(root, chunks):
    """The probe over `chunks` (their draws in order) as one il_kl_probe.Probe."""
    from .il_kl_probe import Probe
    key = probe_hash(chunks)
    if key not in _PROBES:
        rows = []; parts = []
        for chunk in chunks:
            for draw in chunk['draws']:
                metadata, arrays = _read_draw(root, draw); rows += metadata['rows']; parts.append(arrays)
        base = np.cumsum([0] + [int(a['offsets'][-1]) for a in parts[:-1]])
        arrays = dict(states=np.concatenate([a['states'] for a in parts]), actions=np.concatenate([a['actions'] for a in parts]),
                      seats=np.concatenate([a['seats'] for a in parts]), reference=np.concatenate([a['reference'] for a in parts]),
                      offsets=np.concatenate([[0]] + [a['offsets'][1:] + b for a, b in zip(parts, base)]).astype(np.int64))
        config = _read_draw(root, chunks[0]['draws'][0])[0]['config']
        _PROBES[key] = Probe(dict(format=DRAW_FORMAT, rows=rows, config=config, probe_hash=key), arrays, config)
    return _PROBES[key]


def _retain(state):
    """Keep the current probe and the pending draws in memory. The current probe already holds its chunks' arrays,
    so their draws are read back from their files at the next refresh (once per 25 iterations)."""
    probe = state['probe'] or dict(chunks=[], probe_hash=None)
    draws = {d['probe_hash'] for d in state['pending']}
    for key in [k for k in _DRAWS if k not in draws]: del _DRAWS[key]
    for key in [k for k in _PROBES if k != probe['probe_hash']]: del _PROBES[key]


# ---- probabilities on the probe -----------------------------------------------------------------

def _chunk_directory(root, chunk):
    return project_path(root, chunk['draws'][0]['path']).parent.parent / f"chunk-{chunk['probe_hash'][:16]}"


def _checked(values, probe):
    require(values.shape == probe.arrays['reference'].shape and np.isfinite(values).all() and (values >= 0).all(),
            'Invalid distinctness probabilities')
    offsets = probe.arrays['offsets']
    require(np.all(np.abs(np.add.reduceat(values.astype(np.float64), offsets[:-1]) - 1) < 1e-4),
            'Distinctness probabilities are not normalized')
    return values


def _split(probe, chunks, values):
    offsets = probe.arrays['offsets']; parts = []; start = 0
    for chunk in chunks:
        end = start + chunk['positions']; parts.append(values[offsets[start]:offsets[end]]); start = end
    require(start == len(offsets) - 1, 'Distinctness probe and chunks differ')
    return parts


def save_values(root, chunks, probe, model_id, values):
    """`model_id`'s probabilities on `probe` (over `chunks`), one file per chunk; returns the member receipt."""
    for chunk, part in zip(chunks, _split(probe, chunks, values)):
        path = _chunk_directory(root, chunk) / 'members' / (model_id + '.npz')
        if path.exists(): continue
        path.parent.mkdir(parents=True, exist_ok=True); temporary = path.with_suffix('.tmp')
        with temporary.open('wb') as handle: np.savez(handle, reference=part)
        temporary.replace(path)
    return dict(probe_hash=probe_hash(chunks))


def stored_values(root, chunks, probe, model_id):
    """`model_id`'s stored probabilities on `probe`, or None when a chunk lacks them."""
    parts = []
    for chunk in chunks:
        path = _chunk_directory(root, chunk) / 'members' / (model_id + '.npz')
        if not path.is_file(): return None
        with np.load(path, allow_pickle=False) as data: parts.append(data['reference'].copy())
    return _checked(np.concatenate(parts), probe)


def load_values(root, member, chunks, probe):
    require(member['probe']['probe_hash'] == probe_hash(chunks), 'Member probabilities are on another probe')
    values = stored_values(root, chunks, probe, member['model_id'])
    require(values is not None, 'A pool member\'s stored distinctness probabilities are missing')
    return values


def model_values(root, entry, probe, device, update):
    """`entry`'s checkpoint on `probe`: one load and forward pass, under a forked RNG (model construction must
    not move the training RNG)."""
    import torch
    from brass_ai.learning.checkpoint import load_checkpoint
    devices = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
    with torch.random.fork_rng(devices=devices):
        model, raw = load_checkpoint(project_path(root, entry['path']), device=device)
    require(raw['model_id'] == entry['model_id'], 'Pool checkpoint identity differs from its reference')
    try: return _checked(probe.probabilities(model, update), probe)
    finally: del model, raw


def divergence(p, q, offsets, floor):
    """Mean over positions of the symmetric KL 1/2 [KL(p||q) + KL(q||p)] over all legal actions, with the same
    floor and renormalization as the fixed IL probe."""
    starts = offsets[:-1]; lengths = np.diff(offsets)
    a = np.maximum(p.astype(np.float64), floor); b = np.maximum(q.astype(np.float64), floor)
    a /= np.repeat(np.add.reduceat(a, starts), lengths); b /= np.repeat(np.add.reduceat(b, starts), lengths)
    per = .5 * np.add.reduceat((a - b) * (np.log(a) - np.log(b)), starts)
    return float(np.maximum(per, 0.).mean())


# ---- the threshold ------------------------------------------------------------------------------

def lineage(member, lineage_break=None):
    """(line, generation on that line): imported members sit on their source run's line. g7119: after the run's
    learner restarted from another line at `lineage_break`, its later own checkpoints are a line of their own; g8031:
    with several restarts (a list), each own checkpoint is on the line of the latest restart before it."""
    origin = member.get('imported_from')
    if origin: return origin['source_run'], origin['source_generation']
    g = member['generation']
    breaks = [b for b in lineage_breaks(lineage_break) if g > b]
    return (f'own-from-g{breaks[-1]}' if breaks else 'own'), g


def calibrate(members, cache, probe, settings, previous, lineage_break=None):
    """Threshold = target interval x the median divergence per iteration over same-line member pairs whose gap is
    in [min_gap, max_gap], on this probe. A calibration without enough pairs, or whose threshold is not finite or
    is below min_threshold (identical policies), keeps `previous` (None before the first one)."""
    c = settings['calibration']; offsets = probe.arrays['offsets']; floor = probe.config['probability_floor']
    rates = []; pairs = []
    for i, a in enumerate(members):
        for b in members[i + 1:]:
            (la, ga), (lb, gb) = lineage(a, lineage_break), lineage(b, lineage_break)
            gap = abs(ga - gb)
            if la != lb or not c['min_gap'] <= gap <= c['max_gap']: continue
            value = divergence(cache[a['model_id']], cache[b['model_id']], offsets, floor)
            rates.append(value / gap); pairs.append(dict(generations=[ga, gb], line=la, gap=gap, divergence=value))
    result = dict(pairs=len(pairs), min_gap=c['min_gap'], max_gap=c['max_gap'], per_iteration=None,
                  target_interval_iterations=settings['target_interval_iterations'], previous_threshold=previous)
    threshold = None
    if len(pairs) >= c['min_pairs']:
        rate = float(np.median(rates)); threshold = float(settings['target_interval_iterations'] * rate)
        result.update(per_iteration=rate, measured_threshold=threshold,
                      per_iteration_quartiles=[float(np.percentile(rates, 25)), float(np.percentile(rates, 75))])
    if valid_threshold(threshold, settings): result.update(threshold=threshold, source='pairs')
    else:
        result.update(threshold=previous, source=('too_few_pairs' if threshold is None else 'degenerate')
                      + ('_previous' if previous is not None else '_none'))
    result['shortest_pairs'] = sorted(pairs, key=lambda p: p['gap'])[:12]
    return result


# ---- admission ----------------------------------------------------------------------------------

def _evict(pool, cap, pair, event, protected=()):
    """Room for one: unchanged PFSP eviction (easy and redundant among the eligible), or False. g6430: members in
    `protected` (the latest PL fit's top-rated members) are not eligible."""
    from .pfsp_pool import rate
    from .quality_pool import reference
    from .v4_history import bot
    c = pool['config']; e = c['evict']; g = pool['generation']
    scored = [m for m in pool['members'] if not bot(m)]
    if len(scored) < cap: return True
    newest = {m['model_id'] for m in sorted(scored, key=lambda m: (m['admitted_iteration'],
        m['generation'] if 'imported_from' in m else 0, m['model_id']))[-e['protect_newest']:]}
    eligible = [m for m in scored if m['model_id'] not in newest and g - m['admitted_iteration'] >= e['min_age_iterations']
                and m['C'] >= e['min_decayed_comparisons'] and m['model_id'] not in protected]
    event['eligible_members'] = [m['model_id'] for m in eligible]
    if 'protect_top_rated' in e: event['protected_top_rated'] = sorted(m['model_id'] for m in scored if m['model_id'] in protected)
    if not eligible: return False
    high = max(rate(m) for m in eligible); shortlist = [m for m in eligible if rate(m) >= high - e['redundancy_band']]
    nearest = {m['model_id']: min(pair(m, o) for o in scored if o['model_id'] != m['model_id']) for m in shortlist}
    victim = min(shortlist, key=lambda m: (nearest[m['model_id']], -rate(m), m['generation'], m['model_id']))
    event.update(evicted=reference(victim), eviction=dict(reason='easy_and_redundant', x_hat=rate(victim), C=victim['C'],
        highest_eligible_rate=high, shortlist=nearest, nearest_kl=nearest[victim['model_id']]))
    pool['members'].remove(victim)
    return True


def _rated(root, ratings):
    """The latest PL fit's rated model checkpoints (not IL or the trained-start baseline), best first, as
    (points, name), with the fit's receipt; ([], None) before the first fit."""
    if not ratings or not ratings.get('latest_report'): return [], None
    report = read(project_path(root, ratings['latest_report']['path']))
    agents = ratings['agents']; points = report.get('ratings') or {}
    rated = sorted(((v['points'], name) for name, v in points.items() if name in agents and agents[name]['kind'] == 'model'
                    and agents[name]['checkpoint']['generation'] != 0 and type(v.get('points')) in (int, float)
                    and math.isfinite(v['points'])), reverse=True)
    return rated, dict(slot=report.get('generation'), rated=len(rated), path=ratings['latest_report']['path'])


def protected_members(root, pool, ratings):
    """g6430: the pool members among the latest PL fit's top `evict.protect_top_rated` checkpoints (none without
    the setting or a fit)."""
    k = pool['config']['evict'].get('protect_top_rated')
    if not k: return frozenset()
    rated, _ = _rated(root, ratings)
    top = {ratings['agents'][name]['checkpoint']['model_id'] for _, name in rated[:k]}
    return frozenset(m['model_id'] for m in pool['members'] if m['model_id'] in top)


def strength_candidates(root, pool, ratings, top_k, readmit_evicted=False):
    """The latest PL fit's top `top_k` rated model checkpoints (by points; not IL or the trained-start baseline)
    that are not pool members, each with its status. Returns (rows, fit). g8994: with `readmit_evicted` a checkpoint
    evicted before is not refused for it; its row says evicted_before=True."""
    rated, fit = _rated(root, ratings)
    if fit is None: return [], None
    agents = ratings['agents']
    present = {m['model_id'] for m in pool['members']}
    evicted = {e['evicted']['model_id'] for e in pool['events'] if e.get('evicted')}
    rows = []
    for rank, (value, name) in enumerate(rated[:top_k], 1):
        checkpoint = agents[name]['checkpoint']
        if checkpoint['model_id'] in present: continue
        before = checkpoint['model_id'] in evicted
        status = ('evicted_before' if before and not readmit_evicted else
                  'weights_removed' if not project_path(root, checkpoint['path']).is_file() else 'eligible')
        rows.append(dict(name=name, generation=checkpoint['generation'], model_id=checkpoint['model_id'], points=value,
                         rank=rank, status=status, **({'evicted_before': before} if readmit_evicted else {})))
    return rows, fit


def strength_member(root, run, ratings, row, generation, config, fit):
    """A pool member for rated checkpoint `row`, admitted at `generation`. Weights stored in another run lose their
    weights-only mark, so retention.update_population copies them into this run's population."""
    from .fresh_selfplay import IMPORTED
    from .pfsp_pool import prior
    from .quality_pool import reference
    agent = ratings['agents'][row['name']]
    entry = reference(copy.deepcopy(agent['checkpoint']))
    if project_path(root, entry['path']).parent != run / 'population': entry.pop('weights_only', None)
    origin = agent.get('imported_from')
    if origin is not None:
        g = entry['generation']
        entry.update(generation=g - origin['history_through'] - 1, imported_from=dict(contract=IMPORTED,
            source_run=origin['run'], source_generation=g, source_model_id=entry['model_id'],
            history_through=origin['history_through']))
    return dict(entry, admitted_iteration=generation, **prior(config), admission_health=dict(ok=True, route='strength',
        rating=row['name'], points=row['points'], rank=row['rank'], fit=fit,
        scope='A top-rated checkpoint of the latest PL fit; the learner health window applies to the new checkpoint only'))


def _nearest(cache, values, offsets, floor):
    return min((divergence(v, values, offsets, floor) for v in cache.values()), default=None)


def _probe_step(root, run, pool, model, positions, update, event):
    """This boundary's draw, and the first probe or a rolled-in chunk when due. Returns (chunks, probe, cache of the
    members' probabilities on it, the learner's probabilities on it)."""
    from .v4_history import bot
    c = pool['config']; s = c['distinctness']; g = pool['generation']; state = pool['distinctness']
    device = next(model.parameters()).device; neural = [m for m in pool['members'] if not bot(m)]
    require(positions is not None and len(positions) >= 1,
            'Every distinctness admission boundary needs this iteration\'s learner decisions')
    began = time.perf_counter()
    if state['probe'] is None:
        count = s['chunks']
        require(len(positions) >= count, 'Too few learner decisions for the first distinctness probe')
        draws = [write_draw(root, run, g, k, positions[k::count], s) for k in range(count)]
        chunks = [dict(id=f'{g:06d}-{k}', generation=g, draws=[d], probe_hash=chunk_hash([d]), positions=d['positions'])
                  for k, d in enumerate(draws)]
        probe = probe_for(root, chunks); cache = {}
        for member in neural:
            cache[member['model_id']] = model_values(root, member, probe, device, update)
            member['probe'] = save_values(root, chunks, probe, member['model_id'], cache[member['model_id']])
        calibration = calibrate(neural, cache, probe, s, None, state.get(LINEAGE_BREAK))
        state.update(probe=dict(probe_hash=probe_hash(chunks), chunks=chunks), threshold=calibration['threshold'],
                     calibration=dict(calibration, generation=g))
        event['refresh'] = dict(kind='first', generation=g, positions=sum(d['positions'] for d in draws),
                                members=len(neural), calibration=calibration, seconds=time.perf_counter() - began)
        return chunks, probe, cache, _checked(probe.probabilities(model, update), probe)
    state['pending'].append(write_draw(root, run, g, 0, positions, s))
    chunks = state['probe']['chunks']; probe = probe_for(root, chunks)
    if g % s['refresh_every_iterations']:
        cache = {m['model_id']: load_values(root, m, chunks, probe) for m in neural}
        return chunks, probe, cache, _checked(probe.probabilities(model, update), probe)
    # Roll in the draws since the last refresh as one chunk; the oldest chunk leaves once there are `chunks`.
    new = dict(id=f'{g:06d}-0', generation=g, draws=list(state['pending']), probe_hash=chunk_hash(state['pending']),
               positions=sum(d['positions'] for d in state['pending']))
    kept = chunks[max(0, len(chunks) - (s['chunks'] - 1)):]
    rolled = kept + [new]; fresh = probe_for(root, [new]); after = probe_for(root, rolled)
    old_cache = {m['model_id']: load_values(root, m, chunks, probe) for m in neural}
    before = dict(threshold=state['threshold'],
                  minimum_kl=_nearest(old_cache, _checked(probe.probabilities(model, update), probe),
                                      probe.arrays['offsets'], probe.config['probability_floor']))
    loading = time.perf_counter(); cache = {}
    for member in neural:
        save_values(root, [new], fresh, member['model_id'], model_values(root, member, fresh, device, update))
        member['probe'] = dict(probe_hash=probe_hash(rolled))
        cache[member['model_id']] = load_values(root, member, rolled, after)
    loading = time.perf_counter() - loading
    calibration = calibrate(neural, cache, after, s, state['threshold'], state.get(LINEAGE_BREAK))
    state.update(probe=dict(probe_hash=probe_hash(rolled), chunks=rolled), pending=[], threshold=calibration['threshold'],
                 calibration=dict(calibration, generation=g))
    candidate = _checked(after.probabilities(model, update), after)
    shared = sum(k['positions'] for k in kept)
    event['refresh'] = dict(kind='rolling', generation=g, replaced=[k['id'] for k in chunks if k not in kept],
        added=new['id'], draws=[d['generation'] for d in new['draws']], positions=shared + new['positions'],
        kept_share=shared / (shared + new['positions']), members=len(neural), calibration=calibration,
        shift=dict(before=before, after=dict(threshold=calibration['threshold'], minimum_kl=_nearest(cache, candidate,
            after.arrays['offsets'], after.config['probability_floor']))),
        member_seconds=loading, seconds=time.perf_counter() - began)
    return rolled, after, cache, candidate


def finish(root, run, pool, model, entry, update, limit_report, *, positions=None, ratings=None, readmit_evicted=False):
    """The admission boundary of committed generation pool['generation'] (the caller's checkpoint `entry`, still
    pending). `positions` (sample_positions of draw_size) are required at every boundary; `ratings` is the
    committed rating state (strength route); `readmit_evicted` (g8994, from the recipe) lets the strength route
    admit a top-3 checkpoint evicted before."""
    from .pfsp_pool import capacity, prior, seal
    from .v4_history import bot
    pool = copy.deepcopy(pool); c = pool['config']; s = c['distinctness']; g = pool['generation']
    health = limit_report['health']
    pool['health_window'] = (pool['health_window'] + [health['ok'] is True])[-c['admit_health_iterations']:]
    cap = capacity(c, pool['games_done'])
    event = dict(generation=g, candidate=entry['model_id'], admitted=False, evicted=None, reason='not_due',
                 max_scored_members=cap, route=None)
    if g % c['admit_every_iterations']: return pool, event
    state = pool['distinctness']; device = next(model.parameters()).device
    neural = [m for m in pool['members'] if not bot(m)]
    chunks, probe, cache, candidate = _probe_step(root, run, pool, model, positions, update, event)
    offsets = probe.arrays['offsets']; floor = probe.config['probability_floor']
    pair = lambda a, b: divergence(cache[a['model_id']], cache[b['model_id']], offsets, floor)
    protected = protected_members(root, pool, ratings)
    distances = {mid: divergence(values, candidate, offsets, floor) for mid, values in cache.items()}
    threshold = state['threshold']; wait = g - state['last_distinct_admission']
    relaxed = wait >= s['max_wait_iterations']
    effective = None if threshold is None else threshold * (s['relaxed_factor'] if relaxed else 1.)
    event.update(threshold=effective, calibrated_threshold=threshold, relaxed=relaxed, iterations_since_distinct=wait,
                 probe=dict(positions=len(offsets) - 1, chunks=[k['id'] for k in chunks], pending=len(state['pending'])))
    if distances:
        nearest = min(distances, key=distances.get)
        event.update(minimum_kl=distances[nearest],
                     nearest=next(lineage(m, state.get(LINEAGE_BREAK)) for m in neural if m['model_id'] == nearest))
    if len(pool['health_window']) < c['admit_health_iterations'] or not all(pool['health_window']):
        event['reason'] = 'five_healthy_iterations_required'
    elif health.get('ok') is not True: event['reason'] = 'health_unavailable'
    elif entry['model_id'] in {m['model_id'] for m in pool['members']}: event['reason'] = 'already_present'
    elif not (wait >= s['target_interval_iterations'] if effective is None or not distances
              else distances[nearest] >= effective):
        event['reason'] = 'insufficient_distinctness'
    elif not _evict(pool, cap, pair, event, protected): event['reason'] = 'no_eligible_eviction'
    else:
        member = dict(entry, admitted_iteration=g, admission_health=copy.deepcopy(health), **prior(c))
        member['probe'] = save_values(root, chunks, probe, entry['model_id'], candidate)
        pool['members'].append(member); state['last_distinct_admission'] = g
        event.update(admitted=True, reason='healthy_and_distinct', route='distinct')
    if not event['admitted'] and event['reason'] != 'no_eligible_eviction' and threshold is not None:
        rows, fit = strength_candidates(root, pool, ratings, s['strength']['top_k'], readmit_evicted)
        floor_kl = s['strength']['min_distinctness_factor'] * threshold
        for row in rows:
            if row['status'] != 'eligible': continue
            values = stored_values(root, chunks, probe, row['model_id'])
            if values is None:
                values = model_values(root, ratings['agents'][row['name']]['checkpoint'], probe, device, update)
                save_values(root, chunks, probe, row['model_id'], values)
            row['minimum_kl'] = _nearest(cache, values, offsets, floor)
            if row['minimum_kl'] < floor_kl: row['status'] = 'insufficient_distinctness'; continue
            if not _evict(pool, cap, pair, event, protected): row['status'] = 'no_eligible_eviction'; break
            member = strength_member(root, run, ratings, row, g, c, fit)
            member['probe'] = save_values(root, chunks, probe, row['model_id'], values)
            pool['members'].append(member); row['status'] = 'admitted'
            event.update(admitted=True, route='strength', admitted_member=dict(model_id=member['model_id'],
                generation=member['generation'], rating=row['name'], points=row['points'], rank=row['rank']))
            break
        event['strength'] = dict(top_k=s['strength']['top_k'], minimum_kl=floor_kl, fit=fit, candidates=rows,
                                 **({'readmit_evicted': True} if readmit_evicted else {}))
    pool['events'].append(copy.deepcopy(event)); seal(pool); _retain(state)
    return pool, event


# ---- adoption -----------------------------------------------------------------------------------

def migrate(pool, config, generation, games_done):
    """Pure adoption at a committed boundary (publish with the reviewed source transition): the IL member leaves the
    pool, members drop their IL-probe receipts, and the pool takes `config` (pinned [], distinctness)."""
    from . import pfsp_pool
    from .quality_pool import reference, state_digest
    from .v4_history import bot
    pfsp_pool.validate_state(pool, pool['config'], generation)
    require(not configured(pool['config']) and configured(config), 'Distinctness adoption needs the previous PFSP pool')
    require(pool['games_done'] == games_done, 'PFSP ordinary progress differs')
    expected = copy.deepcopy(config); expected.pop('distinctness')
    old = {k: v for k, v in pool['config'].items() if k not in ('admit_min_kl', 'pinned', 'max_scored_members')}
    require({k: v for k, v in expected.items() if k not in ('pinned', 'max_scored_members')} == old,
            'Distinctness adoption changes only the IL pin, the admission rule and the capacity')
    il = [m for m in pool['members'] if m['generation'] == 0 and not bot(m)]
    require(len(il) == 1, 'The PFSP pool has no single IL member to remove')
    result = copy.deepcopy(pool)
    result['members'] = [m for m in result['members'] if m['model_id'] != il[0]['model_id']]
    for member in result['members']: member.pop('probe', None); member.pop('fingerprint', None)
    result.update(config=copy.deepcopy(config), planning=None)
    result['distinctness'] = initial_state(result)
    pfsp_pool.seal(result); pfsp_pool.validate_state(result, config, generation)
    receipt = dict(contract=MIGRATION, generation=generation, games_done=games_done, removed=reference(il[0]),
                   from_digest=state_digest(pool), to_digest=state_digest(result),
                   scope='IL member removed; IL-probe receipts retired; the first admission boundary draws a self-play probe')
    return result, receipt


TRIM = 'self-play-pool-trim/1.0.0'


def trim(root, pool, config, generation, games_done, ratings):
    """g6430 adoption at a committed admission boundary (publish with the reviewed source transition): the v4
    rule-bot member leaves the pool (its ordinary tables stay retired), the pool takes `config` (its capacity and
    the PL top-rated protection), and the pool's own eviction rule removes one member at a time, on the current
    probe's stored probabilities, until the pool fits. Removed members are recorded as evicted. Reads files only."""
    from . import pfsp_pool
    from .quality_pool import reference, state_digest
    from .v4_history import KEY as V4, REMOVED, active, bot
    pfsp_pool.validate_state(pool, pool['config'], generation)
    require(configured(pool['config']) and configured(config) and 'protect_top_rated' not in pool['config']['evict']
            and 'protect_top_rated' in config['evict'], 'The pool trim needs a distinctness pool without PL protection')
    require(pool['games_done'] == games_done and generation % config['admit_every_iterations'] == 0,
            'Trim the pool at a committed admission boundary')
    def unchanged(c):
        c = copy.deepcopy(c); c['evict'].pop('protect_top_rated', None)
        for row in c['max_scored_members']: row.pop('max')
        return c
    require(unchanged(config) == unchanged(pool['config']), 'The pool trim changes only the capacity and the PL protection')
    state = pool['distinctness']
    require(state['probe'] is not None, 'The pool trim needs the committed distinctness probe')
    bots = [m for m in pool['members'] if bot(m)]
    require(len(bots) == 1 and active(pool) and 'removed' not in pool[V4], 'The pool trim removes the one v4 member')
    result = copy.deepcopy(pool); v4 = bots[0]
    result['members'] = [m for m in result['members'] if not bot(m)]
    result[V4]['removed'] = dict(contract=REMOVED, generation=generation, games_done=games_done, authority='user',
        model_id=v4['model_id'], S=v4['S'], C=v4['C'], profile_seats=v4['profile_seats'],
        reason='User request at g6430: v4 leaves the history pool; its ordinary tables stay retired')
    result.update(config=copy.deepcopy(config), planning=None)
    chunks = state['probe']['chunks']; probe = probe_for(root, chunks)
    offsets = probe.arrays['offsets']; floor = probe.config['probability_floor']
    cache = {m['model_id']: load_values(root, m, chunks, probe) for m in result['members']}
    pair = lambda a, b: divergence(cache[a['model_id']], cache[b['model_id']], offsets, floor)
    protected = protected_members(root, result, ratings)
    cap = pfsp_pool.capacity(config, games_done); removed = []
    while len(result['members']) > cap:
        event = dict(generation=generation, kind='g6430_trim', candidate=None, admitted=False, evicted=None,
                     reason='capacity_trim', max_scored_members=cap, route=None)
        require(_evict(result, len(result['members']), pair, event, protected),
                'Too few evictable members to trim the pool to its capacity')
        result['events'].append(event); removed.append(event)
    pfsp_pool.seal(result); pfsp_pool.validate_state(result, config, generation)
    receipt = dict(contract=TRIM, generation=generation, games_done=games_done, v4_removed=v4['model_id'],
        capacity=cap, protected=sorted(protected), trimmed=[dict(reference(e['evicted']), nearest_kl=e['eviction']['nearest_kl'],
            x_hat=e['eviction']['x_hat']) for e in removed], from_digest=state_digest(pool), to_digest=state_digest(result),
        scope='v4 member removed (tables stay retired); eviction rule repeated to the capacity; PL top-rated members protected')
    _retain(state)
    return result, receipt


RESIZE = 'self-play-pool-resize/1.0.0'


def resize(pool, config, generation, games_done):
    """g6690 adoption at a committed admission boundary (publish with the reviewed source transition): the pool takes
    `config`, whose only change is a capacity at least its present size; no member is added or removed, and later
    admissions evict nothing until the pool is full."""
    from . import pfsp_pool
    from .quality_pool import state_digest
    pfsp_pool.validate_state(pool, pool['config'], generation)
    require(configured(pool['config']) and 'protect_top_rated' in pool['config']['evict'],
            'The pool resize needs a g6430 distinctness pool')
    require(pool['games_done'] == games_done and generation % config['admit_every_iterations'] == 0,
            'Resize the pool at a committed admission boundary')
    def unchanged(c):
        c = copy.deepcopy(c)
        for row in c['max_scored_members']: row.pop('max')
        return c
    old, new = (pfsp_pool.capacity(c, games_done) for c in (pool['config'], config))
    require(unchanged(config) == unchanged(pool['config']) and new >= old, 'The pool resize only raises the capacity')
    result = copy.deepcopy(pool); result['config'] = copy.deepcopy(config)
    pfsp_pool.seal(result); pfsp_pool.validate_state(result, config, generation)
    return result, dict(contract=RESIZE, generation=generation, games_done=games_done, capacity=dict(before=old, after=new),
        members=len(result['members']), from_digest=state_digest(pool), to_digest=state_digest(result),
        scope='Capacity raised; membership unchanged; admissions evict nothing until the pool is full')


RESTART = 'self-play-pool-restart/1.0.0'


def restart(root, pool, config, generation, games_done, ratings, *, source, reason, label='g7119'):
    """g7119 restart (restart_g7119; g8031 with `label` 'g8031', restart_g8031): the learner restarts at committed
    generation `generation` from the weights of
    pool member `source` (a model id), which leaves the pool first. The pool takes `config`, whose only changes are
    its capacity and PFSP weighting power; the unchanged eviction rule, with the latest PL fit's top-rated members
    protected, removes one member at a time on the committed probe's stored probabilities until the pool fits
    (ages counted at `generation`). Then, since the learner changed, every PFSP rate restarts from the prior and the
    learner health window empties, and the run's later own checkpoints form a new line for the threshold's
    calibration (LINEAGE_BREAK; a second restart adds its generation to the list). Removed members are recorded as
    evicted, so the strength route never re-admits them. Each `label` restarts once. Reads files only. Returns (pool,
    receipt)."""
    from . import pfsp_pool
    from .quality_pool import reference, state_digest
    from .v4_history import bot
    pfsp_pool.validate_state(pool, pool['config'], pool['generation'])
    require(configured(pool['config']) and configured(config) and 'protect_top_rated' in pool['config']['evict'],
            'The pool restart needs a g6430 distinctness pool')
    require(pool['games_done'] == games_done and generation == pool['generation'] + 1,
            'The pool restart follows the committed pool at the next generation')
    def unchanged(c):
        c = copy.deepcopy(c); c['weighting'].pop('power')
        for row in c['max_scored_members']: row.pop('max')
        return c
    require(unchanged(config) == unchanged(pool['config']), 'The pool restart changes only the capacity and PFSP power')
    state = pool['distinctness']
    breaks = lineage_breaks(state.get(LINEAGE_BREAK))
    require(state['probe'] is not None and f'{label}_restart' not in {e.get('kind') for e in pool['events']}
            and all(b < generation for b in breaks), 'The pool restart needs the committed probe, once')
    leaving = [m for m in pool['members'] if m['model_id'] == source and not bot(m)]
    require(len(leaving) == 1, 'The source checkpoint of the restart is not a pool member')
    leaving = leaving[0]
    result = copy.deepcopy(pool)
    result['members'] = [m for m in result['members'] if m['model_id'] != source]
    result.update(config=copy.deepcopy(config), generation=generation, planning=None)
    cap = pfsp_pool.capacity(config, games_done)
    result['events'].append(dict(generation=generation, kind=f'{label}_restart', candidate=None, admitted=False,
        evicted=reference(leaving), reason='restart_source', max_scored_members=cap, route=None,
        eviction=dict(reason=reason, x_hat=pfsp_pool.rate(leaving), C=leaving['C'])))
    chunks = state['probe']['chunks']; probe = probe_for(root, chunks)
    offsets = probe.arrays['offsets']; floor = probe.config['probability_floor']
    cache = {m['model_id']: load_values(root, m, chunks, probe) for m in result['members'] if not bot(m)}
    pair = lambda a, b: divergence(cache[a['model_id']], cache[b['model_id']], offsets, floor)
    protected = protected_members(root, result, ratings)
    removed = []
    while len([m for m in result['members'] if not bot(m)]) > cap:
        event = dict(generation=generation, kind=f'{label}_trim', candidate=None, admitted=False, evicted=None,
                     reason='capacity_trim', max_scored_members=cap, route=None)
        require(_evict(result, len(result['members']), pair, event, protected),
                'Too few evictable members to trim the pool to its capacity')
        result['events'].append(event); removed.append(event)
    for member in result['members']:
        if not bot(member): member.update(pfsp_pool.prior(config))
    result['health_window'] = []
    result['distinctness'][LINEAGE_BREAK] = [*breaks, generation] if breaks else generation
    pfsp_pool.seal(result); pfsp_pool.validate_state(result, config, generation)
    receipt = dict(contract=RESTART, generation=generation, games_done=games_done,
        removed=dict(reference(leaving), x_hat=pfsp_pool.rate(leaving), reason=reason), capacity=cap,
        weighting_power=dict(before=pool['config']['weighting']['power'], after=config['weighting']['power']),
        protected=sorted(protected), trimmed=[dict(reference(e['evicted']), nearest_kl=e['eviction']['nearest_kl'],
            x_hat=e['eviction']['x_hat']) for e in removed], members=len(result['members']), rates='prior',
        lineage_break=generation, from_digest=state_digest(pool), to_digest=state_digest(result),
        scope='Source checkpoint removed; eviction rule repeated to the capacity with PL top-rated members protected; '
              'PFSP rates and the learner health window restart')
    _retain(result['distinctness'])
    return result, receipt


READMIT = 'self-play-pool-readmission/1.0.0'


def readmit(root, run, pool, generation, games_done, ratings, *, name, reason):
    """The user's choice at committed generation `generation` (pool_readmission): rated checkpoint `name` joins the pool
    without the health, distinctness or strength gates. When the pool is full, the unchanged eviction rule, with the
    latest PL fit's top-rated members protected, first removes one member, so the capacity holds. The member is
    built as the strength route builds one (an imported checkpoint keeps its import record; weights outside this
    run's population are copied in by retention.update_population) and starts from the PFSP prior. Its probabilities
    on the committed probe must already be stored (pool_readmission.store_values). The config, the other members'
    rates, the health window, the threshold and its admission clock stay as they are. Reads files only. Returns
    (pool, receipt)."""
    from . import pfsp_pool
    from .quality_pool import reference, state_digest
    from .v4_history import bot
    pfsp_pool.validate_state(pool, pool['config'], generation)
    c = pool['config']
    require(configured(c) and 'protect_top_rated' in c['evict'], 'The pool readmission needs a g6430 distinctness pool')
    require(pool['games_done'] == games_done, 'PFSP ordinary progress differs')
    agent = (ratings or {}).get('agents', {}).get(name)
    require(agent is not None and agent['kind'] == 'model', f'{name} is not a rated model checkpoint of this run')
    model_id = agent['checkpoint']['model_id']
    require(model_id not in {m['model_id'] for m in pool['members']}, f'{name} is already a pool member')
    state = pool['distinctness']
    require(state['probe'] is not None, 'The pool readmission needs the committed probe')
    chunks = state['probe']['chunks']; probe = probe_for(root, chunks)
    offsets = probe.arrays['offsets']; floor = probe.config['probability_floor']
    values = stored_values(root, chunks, probe, model_id)
    require(values is not None, f"{name}'s probabilities on the committed probe are not stored")
    result = copy.deepcopy(pool)
    neural = [m for m in result['members'] if not bot(m)]
    cache = {m['model_id']: load_values(root, m, chunks, probe) for m in neural}
    pair = lambda a, b: divergence(cache[a['model_id']], cache[b['model_id']], offsets, floor)
    distances = {mid: divergence(v, values, offsets, floor) for mid, v in cache.items()}
    nearest = min(distances, key=distances.get)
    protected = protected_members(root, result, ratings)
    cap = pfsp_pool.capacity(c, games_done)
    event = dict(generation=generation, kind='readmission', candidate=model_id, admitted=False, evicted=None,
                 reason='user_request', max_scored_members=cap, route='user', minimum_kl=distances[nearest],
                 nearest=next(list(lineage(m, state.get(LINEAGE_BREAK))) for m in neural if m['model_id'] == nearest))
    require(_evict(result, cap, pair, event, protected), 'No member is evictable to make room for the readmission')
    rated, fit = _rated(root, ratings)
    rank, points = next(((i, v) for i, (v, n) in enumerate(rated, 1) if n == name), (None, None))
    member = strength_member(root, run, ratings, dict(name=name, points=points, rank=rank), generation, c, fit)
    member['admission_health'] = dict(ok=True, route='user', rating=name, points=points, rank=rank, fit=fit,
        reason=reason, scope="The user's choice: no health, distinctness or strength gate; the eviction rule kept the capacity")
    member['probe'] = dict(probe_hash=probe_hash(chunks))
    result['members'].append(member)
    event.update(admitted=True, admitted_member=dict(model_id=model_id, generation=member['generation'], rating=name,
                                                     points=points, rank=rank))
    result['events'].append(event)
    pfsp_pool.seal(result); pfsp_pool.validate_state(result, c, generation)
    receipt = dict(contract=READMIT, generation=generation, games_done=games_done, reason=reason,
        admitted=dict(reference(member), rating=name, points=points, rank=rank, minimum_kl=distances[nearest],
                      nearest=event['nearest']),
        evicted=None if event['evicted'] is None else dict(event['evicted'], x_hat=event['eviction']['x_hat'],
                                                           nearest_kl=event['eviction']['nearest_kl']),
        capacity=cap, protected=sorted(protected), members=len(result['members']), from_digest=state_digest(pool),
        to_digest=state_digest(result),
        scope='One rated checkpoint admitted by the user at the PFSP prior; the eviction rule kept the capacity')
    _retain(state)
    return result, receipt


SWAP = 'self-play-pool-restart-swap/1.0.0'


def restart_swap(root, run, pool, generation, games_done, ratings, *, admit, remove, reason, label):
    """g8136 restart (restart_g8136): the learner restarts at committed generation `generation` from rated checkpoint
    `admit` (a rating name), and the user's choice replaces pool member `remove` (a rating name) with it: no health,
    distinctness or strength gate and no eviction rule, so the size is unchanged. The config stays. Then, as at the
    other restarts, every PFSP rate restarts from the prior, the learner health window empties, and the run's later own
    checkpoints form a new line for the threshold's calibration (the generation added to the lineage breaks). The
    admitted member is built as the strength route builds one (pool_distinctness.readmit); its probabilities on the
    committed probe must already be stored (pool_readmission.store_values). The removed member is recorded as evicted,
    so the strength route never re-admits it. Each `label` restarts once. Reads files only. Returns (pool, receipt)."""
    from . import pfsp_pool
    from .quality_pool import reference, state_digest
    from .v4_history import bot
    pfsp_pool.validate_state(pool, pool['config'], pool['generation'])
    c = pool['config']
    require(configured(c) and 'protect_top_rated' in c['evict'], 'The pool restart needs a g6430 distinctness pool')
    require(pool['games_done'] == games_done and generation == pool['generation'] + 1,
            'The pool restart follows the committed pool at the next generation')
    state = pool['distinctness']
    breaks = lineage_breaks(state.get(LINEAGE_BREAK))
    require(state['probe'] is not None and f'{label}_restart' not in {e.get('kind') for e in pool['events']}
            and all(b < generation for b in breaks), 'The pool restart needs the committed probe, once')
    agents = (ratings or {}).get('agents', {})
    ids = {}
    for name in (admit, remove):
        agent = agents.get(name)
        require(agent is not None and agent['kind'] == 'model', f'{name} is not a rated model checkpoint of this run')
        ids[name] = agent['checkpoint']['model_id']
    neural = [m for m in pool['members'] if not bot(m)]
    require(ids[admit] not in {m['model_id'] for m in pool['members']}, f'{admit} is already a pool member')
    leaving = [m for m in neural if m['model_id'] == ids[remove]]
    require(len(leaving) == 1, f'{remove} is not a pool member')
    leaving = leaving[0]
    chunks = state['probe']['chunks']; probe = probe_for(root, chunks)
    offsets = probe.arrays['offsets']; floor = probe.config['probability_floor']
    values = stored_values(root, chunks, probe, ids[admit])
    require(values is not None, f"{admit}'s probabilities on the committed probe are not stored")
    protected = protected_members(root, pool, ratings)
    cap = pfsp_pool.capacity(c, games_done)
    result = copy.deepcopy(pool)
    result['members'] = [m for m in result['members'] if m['model_id'] != ids[remove]]
    result.update(generation=generation, planning=None)
    result['events'].append(dict(generation=generation, kind=f'{label}_restart', candidate=None, admitted=False,
        evicted=reference(leaving), reason='user_request', max_scored_members=cap, route=None,
        eviction=dict(reason=reason, x_hat=pfsp_pool.rate(leaving), C=leaving['C'])))
    staying = [m for m in result['members'] if not bot(m)]
    cache = {m['model_id']: load_values(root, m, chunks, probe) for m in staying}
    distances = {mid: divergence(v, values, offsets, floor) for mid, v in cache.items()}
    nearest = min(distances, key=distances.get)
    nearest_line = next(list(lineage(m, state.get(LINEAGE_BREAK))) for m in staying if m['model_id'] == nearest)
    rated, fit = _rated(root, ratings)
    rank, points = next(((i, v) for i, (v, n) in enumerate(rated, 1) if n == admit), (None, None))
    member = strength_member(root, run, ratings, dict(name=admit, points=points, rank=rank), generation, c, fit)
    member['admission_health'] = dict(ok=True, route='user', rating=admit, points=points, rank=rank, fit=fit,
        reason=reason, scope="The user's choice at a restart: no health, distinctness or strength gate; it replaced "
                             f'{remove}')
    member['probe'] = dict(probe_hash=probe_hash(chunks))
    result['members'].append(member)
    result['events'].append(dict(generation=generation, kind=f'{label}_readmission', candidate=ids[admit], admitted=True,
        evicted=None, reason='user_request', max_scored_members=cap, route='user', minimum_kl=distances[nearest],
        nearest=nearest_line, admitted_member=dict(model_id=ids[admit], generation=member['generation'], rating=admit,
                                                   points=points, rank=rank)))
    require(len([m for m in result['members'] if not bot(m)]) <= cap, 'The pool swap exceeds the capacity')
    for m in result['members']:
        if not bot(m): m.update(pfsp_pool.prior(c))
    result['health_window'] = []
    result['distinctness'][LINEAGE_BREAK] = [*breaks, generation] if breaks else generation
    pfsp_pool.seal(result); pfsp_pool.validate_state(result, c, generation)
    receipt = dict(contract=SWAP, generation=generation, games_done=games_done, reason=reason,
        removed=dict(reference(leaving), rating=remove, x_hat=pfsp_pool.rate(leaving), C=leaving['C'],
                     protected_top_rated=leaving['model_id'] in protected),
        admitted=dict(reference(member), rating=admit, points=points, rank=rank, minimum_kl=distances[nearest],
                      nearest=nearest_line),
        capacity=cap, protected=sorted(protected), members=len(result['members']), rates='prior',
        lineage_break=generation, from_digest=state_digest(pool), to_digest=state_digest(result),
        scope="The user's swap at the restart: one rated checkpoint in, one member out, no gate or eviction rule; PFSP "
              'rates and the learner health window restart')
    _retain(result['distinctness'])
    return result, receipt


def summary(pool):
    state = pool.get('distinctness')
    if state is None: return None
    calibration = state['calibration'] or {}; probe = state['probe'] or {}
    return dict(contract=state['contract'], probe_hash=probe.get('probe_hash'),
                chunks=[dict(id=k['id'], positions=k['positions'], draws=[d['generation'] for d in k['draws']])
                        for k in probe.get('chunks', [])],
                pending=[d['generation'] for d in state['pending']], threshold=state['threshold'],
                per_iteration=calibration.get('per_iteration'), pairs=calibration.get('pairs'),
                calibration_source=calibration.get('source'), calibrated_at=calibration.get('generation'),
                last_distinct_admission=state['last_distinct_admission'])
