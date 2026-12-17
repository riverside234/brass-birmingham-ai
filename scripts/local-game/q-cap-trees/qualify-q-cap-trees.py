"""Qualify release 1.4.69 (a Q-weight cap and a choice of search per NN seat) on the local game's captured positions;
audit it after installation.

`qualify`:
- every package (Beta, Beta-Plus, Gamma-1, Gamma-2): each of its six policies ready with both searches, the four caps'
  c2 maps, the separate-trees settings, random seeds and the rest of 1.4.68's settings; the warm-up searched both
  separate trees with the network;
- Gamma-2, policy.json (K16): the shared tree at each cap on the early-Canal root at 3,000 simulations (the reply's c2
  must be the cap's), and separate trees at cap 123 on one action root per era stage at 3,000; every other policy:
  separate trees on the early-Canal root at 3,000; K32: the widest early-Canal root at 11,000 with separate trees (the
  largest separate trees);
- Beta, Beta-Plus and Gamma-1 with policy.json: separate trees on the late-Rail root at 11,000 and the shared tree at
  cap 50 on the early-Canal root at 3,000;
- noise: separate trees on one root as two turns draw different seeds and Gumbels;
- protocol: a cap the policy lacks is refused and the worker keeps answering; a turn cannot change its search.
Every worker must be pinned to the performance cores; every search must complete its simulations (separate trees: half
in each tree) before the cap and answer before its deadline. Thinking time: artifacts/q-cap-trees/measurement.json.
`audit`: the installed release: every package's policy.json, separate trees and the shared tree at cap 64 on the
late-Rail root at 11,000 and 3,000.
"""
import runpy
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / 'src'))  # brass_ai, for the replayed ledgers
G = runpy.run_path(str(HERE / 'build-q-cap-trees.py'))
ROOT, STUDY, OUT, MANAGED, MEASURED = (G[k] for k in ('ROOT', 'STUDY', 'OUT', 'MANAGED', 'MEASURED'))
sha, read, write, pins = (G[k] for k in ('sha', 'read', 'write', 'pins'))
SIMULATIONS, MAX_EDGES, POLICIES, PACKAGES = G['SIMULATIONS'], G['MAX_EDGES'], G['POLICIES'], G['PACKAGES']
CAPS, DEFAULT_CAP, SEEDS = G['CAPS'], G['DEFAULT_CAP'], G['SEEDS']
TQ = runpy.run_path(str(ROOT / 'scripts/local-game/shared-tree/qualify-shared-tree.py'))
M, Q, B = TQ['M'], TQ['Q'], TQ['B']
FORMAT = 'brass-q-cap-trees-release/1.0.0'
SHARED, SEPARATE = 'shared_tree_v1', 'separate_trees_v1'


def ready(w, policy):
    """The worker runs `policy`: both searches, its caps and separate-trees settings, seeds and 1.4.65's settings."""
    d = w.hello['data']
    assert d['method'] == SHARED and d['methods'] == [SHARED, SEPARATE], d
    assert d['k'] == policy['k'] and d['simulations'] == list(SIMULATIONS), d
    assert d['seeds'] == policy['seeds'] and d['c2_by_simulations'] == policy['c2_by_simulations'], d
    assert d['c2_by_q_weight_cap'] == policy['c2_by_q_weight_cap'] and sorted(map(int, d['c2_by_q_weight_cap'])) == list(CAPS), d
    s = d['separate_trees']
    assert s['sessions'] == 2 and s['simulations_per_tree'] == policy['separate_trees']['simulations_per_tree'], s
    assert s['batch'] == policy['separate_trees']['batch'] == G['SEPARATE_BATCH'], s
    m = d['measured_readiness']
    assert m['separate_trees_nn_positions'] > 0 and m['separate_trees_completed'] == [policy['config']['simulations']] * 2, m
    assert d['policy_temperature'] == policy.get('policy_temperature', 1.0), d
    assert d['deadline_ms_per_simulation'] == 4 and d['sessions'] == 1, d
    assert d['virtual_loss'] == B['SEARCH']['virtual_loss'] and d['batch'] == B['SEARCH']['batch'], d
    assert d['max_in_flight'] == d['threads'] * B['SEARCH']['in_flight_per_thread'], d
    return d['threads']


def search(w, p, simulations, instance, method, cap, extra=None):
    """One request (a new turn unless `instance` repeats): the measure worker's search with the search and cap named."""
    inp = p['input']
    ticket = dict(game_instance=instance, game_id='measure', generation=2, revision=inp['view']['context']['revision'],
                  actor=inp['view']['seat'], profile=inp['context']['profile_id'],
                  source_sha256=w.hello['data']['build']['source_sha256'])
    turn_ms = simulations * 4 + 1000
    operation = dict(op='search', input=inp, ticket=ticket, simulations=simulations, deadline_ms=turn_ms, method=method)
    if cap is not None:
        operation['q_weight_cap'] = cap
    operation.update(extra or {})
    began = time.perf_counter()
    rid = w.send(operation)
    reply = w.recv(turn_ms / 1000 + 30)
    wall = time.perf_counter() - began
    assert reply['id'] == rid, reply
    return reply, wall


def record(reply, wall, p, simulations, tag, method):
    if method == SHARED:
        return M['record'](reply, wall, p, simulations, tag)
    d = reply['data']
    if reply['status'] != 'ok':
        return dict(id=p['id'], stage=p['stage'], choices=p['choices'], simulations=simulations, setting=tag,
                    status=reply['status'], error=d.get('error'))
    t = d['timing']
    return dict(id=p['id'], stage=p['stage'], phase=p['phase'], choices=p['choices'], simulations=simulations, setting=tag,
                status='ok', completed=d['completed'], cap_stopped=d['cap_stopped'], provenance=d['provenance'],
                actions=d['actions'], search_s=(t['work_stopped_ns'] - t['started_ns']) / 1e9, wall_s=wall,
                per_sim_ms=(t['work_stopped_ns'] - t['started_ns']) / 1e6 / max(1, d['completed']),
                trees=[dict(completed=o['completed'], quota=(o['quota'] or {}).get('simulations'), positions=o['positions'],
                            effective_k=o['effective_k']) for o in d['replay']['owners']],
                selection=d['selection'], gumbels=d['replay']['root_gumbels'])


def check(w, p, simulations, tag, method, cap, policy):
    reply, wall = search(w, p, simulations, tag, method, cap)
    r = record(reply, wall, p, simulations, tag, method)
    r['peak_working_set_mb'], r['peak_private_mb'] = M['memory'](w.p)
    d = reply['data']
    c2 = policy['c2_by_q_weight_cap'][str(cap)][str(simulations)] if cap else policy['c2_by_simulations'][str(simulations)]
    ok = (reply['status'] == 'ok' and d['method'] == method and d.get('q_weight_cap') == cap and d.get('c2') == c2
          and d['completed'] == simulations and not d['cap_stopped'] and d['actions'] and d['seeds']['mode'] == SEEDS
          and d['response_ready_ns'] < d['deadline_ns'])
    if ok and method == SHARED:
        ok = d['provenance'] == 'search_supported' and (r.get('edges') or MAX_EDGES) < MAX_EDGES
    elif ok:
        half = policy['separate_trees']['simulations_per_tree'][str(simulations)]
        ok = (d['sessions'] == 2 and d['simulations_per_tree'] == half and d['provenance'] == 'pooled_search_supported'
              and [o['completed'] for o in d['replay']['owners']] == [half, half] and all(o['positions'] > 0 for o in d['replay']['owners']))
    r.update(method=method, q_weight_cap=cap, c2=d.get('c2'), seeds=d.get('seeds'))
    print(tag, p['stage'], p['choices'], simulations, method, f'cap {cap}', f"c2 {d.get('c2')}", reply['status'], d.get('completed'),
          f"{r.get('search_s', 0):.2f} s", f"peak {r['peak_private_mb']} MB", d.get('provenance'), '' if ok else 'FAILED', flush=True)
    return r, ok


def run(package, name, cases, results, failed, label, replies=None):
    """`cases`: (position, simulations, method, cap); each search is its own turn (a new game instance)."""
    policy = read(package / name)
    w = M['Worker'](package, name)
    try:
        threads = ready(w, policy)
        for i, (p, simulations, method, cap) in enumerate(cases):
            r, ok = check(w, p, simulations, f'{label}-{name}-{p["id"]}-{simulations}-{i}', method, cap, policy)
            r.update(model=package.name, policy=name, k=policy['k'], temperature=policy.get('policy_temperature', 1.0), threads=threads)
            results.append(r)
            if replies is not None:
                replies.append(r)
            if not ok:
                failed.append(r)
    finally:
        w.close()
    return threads


def protocol(package):
    """A cap the policy lacks is refused and the worker keeps answering; a turn cannot change its search."""
    root = Q['sample'](package)[::6][0]
    w = M['Worker'](package, 'policy.json')
    try:
        reply, _ = search(w, root, 3000, 'protocol-cap', SHARED, 100)
        assert reply['status'] == 'error' and 'Q-weight cap' in reply['data']['error'], reply
        reply, _ = search(w, root, 3000, 'protocol-turn', SEPARATE, 64)
        assert reply['status'] == 'ok' and reply['data']['method'] == SEPARATE, reply['status']
        again, _ = search(w, root, 3000, 'protocol-turn', SHARED, 64)
        assert again['status'] == 'error' and 'turn search changed' in again['data']['error'], again
        after, _ = search(w, root, 3000, 'protocol-after', SHARED, 64)
        assert after['status'] == 'ok' and after['data']['completed'] == 3000, after['status']
    finally:
        w.close()
    return dict(unknown_cap='refused', changed_search='refused', worker_kept_answering=True)


def qualify():
    m = read(OUT / 'build-manifest.json')
    assert pins(OUT / 'BrassNative') == m['nativeFiles'] and pins(ROOT / 'BrassNative') == m['baseNative']
    results, failed, noise = [], [], []
    package = OUT / 'BrassNative' / MEASURED
    positions = Q['sample'](package)[::6]  # one action root per stage: canal_early, canal_late, rail_early, rail_late
    widest = M['l06'](package)[0]  # the widest early-Canal action root
    for name in POLICIES:
        policy = read(package / name)
        if name == 'policy.json':
            cases = [(positions[0], 3000, SHARED, cap) for cap in CAPS] + [(p, 3000, SEPARATE, DEFAULT_CAP) for p in positions]
        else:
            cases = [(positions[0], 3000, SEPARATE, DEFAULT_CAP)]
        if policy['k'] == 32 and policy.get('policy_temperature', 1.0) == 1.0:
            cases.append((widest, 11000, SEPARATE, DEFAULT_CAP))
        run(package, name, cases, results, failed, MEASURED)
    run(package, 'policy.json', [(positions[0], 3000, SEPARATE, DEFAULT_CAP)] * 2, results, failed, 'noise', noise)
    a, b = noise
    assert a['seeds']['search_seed'] != b['seeds']['search_seed'] and a['gumbels'] != b['gumbels'], 'one seed for two turns'
    ready_only = []
    for model in PACKAGES:
        if model == MEASURED:
            continue
        package = OUT / 'BrassNative' / model
        positions = Q['sample'](package)[::6]
        for name in POLICIES:
            cases = [(positions[3], 11000, SEPARATE, DEFAULT_CAP), (positions[0], 3000, SHARED, 50)] if name == 'policy.json' else []
            ready_only.append(dict(model=model, policy=name, threads=run(package, name, cases, results, failed, model)))
    checked = protocol(OUT / 'BrassNative' / MEASURED)
    write(OUT / 'qualification.json', dict(format=FORMAT, passed=not failed, manifest_sha256=sha(OUT / 'build-manifest.json'),
        simulations=list(SIMULATIONS), caps=list(CAPS), seeds=SEEDS, max_edges=MAX_EDGES, searches=len(results),
        failures=len(failed), workers=len(POLICIES) * len(PACKAGES) + 2, ready=ready_only, protocol=checked,
        noise=[dict(seeds=x['seeds'], first_action=x['actions'][0], gumbels=x['gumbels'][:4]) for x in noise],
        peak_edges=max(r.get('edges') or 0 for r in results), peak_private_mb=max(r['peak_private_mb'] for r in results),
        measurement_sha256=sha(STUDY / 'measurement.json'), results=results))
    if failed:
        print('FAILED', len(failed), 'searches', flush=True)
        sys.exit(2)
    print('Qualified', OUT, len(results), 'searches', flush=True)


def audit():
    m = read(OUT / 'build-manifest.json')
    receipt = read(ROOT / 'artifacts/patch-installation.json')
    assert receipt['version'] == m['version'] and receipt['files'] == m['files']
    assert pins(ROOT / 'BrassNative') == m['nativeFiles']
    for p in m['files']:
        assert sha(ROOT / MANAGED / p['name']) == p['sha256'].lower()
    rows, failed = [], []
    for model in PACKAGES:
        package = ROOT / 'BrassNative' / model
        positions = Q['sample'](package)[::6]
        run(package, 'policy.json', [(positions[3], 11000, SEPARATE, DEFAULT_CAP), (positions[0], 3000, SHARED, 64)], rows, failed, 'audit')
    assert not failed, failed
    assert len({r['seeds']['search_seed'] for r in rows}) == len(rows)
    write(STUDY / 'installed-verification.json', dict(passed=True, version=m['version'], searches=rows,
        qualification_sha256=sha(OUT / 'qualification.json')))
    print('Audited', len(rows), 'searches', flush=True)


if __name__ == '__main__':
    {'qualify': qualify, 'audit': audit}[sys.argv[1]]()
