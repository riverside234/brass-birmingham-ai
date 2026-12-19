"""Qualify release 1.4.70 (Gamma-3, Q-weight cap 50 by default, the shared tree only) on the local game's captured
positions; audit it after installation.

One model of each kind searches (build-gamma3.py SEARCHED: Gamma-3 for the three Gamma models, which share one
structure; Beta for Beta and Beta-Plus); the others are only started.

`qualify`:
- every package (Beta, Beta-Plus, Gamma-1, Gamma-2, Gamma-3): each of its six policies ready with the shared tree only
  (no separate-trees settings, no second search warmed up), the four caps' c2 maps, random seeds and the rest of 1.4.68's
  settings;
- Gamma-3: policy.json (K16) each cap on the early-Canal root at 3,000 simulations (the reply's c2 must be the cap's);
  policy-k32.json cap 50 on the widest early-Canal root at 11,000 (the largest tree); two turns on one root draw
  different seeds and Gumbels; a cap the policy lacks and separate trees are refused, a turn cannot change its cap, and
  the worker keeps answering;
- Beta: policy.json cap 50 on the late-Rail root at 3,000.
Every worker must be pinned to the performance cores; every search must complete its simulations before the cap and
answer before its deadline.
`audit`: the installed release: every package's policy.json started; Gamma-3 and Beta search cap 50 on the late-Rail
root at 11,000 and cap 64 on the early-Canal root at 3,000.
"""
import runpy
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / 'src'))  # brass_ai, for the replayed ledgers
G = runpy.run_path(str(HERE / 'build-gamma3.py'))
ROOT, STUDY, OUT, MANAGED, NEW, SEARCHED = (G[k] for k in ('ROOT', 'STUDY', 'OUT', 'MANAGED', 'PACKAGE', 'SEARCHED'))
sha, read, write, pins = (G[k] for k in ('sha', 'read', 'write', 'pins'))
SIMULATIONS, MAX_EDGES, POLICIES = G['SIMULATIONS'], G['MAX_EDGES'], G['POLICIES']
PACKAGES = list(G['FEATURES'])  # the four updated packages, then Gamma-3
CAPS, DEFAULT_CAP, SEEDS = G['CAPS'], G['DEFAULT_CAP'], G['SEEDS']
TQ = runpy.run_path(str(ROOT / 'scripts/local-game/shared-tree/qualify-shared-tree.py'))
M, Q, B = TQ['M'], TQ['Q'], TQ['B']
FORMAT = 'brass-gamma3-release/1.0.0'
SHARED, SEPARATE = 'shared_tree_v1', 'separate_trees_v1'


def ready(w, policy):
    """The worker runs `policy`: the shared tree only, its caps, seeds and 1.4.65's settings."""
    d = w.hello['data']
    assert d['method'] == SHARED and d['methods'] == [SHARED] and 'separate_trees' not in d, d
    assert 'separate_trees' not in policy and 'separate_trees_nn_positions' not in d['measured_readiness'], d
    assert d['k'] == policy['k'] and d['simulations'] == list(SIMULATIONS), d
    assert d['seeds'] == policy['seeds'] == SEEDS and d['c2_by_simulations'] == policy['c2_by_simulations'], d
    assert d['c2_by_q_weight_cap'] == policy['c2_by_q_weight_cap'] and sorted(map(int, d['c2_by_q_weight_cap'])) == list(CAPS), d
    assert d['policy_temperature'] == policy.get('policy_temperature', 1.0), d
    assert d['deadline_ms_per_simulation'] == 4 and d['sessions'] == 1, d
    assert d['virtual_loss'] == B['SEARCH']['virtual_loss'] and d['batch'] == B['SEARCH']['batch'], d
    assert d['max_in_flight'] == d['threads'] * B['SEARCH']['in_flight_per_thread'], d
    return d['threads']


def search(w, p, simulations, instance, cap, method=SHARED):
    """One request (a new turn unless `instance` repeats) with the cap named."""
    inp = p['input']
    ticket = dict(game_instance=instance, game_id='measure', generation=2, revision=inp['view']['context']['revision'],
                  actor=inp['view']['seat'], profile=inp['context']['profile_id'],
                  source_sha256=w.hello['data']['build']['source_sha256'])
    turn_ms = simulations * 4 + 1000
    operation = dict(op='search', input=inp, ticket=ticket, simulations=simulations, deadline_ms=turn_ms, method=method,
                     q_weight_cap=cap)
    began = time.perf_counter()
    rid = w.send(operation)
    reply = w.recv(turn_ms / 1000 + 30)
    wall = time.perf_counter() - began
    assert reply['id'] == rid, reply
    return reply, wall


def check(w, p, simulations, tag, cap, policy):
    reply, wall = search(w, p, simulations, tag, cap)
    r = M['record'](reply, wall, p, simulations, tag)
    r['peak_working_set_mb'], r['peak_private_mb'] = M['memory'](w.p)
    d = reply['data']
    c2 = policy['c2_by_q_weight_cap'][str(cap)][str(simulations)]
    ok = (reply['status'] == 'ok' and d['method'] == SHARED and d.get('q_weight_cap') == cap and d.get('c2') == c2
          and d['completed'] == simulations and not d['cap_stopped'] and d['actions'] and d['seeds']['mode'] == SEEDS
          and d['response_ready_ns'] < d['deadline_ns'] and d['provenance'] == 'search_supported'
          and (r.get('edges') or MAX_EDGES) < MAX_EDGES)
    r.update(method=SHARED, q_weight_cap=cap, c2=d.get('c2'), seeds=d.get('seeds'),
             gumbels=(d.get('replay') or {}).get('root_gumbels'))
    print(tag, p['stage'], p['choices'], simulations, f'cap {cap}', f"c2 {d.get('c2')}", reply['status'], d.get('completed'),
          f"{r.get('search_s', 0):.2f} s", f"peak {r['peak_private_mb']} MB", d.get('provenance'), '' if ok else 'FAILED', flush=True)
    return r, ok


def run(package, name, cases, results, failed, label, replies=None):
    """`cases`: (position, simulations, cap); each search is its own turn (a new game instance)."""
    policy = read(package / name)
    began = time.perf_counter()
    w = M['Worker'](package, name)
    started = time.perf_counter() - began
    try:
        threads = ready(w, policy)
        for i, (p, simulations, cap) in enumerate(cases):
            r, ok = check(w, p, simulations, f'{label}-{name}-{p["id"]}-{simulations}-{i}', cap, policy)
            r.update(model=package.name, policy=name, k=policy['k'], temperature=policy.get('policy_temperature', 1.0), threads=threads)
            results.append(r)
            if replies is not None:
                replies.append(r)
            if not ok:
                failed.append(r)
    finally:
        w.close()
    return threads, started


def protocol(package):
    """A cap the policy lacks and separate trees are refused; a turn cannot change its cap; the worker keeps answering."""
    root = Q['sample'](package)[::6][0]
    w = M['Worker'](package, 'policy.json')
    try:
        reply, _ = search(w, root, 3000, 'protocol-cap', 100)
        assert reply['status'] == 'error' and 'Q-weight cap' in reply['data']['error'], reply
        reply, _ = search(w, root, 3000, 'protocol-separate', 50, SEPARATE)
        assert reply['status'] == 'error' and 'separate trees are not offered' in reply['data']['error'], reply
        reply, _ = search(w, root, 3000, 'protocol-turn', 50)
        assert reply['status'] == 'ok' and reply['data']['q_weight_cap'] == 50, reply['status']
        again, _ = search(w, root, 3000, 'protocol-turn', 64)
        assert again['status'] == 'error' and 'turn Q-weight cap changed' in again['data']['error'], again
        after, _ = search(w, root, 3000, 'protocol-after', 64)
        assert after['status'] == 'ok' and after['data']['completed'] == 3000, after['status']
    finally:
        w.close()
    return dict(unknown_cap='refused', separate_trees='refused', changed_cap='refused', worker_kept_answering=True)


def qualify():
    m = read(OUT / 'build-manifest.json')
    assert pins(OUT / 'BrassNative') == m['nativeFiles'] and pins(ROOT / 'BrassNative') == m['baseNative']
    results, failed, noise, starts = [], [], [], []
    assert sorted(m for kind in SEARCHED.values() for m in kind) == sorted(PACKAGES)
    for model in PACKAGES:
        package = OUT / 'BrassNative' / model
        positions = Q['sample'](package)[::6]  # one action root per stage: canal_early, canal_late, rail_early, rail_late
        for name in POLICIES:
            cases = []
            if model == NEW and name == 'policy.json':
                cases = [(positions[0], 3000, cap) for cap in CAPS]
            elif model == NEW and name == 'policy-k32.json':
                cases = [(M['l06'](package)[0], 11000, DEFAULT_CAP)]  # the widest early-Canal action root
            elif model == 'beta-g1290' and name == 'policy.json':
                cases = [(positions[3], 3000, DEFAULT_CAP)]
            threads, started = run(package, name, cases, results, failed, model)
            starts.append(dict(model=model, policy=name, threads=threads, ready_s=round(started, 2)))
    package = OUT / 'BrassNative' / NEW
    run(package, 'policy.json', [(Q['sample'](package)[0], 3000, DEFAULT_CAP)] * 2, results, failed, 'noise', noise)
    a, b = noise
    assert a['seeds']['search_seed'] != b['seeds']['search_seed'] and a['gumbels'] != b['gumbels'], 'one seed for two turns'
    checked = protocol(package)
    write(OUT / 'qualification.json', dict(format=FORMAT, passed=not failed, manifest_sha256=sha(OUT / 'build-manifest.json'),
        simulations=list(SIMULATIONS), caps=list(CAPS), default_cap=DEFAULT_CAP, seeds=SEEDS, max_edges=MAX_EDGES,
        searches=len(results), failures=len(failed), workers=len(POLICIES) * len(PACKAGES) + 2, searched=SEARCHED,
        protocol=checked, starts=starts, noise=[dict(seeds=x['seeds'], first_action=x['actions'][0], gumbels=x['gumbels'][:4]) for x in noise],
        peak_edges=max(r.get('edges') or 0 for r in results), peak_private_mb=max(r['peak_private_mb'] for r in results),
        timing_sha256=sha(G['TIMING']), results=results))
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
        cases = [(positions[3], 11000, DEFAULT_CAP), (positions[0], 3000, 64)] if model in SEARCHED else []
        run(package, 'policy.json', cases, rows, failed, 'audit')
    assert not failed, failed
    assert len({r['seeds']['search_seed'] for r in rows}) == len(rows)
    write(STUDY / 'installed-verification.json', dict(passed=True, version=m['version'], searches=rows,
        qualification_sha256=sha(OUT / 'qualification.json')))
    print('Audited', len(rows), 'searches', flush=True)


if __name__ == '__main__':
    {'qualify': qualify, 'audit': audit}[sys.argv[1]]()
