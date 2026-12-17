"""Qualify release 1.4.68 (random search noise, c_scale 0.1) on the local game's captured positions; audit it after
installation.

`qualify`:
- every package (Beta, Beta-Plus, Gamma-1, Gamma-2): each of its six policies ready with random seeds, c2 0.1 at all
  five counts, and the rest of 1.4.67's settings;
- Gamma-2: one action root per era stage at 3,000 simulations with each policy, and the widest early-Canal root at
  11,000 with K32 (the largest tree, below the edge limit); Beta, Beta-Plus and Gamma-1 with policy.json: the late-Rail
  root at 11,000 and the early-Canal root at 3,000;
- noise: Gamma-2 searches one root twice as two turns: the seeds and the root's Gumbel draws must differ. A scratch copy
  whose policy says `"seeds": "fixed"` with 1.4.67's c2 map (the switch back) must draw the same Gumbels twice, and the
  same Gumbels as the installed 1.4.67 worker.
Every worker must be pinned to the performance cores; every search must complete its simulations before the cap and
answer before its deadline. Thinking time is in artifacts/search-noise/measurement.json (`build-search-noise.py measure`).
`audit`: the installed release: Gamma-2 at K16 on one action root per stage at 3,000 simulations, and every package's
policy.json on the late-Rail root at 11,000.
"""
import runpy
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / 'src'))  # brass_ai, for the replayed ledgers
G = runpy.run_path(str(HERE / 'build-search-noise.py'))
ROOT, STUDY, OUT, MANAGED, MEASURED = (G[k] for k in ('ROOT', 'STUDY', 'OUT', 'MANAGED', 'MEASURED'))
sha, read, write, pins = (G[k] for k in ('sha', 'read', 'write', 'pins'))
SIMULATIONS, MAX_EDGES, POLICIES, PACKAGES = G['SIMULATIONS'], G['MAX_EDGES'], G['POLICIES'], G['PACKAGES']
C_SCALE, SEEDS, BASE_C2 = G['C_SCALE'], G['SEEDS'], G['BASE_C2']
TQ = runpy.run_path(str(ROOT / 'scripts/local-game/shared-tree/qualify-shared-tree.py'))
M, Q, B, check = TQ['M'], TQ['Q'], TQ['B'], TQ['check']
FORMAT = 'brass-search-noise-release/1.0.0'


def ready(w, policy):
    """The worker runs `policy`: its seeds and c2 map, the five counts, 1.4.65's search settings."""
    d = w.hello['data']
    assert d['method'] == 'shared_tree_v1' and d['k'] == policy['k'] and d['simulations'] == list(SIMULATIONS), d
    assert d['seeds'] == policy['seeds'] and d['c2_by_simulations'] == policy['c2_by_simulations'], d
    assert d['policy_temperature'] == policy.get('policy_temperature', 1.0), d
    assert d['deadline_ms_per_simulation'] == 4 and d['sessions'] == 1, d
    assert d['virtual_loss'] == B['SEARCH']['virtual_loss'] and d['batch'] == B['SEARCH']['batch'], d
    assert d['max_in_flight'] == d['threads'] * B['SEARCH']['in_flight_per_thread'], d
    return d['threads']


def run(package, name, cases, results, failed, label, replies=None):
    policy = read(package / name)
    assert policy['config']['max_edges'] == MAX_EDGES, policy['config']
    w = M['Worker'](package, name)
    try:
        threads = ready(w, policy) if 'seeds' in policy else w.hello['data']['threads']
        for i, (p, simulations) in enumerate(cases):
            tag = f'{label}-{name}-{p["id"]}-{simulations}-{i}'  # each search is its own turn (a new game instance)
            reply, wall = w.search(p, simulations, tag)
            r = M['record'](reply, wall, p, simulations, tag)
            r['peak_working_set_mb'], r['peak_private_mb'] = M['memory'](w.p)
            d = reply['data']
            ok = (reply['status'] == 'ok' and d['completed'] == simulations and not d['cap_stopped'] and d['actions']
                  and d['response_ready_ns'] < d['deadline_ns'] and d['provenance'] == 'search_supported'
                  and (r.get('edges') or MAX_EDGES) < MAX_EDGES)
            print(tag, p['stage'], p['choices'], simulations, reply['status'], d.get('completed'), f"{r.get('search_s', 0):.2f} s",
                  f"edges {r.get('edges')}", f"peak {r['peak_private_mb']} MB", d.get('seeds'), '' if ok else 'FAILED', flush=True)
            r.update(model=package.name, policy=name, k=policy['k'], temperature=policy.get('policy_temperature', 1.0),
                     threads=threads, simulations=simulations, seeds=d.get('seeds'))
            results.append(r)
            if replies is not None:
                replies.append(d)
            if not ok:
                failed.append(r)
    finally:
        w.close()
    return threads


def noise(package, results, failed):
    """Two turns on one root: random seeds differ; the fixed switch (with 1.4.67's c2) repeats 1.4.67's draws."""
    root = Q['sample'](package)[::6][0]  # early Canal
    random_replies, fixed_replies, installed_replies = [], [], []
    run(package, 'policy.json', [(root, 3000), (root, 3000)], results, failed, 'noise-random', random_replies)
    a, b = random_replies
    assert a['seeds']['mode'] == b['seeds']['mode'] == 'random', (a['seeds'], b['seeds'])
    assert a['seeds']['search_seed'] != b['seeds']['search_seed'], 'one seed for two turns'
    assert all(d['seeds']['sample_seed'] == d['seeds']['search_seed'] for d in random_replies), 'first request: seed + 0'
    assert a['replay']['root_gumbels'] != b['replay']['root_gumbels'], 'the same Gumbel draws for two turns'
    scratch = STUDY / 'scratch-fixed'
    assert not scratch.exists(), 'Preserve existing evidence'
    shutil.copytree(package, scratch / package.name)
    fixed = scratch / package.name
    policy = read(fixed / 'policy.json')
    write(fixed / 'policy.json', dict(policy, seeds='fixed',
                                      c2_by_simulations={str(s): c for s, c in BASE_C2[policy['k']].items()}))
    try:
        run(fixed, 'policy.json', [(root, 3000), (root, 3000)], results, failed, 'noise-fixed', fixed_replies)
    finally:
        shutil.rmtree(scratch)
    c, d = fixed_replies
    assert c['seeds'] == d['seeds'] == {'mode': 'fixed'}, (c['seeds'], d['seeds'])
    assert c['replay']['root_gumbels'] == d['replay']['root_gumbels'], 'fixed seeds drew different Gumbels'
    # The installed 1.4.67 worker on the same root: the same draws as the fixed switch.
    run(ROOT / 'BrassNative' / package.name, 'policy.json', [(root, 3000)], results, failed, 'noise-1.4.67', installed_replies)
    assert installed_replies[0]['replay']['root_gumbels'] == c['replay']['root_gumbels'], 'the fixed switch differs from 1.4.67'
    return dict(root=root['id'], choices=root['choices'],
                random=[dict(seeds=x['seeds'], first_action=x['actions'][0], gumbels=x['replay']['root_gumbels'][:4]) for x in random_replies],
                fixed=[dict(seeds=x['seeds'], first_action=x['actions'][0], gumbels=x['replay']['root_gumbels'][:4]) for x in fixed_replies],
                installed_1467=dict(first_action=installed_replies[0]['actions'][0]),
                random_first_actions_differ=a['actions'][0] != b['actions'][0])


def qualify():
    m = read(OUT / 'build-manifest.json')
    assert pins(OUT / 'BrassNative') == m['nativeFiles'] and pins(ROOT / 'BrassNative') == m['baseNative']
    results, failed, ready_only = [], [], []
    package = OUT / 'BrassNative' / MEASURED
    positions = Q['sample'](package)[::6]  # one action root per stage: canal_early, canal_late, rail_early, rail_late
    widest = M['l06'](package)[0]  # the widest early-Canal action root
    for name in POLICIES:
        policy = read(package / name)
        assert policy['seeds'] == SEEDS and set(policy['c2_by_simulations'].values()) == {C_SCALE}, policy
        cases = [(p, 3000) for p in positions]
        if policy['k'] == 32 and policy.get('policy_temperature', 1.0) == 1.0:
            cases.append((widest, 11000))
        run(package, name, cases, results, failed, MEASURED)
    for model in PACKAGES:
        if model == MEASURED:
            continue
        package = OUT / 'BrassNative' / model
        positions = Q['sample'](package)[::6]
        for name in POLICIES:
            policy = read(package / name)
            assert policy['seeds'] == SEEDS and set(policy['c2_by_simulations'].values()) == {C_SCALE}, policy
            cases = [(positions[3], 11000), (positions[0], 3000)] if name == 'policy.json' else []
            threads = run(package, name, cases, results, failed, model)
            ready_only.append(dict(model=model, policy=name, threads=threads))
    checked = noise(OUT / 'BrassNative' / MEASURED, results, failed)
    write(OUT / 'qualification.json', dict(format=FORMAT, passed=not failed, manifest_sha256=sha(OUT / 'build-manifest.json'),
        simulations=list(SIMULATIONS), seeds=SEEDS, c_scale=C_SCALE, max_edges=MAX_EDGES, searches=len(results),
        failures=len(failed), workers=len(POLICIES) * len(PACKAGES) + 3, ready=ready_only, noise=checked,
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
    package = ROOT / 'BrassNative' / MEASURED
    run(package, 'policy.json', [(p, 3000) for p in Q['sample'](package)[::6]], rows, failed, 'audit')
    for model in PACKAGES:
        package = ROOT / 'BrassNative' / model
        run(package, 'policy.json', [(Q['sample'](package)[::6][3], 11000)], rows, failed, 'audit')
    assert not failed, failed
    assert all(r['seeds']['mode'] == SEEDS for r in rows) and len({r['seeds']['search_seed'] for r in rows}) == len(rows)
    write(STUDY / 'installed-verification.json', dict(passed=True, version=m['version'], searches=rows,
        qualification_sha256=sha(OUT / 'qualification.json')))
    print('Audited', len(rows), 'searches', flush=True)


if __name__ == '__main__':
    {'qualify': qualify, 'audit': audit}[sys.argv[1]]()
