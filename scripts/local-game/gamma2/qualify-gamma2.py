"""Qualify release 1.4.67 (Gamma-2, Ultra) on the local game's captured positions; audit it after installation.

`qualify`:
- Gamma-2: each of its six policies (K8/16/32 x T1.0/1.5) ready with the five counts and its c2 map, then one action
  root per era stage at 3,000 simulations; the widest early-Canal root at 11,000 simulations with K32 (the largest
  tree, below the edge limit).
- Beta, Beta-Plus and Gamma-1 (the rebuilt worker): every policy ready with the five counts; with policy.json, the
  late-Rail root at 11,000 simulations and the early-Canal root at 3,000.
Every worker must be pinned to the performance cores; every search must complete its simulations before the cap and
answer before its deadline. Thinking time is in artifacts/gamma2/measurement.json (`build-gamma2.py measure`).
`audit`: the installed release: Gamma-2 at K16 on one action root per stage at 3,000 simulations, and every package's
policy.json on the late-Rail root at 11,000.
"""
import runpy
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / 'src'))  # brass_ai, for the replayed ledgers
G = runpy.run_path(str(HERE / 'build-gamma2.py'))
ROOT, STUDY, OUT, PACKAGE, MANAGED = (G[k] for k in ('ROOT', 'STUDY', 'OUT', 'PACKAGE', 'MANAGED'))
sha, read, write, pins = (G[k] for k in ('sha', 'read', 'write', 'pins'))
SIMULATIONS, MAX_EDGES, POLICIES, UPDATED = G['SIMULATIONS'], G['MAX_EDGES'], G['POLICIES'], G['UPDATED']
TQ = runpy.run_path(str(ROOT / 'scripts/local-game/shared-tree/qualify-shared-tree.py'))
M, Q, B, check = TQ['M'], TQ['Q'], TQ['B'], TQ['check']
FORMAT = 'brass-gamma2-release/1.0.0'


def ready(w, policy):
    """The worker runs `policy` with the five counts (1.4.65's `ready`, which pins the four)."""
    d = w.hello['data']
    assert d['method'] == 'shared_tree_v1' and d['k'] == policy['k'] and d['simulations'] == list(SIMULATIONS), d
    assert d['c2_by_simulations'] == policy['c2_by_simulations'] and d['policy_temperature'] == policy.get('policy_temperature', 1.0), d
    assert d['deadline_ms_per_simulation'] == 4 and d['sessions'] == 1, d
    assert d['virtual_loss'] == B['SEARCH']['virtual_loss'] and d['batch'] == B['SEARCH']['batch'], d
    assert d['max_in_flight'] == d['threads'] * B['SEARCH']['in_flight_per_thread'], d
    return d['threads']


def run(package, name, cases, results, failed, label):
    policy = read(package / name)
    assert policy['config']['max_edges'] == MAX_EDGES, policy['config']
    w = M['Worker'](package, name)
    try:
        threads = ready(w, policy)
        for p, simulations in cases:
            r, ok = check(w, p, simulations, f'{label}-{name}-{p["id"]}-{simulations}', MAX_EDGES)
            r.update(model=package.name, policy=name, k=policy['k'], temperature=policy.get('policy_temperature', 1.0),
                     threads=threads, simulations=simulations)
            results.append(r)
            if not ok:
                failed.append(r)
    finally:
        w.close()
    return threads


def qualify():
    m = read(OUT / 'build-manifest.json')
    assert pins(OUT / 'BrassNative') == m['nativeFiles'] and pins(ROOT / 'BrassNative') == m['baseNative']
    results, failed, ready_only = [], [], []
    package = OUT / 'BrassNative' / PACKAGE
    positions = Q['sample'](package)[::6]  # one action root per stage: canal_early, canal_late, rail_early, rail_late
    widest = M['l06'](package)[0]  # the widest early-Canal action root
    for name in POLICIES:
        k = read(package / name)['k']
        temperature = read(package / name).get('policy_temperature', 1.0)
        cases = [(p, 3000) for p in positions] + ([(widest, 11000)] if k == 32 and temperature == 1.0 else [])
        run(package, name, cases, results, failed, PACKAGE)
    for model in UPDATED:
        package = OUT / 'BrassNative' / model
        positions = Q['sample'](package)[::6]
        for name in POLICIES:
            cases = [(positions[3], 11000), (positions[0], 3000)] if name == 'policy.json' else []
            threads = run(package, name, cases, results, failed, model)
            ready_only.append(dict(model=model, policy=name, threads=threads))
    write(OUT / 'qualification.json', dict(format=FORMAT, passed=not failed, manifest_sha256=sha(OUT / 'build-manifest.json'),
        package=PACKAGE, simulations=list(SIMULATIONS), max_edges=MAX_EDGES, searches=len(results), failures=len(failed),
        workers=len(POLICIES) * (1 + len(UPDATED)), ready=ready_only,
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
    package = ROOT / 'BrassNative' / PACKAGE
    run(package, 'policy.json', [(p, 3000) for p in Q['sample'](package)[::6]], rows, failed, 'audit')
    for model in [PACKAGE, *UPDATED]:
        package = ROOT / 'BrassNative' / model
        run(package, 'policy.json', [(Q['sample'](package)[::6][3], 11000)], rows, failed, 'audit')
    assert not failed, failed
    write(STUDY / 'installed-verification.json', dict(passed=True, version=m['version'], searches=rows,
        qualification_sha256=sha(OUT / 'qualification.json')))
    print('Audited', len(rows), 'searches', flush=True)


if __name__ == '__main__':
    {'qualify': qualify, 'audit': audit}[sys.argv[1]]()
