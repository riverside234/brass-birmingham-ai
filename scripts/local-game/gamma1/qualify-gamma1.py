"""Qualify Gamma-1 (release 1.4.66) on the local game's captured positions; audit it after installation.

`qualify`: Gamma-1's K16, K8, K32 and K16 T1.5 policies, one action root per era stage at 3,000 simulations, and the
widest L06 root at 9,000 simulations with K32 (the largest tree), as 1.4.65 qualified Beta and Beta-Plus. Every
worker must be ready with its policy's shared-tree settings and pinned to the performance cores; every search must
complete its simulations before the cap and answer before its deadline, below the edge limit. Then Gamma-1's thinking
time at each difficulty (K16) on the 15 positions that measured Beta-Plus for 1.4.65 (`measure-shared-tree.py dec15`),
beside the ranges the chooser quotes (DifficultyCatalog.NativeSeconds) and Beta-Plus's measured range.
`audit`: the installed packages: Beta and Beta-Plus exactly as 1.4.65 shipped them, and Gamma-1 at K16 on one action
root per stage at 3,000 simulations.
"""
import runpy
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / 'src'))  # brass_ai, for the replayed ledgers
G = runpy.run_path(str(HERE / 'build-gamma1.py'))
ROOT, STUDY, OUT, PACKAGE, MANAGED = (G[k] for k in ('ROOT', 'STUDY', 'OUT', 'PACKAGE', 'MANAGED'))
sha, read, write, pins = (G[k] for k in ('sha', 'read', 'write', 'pins'))
TREE_DIR = ROOT / 'scripts/local-game/shared-tree'
TQ = runpy.run_path(str(TREE_DIR / 'qualify-shared-tree.py'))
M, Q, B = TQ['M'], TQ['Q'], TQ['B']
ready, check, POLICIES = TQ['ready'], TQ['check'], TQ['POLICIES']
FORMAT = 'brass-gamma1-release/1.0.0'
SIMULATIONS = B['SIMULATIONS']
QUOTED = {3000: (1, 4), 5000: (2, 7), 7000: (3, 9), 9000: (4, 12)}  # DifficultyCatalog.NativeSeconds, seconds


def qualify():
    m = read(OUT / 'build-manifest.json')
    assert pins(OUT / 'BrassNative') == m['nativeFiles'] and pins(ROOT / 'BrassNative') == m['baseNative']
    limit = B['MAX_EDGES']
    package = OUT / 'BrassNative' / PACKAGE
    positions = Q['sample'](package)[::6]  # one action root per stage
    widest = M['l06'](package)[0]  # the widest early-Canal action root
    results, failed = [], []
    for name, (k, temperature) in POLICIES.items():
        policy = read(package / name)
        assert policy['config']['max_edges'] == limit and policy['backend'] == G['BACKEND'], name
        w = M['Worker'](package, name)
        try:
            threads = ready(w, policy, k, temperature)
            cases = [(p, 3000) for p in positions] + ([(widest, 9000)] if k == 32 else [])
            for p, simulations in cases:
                r, ok = check(w, p, simulations, f'{PACKAGE}-{name}-{p["id"]}', limit)
                r.update(model=PACKAGE, policy=name, k=k, temperature=temperature, threads=threads)
                results.append(r)
                if not ok:
                    failed.append(r)
        finally:
            w.close()
    # Thinking time by difficulty on the 1.4.65 measurement's positions.
    timing = []
    w = M['Worker'](package, 'policy.json')
    try:
        ready(w, read(package / 'policy.json'), 16, 1.0)
        for p in M['dec15'](package):
            for simulations in SIMULATIONS:
                r, ok = check(w, p, simulations, f'timing-{p["id"]}-{simulations}', limit)
                timing.append(dict(r, simulations=simulations))
                if not ok:
                    failed.append(r)
    finally:
        w.close()
    measured = read(ROOT / 'artifacts/shared-tree/measurement.json')
    thinking = {}
    for simulations in SIMULATIONS:
        seconds = sorted(r['search_s'] for r in timing if r['simulations'] == simulations)
        thinking[str(simulations)] = dict(min=round(seconds[0], 2), median=round(seconds[len(seconds) // 2], 2),
            max=round(seconds[-1], 2), quoted=QUOTED[simulations], positions=len(seconds),
            beta_plus=measured['thinking_k16'].get(str(simulations)))
    write(OUT / 'qualification.json', dict(format=FORMAT, passed=not failed, manifest_sha256=sha(OUT / 'build-manifest.json'),
        package=PACKAGE, search=B['SEARCH'], max_edges=limit, searches=len(results) + len(timing), failures=len(failed),
        peak_edges=max(r.get('edges') or 0 for r in results + timing),
        peak_private_mb=max(r['peak_private_mb'] for r in results + timing), thinking_k16=thinking,
        results=results, timing=timing))
    for key, value in thinking.items():
        print(key, value, flush=True)
    if failed:
        print('FAILED', len(failed), 'searches', flush=True)
        sys.exit(2)
    print('Qualified', OUT, len(results) + len(timing), 'searches', flush=True)


def audit():
    m = read(OUT / 'build-manifest.json')
    receipt = read(ROOT / 'artifacts/patch-installation.json')
    assert receipt['version'] == m['version'] and receipt['files'] == m['files']
    assert pins(ROOT / 'BrassNative') == m['nativeFiles']
    assert all(p in m['nativeFiles'] for p in m['baseNative']), 'Beta and Beta-Plus must be as 1.4.65 shipped them'
    for p in m['files']:
        assert sha(ROOT / MANAGED / p['name']) == p['sha256'].lower()
    package = ROOT / 'BrassNative' / PACKAGE
    rows = []
    w = M['Worker'](package, 'policy.json')
    try:
        ready(w, read(package / 'policy.json'), 16, 1.0)
        for p in Q['sample'](package)[::6]:
            r, ok = check(w, p, 3000, f'audit-{PACKAGE}-{p["id"]}', B['MAX_EDGES'])
            assert ok, r
            rows.append(dict(r, model=PACKAGE))
    finally:
        w.close()
    write(STUDY / 'installed-verification.json', dict(passed=True, version=m['version'], searches=rows,
        qualification_sha256=sha(OUT / 'qualification.json')))
    print('Audited', len(rows), 'searches', flush=True)


if __name__ == '__main__':
    {'qualify': qualify, 'audit': audit}[sys.argv[1]]()
