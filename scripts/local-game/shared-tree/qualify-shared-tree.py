"""Qualify the 1.4.65 release on the local game's captured positions; audit it after installation.

`qualify`: for Beta and Beta-Plus, the release's K16, K8, K32 and K16 T1.5 policies, one action root per era stage
(the 1.4.63 qualification sample) at 3,000 simulations, and the widest L06 root at 9,000 simulations with K32 (the
largest tree). Every worker must be ready with the shared-tree settings of its policy and pinned to the performance
cores; every search must complete its simulations before the cap and answer before its deadline; the 9,000 tree
must stay below the edge limit.
`audit`: the installed packages, K16, one action root per stage at 3,000 simulations.
"""
import runpy
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / 'src'))  # brass_ai, for the replayed ledgers
B = runpy.run_path(str(HERE / 'build-shared-tree.py'))
M = runpy.run_path(str(HERE / 'measure-shared-tree.py'))
Q = runpy.run_path(str(B['ROOT'] / 'scripts/local-game/search-stage/qualify-search-stage.py'))
ROOT, STUDY, OUT, PACKAGES, MANAGED = (B[k] for k in ('ROOT', 'STUDY', 'OUT', 'PACKAGES', 'MANAGED'))
sha, read, write, pins = (B[k] for k in ('sha', 'read', 'write', 'pins'))
FORMAT = 'brass-shared-tree-release/1.0.0'
POLICIES = {'policy.json': (16, 1.0), 'policy-k8.json': (8, 1.0), 'policy-k32.json': (32, 1.0), 'policy-t15.json': (16, 1.5)}


def ready(w, policy, k, temperature):
    d = w.hello['data']
    assert d['method'] == 'shared_tree_v1' and d['k'] == k and d['simulations'] == list(B['SIMULATIONS']), d
    assert d['c2_by_simulations'] == policy['c2_by_simulations'] and d['policy_temperature'] == temperature, d
    assert d['deadline_ms_per_simulation'] == B['DEADLINE_MS_PER_SIMULATION'] and d['sessions'] == 1, d
    assert d['virtual_loss'] == B['SEARCH']['virtual_loss'] and d['batch'] == B['SEARCH']['batch'], d
    assert d['max_in_flight'] == d['threads'] * B['SEARCH']['in_flight_per_thread'], d
    return d['threads']


def check(w, p, simulations, tag, limit):
    reply, wall = w.search(p, simulations, tag)
    r = M['record'](reply, wall, p, simulations, tag)
    r['peak_working_set_mb'], r['peak_private_mb'] = M['memory'](w.p)
    d = reply['data']
    ok = (reply['status'] == 'ok' and d['completed'] == simulations and not d['cap_stopped'] and d['actions']
          and d['response_ready_ns'] < d['deadline_ns'] and d['provenance'] == 'search_supported' and (r.get('edges') or limit) < limit)
    print(tag, p['stage'], p['choices'], simulations, reply['status'], d.get('completed'), f"{r.get('search_s', 0):.2f} s",
          f"edges {r.get('edges')}", f"peak {r['peak_private_mb']} MB", '' if ok else 'FAILED', flush=True)
    return r, ok


def qualify():
    m = read(OUT / 'build-manifest.json')
    assert pins(OUT / 'BrassNative') == m['nativeFiles'] and pins(ROOT / 'BrassNative') == m['baseNative']
    limit = B['MAX_EDGES']
    results, failed = [], []
    for model in PACKAGES:
        package = OUT / 'BrassNative' / model
        positions = Q['sample'](package)[::6]  # one action root per stage
        widest = M['l06'](package)[0]  # the widest early-Canal action root
        for name, (k, temperature) in POLICIES.items():
            policy = read(package / name)
            assert policy['config']['max_edges'] == limit, policy['config']
            w = M['Worker'](package, name)
            try:
                threads = ready(w, policy, k, temperature)
                cases = [(p, 3000) for p in positions] + ([(widest, 9000)] if k == 32 else [])
                for p, simulations in cases:
                    r, ok = check(w, p, simulations, f'{model}-{name}-{p["id"]}', limit)
                    r.update(model=model, policy=name, k=k, temperature=temperature, threads=threads)
                    results.append(r)
                    if not ok:
                        failed.append(r)
            finally:
                w.close()
    write(OUT / 'qualification.json', dict(format=FORMAT, passed=not failed, manifest_sha256=sha(OUT / 'build-manifest.json'),
        search=B['SEARCH'], max_edges=limit, searches=len(results), failures=len(failed),
        peak_edges=max(r.get('edges') or 0 for r in results), peak_private_mb=max(r['peak_private_mb'] for r in results), results=results))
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
    rows = []
    for model in PACKAGES:
        package = ROOT / 'BrassNative' / model
        w = M['Worker'](package, 'policy.json')
        try:
            ready(w, read(package / 'policy.json'), 16, 1.0)
            for p in Q['sample'](package)[::6]:
                r, ok = check(w, p, 3000, f'audit-{model}-{p["id"]}', B['MAX_EDGES'])
                assert ok, r
                rows.append(dict(r, model=model))
        finally:
            w.close()
    write(STUDY / 'installed-verification.json', dict(passed=True, version=m['version'], searches=rows,
        qualification_sha256=sha(OUT / 'qualification.json')))
    print('Audited', len(rows), 'searches', flush=True)


if __name__ == '__main__':
    {'qualify': qualify, 'audit': audit}[sys.argv[1]]()
