"""Qualify 1.4.64 against the installed 1.4.63 on the local game's captured positions; audit it after installation.

For each stage, six action roots from different games (the 1.4.63 qualification sample), on Beta and Beta-Plus,
K 16 and K 8, at 4 s, installed and candidate interleaved. The candidate pins itself to the performance cores at
High QoS (as calibrated); the installed worker runs at the High QoS a focused game gives it. Every candidate search must use its stage's estimate and
the batch policy, complete its quota before the work deadline and answer inside the allowance. The record shows
the simulations each side completed and when each answered. A stage that overran is raised as `verify` raises it
(recorded in calibration.json); then run `calibrate-search-speed.py verify <stage>`, `release` and `qualify` again.
"""
import math
import runpy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'src'))  # brass_ai, for the replayed ledgers
H = runpy.run_path(str(Path(__file__).with_name('build-search-speed.py')))
C = runpy.run_path(str(H['ROOT'] / 'scripts/local-game/search-stage/calibrate-search-stage.py'))
K = runpy.run_path(str(Path(__file__).with_name('calibrate-search-speed.py')))  # High-QoS workers, as calibrated
Q = runpy.run_path(str(H['ROOT'] / 'scripts/local-game/search-stage/qualify-search-stage.py'))
ROOT, STUDY, OUT, PACKAGES, MANAGED, STAGES, BATCH = (H[k] for k in ('ROOT', 'STUDY', 'OUT', 'PACKAGES', 'MANAGED', 'STAGES', 'BATCH'))
sha, read, write, pins = (H[k] for k in ('sha', 'read', 'write', 'pins'))
FORMAT = 'brass-search-speed-release/1.0.0'


def qualify():
    m = read(OUT / 'build-manifest.json')
    assert pins(OUT / 'BrassNative') == m['nativeFiles'] and pins(ROOT / 'BrassNative') == m['baseNative']
    table = m['startupNsByStage']
    calibration = read(STUDY / 'calibration.json')
    assert calibration['table_ns'] == table, 'Assemble the release from the current calibration first'
    results, failed = [], []
    for model in PACKAGES:
        new_package, old_package = OUT / 'BrassNative' / model, ROOT / 'BrassNative' / model
        positions = Q['sample'](new_package)
        for name in ('policy.json', 'policy-k8.json'):
            new, old = K['worker'](new_package, name), K['installed_worker'](old_package, name)
            assert new.hello['data']['startup_ns_by_stage'] == table and new.hello['data']['batch_policy'] == BATCH, new.hello['data']
            try:
                for p in positions:
                    tag = f"{model}-{name}-{p['id']}"
                    before = C['search'](old, p, 'installed-' + tag)
                    after = C['search'](new, p, 'candidate-' + tag)
                    assert after['estimate_ns'] == table[p['stage']] and after['source'].endswith(p['stage']), after
                    row = dict(model=model, policy=name, id=p['id'], stage=p['stage'], round=p['round'],
                               installed=before, candidate=after, ratio=sum(after['completed']) / sum(before['completed']))
                    results.append(row)
                    ok = after['full'] and after['used'] <= 1 and after['reply_s'] < C['ALLOWANCE_MS'] / 1000
                    if not ok:
                        failed.append(row)
                    print(model, name, p['stage'], p['round'], 'simulations', sum(before['completed']), '->', sum(after['completed']),
                          f"reply {before['reply_s']:.2f} -> {after['reply_s']:.2f} s", '' if ok else f"OVERRUN cost {after['cost_ns'] / 1e6:.3f} ms",
                          flush=True)
            finally:
                new.close(); old.close()
    by = {s: sorted(r['ratio'] for r in results if r['stage'] == s) for s in STAGES}
    medians = {s: v[len(v) // 2] for s, v in by.items()}
    write(OUT / 'qualification.json', dict(format=FORMAT, passed=not failed, manifest_sha256=sha(OUT / 'build-manifest.json'),
        qos=K['QOS'], allowance_ms=C['ALLOWANCE_MS'], startup_ns_by_stage=table, batch_policy=BATCH, median_simulation_ratio_by_stage=medians,
        searches=len(results), overruns=len(failed), results=results))
    if failed:
        # As verify does: raise each overrunning stage to the largest cost the candidate showed there, plus the margin.
        raised = dict(table)
        for s in {r['stage'] for r in failed}:
            top = max(r['candidate']['cost_ns'] for r in results if r['stage'] == s) * (1 + K['MARGIN'])
            raised[s] = int(math.ceil(top / 1000) * 1000)
        calibration['iterations'].append(dict(source='qualification', table_ns=table, failed=len(failed), raised_ns=raised, margin=K['MARGIN'],
            failures=[dict(model=r['model'], id=r['id'], policy=r['policy'], stage=r['stage'], cost_ns=r['candidate']['cost_ns'],
                           used=r['candidate']['used']) for r in failed]))
        calibration.update(table_ns=raised, fallback_ns=max(raised.values()))
        write(STUDY / 'calibration.json', calibration)
        print('Raised', raised, '- run verify for', sorted({r['stage'] for r in failed}), 'then release and qualify again', flush=True)
        sys.exit(2)
    print('Qualified', OUT, 'median simulations ratio by stage', {s: round(v, 2) for s, v in medians.items()}, flush=True)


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
        w = K['worker'](package, 'policy.json')
        try:
            assert w.hello['data']['startup_ns_by_stage'] == m['startupNsByStage'] and w.hello['data']['batch_policy'] == BATCH
            for p in Q['sample'](package)[::6]:  # one action root per stage
                r = C['search'](w, p, f"audit-{model}-{p['id']}")
                assert r['full'] and r['estimate_ns'] == m['startupNsByStage'][p['stage']], r
                rows.append(dict(model=model, stage=p['stage'], search=r))
                print(model, p['stage'], sum(r['completed']), 'simulations', f"reply {r['reply_s']:.2f} s", flush=True)
        finally:
            w.close()
    write(STUDY / 'installed-verification.json', dict(passed=True, version=m['version'], workers=rows,
        qualification_sha256=sha(OUT / 'qualification.json')))


if __name__ == '__main__':
    {'qualify': qualify, 'audit': audit}[sys.argv[1]]()
