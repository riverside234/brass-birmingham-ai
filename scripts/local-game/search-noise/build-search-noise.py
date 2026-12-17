"""Local release 1.4.68: random search noise and c_scale 0.1 for every NN search, as in training (user, 2026-12-17).

Random seeds: up to 1.4.67 the local worker drew a turn's Gumbel noise from the policy's fixed `config.seed` (7, plus the
session's request count) and its hidden-card samples from the game's fixed `sample_seed` (17), so a position always got
the same noise and the same move. Training draws a random sampling seed per game and uses it plus the decision row for
both (lab-native/src/teacher.rs). The worker now reads `"seeds": "random"` from the policy and draws a fresh seed at each
turn's first request: the Gumbel draws use it, and each request's hidden-card samples use it plus the request's place in
the turn. `"seeds": "fixed"` restores the old behaviour (native/brass-ai-worker/src/local.rs, `Seeds`).

c_scale: the policies' `c2_by_simulations` held the Q weight near the 1.4.64 8 s weight (1.4.65 hold rule, 0.1 down to
0.038 at the higher counts). 1.4.68 lists C_SCALE = 0.1 at every count and K, the training value. The worker still reads
the map from the policy, so going back is a policy change (or `install-search-noise.ps1 -Action Rollback`).

The four installed packages (Beta, Beta-Plus, Gamma-1, Gamma-2) get the rebuilt worker, its source archive, the six
policies and build.json; models, warm-ups and READMEs are unchanged.

Thinking time: Gamma-2's medians stayed within a few percent of 1.4.67, but its slowest searches went past three quoted
ranges (Hard 10.2 s, Max 13.2 s, Ultra 16.6 s), so BrassLegacyAI.dll quotes 3-11, 4-14 and 5-17 s
(DifficultyCatalog.NativeSeconds); Easy 1-5 and Mid 2-7 still hold.

Stages: `binaries` (the four workers from native/, worker tests for each feature), `measure` (Gamma-2's thinking time at
every count on the 15 positions that measured 1.4.65-1.4.67), `managed` (1.4.67's managed stage with the new ranges),
`release` (checks the measurement against the compiled ranges), `candidate`.
"""
import math
import runpy
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
G2 = runpy.run_path(str(ROOT / 'scripts/local-game/gamma2/build-gamma2.py'))
sha, read, write, pins, MANAGED = (G2[k] for k in ('sha', 'read', 'write', 'pins', 'MANAGED'))
POLICIES, SIMULATIONS, KEYS, MAX_EDGES = G2['POLICIES'], G2['SIMULATIONS'], G2['KEYS'], G2['MAX_EDGES']
STUDY = ROOT / 'artifacts/search-noise'
BASE_VERSION = G2['VERSION']  # 1.4.67-rust-local
BASE = G2['OUT']  # artifacts/gamma2/release-1.4.67
VERSION = '1.4.68-rust-local'
WORKERS = STUDY / 'native-build-1.4.68'
SCRATCH = STUDY / 'scratch'  # Gamma-2 for `measure`, before the release exists
OUT = STUDY / 'release-1.4.68'
NATIVE = ROOT / 'native'
PACKAGES = dict(G2['FEATURES'])  # beta-g1290, beta2-g1190, gamma1-g12310, gamma2-g11870 -> worker features
MEASURED = G2['PACKAGE']  # Gamma-2, the slowest model (1.4.67 measurement)

MANAGED_BASE = G2['MANAGED_OUT']  # artifacts/gamma2/managed-1.4.67
MANAGED_SCOPE = ['src/BrassLocalAI/Policy/DifficultyCatalog.cs']
MANAGED_OUT = STUDY / 'managed-1.4.68'
LEGACY = G2['LEGACY']  # BrassLegacyAI.dll

C_SCALE = 0.1  # c2 at every simulation count and K; the 1.4.65-1.4.67 map is BASE_C2
SEEDS = 'random'  # 'fixed' is the 1.4.67 behaviour
BASE_C2 = G2['C2']  # {k: {simulations: c2}}, the hold rule
C2 = {k: {s: C_SCALE for s in SIMULATIONS} for k in BASE_C2}


def binaries():
    """The four workers and their tests: 1.4.67's stage with this release's build folder."""
    G2['retarget'](G2['binaries'], WORKERS=WORKERS)


def settings(policy):
    """A 1.4.67 policy with c_scale C_SCALE at every count and random seeds; everything else unchanged."""
    k = policy['k']
    assert policy['method'] == 'shared_tree_v1' and policy['simulations'] == list(SIMULATIONS) and 'seeds' not in policy
    assert {int(s): c for s, c in policy['c2_by_simulations'].items()} == BASE_C2[k], policy['c2_by_simulations']
    assert policy['config']['seed'] == 7 and policy['config']['c2'] == 0.1 and policy['deadline_ms_per_simulation'] == 4
    return dict(policy, c2_by_simulations={str(s): C2[k][s] for s in SIMULATIONS}, seeds=SEEDS)


def package(name, out):
    """BrassNative/<name> at `out`: the installed package with the new worker, its source and the 1.4.68 policies."""
    built = read(WORKERS / 'build.json')
    directory = out / 'BrassNative' / name
    shutil.copytree(ROOT / 'BrassNative' / name, directory)
    shutil.copyfile(WORKERS / (name + '.exe'), directory / 'brass-ai-local.exe')
    shutil.copyfile(WORKERS / 'native-source.zip', directory / 'native-source.zip')
    for policy in POLICIES:
        write(directory / policy, settings(read(directory / policy)))
    listed = read(directory / 'build.json')
    listed['source_sha256'] = built['source_sha256']
    for pin in listed['files']:
        if pin['path'] in ('brass-ai-local.exe', 'native-source.zip', *POLICIES):
            pin['sha256'] = sha(directory / pin['path'])
        else:
            assert pin['sha256'] == sha(directory / pin['path']), pin['path']
    write(directory / 'build.json', listed)
    return directory


def measure():
    """Gamma-2's thinking time (K16, T1.0) at every count on 1.4.65's 15 positions, with c_scale 0.1 and random seeds,
    in a scratch copy of its package. The chooser's quoted ranges must still hold."""
    target = STUDY / 'measurement.json'
    assert not target.exists() and not SCRATCH.exists(), 'Preserve existing measurement evidence'
    TQ = runpy.run_path(str(ROOT / 'scripts/local-game/shared-tree/qualify-shared-tree.py'))
    M = TQ['M']
    directory = package(MEASURED, SCRATCH)
    rows = []
    w = M['Worker'](directory, 'policy.json')
    try:
        d = w.hello['data']
        assert d['simulations'] == list(SIMULATIONS) and d['k'] == 16 and d['seeds'] == SEEDS, d
        assert d['c2_by_simulations'] == {str(s): C_SCALE for s in SIMULATIONS}, d
        for p in M['dec15'](directory):
            for simulations in SIMULATIONS:
                r, ok = TQ['check'](w, p, simulations, f'measure-{p["id"]}-{simulations}', MAX_EDGES)
                assert ok, r
                rows.append(dict(r, simulations=simulations))
    finally:
        w.close()
    thinking, quote = {}, {}
    before = read(G2['STUDY'] / 'measurement.json')['thinking_k16']
    for key, simulations in zip(KEYS, SIMULATIONS):
        seconds = sorted(r['search_s'] for r in rows if r['simulations'] == simulations)
        thinking[str(simulations)] = dict(searches=len(seconds), min_s=round(seconds[0], 2),
            median_s=round(seconds[len(seconds) // 2], 2), max_s=round(seconds[-1], 2), cap_s=simulations * 4 / 1000,
            median_1467_s=before[str(simulations)]['median_s'], max_1467_s=before[str(simulations)]['max_s'])
        quote[key] = [math.floor(seconds[0]), math.ceil(seconds[-1])]
    write(target, dict(model=MEASURED, k=16, temperature=1.0, positions='measure-shared-tree.py dec15', c_scale=C_SCALE,
        seeds=SEEDS, thinking_k16=thinking, native_seconds=quote, peak_edges=max(r.get('edges') or 0 for r in rows),
        peak_private_mb=max(r['peak_private_mb'] for r in rows), rows=rows))
    shutil.rmtree(SCRATCH)
    for key, value in thinking.items():
        print(key, value, flush=True)
    print('native_seconds', quote, flush=True)


def managed():
    """BrassLegacyAI.dll for 1.4.68: 1.4.67's managed stage on its build, with the new quoted ranges."""
    G2['retarget'](G2['G1']['managed'], MANAGED_BASE=MANAGED_BASE, MANAGED_SCOPE=MANAGED_SCOPE, MANAGED_OUT=MANAGED_OUT)


def release():
    assert not OUT.exists(), 'Preserve existing build evidence'
    receipt = ROOT / 'artifacts/patch-installation.json'
    installed = read(receipt)
    receipt_hash = sha(receipt)
    assert installed['version'] == BASE_VERSION, installed['version']
    base_native = pins(ROOT / 'BrassNative')
    assert base_native == read(BASE / 'build-manifest.json')['nativeFiles'], 'The installed packages differ from 1.4.67'
    for file in installed['files']:
        assert sha(ROOT / MANAGED / file['name']) == file['sha256'].lower(), file['name']
    measured = read(STUDY / 'measurement.json')
    quoted = G2['quoted_seconds']()  # as DifficultyCatalog.cs compiles them
    for key in KEYS:  # every Gamma-2 search falls inside the range the chooser quotes
        low, high = quoted[key]
        assert low <= measured['native_seconds'][key][0] and measured['native_seconds'][key][1] <= high, (key, quoted, measured)
    built = read(MANAGED_OUT / 'build.json')
    assert [f['name'] for f in built['files']] == [f['name'] for f in installed['files']]
    for f, old in zip(built['files'], installed['files']):
        assert (f['sha256'] != old['sha256'].upper()) == (f['name'] == LEGACY), f['name']
    for pin in built['sourcePins']:
        assert sha(MANAGED_OUT / 'runtime' / pin['path']) == pin['sha256'], pin['path']
    for name in MANAGED_SCOPE:
        assert sha(ROOT / name) == sha(MANAGED_OUT / 'runtime' / name), f'{name} changed after the managed build'
    for name in PACKAGES:
        package(name, OUT)
    native = pins(OUT / 'BrassNative')
    assert {p['path'] for p in native} == {p['path'] for p in base_native}
    changed = sorted(p['path'] for p in native if p not in base_native)
    names = ('brass-ai-local.exe', 'native-source.zip', 'build.json', *POLICIES)
    assert changed == sorted(f'{p}/{n}' for p in PACKAGES for n in names), changed
    (OUT / MANAGED).mkdir(parents=True)
    shutil.copyfile(MANAGED_OUT / 'Managed' / LEGACY, OUT / MANAGED / LEGACY)
    assert sha(OUT / MANAGED / LEGACY).upper() == next(f['sha256'] for f in built['files'] if f['name'] == LEGACY)
    assert sha(receipt) == receipt_hash and pins(ROOT / 'BrassNative') == base_native
    write(OUT / 'build-manifest.json', dict(version=VERSION, baseVersion=BASE_VERSION, stockSha256=installed['stockSha256'],
        baseFiles=installed['files'], files=built['files'], managedBuildSha256=sha(MANAGED_OUT / 'build.json'), baseNative=base_native, nativeFiles=native, addedNative=[],
        changedNative=changed, removedNative=[], installedBaselineReceiptSha256=receipt_hash,
        nativeSourceSha256=read(WORKERS / 'build.json')['source_sha256'], simulations=list(SIMULATIONS),
        seeds=SEEDS, cScale=C_SCALE, c2BySimulations={str(k): {str(s): c for s, c in v.items()} for k, v in C2.items()},
        baseC2BySimulations={str(k): {str(s): c for s, c in v.items()} for k, v in BASE_C2.items()},
        nativeSeconds=quoted, measurementSha256=sha(STUDY / 'measurement.json'),
        workerTests={f: sha(WORKERS / f'worker-tests-{f}.log') for f in PACKAGES.values()},
        # What built and qualifies the release; install-search-noise.ps1 and test-search-noise.ps1 stay editable.
        sourcePins=[dict(path=p.relative_to(ROOT).as_posix(), sha256=sha(p)) for p in sorted([
            HERE / 'build-search-noise.py', HERE / 'qualify-search-noise.py', NATIVE / 'brass-ai-worker/src/local.rs',
            *(ROOT / n for n in MANAGED_SCOPE)])]))
    print('Built', OUT, flush=True)


def candidate():
    """The release in the spare game copy (the installed game is not touched); its previous BrassNative is kept."""
    game = G2['CANDIDATE']
    assert (game / 'BrassBirminghamUnity.exe').is_file() and game.resolve().is_relative_to(ROOT.resolve())
    m = read(OUT / 'build-manifest.json')
    for dll in sorted((ROOT / MANAGED).glob('*.dll')):
        target = game / MANAGED / dll.name
        if not target.is_file() or sha(target) != sha(dll):
            shutil.copyfile(dll, target)
    shutil.copyfile(OUT / MANAGED / LEGACY, game / MANAGED / LEGACY)
    for f in m['files']:
        assert sha(game / MANAGED / f['name']) == f['sha256'].lower(), f['name']
    if pins(game / 'BrassNative') != m['nativeFiles']:
        current = game / 'BrassNative'
        if current.exists():
            current.rename(game / 'artifacts' / ('native-retained-search-noise-' + time.strftime('%Y%m%dT%H%M%S')))
        shutil.copytree(OUT / 'BrassNative', current)
    assert pins(game / 'BrassNative') == m['nativeFiles']
    print('Candidate ready', game, flush=True)


if __name__ == '__main__':
    {'binaries': binaries, 'measure': measure, 'managed': managed, 'release': release, 'candidate': candidate}[sys.argv[1]]()
