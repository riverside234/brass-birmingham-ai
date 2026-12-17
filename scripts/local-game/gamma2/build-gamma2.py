"""Local release 1.4.67: Gamma-2 (the g11870 checkpoint) as the default NN model, and Ultra, an 11,000-simulation
difficulty for every NN model.

Gamma-2 is the exact g11870 checkpoint of artifacts/step5/joint7-v11-2-g6190-soft8-unmasked, the run Gamma-1 (g12310)
came from (test_nn/generation-011870.json; restore it with
`python scripts/training/checkpoints/export-test-nn.py --restore --select g11870`). It is exported and admitted exactly
like Gamma-1 (scripts/local-game/gamma1/build-gamma1.py): trained with reward 3.0.0, labelled 2.0.0 for the search (the
same coefficients and full-game value), admitted mechanically. The user named it Gamma-2 and made it the default model
(2026-12-17): the chooser lists it first with a "Default" badge, and a seat with no installed model remembered starts
on it.

Ultra: the worker's simulation choices become 3000/5000/7000/9000/11000 (`SIMULATIONS` in
native/brass-ai-worker/src/local.rs), so every package gets the rebuilt worker and policies listing 11000 with its c2
from the 1.4.65 hold rule (weight 123). The cap stays 4 ms per simulation: 44 s plus the 1 s delivery grace. V4 seats
keep their four allowances; Ultra is offered on NN seats only.

Stages: `export` (Gamma-1's export, re-targeted), `binaries` (the four workers from native/; worker tests for each
feature), `measure` (Gamma-2's thinking time at every count on the 15 positions that measured 1.4.65, for the chooser's
ranges), `managed` (Gamma-1's managed stage on the 1.4.66 build, with this release's sources), `release`, `candidate`.
"""
import math
import re
import runpy
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
G1 = runpy.run_path(str(ROOT / 'scripts/local-game/gamma1/build-gamma1.py'))
TREE = G1['TREE']
sha, read, write, pins, MANAGED, tools = (G1[k] for k in ('sha', 'read', 'write', 'pins', 'MANAGED', 'tools'))
POLICIES, LEGACY = G1['POLICIES'], G1['LEGACY']
STUDY = ROOT / 'artifacts/gamma2'
BASE_VERSION = G1['VERSION']  # 1.4.66-rust-local
BASE = G1['OUT']  # artifacts/gamma1/release-1.4.66
VERSION = '1.4.67-rust-local'
MODEL_DIR = STUDY / 'model'
WORKERS = STUDY / 'native-build-1.4.67'
SCRATCH = STUDY / 'scratch'  # the Gamma-2 package for `measure`, before the release exists
OUT = STUDY / 'release-1.4.67'
NATIVE = ROOT / 'native'

SIMULATIONS = (3000, 5000, 7000, 9000, 11000)  # Easy, Mid, Hard, Max, Ultra
assert SIMULATIONS[:4] == TREE['SIMULATIONS']
C2 = {k: {s: TREE['hold_c2'](k, s) for s in SIMULATIONS} for k in (8, 16, 32)}
assert all({s: C2[k][s] for s in SIMULATIONS[:4]} == TREE['C2'][k] for k in C2)  # the four 1.4.65 values stay
assert {k: C2[k][11000] for k in C2} == {8: 0.038, 16: 0.047, 32: 0.056}, C2
MAX_EDGES = TREE['MAX_EDGES']  # 6,000,000: 11,000 simulations on the widest root hold about 3.8M edges
KEYS = ('easy', 'mid', 'hard', 'max', 'ultra')

BUNDLE = ROOT / 'test_nn/joint7-v11-2-g6190-soft8-unmasked-406bab7d-g11870-024f02eb7187-85d727a604f9'
GENERATION = 11870
CHECKPOINT = '024f02eb71874214e88ab84aeae0bde4cd1990ea8d7d0b0669c533970484d641'
TRAINING_MODEL = 'c30e3cc8dc297b21d9dd3232dbc54c73f88c06d27a1303d3863e116c772730f2'
REWARD_ID = G1['REWARD_ID']  # Beta-Plus's and Gamma-1's 2.0.0 search reward
PACKAGE = 'gamma2-g11870'
FEATURE = 'local-gamma2'
UPDATED = dict(G1['FEATURES'])  # beta-g1290, beta2-g1190, gamma1-g12310: the installed packages, new worker and policies
FEATURES = {**UPDATED, PACKAGE: FEATURE}
TEMPLATE = 'gamma1-g12310'  # the same reward, admission kind and policy layout
BACKEND = 'brass-gumbel-is-mcts/gamma2-g11870-v1'
PROFILE = 'gamma2-g11870-neutral/1.0.0'
SCOPE = 'part1-local-gamma2-test'
DECISION = 'user-2026-12-17'

MANAGED_BASE = G1['MANAGED_OUT']  # artifacts/gamma1/managed-1.4.66
MANAGED_SCOPE = ['src/BrassLocalAI/Native/NativeModel.cs', 'src/BrassLocalAI/Native/NativePackage.cs',
                 'src/BrassLocalAI/Policy/AiSelectionCatalog.cs', 'src/BrassLocalAI/Policy/DifficultyCatalog.cs',
                 'src/BrassLocalAI/Policy/ProfileCatalog.cs', 'src/BrassLocalAI/Unity/AiSelectionPanel.cs',
                 'src/BrassLocalAI/Unity/LocalMenu.cs']
MANAGED_OUT = STUDY / 'managed-1.4.67'
README = ('Gamma-2: the exact g11870 checkpoint (joint7-v11-2-g6190-soft8-unmasked). shared_tree_v1: one shared search '
          'tree on one thread per performance core; ONNX Runtime CPU sessions share one weight copy.\n'
          'Original policy/utility weights; no fitting or new calibration receipt. Trained with reward 3.0.0 (the VP '
          'paid in two parts); searched with the 2.0.0 contract, the same coefficients and the same full-game value.\n'
          'Reward: win=1, placement=.1, VP=.001 cap180; insolvency=.0025 cap.025.\n'
          'Sources: native-source.zip and model/export-source.zip. Existing dependency notices apply.\n'
          'Rebuild native/: cargo build --offline --locked --release --bin brass-ai-local --features local-gamma2\n')


def retarget(stage, **names):
    """Run one of Gamma-1's stages with its module constants replaced (the same steps on this release's inputs)."""
    stage.__globals__.update(names)
    return stage()


def export():
    retarget(G1['export'], BUNDLE=BUNDLE, GENERATION=GENERATION, CHECKPOINT=CHECKPOINT, TRAINING_MODEL=TRAINING_MODEL,
             MODEL_DIR=MODEL_DIR, __file__=str(Path(__file__).resolve()))


def binaries():
    assert not WORKERS.exists(), 'Preserve existing build evidence'
    support, env, cargo = tools()
    checkout = WORKERS / 'n'
    shutil.copytree(NATIVE, checkout / 'native', ignore=shutil.ignore_patterns('target', '__pycache__'))
    support['native_fingerprint'].__globals__['NATIVE'] = checkout / 'native'
    source_hash = support['native_fingerprint']()
    support['native_fingerprint'].__globals__['NATIVE'] = NATIVE
    assert support['native_fingerprint']() == source_hash, 'The copy differs from native/'
    with zipfile.ZipFile(WORKERS / 'native-source.zip', 'w', zipfile.ZIP_DEFLATED) as archive:
        for file in sorted(checkout.rglob('*')):
            if file.is_file():
                archive.write(file, file.relative_to(checkout).as_posix())
    target = ROOT / 'artifacts/nn-temperature/target'  # the 1.4.63-1.4.66 build directory; each worker is copied out
    env.update(CARGO_TARGET_DIR=str(target), CARGO_INCREMENTAL='0')
    for package, feature in FEATURES.items():
        print('Building', package, flush=True)
        with (WORKERS / (package + '.log')).open('wb') as log:
            subprocess.run([str(cargo), 'build', '--release', '--offline', '--locked', '--bin', 'brass-ai-local',
                            '--features', feature], cwd=checkout / 'native', env=env, check=True,
                           stdout=log, stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NO_WINDOW)
        shutil.copyfile(target / 'x86_64-pc-windows-gnu/release/brass-ai-local.exe', WORKERS / (package + '.exe'))
    # The core is unchanged since 1.4.65; local.rs (the simulation choices) and local_model.rs change.
    for feature in FEATURES.values():
        print('Testing the worker,', feature, flush=True)
        with (WORKERS / f'worker-tests-{feature}.log').open('wb') as log:
            subprocess.run([str(cargo), 'test', '--release', '--offline', '--locked', '-p', 'brass-ai-worker', '--lib',
                            '--features', feature], cwd=checkout / 'native', env=env, check=True, stdout=log,
                           stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NO_WINDOW)
    write(WORKERS / 'build.json', dict(source_sha256=source_hash, source='native/', packages=list(FEATURES),
          workers={p: sha(WORKERS / (p + '.exe')) for p in FEATURES}))
    print('Built workers', WORKERS, source_hash, flush=True)


def five(policy):
    """A 1.4.65/1.4.66 shared-tree policy with Ultra: 11000 in the choices and its c2; everything else unchanged."""
    k = policy['k']
    assert policy['method'] == 'shared_tree_v1' and policy['simulations'] == list(SIMULATIONS[:4]), policy['simulations']
    assert {int(s): c for s, c in policy['c2_by_simulations'].items()} == {s: C2[k][s] for s in SIMULATIONS[:4]}
    assert policy['config']['max_edges'] == MAX_EDGES and policy['deadline_ms_per_simulation'] == 4
    return dict(policy, simulations=list(SIMULATIONS), c2_by_simulations={str(s): C2[k][s] for s in SIMULATIONS})


def gamma2(out):
    """BrassNative/gamma2-g11870 at `out`: Gamma-1's installed layout and policies with Ultra, Gamma-2's model."""
    model = read(MODEL_DIR / 'manifest.json')
    receipt = read(MODEL_DIR / 'export-receipt.json')
    built = read(WORKERS / 'build.json')
    assert receipt['passed'] and model['checkpoint_sha256'] == CHECKPOINT and model['reward_id'] == REWARD_ID
    assert receipt['training_model_id'] == TRAINING_MODEL and receipt['generation'] == GENERATION
    template = ROOT / 'BrassNative' / TEMPLATE
    directory = out / 'BrassNative' / PACKAGE
    directory.mkdir(parents=True)
    shutil.copyfile(WORKERS / (PACKAGE + '.exe'), directory / 'brass-ai-local.exe')
    shutil.copyfile(WORKERS / 'native-source.zip', directory / 'native-source.zip')
    shutil.copytree(MODEL_DIR, directory / 'model')
    warm = read(template / 'warmup.json')
    assert warm['ledger']['spent'] == [0.] * 4 and warm['reward'] == dict(receipt['reward'])
    warm['context'].update(model_id=model['model_id'], profile_id=PROFILE, reward_id=model['reward_id'], max_cost=model['max_cost'],
                           remaining=[model['max_cost']] * 4)
    write(directory / 'warmup.json', warm)
    acceptance = dict(version='brass-local-utility-acceptance/1.0.0', scope=SCOPE, decision=DECISION,
                      model_id=model['model_id'], export_sha256=model['export_sha256'], checkpoint_sha256=CHECKPOINT,
                      utility_calibration=None, final_model=False)
    for name in POLICIES:
        p = five(read(template / name))
        p.update(backend=BACKEND, model_manifest_sha256=sha(directory / 'model/manifest.json'), acceptance=acceptance,
                 warmup_sha256=sha(directory / 'warmup.json'))
        write(directory / name, p)
    (directory / 'README.txt').write_text(README, encoding='utf-8')
    listed = read(template / 'build.json')
    listed.update(backend=BACKEND, scope=SCOPE[len('part1-'):], source_sha256=built['source_sha256'])
    for pin in listed['files']:
        pin['sha256'] = sha(directory / pin['path'])
    write(directory / 'build.json', listed)
    return directory


def assemble(out):
    """BrassNative for 1.4.67 at `out`: the installed packages with the new worker and Ultra policies, plus Gamma-2."""
    built = read(WORKERS / 'build.json')
    for package in UPDATED:
        directory = out / 'BrassNative' / package
        shutil.copytree(ROOT / 'BrassNative' / package, directory)
        shutil.copyfile(WORKERS / (package + '.exe'), directory / 'brass-ai-local.exe')
        shutil.copyfile(WORKERS / 'native-source.zip', directory / 'native-source.zip')
        for name in POLICIES:
            write(directory / name, five(read(directory / name)))
        listed = read(directory / 'build.json')
        listed['source_sha256'] = built['source_sha256']
        for pin in listed['files']:
            if pin['path'] in ('brass-ai-local.exe', 'native-source.zip', *POLICIES):
                pin['sha256'] = sha(directory / pin['path'])
            else:
                assert pin['sha256'] == sha(directory / pin['path']), pin['path']
        write(directory / 'build.json', listed)
    gamma2(out)


def measure():
    """Gamma-2's thinking time at every count (K16, T1.0) on the 15 positions that measured 1.4.65 (Beta-Plus), in a
    scratch copy of its package. The chooser quotes [floor(fastest), ceil(slowest)] seconds per difficulty."""
    target = STUDY / 'measurement.json'
    assert not target.exists() and not SCRATCH.exists(), 'Preserve existing measurement evidence'
    TQ = runpy.run_path(str(ROOT / 'scripts/local-game/shared-tree/qualify-shared-tree.py'))
    M = TQ['M']
    directory = gamma2(SCRATCH)
    rows = []
    w = M['Worker'](directory, 'policy.json')
    try:
        d = w.hello['data']
        assert d['simulations'] == list(SIMULATIONS) and d['k'] == 16 and d['policy_temperature'] == 1.0, d
        for p in M['dec15'](directory):
            for simulations in SIMULATIONS:
                r, ok = TQ['check'](w, p, simulations, f'measure-{p["id"]}-{simulations}', MAX_EDGES)
                assert ok, r
                rows.append(dict(r, simulations=simulations))
    finally:
        w.close()
    thinking, quote = {}, {}
    for key, simulations in zip(KEYS, SIMULATIONS):
        seconds = sorted(r['search_s'] for r in rows if r['simulations'] == simulations)
        thinking[str(simulations)] = dict(searches=len(seconds), min_s=round(seconds[0], 2),
            median_s=round(seconds[len(seconds) // 2], 2), max_s=round(seconds[-1], 2), cap_s=simulations * 4 / 1000,
            by_stage={s: round(max(r['search_s'] for r in rows if r['simulations'] == simulations and r['stage'] == s), 2)
                      for s in sorted({r['stage'] for r in rows})})
        quote[key] = [math.floor(seconds[0]), math.ceil(seconds[-1])]
    write(target, dict(model=PACKAGE, k=16, temperature=1.0, positions='measure-shared-tree.py dec15',
        thinking_k16=thinking, native_seconds=quote, peak_edges=max(r.get('edges') or 0 for r in rows),
        peak_private_mb=max(r['peak_private_mb'] for r in rows), rows=rows))
    shutil.rmtree(SCRATCH)
    for key, value in thinking.items():
        print(key, value, flush=True)
    print('native_seconds', quote, flush=True)


def managed():
    """BrassLegacyAI.dll for 1.4.67: Gamma-1's managed stage on the 1.4.66 build with this release's sources."""
    retarget(G1['managed'], MANAGED_BASE=MANAGED_BASE, MANAGED_SCOPE=MANAGED_SCOPE, MANAGED_OUT=MANAGED_OUT)


def quoted_seconds():
    """DifficultyCatalog.NativeSeconds as compiled: {key: [low, high]}."""
    text = (ROOT / 'src/BrassLocalAI/Policy/DifficultyCatalog.cs').read_text(encoding='utf-8')
    body = text[text.index('static int[] NativeSeconds'):]
    body = body[:body.index('default:')]
    return {k: [int(a), int(b)] for k, a, b in re.findall(r'case "(\w+)": return new\[\] \{ (\d+), (\d+) \};', body)}


def release():
    assert not OUT.exists(), 'Preserve existing build evidence'
    receipt = ROOT / 'artifacts/patch-installation.json'
    installed = read(receipt)
    receipt_hash = sha(receipt)
    assert installed['version'] == BASE_VERSION, installed['version']
    base_native = pins(ROOT / 'BrassNative')
    assert base_native == read(BASE / 'build-manifest.json')['nativeFiles'], 'The installed packages differ from 1.4.66'
    for file in installed['files']:
        assert sha(ROOT / MANAGED / file['name']) == file['sha256'].lower(), file['name']
    measured = read(STUDY / 'measurement.json')
    quoted = quoted_seconds()
    assert quoted['ultra'] == measured['native_seconds']['ultra'], (quoted, measured['native_seconds'])
    for key in KEYS:  # every Gamma-2 search falls inside the range the chooser quotes
        low, high = quoted[key]
        assert low <= measured['native_seconds'][key][0] and measured['native_seconds'][key][1] <= high, (key, quoted, measured)
    assemble(OUT)
    native = pins(OUT / 'BrassNative')
    base_paths = {p['path'] for p in base_native}
    assert base_paths <= {p['path'] for p in native}
    added = sorted(p['path'] for p in native if p['path'] not in base_paths)
    changed = sorted(p['path'] for p in native if p['path'] in base_paths and p not in base_native)
    names = ('brass-ai-local.exe', 'native-source.zip', 'build.json', *POLICIES)
    assert changed == sorted(f'{p}/{n}' for p in UPDATED for n in names), changed
    assert added and all(p.startswith(PACKAGE + '/') for p in added), added
    built = read(MANAGED_OUT / 'build.json')
    assert [f['name'] for f in built['files']] == [f['name'] for f in installed['files']]
    for f, old in zip(built['files'], installed['files']):
        assert (f['sha256'] != old['sha256'].upper()) == (f['name'] == LEGACY), f['name']
    for pin in built['sourcePins']:
        assert sha(MANAGED_OUT / 'runtime' / pin['path']) == pin['sha256'], pin['path']
    for name in MANAGED_SCOPE:
        assert sha(ROOT / name) == sha(MANAGED_OUT / 'runtime' / name), f'{name} changed after the managed build'
    (OUT / MANAGED).mkdir(parents=True)
    shutil.copyfile(MANAGED_OUT / 'Managed' / LEGACY, OUT / MANAGED / LEGACY)
    assert sha(OUT / MANAGED / LEGACY).upper() == next(f['sha256'] for f in built['files'] if f['name'] == LEGACY)
    assert sha(receipt) == receipt_hash and pins(ROOT / 'BrassNative') == base_native
    model = read(MODEL_DIR / 'manifest.json')
    write(OUT / 'build-manifest.json', dict(version=VERSION, baseVersion=BASE_VERSION, stockSha256=installed['stockSha256'],
        baseFiles=installed['files'], files=built['files'], managedBuildSha256=sha(MANAGED_OUT / 'build.json'),
        baseNative=base_native, nativeFiles=native, addedNative=added, changedNative=changed, removedNative=[],
        installedBaselineReceiptSha256=receipt_hash, nativeSourceSha256=read(WORKERS / 'build.json')['source_sha256'],
        simulations=list(SIMULATIONS), difficultyKeys=list(KEYS), deadlineMsPerSimulation=4,
        c2BySimulations={str(k): {str(s): c for s, c in v.items()} for k, v in C2.items()},
        nativeSeconds=quoted, measurementSha256=sha(STUDY / 'measurement.json'),
        gamma2=dict(package=PACKAGE, label='Gamma-2', key='gamma-2', generation=GENERATION, checkpoint_sha256=CHECKPOINT,
                    model_id=model['model_id'], training_model_id=TRAINING_MODEL, export_sha256=model['export_sha256'],
                    reward_id=REWARD_ID, backend=BACKEND, feature=FEATURE, default=True,
                    exportReceiptSha256=sha(MODEL_DIR / 'export-receipt.json')),
        workerTests={f: sha(WORKERS / f'worker-tests-{f}.log') for f in FEATURES.values()},
        # What built and qualifies the release; install-gamma2.ps1 and test-gamma2.ps1 consume it and stay editable.
        sourcePins=[dict(path=p.relative_to(ROOT).as_posix(), sha256=sha(p)) for p in sorted([
            HERE / 'build-gamma2.py', HERE / 'qualify-gamma2.py', NATIVE / 'brass-ai-worker/Cargo.toml',
            NATIVE / 'brass-ai-worker/src/local_model.rs', NATIVE / 'brass-ai-worker/src/local.rs',
            *(ROOT / n for n in MANAGED_SCOPE)])]))
    print('Built', OUT, flush=True)


CANDIDATE = G1['CANDIDATE']  # artifacts/card-tracker-player, the spare game copy


def candidate():
    """The release in the spare game copy (the installed game is not touched); its previous BrassNative is kept."""
    game = CANDIDATE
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
            current.rename(game / 'artifacts' / ('native-retained-gamma2-' + time.strftime('%Y%m%dT%H%M%S')))
        shutil.copytree(OUT / 'BrassNative', current)
    assert pins(game / 'BrassNative') == m['nativeFiles']
    print('Candidate ready', game, flush=True)


if __name__ == '__main__':
    {'export': export, 'binaries': binaries, 'measure': measure, 'managed': managed, 'release': release,
     'candidate': candidate}[sys.argv[1]]()
