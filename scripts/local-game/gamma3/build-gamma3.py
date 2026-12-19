"""Local release 1.4.70 (user, 2026-12-18): Gamma-3 (the g12630 checkpoint), Q-weight cap 50 by default, and the
shared tree only.

The user's request: "1/Remove the older version search (Separate trees) from the game UI selection. 2/Local game default
Q weight set to 50 (from current 123). 3/... The g12630 is export. Add it to the local game. Call it Gamma-3."

Gamma-3 is the exact g12630 checkpoint of artifacts/step5/joint7-v11-2-g6190-soft8-unmasked, the run Gamma-1 (g12310)
and Gamma-2 (g11870) came from (test_nn/generation-012630.json; restore it with
`python scripts/training/checkpoints/export-test-nn.py --restore --select g12630`). It is exported and admitted exactly
like them (scripts/local-game/gamma1/build-gamma1.py): trained with reward 3.0.0, labelled 2.0.0 for the search (the
same coefficients and full-game value), admitted mechanically. Gamma-2 stays the default model (the user's 2026-12-17
choice); the chooser lists Gamma-3 after it, as the most recently added.

Separate trees: the chooser no longer offers them, and the policies drop `separate_trees`, so every worker offers the
shared tree only and builds no second search (1.4.69's pair cost about 0.4 s of start-up and 145 MB per worker). The
worker keeps the code: a policy that lists the settings offers it again. A 1.4.69 save that names separate trees for a
seat plays the shared tree.

Q-weight cap: new NN seats start at 50 (NativePackage.DefaultQWeightCap). The four caps (50, 64, 96, 123) and their c2
maps are unchanged. A save without a cap still means 123, as 1.4.69 wrote it; setup preferences from 1.4.69 and earlier
that hold 123 (or no cap), the old default, move to 50 (LocalSetupPreferences version 4).

Thinking time is not measured again (user, 2026-12-18: the three Gamma models share one structure, as do Beta and
Beta-Plus): Gamma-3 has Gamma-2's architecture (the same model-config.json), so the chooser keeps the ranges 1.4.68
measured on Gamma-2 (artifacts/search-noise/measurement.json); a cap changes c2, not the work per simulation. For the
same reason qualify-gamma3.py searches with one model of each kind and only starts the others.

Stages: `export` (Gamma-1's export, re-targeted), `binaries` (the five workers from native/; worker tests for each
feature), `managed`, `release` (the chooser's ranges must be 1.4.69's), `candidate`.
"""
import runpy
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
Q = runpy.run_path(str(ROOT / 'scripts/local-game/q-cap-trees/build-q-cap-trees.py'))
N, G2 = Q['N'], Q['G2']
G1 = G2['G1']
sha, read, write, pins, MANAGED = (Q[k] for k in ('sha', 'read', 'write', 'pins', 'MANAGED'))
POLICIES, SIMULATIONS, KEYS, MAX_EDGES, LEGACY = Q['POLICIES'], Q['SIMULATIONS'], Q['KEYS'], Q['MAX_EDGES'], Q['LEGACY']
STUDY = ROOT / 'artifacts/gamma3'
BASE_VERSION = Q['VERSION']  # 1.4.69-rust-local
BASE = Q['OUT']  # artifacts/q-cap-trees/release-1.4.69
VERSION = '1.4.70-rust-local'
MODEL_DIR = STUDY / 'model'
WORKERS = STUDY / 'native-build-1.4.70'
OUT = STUDY / 'release-1.4.70'
NATIVE = ROOT / 'native'
TIMING = N['STUDY'] / 'measurement.json'  # 1.4.68's Gamma-2 measurement, behind the chooser's ranges

CAPS = Q['CAPS']  # 50, 64, 96, 123: unchanged
DEFAULT_CAP = 50  # the chooser's default from 1.4.70 (NativePackage.DefaultQWeightCap)
SEEDS, C_SCALE = Q['SEEDS'], Q['C_SCALE']  # random seeds and c_scale 0.1, kept

BUNDLE = ROOT / 'test_nn/joint7-v11-2-g6190-soft8-unmasked-406bab7d-g12630-ae8dba97e4f3-85d727a604f9'
GENERATION = 12630
CHECKPOINT = 'ae8dba97e4f34c744b5b59111a9ec9a2f43f53bf15fba3da054bfa24828b0569'
TRAINING_MODEL = '6b2b34bc929ecd59ff6039df7ec65a53a18ed177b9d816ab5635723d194ab612'
REWARD_ID = G1['REWARD_ID']  # Beta-Plus's, Gamma-1's and Gamma-2's 2.0.0 search reward
PACKAGE = 'gamma3-g12630'
FEATURE = 'local-gamma3'
UPDATED = dict(Q['PACKAGES'])  # beta-g1290, beta2-g1190, gamma1-g12310, gamma2-g11870: new worker and policies
FEATURES = {**UPDATED, PACKAGE: FEATURE}
TEMPLATE = 'gamma2-g11870'  # the same reward, admission kind and policy layout
BACKEND = 'brass-gumbel-is-mcts/gamma3-g12630-v1'
PROFILE = 'gamma3-g12630-neutral/1.0.0'
SCOPE = 'part1-local-gamma3-test'
DECISION = 'user-2026-12-18'
# One package of each kind searches in qualification; the others are only started (the same structures).
SEARCHED = {PACKAGE: ('gamma1-g12310', 'gamma2-g11870', PACKAGE), 'beta-g1290': ('beta-g1290', 'beta2-g1190')}

MANAGED_BASE = Q['MANAGED_OUT']  # artifacts/q-cap-trees/managed-1.4.69
MANAGED_SCOPE = ['src/BrassLocalAI/Native/NativeGameState.cs', 'src/BrassLocalAI/Native/NativeModel.cs',
                 'src/BrassLocalAI/Native/NativePackage.cs', 'src/BrassLocalAI/Native/NativeProcess.cs',
                 'src/BrassLocalAI/Policy/DifficultyCatalog.cs', 'src/BrassLocalAI/Policy/LocalSetupPreferences.cs',
                 'src/BrassLocalAI/Policy/MixedGameState.cs', 'src/BrassLocalAI/Policy/PlayerSelectionDraft.cs',
                 'src/BrassLocalAI/Unity/AiSelectionPanel.cs', 'src/BrassLocalAI/Unity/LocalMenu.cs',
                 'src/BrassLocalAI/Unity/LocalTurnBridge.cs']
MANAGED_OUT = STUDY / 'managed-1.4.70'
README = ('Gamma-3: the exact g12630 checkpoint (joint7-v11-2-g6190-soft8-unmasked). shared_tree_v1: one shared search '
          'tree on one thread per performance core; ONNX Runtime CPU sessions share one weight copy.\n'
          'Original policy/utility weights; no fitting or new calibration receipt. Trained with reward 3.0.0 (the VP '
          'paid in two parts); searched with the 2.0.0 contract, the same coefficients and the same full-game value.\n'
          'Reward: win=1, placement=.1, VP=.001 cap180; insolvency=.0025 cap.025.\n'
          'Sources: native-source.zip and model/export-source.zip. Existing dependency notices apply.\n'
          'Rebuild native/: cargo build --offline --locked --release --bin brass-ai-local --features local-gamma3\n')


def export():
    G2['retarget'](G1['export'], BUNDLE=BUNDLE, GENERATION=GENERATION, CHECKPOINT=CHECKPOINT,
                   TRAINING_MODEL=TRAINING_MODEL, MODEL_DIR=MODEL_DIR, __file__=str(Path(__file__).resolve()))


def binaries():
    """The five workers and their tests: 1.4.67's stage with this release's build folder and features."""
    G2['retarget'](G2['binaries'], WORKERS=WORKERS, FEATURES=FEATURES)


def settings(policy):
    """A 1.4.69 policy without the separate-trees settings (the shared tree only); everything else unchanged."""
    assert policy['method'] == 'shared_tree_v1' and policy['simulations'] == list(SIMULATIONS) and policy['seeds'] == SEEDS
    assert sorted(map(int, policy['c2_by_q_weight_cap'])) == list(CAPS) and 'separate_trees' in policy, policy
    return {k: v for k, v in policy.items() if k != 'separate_trees'}


def refresh(directory, changed):
    """build.json at `directory`: the new worker's source and the pins of `changed`; every other pin must hold."""
    listed = read(directory / 'build.json')
    listed['source_sha256'] = read(WORKERS / 'build.json')['source_sha256']
    for pin in listed['files']:
        if pin['path'] in changed:
            pin['sha256'] = sha(directory / pin['path'])
        else:
            assert pin['sha256'] == sha(directory / pin['path']), pin['path']
    return listed


def package(name, out):
    """BrassNative/<name> at `out`: the installed package with the new worker, its source and the 1.4.70 policies."""
    directory = out / 'BrassNative' / name
    shutil.copytree(ROOT / 'BrassNative' / name, directory)
    shutil.copyfile(WORKERS / (name + '.exe'), directory / 'brass-ai-local.exe')
    shutil.copyfile(WORKERS / 'native-source.zip', directory / 'native-source.zip')
    for policy in POLICIES:
        write(directory / policy, settings(read(directory / policy)))
    write(directory / 'build.json', refresh(directory, ('brass-ai-local.exe', 'native-source.zip', *POLICIES)))
    return directory


def gamma3(out):
    """BrassNative/gamma3-g12630 at `out`: Gamma-2's installed layout and 1.4.70 policies, Gamma-3's model."""
    model = read(MODEL_DIR / 'manifest.json')
    receipt = read(MODEL_DIR / 'export-receipt.json')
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
    warm['context'].update(model_id=model['model_id'], profile_id=PROFILE, reward_id=model['reward_id'],
                           max_cost=model['max_cost'], remaining=[model['max_cost']] * 4)
    write(directory / 'warmup.json', warm)
    acceptance = dict(version='brass-local-utility-acceptance/1.0.0', scope=SCOPE, decision=DECISION,
                      model_id=model['model_id'], export_sha256=model['export_sha256'], checkpoint_sha256=CHECKPOINT,
                      utility_calibration=None, final_model=False)
    for name in POLICIES:
        p = settings(read(template / name))
        p.update(backend=BACKEND, model_manifest_sha256=sha(directory / 'model/manifest.json'), acceptance=acceptance,
                 warmup_sha256=sha(directory / 'warmup.json'))
        write(directory / name, p)
    (directory / 'README.txt').write_text(README, encoding='utf-8')
    listed = read(template / 'build.json')
    listed.update(backend=BACKEND, scope=SCOPE[len('part1-'):], source_sha256=read(WORKERS / 'build.json')['source_sha256'])
    for pin in listed['files']:
        pin['sha256'] = sha(directory / pin['path'])
    write(directory / 'build.json', listed)
    return directory


def assemble(out):
    """BrassNative for 1.4.70 at `out`: the installed packages with the new worker and policies, plus Gamma-3."""
    for name in UPDATED:
        package(name, out)
    gamma3(out)


def managed():
    """BrassLegacyAI.dll for 1.4.70: 1.4.69's managed stage on its build, with MANAGED_SCOPE from the repository."""
    G2['retarget'](G1['managed'], MANAGED_BASE=MANAGED_BASE, MANAGED_SCOPE=MANAGED_SCOPE, MANAGED_OUT=MANAGED_OUT)


def release():
    assert not OUT.exists(), 'Preserve existing build evidence'
    receipt = ROOT / 'artifacts/patch-installation.json'
    installed = read(receipt)
    receipt_hash = sha(receipt)
    assert installed['version'] == BASE_VERSION, installed['version']
    base_native = pins(ROOT / 'BrassNative')
    assert base_native == read(BASE / 'build-manifest.json')['nativeFiles'], 'The installed packages differ from 1.4.69'
    for file in installed['files']:
        assert sha(ROOT / MANAGED / file['name']) == file['sha256'].lower(), file['name']
    quoted = G2['quoted_seconds']()  # as DifficultyCatalog.cs compiles them
    assert quoted == read(BASE / 'build-manifest.json')['nativeSeconds'] == read(TIMING)['native_seconds'], 'the chooser keeps its ranges'
    built = read(MANAGED_OUT / 'build.json')
    assert [f['name'] for f in built['files']] == [f['name'] for f in installed['files']]
    for f, old in zip(built['files'], installed['files']):
        assert (f['sha256'] != old['sha256'].upper()) == (f['name'] == LEGACY), f['name']
    for pin in built['sourcePins']:
        assert sha(MANAGED_OUT / 'runtime' / pin['path']) == pin['sha256'], pin['path']
    for name in MANAGED_SCOPE:
        assert sha(ROOT / name) == sha(MANAGED_OUT / 'runtime' / name), f'{name} changed after the managed build'
    assemble(OUT)
    native = pins(OUT / 'BrassNative')
    base_paths = {p['path'] for p in base_native}
    assert base_paths <= {p['path'] for p in native}
    added = sorted(p['path'] for p in native if p['path'] not in base_paths)
    changed = sorted(p['path'] for p in native if p['path'] in base_paths and p not in base_native)
    names = ('brass-ai-local.exe', 'native-source.zip', 'build.json', *POLICIES)
    assert changed == sorted(f'{p}/{n}' for p in UPDATED for n in names), changed
    assert added and all(p.startswith(PACKAGE + '/') for p in added), added
    (OUT / MANAGED).mkdir(parents=True)
    shutil.copyfile(MANAGED_OUT / 'Managed' / LEGACY, OUT / MANAGED / LEGACY)
    assert sha(OUT / MANAGED / LEGACY).upper() == next(f['sha256'] for f in built['files'] if f['name'] == LEGACY)
    assert sha(receipt) == receipt_hash and pins(ROOT / 'BrassNative') == base_native
    model = read(MODEL_DIR / 'manifest.json')
    write(OUT / 'build-manifest.json', dict(version=VERSION, baseVersion=BASE_VERSION, stockSha256=installed['stockSha256'],
        baseFiles=installed['files'], files=built['files'], managedBuildSha256=sha(MANAGED_OUT / 'build.json'),
        baseNative=base_native, nativeFiles=native, addedNative=added, changedNative=changed, removedNative=[],
        installedBaselineReceiptSha256=receipt_hash, nativeSourceSha256=read(WORKERS / 'build.json')['source_sha256'],
        simulations=list(SIMULATIONS), difficultyKeys=list(KEYS), seeds=SEEDS, cScale=C_SCALE, qWeightCaps=list(CAPS),
        defaultQWeightCap=DEFAULT_CAP, absentQWeightCap=123, methods=['shared_tree_v1'], nativeSeconds=quoted,
        timingSha256=sha(TIMING), timingModel=read(TIMING)['model'],
        gamma3=dict(package=PACKAGE, label='Gamma-3', key='gamma-3', generation=GENERATION, checkpoint_sha256=CHECKPOINT,
                    model_id=model['model_id'], training_model_id=TRAINING_MODEL, export_sha256=model['export_sha256'],
                    reward_id=REWARD_ID, backend=BACKEND, feature=FEATURE, default=False,
                    exportReceiptSha256=sha(MODEL_DIR / 'export-receipt.json')),
        workerTests={f: sha(WORKERS / f'worker-tests-{f}.log') for f in FEATURES.values()},
        # What built and qualifies the release; install-gamma3.ps1 and test-gamma3.ps1 consume it and stay editable.
        sourcePins=[dict(path=p.relative_to(ROOT).as_posix(), sha256=sha(p)) for p in sorted([
            HERE / 'build-gamma3.py', HERE / 'qualify-gamma3.py', NATIVE / 'brass-ai-worker/Cargo.toml',
            NATIVE / 'brass-ai-worker/src/local_model.rs', NATIVE / 'brass-ai-worker/src/local.rs',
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
            current.rename(game / 'artifacts' / ('native-retained-gamma3-' + time.strftime('%Y%m%dT%H%M%S')))
        shutil.copytree(OUT / 'BrassNative', current)
    assert pins(game / 'BrassNative') == m['nativeFiles']
    print('Candidate ready', game, flush=True)


if __name__ == '__main__':
    {'export': export, 'binaries': binaries, 'managed': managed, 'release': release, 'candidate': candidate}[sys.argv[1]]()
