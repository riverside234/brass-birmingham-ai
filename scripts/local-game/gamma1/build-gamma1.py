"""Local release 1.4.66: Gamma-1 (the g12310 checkpoint) as a third NN model, and a redesigned AI chooser.

Gamma-1 is the exact g12310 checkpoint of artifacts/step5/joint7-v11-2-g6190-soft8-unmasked
(test_nn/generation-012310.json; restore it with
`python scripts/training/checkpoints/export-test-nn.py --restore --select g12310`). It is packaged like Beta-Plus
(BrassNative/gamma1-g12310, worker feature local-gamma1) and searches with 1.4.65's shared tree, policies and
simulation counts. Beta and Beta-Plus stay byte for byte.

The reward label. g12310 was trained with `brass-combined-return/3.0.0`: the 2.0.0 coefficients (win 1, placement .1,
VP .001 capped at 180, insolvency .0025 capped at .025) with the VP paid in two parts during training (the canal
score at the canal's end, the rest at the end). The value head still learns the full-game utility
(`src/brass_ai/recovery/updates.py` trains on `anchored_utility`; `src/brass_ai/learning/reward_timing.py`: "The NN
and undiscounted search keep a full-game value coordinate"), and the forward pass reads only the coefficients
(`UtilityNet.predict_utility`). The local search's reward contract is 2.0.0 (the core's `Reward::validate`, a teacher
file). So the export relabels the utility version to 2.0.0 before exporting: the graph is identical, and the export's
model ID (config plus weights) becomes the local identity. The receipt records the training model ID.

Stages: `export` (ONNX, parity, manifest), `binaries` (the Gamma-1 worker from native/; worker tests for all three
features), `managed` (BrassLegacyAI.dll from 1.4.65's pinned sources with MANAGED_SCOPE from the repository),
`release` (the package, the DLL and the build manifest).
"""
import dataclasses
import runpy
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
TREE = runpy.run_path(str(ROOT / 'scripts/local-game/shared-tree/build-shared-tree.py'))
sha, read, write, pins, MANAGED, tools = (TREE[k] for k in ('sha', 'read', 'write', 'pins', 'MANAGED', 'tools'))
POLICIES, CSC, LEGACY = TREE['POLICIES'], TREE['CSC'], TREE['LEGACY']
STUDY = ROOT / 'artifacts/gamma1'
BASE_VERSION = TREE['VERSION']  # 1.4.65-rust-local
BASE = TREE['OUT']  # artifacts/shared-tree/release-1.4.65
VERSION = '1.4.66-rust-local'
MODEL_DIR = STUDY / 'model'
WORKERS = STUDY / 'native-build-1.4.66'
OUT = STUDY / 'release-1.4.66'
NATIVE = ROOT / 'native'

BUNDLE = ROOT / 'test_nn/joint7-v11-2-g6190-soft8-unmasked-406bab7d-g12310-62010412ba2b-85d727a604f9'
GENERATION = 12310
CHECKPOINT = '62010412ba2b24f9a6ac10cbd69a425445aef1af209bad69971dcdf36fae5ae1'
TRAINING_MODEL = '00c4ab44cd13896b7d79c790f0f3e92d2e4976eeb6c9b3d27f29d081507b4407'
TRAINED_REWARD = 'brass-combined-return/3.0.0'
SEARCH_REWARD = 'brass-combined-return/2.0.0'
REWARD_ID = '49711b4abaa95940928db567fa76ab654a5d60c417e1b5eca8dbb44ffb5327c1'  # Beta-Plus's: the same 2.0.0 spec
PACKAGE = 'gamma1-g12310'
FEATURE = 'local-gamma1'
FEATURES = {'beta-g1290': 'local-beta', 'beta2-g1190': 'local-beta2', PACKAGE: FEATURE}
TEMPLATE = 'beta2-g1190'  # the same reward and admission kind (mechanical, no calibration receipt)
BACKEND = 'brass-gumbel-is-mcts/gamma1-g12310-v1'
PROFILE = 'gamma1-g12310-neutral/1.0.0'
SCOPE = 'part1-local-gamma1-test'
DECISION = 'user-2026-12-17'

MANAGED_BASE = TREE['MANAGED_OUT']  # artifacts/shared-tree/managed-1.4.65
MANAGED_SCOPE = ['src/BrassLocalAI/Native/NativeModel.cs', 'src/BrassLocalAI/Native/NativePackage.cs',
                 'src/BrassLocalAI/Policy/AiSelectionCatalog.cs', 'src/BrassLocalAI/Policy/DifficultyCatalog.cs',
                 'src/BrassLocalAI/Unity/AiSelectionPanel.cs']
MANAGED_OUT = STUDY / 'managed-1.4.66'
README = ('Gamma-1: the exact g12310 checkpoint (joint7-v11-2-g6190-soft8-unmasked). shared_tree_v1: one shared search '
          'tree on one thread per performance core; ONNX Runtime CPU sessions share one weight copy.\n'
          'Original policy/utility weights; no fitting or new calibration receipt. Trained with reward 3.0.0 (the VP '
          'paid in two parts); searched with the 2.0.0 contract, the same coefficients and the same full-game value.\n'
          'Reward: win=1, placement=.1, VP=.001 cap180; insolvency=.0025 cap.025.\n'
          'Sources: native-source.zip and model/export-source.zip. Existing dependency notices apply.\n'
          'Rebuild native/: cargo build --offline --locked --release --bin brass-ai-local --features local-gamma1\n')


def export():
    sys.path[:0] = [str(ROOT / 'src')] + [str(ROOT / p) for p in (
        'artifacts/r2-pythondeps', 'artifacts/r4-pythondeps', 'artifacts/r0-pythonlibs',
        'artifacts/r0-validation-deps', 'artifacts/onnx-export-deps')]
    import torch
    import onnxruntime as ort
    from brass_ai.learning.checkpoint import load_checkpoint
    from brass_ai.learning.batching import model_id
    from brass_ai.learning.contracts import digest
    from brass_ai.personality.laptop.export import export as onnx_export
    from brass_ai.native.features import SCHEMA, GROUP, ENTITY
    assert not MODEL_DIR.exists(), 'Preserve export evidence'
    exporter = runpy.run_path(str(ROOT / 'scripts/training/checkpoints/export-test-nn.py'))
    source = exporter['verify_bundle'](BUNDLE)
    assert source['checkpoint']['sha256'] == sha(BUNDLE / 'checkpoint.pt') == CHECKPOINT
    assert source['recorded_checkpoint']['generation'] == GENERATION
    assert ort.__version__ == '1.22.1'
    torch.set_num_threads(1); torch.set_num_interop_threads(1)
    model, raw = load_checkpoint(BUNDLE / 'checkpoint.pt')
    assert raw['model_id'] == TRAINING_MODEL == model_id(model)
    # The checkpoint carries the exporter's read-only validation receipt: no fitting, no parameters, metadata only
    # (nothing in the forward pass reads it). Its reward ID is the 3.0.0 label's, so the package is admitted
    # mechanically like Beta-Plus; the receipt stays in model/checkpoint-manifest.json and the export receipt.
    validation = model.utility_calibration
    assert (validation['mode'] == 'read-only-validation' and validation['steps'] == 0 and validation['weights_unchanged']
            and validation['source_model_id'] == TRAINING_MODEL), validation
    trained = model.config.to_dict()['utility']
    assert trained['version'] == TRAINED_REWARD and trained['insolvency'] == dict(event_cost=.0025, max_cost=.025)
    # The search contract: the same coefficients under 2.0.0 (see the module docstring). Only the label changes.
    reward = dict(trained, version=SEARCH_REWARD)
    assert {k: v for k, v in reward.items() if k != 'version'} == {k: v for k, v in trained.items() if k != 'version'}
    assert digest(reward) == REWARD_ID
    model.config = dataclasses.replace(model.config, utility=reward)
    model.utility_calibration = None
    local_model = model_id(model)
    MODEL_DIR.mkdir(parents=True)
    sources = [p for folder in ('src/brass_ai/learning', 'src/brass_ai/personality/laptop', 'src/brass_ai/native')
               for p in sorted((ROOT / folder).rglob('*.py'))] + [Path(__file__).resolve()]
    source_pins = [dict(path=p.relative_to(ROOT).as_posix(), sha256=sha(p)) for p in sources]
    began = time.perf_counter()
    meta = onnx_export(model.eval(), MODEL_DIR / 'model.onnx')
    assert meta['model_id'] == local_model and meta['reward_id'] == REWARD_ID and meta['parity']['passed']
    for p in source_pins:
        assert sha(ROOT / p['path']) == p['sha256'], 'Export source changed'
    with zipfile.ZipFile(MODEL_DIR / 'export-source.zip', 'w', zipfile.ZIP_DEFLATED) as z:
        for p in source_pins:
            z.write(ROOT / p['path'], p['path'])
    runtime = Path(ort.__file__).parent / 'capi/onnxruntime.dll'
    shutil.copyfile(runtime, MODEL_DIR / 'onnxruntime.dll')
    shutil.copyfile(BUNDLE / 'manifest.json', MODEL_DIR / 'checkpoint-manifest.json')
    manifest = dict(format='brass-native-model/1.0.0', model_id=local_model, checkpoint_sha256=CHECKPOINT,
        export_sha256=sha(MODEL_DIR / 'model.onnx'), export_file='model.onnx', metadata_sha256=sha(MODEL_DIR / 'model.json'),
        runtime_file='onnxruntime.dll', runtime_sha256=sha(runtime), runtime_version=ort.__version__, binding_version='2.0.0-rc.10',
        architecture=meta['config']['architecture'], feature_schema=SCHEMA, group_layout=GROUP, entity_layout=ENTITY,
        reward_id=meta['reward_id'], max_cost=reward['insolvency']['max_cost'], precision='float32', opset=17,
        inputs=meta['inputs'], outputs=meta['outputs'], mechanical_only=True, utility_calibration=None,
        intra_threads=1, inter_threads=1, sequential=True, provider='CPUExecutionProvider', optimization='all-exact-gelu',
        source_archive_sha256=sha(MODEL_DIR / 'export-source.zip'))
    write(MODEL_DIR / 'manifest.json', manifest)
    assert sha(BUNDLE / 'checkpoint.pt') == CHECKPOINT
    write(MODEL_DIR / 'export-receipt.json', dict(passed=True, generation=GENERATION, model_id=local_model,
        training_model_id=TRAINING_MODEL, checkpoint_sha256=CHECKPOINT, export_sha256=manifest['export_sha256'],
        reward_id=meta['reward_id'], reward=reward, trained_reward=trained,
        reward_relabel=dict(from_version=TRAINED_REWARD, to_version=SEARCH_REWARD, coefficients_equal=True,
            reason='3.0.0 only times the VP payout in training; the value head keeps the full-game coordinate, '
                   'the forward pass reads only the coefficients, and the local search contract is 2.0.0.'),
        manifest_sha256=sha(MODEL_DIR / 'manifest.json'), parity=meta['parity'], parameters=model.parameter_count,
        checkpoint_unchanged=True, training_steps=0, utility_calibration=None,
        readonly_validation=dict(request_id=validation['request_id'], reward_id=validation['reward_id'],
            source_checkpoint_sha256=validation['source_checkpoint_sha256'], steps=0, weights_unchanged=True,
            overall=validation['metrics']['overall'], admission='mechanical; the receipt is metadata only'),
        auxiliary_heads=source['recorded_checkpoint'].get('auxiliary_heads'),
        scope='Original policy and learned utility outputs. Companion heads retained in the source checkpoint.',
        seconds=time.perf_counter() - began, source_pins=source_pins))
    print(dict(passed=True, model_id=local_model, export_sha256=manifest['export_sha256'], reward_id=meta['reward_id'],
               parity=meta['parity']['errors']), flush=True)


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
    target = ROOT / 'artifacts/nn-temperature/target'  # the 1.4.63-1.4.65 build directory; the worker is copied out
    env.update(CARGO_TARGET_DIR=str(target), CARGO_INCREMENTAL='0')
    print('Building', PACKAGE, flush=True)
    with (WORKERS / (PACKAGE + '.log')).open('wb') as log:
        subprocess.run([str(cargo), 'build', '--release', '--offline', '--locked', '--bin', 'brass-ai-local',
                        '--features', FEATURE], cwd=checkout / 'native', env=env, check=True,
                       stdout=log, stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NO_WINDOW)
    shutil.copyfile(target / 'x86_64-pc-windows-gnu/release/brass-ai-local.exe', WORKERS / (PACKAGE + '.exe'))
    # The core is unchanged since 1.4.65; local_model.rs selects the model for every feature.
    for feature in FEATURES.values():
        print('Testing the worker,', feature, flush=True)
        with (WORKERS / f'worker-tests-{feature}.log').open('wb') as log:
            subprocess.run([str(cargo), 'test', '--release', '--offline', '--locked', '-p', 'brass-ai-worker', '--lib',
                            '--features', feature], cwd=checkout / 'native', env=env, check=True, stdout=log,
                           stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NO_WINDOW)
    write(WORKERS / 'build.json', dict(source_sha256=source_hash, source='native/', package=PACKAGE, feature=FEATURE,
          worker=sha(WORKERS / (PACKAGE + '.exe'))))
    print('Built worker', WORKERS, source_hash, flush=True)


def managed():
    """BrassLegacyAI.dll for 1.4.66: 1.4.65's pinned runtime sources with MANAGED_SCOPE from the repository, compiled
    with 1.4.65's response file against the installed assemblies. Assembly-CSharp.dll and BrassPatch.dll stay."""
    assert not MANAGED_OUT.exists(), 'Preserve existing build evidence'
    installed = read(ROOT / 'artifacts/patch-installation.json')
    baseline = read(MANAGED_BASE / 'build.json')
    for file in installed['files']:
        assert sha(ROOT / MANAGED / file['name']) == file['sha256'].lower() == sha(MANAGED_BASE / 'Managed' / file['name']), file['name']
    for pin in baseline['sourcePins']:
        assert sha(MANAGED_BASE / 'runtime' / pin['path']) == pin['sha256'], pin['path']
    response = (MANAGED_BASE / 'legacy.rsp').read_text(encoding='utf-8-sig')
    for name in MANAGED_SCOPE:
        source = MANAGED_BASE / 'runtime' / name
        assert source.is_file() and str(source) in response, name
    pinned = {p['path'] for p in baseline['sourcePins']} | set(MANAGED_SCOPE)
    for directory in ('Managed', 'runtime'):
        shutil.copytree(MANAGED_BASE / directory, MANAGED_OUT / directory)
    for name in MANAGED_SCOPE:
        shutil.copyfile(ROOT / name, MANAGED_OUT / 'runtime' / name)
    rsp = MANAGED_OUT / 'legacy.rsp'
    rsp.write_text(response.replace(str(MANAGED_BASE), str(MANAGED_OUT)), encoding='utf-8-sig')
    with (MANAGED_OUT / 'csc.log').open('wb') as log:
        done = subprocess.run([str(CSC), '@' + str(rsp)], stdout=log, stderr=subprocess.STDOUT,
                              creationflags=subprocess.CREATE_NO_WINDOW)
    if done.returncode:
        print((MANAGED_OUT / 'csc.log').read_text(errors='replace')[-4000:], flush=True)
        shutil.rmtree(MANAGED_OUT)
        raise SystemExit('Managed build failed')
    files = [dict(name=f['name'], sha256=sha(MANAGED_OUT / 'Managed' / f['name']).upper()) for f in installed['files']]
    changed = {f['name'] for f, old in zip(files, installed['files']) if f['sha256'] != old['sha256'].upper()}
    assert changed == {LEGACY}, changed
    source_pins = [dict(path=p, sha256=sha(MANAGED_OUT / 'runtime' / p)) for p in sorted(pinned)]
    write(MANAGED_OUT / 'build.json', dict(base=MANAGED_BASE.relative_to(ROOT).as_posix(), scope=MANAGED_SCOPE, files=files,
          sourcePins=source_pins, compilerSha256=sha(CSC)))
    print('Built', MANAGED_OUT / 'Managed' / LEGACY, flush=True)


def package(out):
    """BrassNative/gamma1-g12310 at `out`, from the installed Beta-Plus package's layout and 1.4.65 policies."""
    model = read(MODEL_DIR / 'manifest.json')
    receipt = read(MODEL_DIR / 'export-receipt.json')
    built = read(WORKERS / 'build.json')
    assert receipt['passed'] and model['checkpoint_sha256'] == CHECKPOINT and model['reward_id'] == REWARD_ID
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
        p = read(template / name)
        assert p['method'] == 'shared_tree_v1' and p['protocol'] == TREE['PROTOCOL'], name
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


def release():
    assert not OUT.exists(), 'Preserve existing build evidence'
    receipt = ROOT / 'artifacts/patch-installation.json'
    installed = read(receipt)
    receipt_hash = sha(receipt)
    assert installed['version'] == BASE_VERSION, installed['version']
    base_native = pins(ROOT / 'BrassNative')
    assert base_native == read(BASE / 'build-manifest.json')['nativeFiles'], 'The installed packages differ from 1.4.65'
    for file in installed['files']:
        assert sha(ROOT / MANAGED / file['name']) == file['sha256'].lower(), file['name']
    shutil.copytree(ROOT / 'BrassNative', OUT / 'BrassNative')
    package(OUT)
    native = pins(OUT / 'BrassNative')
    added = sorted(p['path'] for p in native if p not in base_native)
    assert all(p in native for p in base_native) and all(p.startswith(PACKAGE + '/') for p in added), added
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
        baseNative=base_native, nativeFiles=native, addedNative=added, removedNative=[],
        installedBaselineReceiptSha256=receipt_hash, nativeSourceSha256=read(WORKERS / 'build.json')['source_sha256'],
        gamma1=dict(package=PACKAGE, label='Gamma-1', key='gamma-1', generation=GENERATION, checkpoint_sha256=CHECKPOINT,
                    model_id=model['model_id'], training_model_id=TRAINING_MODEL, export_sha256=model['export_sha256'],
                    reward_id=REWARD_ID, backend=BACKEND, feature=FEATURE,
                    exportReceiptSha256=sha(MODEL_DIR / 'export-receipt.json')),
        workerTests={f: sha(WORKERS / f'worker-tests-{f}.log') for f in FEATURES.values()},
        # What built and qualifies the release; install-gamma1.ps1 and test-gamma1.ps1 consume it and stay editable.
        sourcePins=[dict(path=p.relative_to(ROOT).as_posix(), sha256=sha(p)) for p in sorted([
            HERE / 'build-gamma1.py', HERE / 'qualify-gamma1.py', NATIVE / 'brass-ai-worker/Cargo.toml',
            NATIVE / 'brass-ai-worker/src/local_model.rs', *(ROOT / n for n in MANAGED_SCOPE)])]))
    print('Built', OUT, flush=True)


CANDIDATE = ROOT / 'artifacts/card-tracker-player'  # the spare copy of the game used for candidate checks since 1.4.55


def candidate():
    """The release in the spare game copy: the installed managed assemblies with the new BrassLegacyAI.dll and the
    release's BrassNative (the copy's previous BrassNative is kept under its own artifacts/). The installed game is
    not touched."""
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
            current.rename(game / 'artifacts' / ('native-retained-gamma1-' + time.strftime('%Y%m%dT%H%M%S')))
        shutil.copytree(OUT / 'BrassNative', current)
    assert pins(game / 'BrassNative') == m['nativeFiles']
    print('Candidate ready', game, flush=True)


if __name__ == '__main__':
    {'export': export, 'binaries': binaries, 'managed': managed, 'release': release, 'candidate': candidate}[sys.argv[1]]()
