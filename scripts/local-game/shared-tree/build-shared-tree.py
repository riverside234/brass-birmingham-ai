"""Local release 1.4.65: one shared search tree and fixed simulation counts for Beta and Beta-Plus
(ai-research/local-game/performance/LOCAL_SHARED_TREE_SEARCH_PLAN.md).

Built from the repository's native/ tree like 1.4.64 (scripts/local-game/search-speed). 1.4.65 changes:
- the worker searches one tree on one thread per performance core (native/brass-ai-core/src/search/session/shared.rs,
  native/brass-ai-worker/src/shared_owner.rs): below the root, selection counts in-flight (virtual) visits; the root
  keeps its Gumbel draws and halving rounds; backups are published in launch order; the final pick and the whole-turn
  plan come from the one tree (no two lanes, no pooled merge). The ONNX sessions share one prepacked weight copy;
- protocol brass-local-native/2.0.0: a request names its simulations (3000/5000/7000/9000 for Easy/Mid/Hard/Max) and
  its deadline (4 ms per simulation plus the 1 s delivery grace); the startup-estimate sizing is gone;
- the Q weight is held near the 1.4.64 8 s weight (about 123) by a c2 per simulation count and K (C2 below);
- K choices 8, 16 and 32 (policy.json, policy-k8.json, policy-k32.json and their t15 copies).
The managed change (BrassLegacyAI.dll): the NN difficulty keys send simulations, the turn clock is the cap plus 1 s,
the package and readiness checks, and the labels.

`binaries` builds the two workers from native/ and runs the core and worker tests. `managed` builds BrassLegacyAI.dll
from the installed build's pinned sources with the repository's changed files. `release` assembles the release.
"""
import runpy
import shutil
import subprocess
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
SPEED = runpy.run_path(str(ROOT / 'scripts/local-game/search-speed/build-search-speed.py'))
sha, read, write, pins, MANAGED, tools = (SPEED[k] for k in ('sha', 'read', 'write', 'pins', 'MANAGED', 'tools'))
PACKAGES, POLICIES = SPEED['PACKAGES'], SPEED['POLICIES']
STUDY = ROOT / 'artifacts/shared-tree'
BASE_VERSION = SPEED['VERSION']  # 1.4.64-rust-local
BASE = SPEED['OUT']  # artifacts/search-speed/release-1.4.64
VERSION = '1.4.65-rust-local'
WORKERS = STUDY / 'native-build-1.4.65'
OUT = STUDY / 'release-1.4.65'
NATIVE = ROOT / 'native'
PROTOCOL = 'brass-local-native/2.0.0'
SIMULATIONS = (3000, 5000, 7000, 9000)
DEADLINE_MS_PER_SIMULATION = 4
# The Q weight c2*(c1 + max N) held at 123 (the 1.4.64 8 s weight; ai-research memory local-search-q-weight):
# c2 = min(0.1, 123 / (50 + f*S)), f the finalist's share of S under sequential halving, (K-1)/(K log2 K).
HOLD_WEIGHT = 123


def hold_c2(k, simulations):
    share = (k - 1) / (k * (k.bit_length() - 1))
    return round(min(0.1, HOLD_WEIGHT / (50 + share * simulations)), 3)


C2 = {k: {s: hold_c2(k, s) for s in SIMULATIONS} for k in (8, 16, 32)}
assert C2[16] == {3000: 0.1, 5000: 0.1, 7000: 0.073, 9000: 0.057}, C2[16]
assert C2[8] == {3000: 0.1, 5000: 0.082, 7000: 0.059, 9000: 0.046}, C2[8]
assert C2[32] == {3000: 0.1, 5000: 0.1, 7000: 0.087, 9000: 0.069}, C2[32]
# Measured on the laptop (measure-shared-tree.py, artifacts/shared-tree/measure): per-thread network calls beat one
# joint call (median 0.74 vs 0.95 ms per simulation); 8 in flight per thread beat 4 by 15% (6: 10%); the worst-return
# virtual loss was no faster than the visit alone; every setting chose the same first move on all 10 positions.
SEARCH = dict(threads=dict(most=8, unpinned=2), in_flight_per_thread=8, virtual_loss='visit',
              batch=dict(layout='per_thread', flush_us=2000))
# A full tree is an error: 9,000 simulations on the widest L06 Canal root hold about 2.9M edges (2,000,000 before).
MAX_EDGES = 6_000_000
FIXTURES = ('tests/GumbelISMCTS/fixtures/session-v1.json', 'tests/GumbelISMCTS/fixtures/coordinator-v1.json')
# The installed BrassLegacyAI.dll is 1.4.64's build: its pinned runtime sources, response file and assemblies.
MANAGED_BASE = SPEED['MANAGED_OUT']  # artifacts/search-speed/managed-1.4.64
MANAGED_SCOPE = ['src/BrassLocalAI/Native/NativeProcess.cs', 'src/BrassLocalAI/Native/NativePackage.cs',
                 'src/BrassLocalAI/Native/NativeInput.cs', 'src/BrassLocalAI/Policy/DifficultyCatalog.cs',
                 'src/BrassLocalAI/Policy/LocalSetupPreferences.cs', 'src/BrassLocalAI/Unity/LocalTurnBridge.cs',
                 'src/BrassLocalAI/Unity/AiSelectionPanel.cs', 'src/BrassLocalAI/Unity/AiSetupRow.cs']
MANAGED_OUT = STUDY / 'managed-1.4.65'
LEGACY = 'BrassLegacyAI.dll'
CSC = SPEED['CSC']


SHARED = 'one shared search tree on one thread per performance core; ONNX Runtime CPU sessions share one weight copy.'
README = {'beta-g1290': [('search_v1, V205 disabled.', 'shared_tree_v1, V205 disabled.'),
                         ('Two independent ONNX Runtime CPU sessions; one compute thread per session.', SHARED[0].upper() + SHARED[1:])],
          'beta2-g1190': [('search_v1, ONNX Runtime CPU, two one-thread sessions.', 'shared_tree_v1: ' + SHARED)]}


def policy_k(policy):
    ks = set(policy['k_by_allowance_ms'].values())
    assert len(ks) == 1, ks
    return ks.pop()


def shared_policy(old, search=None, k=None):
    """A 1.4.64 policy file as a 1.4.65 shared-tree policy: the same model, acceptance, base config, warmup, K and
    temperature; the simulation choices, c2 map, cap and search settings in place of the allowance table."""
    assert old['protocol'] == 'brass-local-native/1.0.0' and old['method'] == 'search_v1', old['protocol']
    k = policy_k(old) if k is None else k
    assert old['config']['max_edges'] == 2_000_000 and old['config']['max_nodes'] == 16384, old['config']
    new = dict(protocol=PROTOCOL, backend=old['backend'], model_manifest_sha256=old['model_manifest_sha256'],
               acceptance=old['acceptance'], config=dict(old['config'], max_edges=MAX_EDGES), warmup_sha256=old['warmup_sha256'],
               method='shared_tree_v1', k=k, simulations=list(SIMULATIONS),
               c2_by_simulations={str(s): c for s, c in C2[k].items()},
               deadline_ms_per_simulation=DEADLINE_MS_PER_SIMULATION, **(search or SEARCH))
    if 'policy_temperature' in old:
        new['policy_temperature'] = old['policy_temperature']
    return new


def package_copy(model, worker, target, policies):
    """The installed package `model` at `target` with `worker` and `policies` ({name: policy})."""
    shutil.copytree(ROOT / 'BrassNative' / model, target)
    shutil.copyfile(worker, target / 'brass-ai-local.exe')
    for name, policy in policies.items():
        write(target / name, policy)
    return target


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
    target = ROOT / 'artifacts/nn-temperature/target'  # the 1.4.63/1.4.64 build directory; each worker is copied out
    env.update(CARGO_TARGET_DIR=str(target), CARGO_INCREMENTAL='0')
    for package, feature in PACKAGES.items():
        print('Building', package, flush=True)
        with (WORKERS / (package + '.log')).open('wb') as log:
            subprocess.run([str(cargo), 'build', '--release', '--offline', '--locked', '--bin', 'brass-ai-local',
                            '--features', feature], cwd=checkout / 'native', env=env, check=True,
                           stdout=log, stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NO_WINDOW)
        shutil.copyfile(target / 'x86_64-pc-windows-gnu/release/brass-ai-local.exe', WORKERS / (package + '.exe'))
    print('Testing the core and the worker', flush=True)
    # The core library, the shared-tree, cooperative and session tests, and every worker library test.
    for name in FIXTURES:
        (checkout / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, checkout / name)
    tests = [('core-tests.log', ['-p', 'brass-ai-core', '--lib', '--test', 'shared', '--test', 'cooperative',
                                 '--test', 'sessions', '--test', 'search'])]
    tests += [(f'worker-tests-{f}.log', ['-p', 'brass-ai-worker', '--lib', '--features', f]) for f in PACKAGES.values()]
    for name, args in tests:
        with (WORKERS / name).open('wb') as log:
            subprocess.run([str(cargo), 'test', '--release', '--offline', '--locked', *args], cwd=checkout / 'native', env=env,
                           check=True, stdout=log, stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NO_WINDOW)
    write(WORKERS / 'build.json', dict(source_sha256=source_hash, source='native/', packages=list(PACKAGES),
          workers={p: sha(WORKERS / (p + '.exe')) for p in PACKAGES}))
    print('Built workers', WORKERS, source_hash, flush=True)


def managed():
    """BrassLegacyAI.dll for 1.4.65: 1.4.64's pinned runtime sources with MANAGED_SCOPE from the repository, compiled
    with 1.4.64's response file against the installed assemblies. Assembly-CSharp.dll and BrassPatch.dll stay."""
    assert not MANAGED_OUT.exists(), 'Preserve existing build evidence'
    installed = read(ROOT / 'artifacts/patch-installation.json')
    baseline = read(MANAGED_BASE / 'build.json')
    for file in installed['files']:
        assert sha(ROOT / MANAGED / file['name']) == file['sha256'].lower() == sha(MANAGED_BASE / 'Managed' / file['name']), file['name']
    for pin in baseline['sourcePins']:
        assert sha(MANAGED_BASE / 'runtime' / pin['path']) == pin['sha256'], pin['path']
    # 1.4.64 pinned only the files it changed; every MANAGED_SCOPE file is one of its compiled runtime sources (which
    # equal this repository's HEAD), so the copies below carry exactly the 1.4.65 changes.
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
    rsp.write_text((MANAGED_BASE / rsp.name).read_text(encoding='utf-8-sig').replace(str(MANAGED_BASE), str(MANAGED_OUT)),
                   encoding='utf-8-sig')
    with (MANAGED_OUT / 'csc.log').open('wb') as log:
        subprocess.run([str(CSC), '@' + str(rsp)], check=True, stdout=log, stderr=subprocess.STDOUT,
                       creationflags=subprocess.CREATE_NO_WINDOW)
    files = [dict(name=f['name'], sha256=sha(MANAGED_OUT / 'Managed' / f['name']).upper()) for f in installed['files']]
    changed = {f['name'] for f, old in zip(files, installed['files']) if f['sha256'] != old['sha256'].upper()}
    assert changed == {LEGACY}, changed
    source_pins = [dict(path=p, sha256=sha(MANAGED_OUT / 'runtime' / p)) for p in sorted(pinned)]
    write(MANAGED_OUT / 'build.json', dict(base=MANAGED_BASE.relative_to(ROOT).as_posix(), scope=MANAGED_SCOPE, files=files,
          sourcePins=source_pins, compilerSha256=sha(CSC)))
    print('Built', MANAGED_OUT / 'Managed' / LEGACY, flush=True)


def assemble(out):
    """BrassNative for 1.4.65 at `out`: the two installed packages with the new workers and shared-tree policies."""
    built = read(WORKERS / 'build.json')
    for package in PACKAGES:
        directory = out / 'BrassNative' / package
        shutil.copytree(ROOT / 'BrassNative' / package, directory)
        shutil.copyfile(WORKERS / (package + '.exe'), directory / 'brass-ai-local.exe')
        shutil.copyfile(WORKERS / 'native-source.zip', directory / 'native-source.zip')
        for name in POLICIES:
            write(directory / name, shared_policy(read(directory / name)))
        readme = directory / 'README.txt'
        text = readme.read_text(encoding='utf-8')
        for old, new in README[package]:
            assert text.count(old) == 1, (package, old)
            text = text.replace(old, new)
        assert 'search_v1' not in text, package
        readme.write_text(text, encoding='utf-8')
        listed = read(directory / 'build.json')
        listed['source_sha256'] = built['source_sha256']
        for pin in listed['files']:
            if pin['path'] in ('brass-ai-local.exe', 'README.txt', *POLICIES):
                pin['sha256'] = sha(directory / pin['path'])
            else:
                assert pin['sha256'] == sha(directory / pin['path']), pin['path']
        write(directory / 'build.json', listed)


def release():
    assert not OUT.exists(), 'Preserve existing build evidence'
    receipt = ROOT / 'artifacts/patch-installation.json'
    installed = read(receipt)
    receipt_hash = sha(receipt)
    assert installed['version'] == BASE_VERSION, installed['version']
    base_native = pins(ROOT / 'BrassNative')
    assert base_native == read(BASE / 'build-manifest.json')['nativeFiles'], 'The installed packages differ from 1.4.64'
    for file in installed['files']:
        assert sha(ROOT / MANAGED / file['name']) == file['sha256'].lower(), file['name']
    measured = read(STUDY / 'measurement.json')
    assert measured['chosen'] == SEARCH, 'Measure the search settings first'
    assemble(OUT)
    native = pins(OUT / 'BrassNative')
    assert {p['path'] for p in native} == {p['path'] for p in base_native}
    changed = sorted(p['path'] for p in native if p not in base_native)
    names = ('brass-ai-local.exe', 'native-source.zip', 'build.json', 'README.txt', *POLICIES)
    expected = sorted(f'{p}/{n}' for p in PACKAGES for n in names)
    assert changed == expected, changed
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
    write(OUT / 'build-manifest.json', dict(version=VERSION, baseVersion=BASE_VERSION, stockSha256=installed['stockSha256'],
        baseFiles=installed['files'], files=built['files'], managedBuildSha256=sha(MANAGED_OUT / 'build.json'),
        baseNative=base_native, nativeFiles=native, removedNative=[],
        installedBaselineReceiptSha256=receipt_hash, nativeSourceSha256=read(WORKERS / 'build.json')['source_sha256'],
        protocol=PROTOCOL, simulations=list(SIMULATIONS), deadlineMsPerSimulation=DEADLINE_MS_PER_SIMULATION,
        c2BySimulations={str(k): {str(s): c for s, c in v.items()} for k, v in C2.items()}, holdWeight=HOLD_WEIGHT,
        search=SEARCH, measurementSha256=sha(STUDY / 'measurement.json'),
        coreTestsSha256=sha(WORKERS / 'core-tests.log'),
        workerTests={f: sha(WORKERS / f'worker-tests-{f}.log') for f in PACKAGES.values()},
        sourcePins=[dict(path=p.relative_to(ROOT).as_posix(), sha256=sha(p)) for p in sorted([
            *HERE.glob('*.py'), *HERE.glob('*.ps1'), NATIVE / 'brass-ai-worker/src/local.rs',
            NATIVE / 'brass-ai-worker/src/shared_owner.rs', NATIVE / 'brass-ai-worker/src/lib.rs',
            NATIVE / 'brass-ai-core/src/search/session/shared.rs', NATIVE / 'brass-ai-core/src/search/tree.rs',
            NATIVE / 'brass-ai-core/src/search/trajectory.rs', NATIVE / 'brass-ai-core/src/search/math.rs',
            NATIVE / 'brass-ai-inference/src/runtime.rs', *(ROOT / n for n in MANAGED_SCOPE)])]))
    print('Built', OUT, flush=True)


if __name__ == '__main__':
    import sys
    {'binaries': binaries, 'managed': managed, 'release': release}[sys.argv[1]]()
