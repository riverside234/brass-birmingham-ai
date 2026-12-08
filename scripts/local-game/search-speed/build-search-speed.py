"""Local release 1.4.64: faster search_v1 for Beta and Beta-Plus, with its startup estimates re-calibrated.

Built from the repository's native/ tree like 1.4.63 (scripts/local-game/search-stage), so the engine changes
reach the local game and the training CPU teacher in one pass. 1.4.64 changes (ai-research/LOCAL_SEARCH_SPEED_1464.md):
- root-distinct leaf waves: every policy file gets `batch` (cap 4, flush 2 ms, distinct roots). A wave never holds
  two trajectories under one root edge, so the search equals the one-at-a-time search apart from batched-forward
  rounding (native/brass-ai-core/tests/cooperative.rs), and the network scores up to four leaves per call;
- exact trims on the leaf path: no formatted semantic-ID check, no per-row ID string compares on the network
  reply, branch-free finite checks, an Fx hash for the encoder's never-iterated sets;
- after the search: the engine state (decision cache, tree) is freed on a reclaimer thread after the final reply,
  and the worker wakes on an owner's reply instead of its next Windows timer tick (15.6 ms);
- placement (native/brass-ai-worker/src/local_cpu.rs): on a hybrid CPU the worker pins itself to the performance
  cores at High QoS and reports the masks, and the game keeps its own threads on the other cores
  (src/BrassLocalAI/Native/NativeProcess.cs, the one managed change: BrassLegacyAI.dll).
Only the startup estimates change in the policy files besides `batch` (calibrate-search-speed.py).

`binaries` builds the two workers from native/ and runs the core and worker tests. `managed` builds
BrassLegacyAI.dll from the installed build's pinned sources with NativeProcess.cs from the repository. `release`
assembles the release from the calibrated table.
"""
import runpy
import shutil
import subprocess
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
STAGE = runpy.run_path(str(ROOT / 'scripts/local-game/search-stage/build-search-stage.py'))
sha, read, write, pins, MANAGED, tools = (STAGE[k] for k in ('sha', 'read', 'write', 'pins', 'MANAGED', 'tools'))
PACKAGES, POLICIES, STAGES = STAGE['PACKAGES'], STAGE['POLICIES'], STAGE['STAGES']
STUDY = ROOT / 'artifacts/search-speed'
BASE_VERSION = STAGE['VERSION']  # 1.4.63-rust-local
BASE = STAGE['OUT']  # artifacts/search-stage/release-1.4.63
VERSION = '1.4.64-rust-local'
WORKERS = STUDY / 'native-build-1.4.64'
OUT = STUDY / 'release-1.4.64'
NATIVE = ROOT / 'native'
BATCH = dict(cap=4, pending_limit=4, max_candidate_cells=8192, flush_us=2000, distinct_roots=True)
FIXTURES = ('tests/GumbelISMCTS/fixtures/session-v1.json', 'tests/GumbelISMCTS/fixtures/coordinator-v1.json')
# The installed BrassLegacyAI.dll is 1.4.60's build: its pinned sources, response file and reference assemblies.
MANAGED_BASE = ROOT / 'artifacts/nn-opening-temperature/release-1.4.60'
MANAGED_SCOPE = ['src/BrassLocalAI/Native/NativeProcess.cs']
MANAGED_OUT = STUDY / 'managed-1.4.64'
LEGACY = 'BrassLegacyAI.dll'
CSC = ROOT / 'artifacts/patch-tools/microsoft.net.compilers.toolset.4.12.0/tasks/net472/csc.exe'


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
    target = ROOT / 'artifacts/nn-temperature/target'  # the 1.4.63 build directory; each worker is copied out
    env.update(CARGO_TARGET_DIR=str(target), CARGO_INCREMENTAL='0')
    for package, feature in PACKAGES.items():
        print('Building', package, flush=True)
        with (WORKERS / (package + '.log')).open('wb') as log:
            subprocess.run([str(cargo), 'build', '--release', '--offline', '--locked', '--bin', 'brass-ai-local',
                            '--features', feature], cwd=checkout / 'native', env=env, check=True,
                           stdout=log, stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NO_WINDOW)
        shutil.copyfile(target / 'x86_64-pc-windows-gnu/release/brass-ai-local.exe', WORKERS / (package + '.exe'))
    print('Testing the core and the worker', flush=True)
    # The core library, the cooperative (root-distinct waves) and session tests, and every worker library test.
    # Two of their fixtures live in the repository's tests/ (after the source archive, which holds native/ only).
    for name in FIXTURES:
        (checkout / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, checkout / name)
    tests = [('core-tests.log', ['-p', 'brass-ai-core', '--lib', '--test', 'cooperative', '--test', 'sessions'])]
    tests += [(f'worker-tests-{f}.log', ['-p', 'brass-ai-worker', '--lib', '--features', f]) for f in PACKAGES.values()]
    for name, args in tests:
        with (WORKERS / name).open('wb') as log:
            subprocess.run([str(cargo), 'test', '--release', '--offline', '--locked', *args], cwd=checkout / 'native', env=env,
                           check=True, stdout=log, stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NO_WINDOW)
    write(WORKERS / 'build.json', dict(source_sha256=source_hash, source='native/', packages=list(PACKAGES),
          workers={p: sha(WORKERS / (p + '.exe')) for p in PACKAGES}))
    print('Built workers', WORKERS, source_hash, flush=True)


def managed():
    """BrassLegacyAI.dll for 1.4.64: 1.4.60's pinned sources with NativeProcess.cs from the repository, compiled with
    1.4.60's response file against the installed assemblies. Assembly-CSharp.dll and BrassPatch.dll stay as installed."""
    assert not MANAGED_OUT.exists(), 'Preserve existing build evidence'
    installed = read(ROOT / 'artifacts/patch-installation.json')
    baseline = read(MANAGED_BASE / 'build-manifest.json')
    for file in installed['files']:
        assert sha(ROOT / MANAGED / file['name']) == file['sha256'].lower() == sha(MANAGED_BASE / 'Managed' / file['name']), file['name']
    for pin in baseline['sourcePins']:
        if pin['path'].startswith('src/'):
            assert sha(MANAGED_BASE / 'runtime' / pin['path']) == pin['sha256'].lower(), pin['path']
    for name in MANAGED_SCOPE:
        assert name in {p['path'] for p in baseline['sourcePins']}, name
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
    source_pins = [dict(path=p, sha256=sha(MANAGED_OUT / 'runtime' / p)) for p in
                   sorted(p['path'] for p in baseline['sourcePins'] if p['path'].startswith('src/'))]
    write(MANAGED_OUT / 'build.json', dict(base=MANAGED_BASE.relative_to(ROOT).as_posix(), scope=MANAGED_SCOPE, files=files,
          sourcePins=source_pins, compilerSha256=sha(CSC)))
    print('Built', MANAGED_OUT / 'Managed' / LEGACY, flush=True)


def speed_policy(policy, table, fallback, source):
    """`policy` with the 1.4.64 stage table and the root-distinct batch policy; everything else as installed."""
    keep = ('startup_ns', 'startup_source', 'startup_ns_by_stage', 'batch')
    assert 'batch' not in policy and set(policy['startup_ns_by_stage']) == set(STAGES)
    before = {k: v for k, v in policy.items() if k not in keep}
    result = dict(policy, startup_ns=fallback, startup_source=source, startup_ns_by_stage={s: table[s] for s in STAGES}, batch=BATCH)
    assert {k: v for k, v in result.items() if k not in keep} == before
    return result


def assemble(out, table, fallback, source):
    """BrassNative for 1.4.64 at `out`: the two installed packages with the new workers, table and batch policy."""
    built = read(WORKERS / 'build.json')
    for package in PACKAGES:
        directory = out / 'BrassNative' / package
        shutil.copytree(ROOT / 'BrassNative' / package, directory)
        shutil.copyfile(WORKERS / (package + '.exe'), directory / 'brass-ai-local.exe')
        shutil.copyfile(WORKERS / 'native-source.zip', directory / 'native-source.zip')
        for name in POLICIES:
            write(directory / name, speed_policy(read(directory / name), table, fallback, source))
        listed = read(directory / 'build.json')
        listed['source_sha256'] = built['source_sha256']
        for pin in listed['files']:
            if pin['path'] == 'brass-ai-local.exe' or pin['path'] in POLICIES:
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
    assert base_native == read(BASE / 'build-manifest.json')['nativeFiles'], 'The installed packages differ from 1.4.63'
    for file in installed['files']:
        assert sha(ROOT / MANAGED / file['name']) == file['sha256'].lower(), file['name']
    calibration = read(STUDY / 'calibration.json')
    verification = read(STUDY / 'verification.json')
    table, fallback = calibration['table_ns'], calibration['fallback_ns']
    assert set(table) == set(STAGES) and fallback >= max(table.values())
    assert verification['table_ns'] == table and verification['full_quota'] == verification['searches'], 'Verify the table first'
    source = f'1.4.64 era-stage calibration maximum; {sha(STUDY / "calibration.json")}'
    assemble(OUT, table, fallback, source)
    native = pins(OUT / 'BrassNative')
    assert {p['path'] for p in native} == {p['path'] for p in base_native}
    changed = sorted(p['path'] for p in native if p not in base_native)
    expected = sorted(f'{p}/{n}' for p in PACKAGES for n in ('brass-ai-local.exe', 'native-source.zip', 'build.json', *POLICIES))
    assert changed == expected, changed
    # The managed change: BrassLegacyAI.dll, at its game path.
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
    previous = read(BASE / 'build-manifest.json')
    write(OUT / 'build-manifest.json', dict(version=VERSION, baseVersion=BASE_VERSION, stockSha256=installed['stockSha256'],
        baseFiles=installed['files'], files=built['files'], managedBuildSha256=sha(MANAGED_OUT / 'build.json'),
        baseNative=base_native, nativeFiles=native, removedNative=[],
        installedBaselineReceiptSha256=receipt_hash, nativeSourceSha256=read(WORKERS / 'build.json')['source_sha256'],
        startupNsByStage=table, startupNs=fallback, previousStartupNsByStage=previous['startupNsByStage'],
        previousStartupNs=previous['startupNs'], startupSource=source, batchPolicy=BATCH, calibrationQos=calibration.get('qos'),
        calibrationSha256=sha(STUDY / 'calibration.json'), verificationSha256=sha(STUDY / 'verification.json'),
        coreTestsSha256=sha(WORKERS / 'core-tests.log'),
        workerTests={f: sha(WORKERS / f'worker-tests-{f}.log') for f in PACKAGES.values()},
        sourcePins=[dict(path=p.relative_to(ROOT).as_posix(), sha256=sha(p)) for p in sorted([
            *HERE.glob('*.py'), *HERE.glob('*.ps1'), NATIVE / 'brass-ai-worker/src/local.rs', NATIVE / 'brass-ai-worker/src/pair.rs',
            NATIVE / 'brass-ai-worker/src/local_startup.rs', NATIVE / 'brass-ai-worker/src/lib.rs',
            NATIVE / 'brass-ai-worker/src/local_cpu.rs', NATIVE / 'brass-ai-worker/Cargo.toml', *(ROOT / n for n in MANAGED_SCOPE)])]))
    print('Built', OUT, 'table', table, 'fallback', fallback, flush=True)


if __name__ == '__main__':
    import sys
    {'binaries': binaries, 'managed': managed, 'release': release}[sys.argv[1]]()
