"""Local release 1.4.69: a Q-weight cap and a choice of search for each NN seat (user, 2026-12-17).

The user's request: "add Q weight cap choices 64, 96 and 123 so I can test those", then 50 as well and no uncapped
choice; and "add search choice of using either the older version search (Separate trees) or the current one shared
tree. Keep random seed revision."

Q-weight cap: the final root pick weighs the value estimates by c2·(c1 + max N). 1.4.65-1.4.67 held that weight at 123
(c2 = min(0.1, 123 / (50 + f·S)), f = (K-1)/(K log2 K), a finalist's share of S under sequential halving); 1.4.68 set
c2 to 0.1 at every count, so the weight grew with the simulations. Each policy now lists `c2_by_q_weight_cap`: that rule
at each of CAPS for every count, with c_scale C_SCALE as the ceiling. Every NN seat chooses one (123 by default, the old
hold); the game names it in each request. Cap 123 gives exactly the 1.4.65-1.4.67 maps. `c2_by_simulations` stays at
C_SCALE for a request without a cap (none from the 1.4.69 game).

Search: `shared_tree_v1` (1.4.65, one tree searched by a thread per performance core) or `separate_trees_v1`, the 1.4.64
search (native/brass-ai-worker/src/pair.rs, still in the worker): two trees, one per performance core, with their
root counts pooled for the first move and the turn's plan taken from the tree that backed it most. Each tree searches
half the difficulty's simulations (`separate_trees.simulations_per_tree`), so a difficulty is the same work in both, and
uses 1.4.64's leaf batches (waves of up to four under distinct root moves). The c2 is the same in both: pooled at the
root, the two trees' visits add up to S. Random seeds stay: the turn's seed drives both trees' Gumbel draws (common root
draws, as in 1.4.64) and hidden-card samples, the second tree XORing both with its own constants.

The four installed packages (Beta, Beta-Plus, Gamma-1, Gamma-2) get the rebuilt worker, its source archive, the six
policies and build.json. BrassLegacyAI.dll gets the chooser rows, the per-seat settings (setup preferences and saves,
where an absent setting reads as the shared tree and cap 123) and the request fields.

Thinking time: `measure` times separate trees (Gamma-2, K16, cap 123) on the 15 positions that measured 1.4.65-1.4.68.
Their medians came out 5-15% above 1.4.68's shared tree and their slowest searches below it, so the chooser's 1.4.68
ranges (DifficultyCatalog.NativeSeconds) hold for both searches; `release` checks that.

Stages: `binaries`, `measure`, `managed`, `release` (checks the measurement against the compiled ranges), `candidate`.
"""
import math
import runpy
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
N = runpy.run_path(str(ROOT / 'scripts/local-game/search-noise/build-search-noise.py'))
G2 = N['G2']
sha, read, write, pins, MANAGED = (N[k] for k in ('sha', 'read', 'write', 'pins', 'MANAGED'))
POLICIES, SIMULATIONS, KEYS, MAX_EDGES = N['POLICIES'], N['SIMULATIONS'], N['KEYS'], N['MAX_EDGES']
STUDY = ROOT / 'artifacts/q-cap-trees'
BASE_VERSION = N['VERSION']  # 1.4.68-rust-local
BASE = N['OUT']  # artifacts/search-noise/release-1.4.68
VERSION = '1.4.69-rust-local'
WORKERS = STUDY / 'native-build-1.4.69'
SCRATCH = STUDY / 'scratch'
OUT = STUDY / 'release-1.4.69'
NATIVE = ROOT / 'native'
PACKAGES = dict(N['PACKAGES'])  # beta-g1290, beta2-g1190, gamma1-g12310, gamma2-g11870 -> worker features
MEASURED = N['MEASURED']  # Gamma-2, the slowest model

MANAGED_BASE = N['MANAGED_OUT']  # artifacts/search-noise/managed-1.4.68
MANAGED_SCOPE = ['src/BrassLocalAI/Native/NativeGameState.cs', 'src/BrassLocalAI/Native/NativePackage.cs',
                 'src/BrassLocalAI/Native/NativeProcess.cs', 'src/BrassLocalAI/Policy/DifficultyCatalog.cs',
                 'src/BrassLocalAI/Policy/LocalSetupPreferences.cs', 'src/BrassLocalAI/Policy/MixedGameState.cs',
                 'src/BrassLocalAI/Policy/PlayerSelectionDraft.cs', 'src/BrassLocalAI/Unity/AiSelectionPanel.cs',
                 'src/BrassLocalAI/Unity/AiSetupRow.cs', 'src/BrassLocalAI/Unity/LocalMenu.cs',
                 'src/BrassLocalAI/Unity/LocalTurnBridge.cs']
MANAGED_OUT = STUDY / 'managed-1.4.69'
LEGACY = N['LEGACY']  # BrassLegacyAI.dll

C_SCALE = N['C_SCALE']  # 0.1: the ceiling of every cap's c2, and c2_by_simulations
SEEDS = N['SEEDS']  # 'random', kept from 1.4.68
CAPS = (50, 64, 96, 123)  # the chooser's choices (NativePackage.QWeightCapChoices); 123 is the default
DEFAULT_CAP = 123
C1 = 50.0


def cap_c2(cap, k, simulations):
    """The 1.4.65 hold rule at `cap`, to three places: min(C_SCALE, cap / (c1 + f·S)), f = (K-1)/(K log2 K)."""
    share = (k - 1) / (k * math.log2(k))
    return round(min(C_SCALE, cap / (C1 + share * simulations)), 3)


CAP_C2 = {k: {cap: {s: cap_c2(cap, k, s) for s in SIMULATIONS} for cap in CAPS} for k in (8, 16, 32)}
assert all(CAP_C2[k][123] == G2['C2'][k] for k in CAP_C2), 'cap 123 must be the 1.4.65-1.4.67 maps'
PER_TREE = {s: s // 2 for s in SIMULATIONS}  # each separate tree: half the difficulty's simulations
SEPARATE_BATCH = dict(cap=4, pending_limit=4, max_candidate_cells=8192, flush_us=2000, distinct_roots=True)  # 1.4.64's


def binaries():
    """The four workers and their tests: 1.4.67's stage with this release's build folder."""
    G2['retarget'](G2['binaries'], WORKERS=WORKERS)


def settings(policy):
    """A 1.4.68 policy with the Q-weight caps and the separate-trees settings; everything else unchanged."""
    k = policy['k']
    assert policy['method'] == 'shared_tree_v1' and policy['simulations'] == list(SIMULATIONS) and policy['seeds'] == SEEDS
    assert set(policy['c2_by_simulations'].values()) == {C_SCALE} and 'c2_by_q_weight_cap' not in policy, policy
    return dict(policy, c2_by_q_weight_cap={str(cap): {str(s): c for s, c in CAP_C2[k][cap].items()} for cap in CAPS},
                separate_trees=dict(simulations_per_tree={str(s): n for s, n in PER_TREE.items()}, batch=SEPARATE_BATCH))


def package(name, out):
    """BrassNative/<name> at `out`: the installed package with the new worker, its source and the 1.4.69 policies."""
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
    """Separate trees' thinking time: Gamma-2 (K16, T1.0, cap 123) at every count on 1.4.65's 15 positions, in a
    scratch copy of its package. The chooser's ranges must hold for them too."""
    target = STUDY / 'measurement.json'
    assert not target.exists() and not SCRATCH.exists(), 'Preserve existing measurement evidence'
    Q = runpy.run_path(str(HERE / 'qualify-q-cap-trees.py'))
    M = Q['M']
    directory = package(MEASURED, SCRATCH)
    rows = []
    w = M['Worker'](directory, 'policy.json')
    try:
        Q['ready'](w, read(directory / 'policy.json'))
        for p in M['dec15'](directory):
            for simulations in SIMULATIONS:
                r, ok = Q['check'](w, p, simulations, f'measure-{p["id"]}-{simulations}', 'separate_trees_v1', DEFAULT_CAP,
                                   read(directory / 'policy.json'))
                assert ok, r
                rows.append(r)
    finally:
        w.close()
    thinking, quote = {}, {}
    before = read(N['STUDY'] / 'measurement.json')['thinking_k16']
    for key, simulations in zip(KEYS, SIMULATIONS):
        seconds = sorted(r['search_s'] for r in rows if r['simulations'] == simulations)
        thinking[str(simulations)] = dict(searches=len(seconds), min_s=round(seconds[0], 2),
            median_s=round(seconds[len(seconds) // 2], 2), max_s=round(seconds[-1], 2), cap_s=simulations * 4 / 1000,
            shared_median_1468_s=before[str(simulations)]['median_s'], shared_max_1468_s=before[str(simulations)]['max_s'])
        quote[key] = [math.floor(seconds[0]), math.ceil(seconds[-1])]
    write(target, dict(model=MEASURED, k=16, temperature=1.0, positions='measure-shared-tree.py dec15', method='separate_trees_v1',
        q_weight_cap=DEFAULT_CAP, per_tree=PER_TREE, seeds=SEEDS, thinking_k16=thinking, native_seconds_separate=quote,
        peak_private_mb=max(r['peak_private_mb'] for r in rows), rows=rows))
    shutil.rmtree(SCRATCH)
    for key, value in thinking.items():
        print(key, value, flush=True)
    print('native_seconds_separate', quote, flush=True)


def managed():
    """BrassLegacyAI.dll for 1.4.69: 1.4.68's managed stage on its build, with MANAGED_SCOPE from the repository."""
    G2['retarget'](G2['G1']['managed'], MANAGED_BASE=MANAGED_BASE, MANAGED_SCOPE=MANAGED_SCOPE, MANAGED_OUT=MANAGED_OUT)


def release():
    assert not OUT.exists(), 'Preserve existing build evidence'
    receipt = ROOT / 'artifacts/patch-installation.json'
    installed = read(receipt)
    receipt_hash = sha(receipt)
    assert installed['version'] == BASE_VERSION, installed['version']
    base_native = pins(ROOT / 'BrassNative')
    assert base_native == read(BASE / 'build-manifest.json')['nativeFiles'], 'The installed packages differ from 1.4.68'
    for file in installed['files']:
        assert sha(ROOT / MANAGED / file['name']) == file['sha256'].lower(), file['name']
    measured = read(STUDY / 'measurement.json')
    quoted = G2['quoted_seconds']()  # as DifficultyCatalog.cs compiles them
    assert quoted == read(BASE / 'build-manifest.json')['nativeSeconds'], 'the chooser keeps its 1.4.68 quotes'
    for key in KEYS:  # every separate-trees search falls inside the range the chooser quotes
        low, high = quoted[key]
        got = measured['native_seconds_separate'][key]
        assert low <= got[0] and got[1] <= high, (key, quoted, measured['native_seconds_separate'])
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
        seeds=SEEDS, cScale=C_SCALE, qWeightCaps=list(CAPS), defaultQWeightCap=DEFAULT_CAP,
        c2ByQWeightCap={str(k): {str(c): {str(s): v for s, v in m.items()} for c, m in caps.items()} for k, caps in CAP_C2.items()},
        methods=['shared_tree_v1', 'separate_trees_v1'], simulationsPerTree={str(s): n for s, n in PER_TREE.items()},
        separateBatch=SEPARATE_BATCH, nativeSeconds=quoted, measuredSecondsSeparate=read(STUDY / 'measurement.json')['native_seconds_separate'],
        measurementSha256=sha(STUDY / 'measurement.json'),
        workerTests={f: sha(WORKERS / f'worker-tests-{f}.log') for f in PACKAGES.values()},
        # What built and qualifies the release; install-q-cap-trees.ps1 and test-q-cap-trees.ps1 stay editable.
        sourcePins=[dict(path=p.relative_to(ROOT).as_posix(), sha256=sha(p)) for p in sorted([
            HERE / 'build-q-cap-trees.py', HERE / 'qualify-q-cap-trees.py', NATIVE / 'brass-ai-worker/src/local.rs',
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
            current.rename(game / 'artifacts' / ('native-retained-q-cap-trees-' + time.strftime('%Y%m%dT%H%M%S')))
        shutil.copytree(OUT / 'BrassNative', current)
    assert pins(game / 'BrassNative') == m['nativeFiles']
    print('Candidate ready', game, flush=True)


if __name__ == '__main__':
    {'binaries': binaries, 'measure': measure, 'managed': managed, 'release': release, 'candidate': candidate}[sys.argv[1]]()
