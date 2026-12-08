"""Re-calibrate the search_v1 startup estimate by era stage for 1.4.64, on the local game's own captured positions.

Positions: the 1.4.63 set (scripts/local-game/search-stage/calibrate-search-stage.py `positions`): the L06 capture's
roots from 20 local-rules games, each root's settled rounds replayed at the package's own reward; debt and forced
roots excluded. 138 per model.

`measure`  the 1.4.64 workers (build-search-speed.py binaries) with the batch policy, K 8, 4 s, every position on
           both models, at a provisional table near the expected result, so each search runs near its final quota
           (the cost hardly changes with the quota: within the +-8% run-to-run spread at 2.7x the 1.4.63 quotas).
           K 8 is the costliest K for root-distinct waves: a third of its simulations fall in the last halving round,
           where two survivors allow waves of two at most (a quarter for K 16, a fifth for K 32).
           Cost = receipt to the lane's last completed simulation / completed. The table is each stage's maximum,
           rounded up to a microsecond (the 1.4.63 rule); the fallback is the table's maximum.
`verify`   the assembled packages with the table, on both models: each stage's three costliest positions from
           `measure` and three other action roots at K 8, K 16 and K 32 (4 s); the three costliest at K 16 with
           temperature 1.5; each stage's costliest and widest action roots at 12 s (K 16: the largest quotas and
           trees). Every search must complete its quota. A stage that overran is raised to the largest cost it showed
           at its real quotas plus MARGIN (recorded in calibration.json); then run `verify <stage>...` again for the
           raised stages. Some roots cost up to 9% more per simulation at K 16 or K 32 than at K 8, so the verified
           maximum, not the K 8 measurement, is what sets those stages.

The costs are the laptop's on AC power (recorded with each sweep). On battery, Windows' power-efficiency mode is
slower: a turn's first search may then stop at its work deadline before its last halving round completes. It
still answers on time, and the turn's later searches size their quotas from measured costs.

Every 1.4.64 worker places itself: on a hybrid CPU it pins its process to the performance cores at High QoS
(native/brass-ai-worker/src/local_cpu.rs), as it does in the game, and `worker` checks its report. A windowless
worker otherwise takes the QoS of the window its ancestors own: here this harness's terminal, whose focus changes.
At that default the same root cost 1.3-1.9x as much from one run to the next (efficient cores, lower frequency), so
no stage maximum held. The earlier attempts are kept: calibration-default-qos.json and verification-default-qos.json
(default QoS), calibration-high-qos-unpinned.json (the harness set High QoS on an unpinned worker).
"""
import ctypes
import json
import runpy
import shutil
import subprocess
import sys
from collections import defaultdict
from ctypes import wintypes
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'src'))  # brass_ai, for the replayed ledgers
B = runpy.run_path(str(Path(__file__).with_name('build-search-speed.py')))
C = runpy.run_path(str(ROOT / 'scripts/local-game/search-stage/calibrate-search-stage.py'))
sha, read, write, STUDY, PACKAGES, STAGES, WORKERS = (B[k] for k in ('sha', 'read', 'write', 'STUDY', 'PACKAGES', 'STAGES', 'WORKERS'))
SCRATCH = ROOT / 'tmp/search-speed'
QOS = 'performance-cores-high'  # the worker's own placement (local_cpu.rs)
# A stage that overran is raised to the largest cost it showed plus this margin: pinned at High QoS, the same search
# repeated within 3.3% (median about 1%), so raising to the bare maximum would leave the next check a coin flip.
MARGIN = 0.03
# Near the result: the High-QoS sweep of the unpinned worker (calibration-high-qos-unpinned.json) put the stage
# maxima at 2.97, 1.86, 2.40 (second 2.03) and 1.41 ms; pinned costs matched High QoS within about 1% in a probe.
PROVISIONAL_NS = dict(canal_early=2_900_000, canal_late=1_800_000, rail_early=2_200_000, rail_late=1_400_000)


class _Throttling(ctypes.Structure):  # PROCESS_POWER_THROTTLING_STATE
    _fields_ = [('Version', wintypes.ULONG), ('ControlMask', wintypes.ULONG), ('StateMask', wintypes.ULONG)]


def high_qos(w):
    """Turn execution-speed throttling off for a worker that does not place itself (the installed 1.4.63): the High
    QoS a focused game gives its child (SetProcessInformation, ProcessPowerThrottling; ControlMask EXECUTION_SPEED,
    StateMask 0)."""
    kernel32 = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel32.SetProcessInformation.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    kernel32.SetProcessInformation.restype = wintypes.BOOL
    state = _Throttling(1, 1, 0)
    if not kernel32.SetProcessInformation(int(w.p._handle), 4, ctypes.byref(state), ctypes.sizeof(state)):
        raise ctypes.WinError(ctypes.get_last_error())
    return w


def worker(package, name):
    """A 1.4.64 worker, which must report itself pinned to the performance cores at High QoS."""
    w = C['worker'](package, name)
    cpu = w.hello['data'].get('cpu') or {}
    if not (cpu.get('pinned') and cpu.get('high_qos') and cpu.get('performance_mask')):
        w.close()
        raise AssertionError(f'worker not placed on the performance cores: {cpu}')
    return w


def installed_worker(package, name):
    """The installed 1.4.63 worker, at the High QoS a focused game gives it (it does not place itself)."""
    return high_qos(C['worker'](package, name))


def sweep(packages, rows_for, label, allowance=C['ALLOWANCE_MS']):
    """calibrate-search-stage.py's sweep with High-QoS workers: models interleaved over the positions, one search each."""
    workers = {m: worker(*packages[m]) for m in packages}
    out = []
    try:
        lists = {m: rows_for(m) for m in packages}
        for i in range(max(len(v) for v in lists.values())):
            for m in packages:
                if i >= len(lists[m]):
                    continue
                p = lists[m][i]
                r = C['search'](workers[m], p, f'{label}-{m}-{p["id"]}-{allowance}', allowance)
                if r is None:
                    continue
                assert 'error' not in r, (m, p['id'], r)
                out.append(dict(r, model=m, id=p['id'], game=p['game'], era=p['era'], round=p['round'], phase=p['phase'],
                                stage=p['stage'], choices=p['choices'], allowance_ms=allowance))
            if i % 50 == 49:
                print(label, i + 1, 'positions', flush=True)
    finally:
        for w in workers.values():
            w.close()
    return out


def power():
    """AC or battery and the Windows power-mode overlay, for the record."""
    script = ("$b=Get-CimInstance Win32_Battery -ErrorAction SilentlyContinue;"
              "$p=Get-ItemProperty 'HKLM:\\SYSTEM\\CurrentControlSet\\Control\\Power\\User\\PowerSchemes' -ErrorAction SilentlyContinue;"
              "@{battery_status=$(if($b){$b.BatteryStatus}else{$null});overlay_ac=$p.ActiveOverlayAcPowerScheme;"
              "overlay_dc=$p.ActiveOverlayDcPowerScheme}|ConvertTo-Json -Compress")
    out = subprocess.run(['powershell', '-NoProfile', '-NonInteractive', '-Command', script], capture_output=True, text=True,
                         creationflags=subprocess.CREATE_NO_WINDOW)
    value = json.loads(out.stdout or '{}')
    value['on_ac'] = value.get('battery_status') in (None, 2)  # Win32_Battery: 2 = on AC
    return value


def measuring_package(model):
    """The installed package with the 1.4.64 worker and one measuring policy: K 8, batch, the provisional table."""
    target = SCRATCH / 'measure' / model
    if target.exists():
        shutil.rmtree(target)
    shutil.copytree(ROOT / 'BrassNative' / model, target)
    shutil.copyfile(WORKERS / (model + '.exe'), target / 'brass-ai-local.exe')
    name = 'policy-measure-k8.json'
    write(target / name, B['speed_policy'](read(target / 'policy-k8.json'), PROVISIONAL_NS, max(PROVISIONAL_NS.values()),
                                           '1.4.64 provisional measuring table'))
    return target, name


def summary(rows):
    by = defaultdict(list)
    for r in rows:
        by[r['stage']].append(r['cost_ns'])
    return {s: dict(searches=len(by[s]), maximum_ns=max(by[s]), median_ns=sorted(by[s])[len(by[s]) // 2]) for s in STAGES}


def measure():
    installed = read(ROOT / 'artifacts/patch-installation.json')
    assert installed['version'] == B['BASE_VERSION'], installed['version']
    previous = read(B['BASE'] / 'build-manifest.json')['startupNsByStage']
    packages = {m: measuring_package(m) for m in PACKAGES}
    cache = {m: C['positions'](packages[m][0]) for m in PACKAGES}
    state = power()
    rows = sweep(packages, lambda m: cache[m], 'measure')
    table = {s: C['up'](max(r['cost_ns'] for r in rows if r['stage'] == s)) for s in STAGES}
    rounds = defaultdict(list)
    for r in rows:
        rounds[f"{r['era']}-{r['round']}"].append(r['cost_ns'])
    STUDY.mkdir(parents=True, exist_ok=True)
    record = dict(format='brass-search-v1-stage-calibration/2.1.0',
        engine=f"1.4.64-rust-local workers (native/ source {read(WORKERS / 'build.json')['source_sha256']})",
        positions='L06 capture roots of 20 local-rules games, ledgers replayed from L05; debt and forced roots excluded',
        method='timed K8 searches at 4 s with the batch policy and a provisional stage table near the result; '
               'cost = receipt to last completed / completed; stage table = each stage maximum rounded up to a microsecond',
        qos=QOS, power=dict(before=state, after=power()), provisional_ns=PROVISIONAL_NS, batch=B['BATCH'],
        table_ns=table, fallback_ns=max(table.values()), previous_table_ns=previous,
        simulations_vs_1463_by_stage={s: previous[s] / table[s] for s in STAGES},
        stage_summary=summary(rows), round_summary={k: dict(searches=len(v), maximum_ns=max(v)) for k, v in sorted(rounds.items())},
        incomplete=sum(not r['full'] for r in rows), iterations=[], searches=rows)
    write(STUDY / 'calibration.json', record)
    print(json.dumps({k: record[k] for k in ('power', 'table_ns', 'fallback_ns', 'previous_table_ns', 'simulations_vs_1463_by_stage',
                                             'stage_summary', 'incomplete')}, indent=1), flush=True)


def chosen(calibration, model, positions):
    """Each stage's three costliest measured positions and three other action roots spread over the stage."""
    measured = [r for r in calibration['searches'] if r['model'] == model]
    by_id = {p['id']: p for p in positions}
    top, spread = [], []
    for s in STAGES:
        costly = [r['id'] for r in sorted((r for r in measured if r['stage'] == s), key=lambda r: (-r['cost_ns'], r['id']))[:3]]
        others = sorted(p['id'] for p in positions if p['stage'] == s and p['phase'] == 'action' and p['id'] not in costly)
        step = max(1, len(others) // 3)
        top += [by_id[i] for i in costly]
        spread += [by_id[i] for i in others[step // 2::step][:3]]
    return top, spread


def verify(*only):
    """With stage names, verify only those stages again (after a raise) and keep the other stages' rows from the
    previous verification, which must have passed at the same values."""
    stages = only or STAGES
    assert set(stages) <= set(STAGES), stages
    calibration = read(STUDY / 'calibration.json')
    assert calibration.get('qos') == QOS, 'Measure at this QoS first'
    table, fallback = calibration['table_ns'], calibration['fallback_ns']
    kept = []
    if only:
        previous = read(STUDY / 'verification.json')
        assert previous.get('qos') == QOS, 'The previous verification ran at another QoS: verify every stage'
        kept = [r for r in previous['rows'] if r['stage'] not in stages]
        assert all(previous['table_ns'][s] == table[s] for s in STAGES if s not in stages), 'Verify every stage whose value changed'
        assert all(r['full'] for r in kept), 'A kept stage overran: verify it again'
    target = SCRATCH / 'verify'
    if target.exists():
        shutil.rmtree(target)
    B['assemble'](target, table, fallback, 'verification')
    package = {m: target / 'BrassNative' / m for m in PACKAGES}
    positions = {m: C['positions'](package[m]) for m in PACKAGES}
    picks = {m: [[p for p in group if p['stage'] in stages] for group in chosen(calibration, m, positions[m])] for m in PACKAGES}
    cost = {(r['model'], r['id']): r['cost_ns'] for r in calibration['searches']}

    def long_roots(m):
        """At 12 s, each stage's costliest action root and its widest (the largest quota, and the most tree edges
        per node: a full tree is an error, not a stop)."""
        out = []
        for s in stages:
            actions = [p for p in positions[m] if p['stage'] == s and p['phase'] == 'action']
            for p in (max(actions, key=lambda p: cost[m, p['id']]), max(actions, key=lambda p: (p['choices'], p['id']))):
                if p not in out:
                    out.append(p)
        return out
    state = power()
    rows = []
    for name, label in (('policy-k8.json', 'verify-k8'), ('policy.json', 'verify-k16'), ('policy-k32.json', 'verify-k32')):
        rows += [dict(r, policy=name) for r in sweep({m: (package[m], name) for m in PACKAGES}, lambda m: picks[m][0] + picks[m][1], label)]
    rows += [dict(r, policy='policy-t15.json') for r in sweep({m: (package[m], 'policy-t15.json') for m in PACKAGES}, lambda m: picks[m][0], 'verify-t15')]
    rows += [dict(r, policy='policy.json') for r in sweep({m: (package[m], 'policy.json') for m in PACKAGES}, long_roots, 'verify-12s', 12000)]
    for r in rows:
        assert r['source'].endswith(r['stage']) and r['estimate_ns'] == table[r['stage']], r  # each root got its stage's estimate
    failed = [r for r in rows if not r['full']]
    rows = kept + rows
    result = dict(table_ns=table, reverified_stages=list(only), qos=QOS, power=dict(before=state, after=power()), searches=len(rows),
                  full_quota=len(rows) - len(failed),
                  max_used=max(r['used'] for r in rows), max_reply_s={str(a): max(r['reply_s'] for r in rows if r['allowance_ms'] == a)
                                                                      for a in sorted({r['allowance_ms'] for r in rows})},
                  by_stage={s: dict(searches=sum(r['stage'] == s for r in rows), full=sum(r['stage'] == s and r['full'] for r in rows),
                                    max_cost_ns=max(r['cost_ns'] for r in rows if r['stage'] == s),
                                    max_used=max(r['used'] for r in rows if r['stage'] == s)) for s in STAGES},
                  by_policy={p: dict(searches=sum(r['policy'] == p for r in rows), full=sum(r['policy'] == p and r['full'] for r in rows),
                                     max_used=max(r['used'] for r in rows if r['policy'] == p)) for p in sorted({r['policy'] for r in rows})})
    write(STUDY / 'verification.json', dict(result, rows=rows))
    print(json.dumps({k: v for k, v in result.items()}, indent=1), flush=True)
    if failed:
        # Raise each overrunning stage to the largest cost it showed at its real quotas (every K and allowance
        # verified), plus the repeat margin; keep the record of this round.
        raised = dict(table)
        for s in {r['stage'] for r in failed}:
            raised[s] = C['up'](max(r['cost_ns'] for r in rows if r['stage'] == s) * (1 + MARGIN))
        calibration['iterations'].append(dict(table_ns=table, failed=len(failed), raised_ns=raised, margin=MARGIN,
                                              failures=[dict(model=r['model'], id=r['id'], policy=r['policy'], stage=r['stage'],
                                                             cost_ns=r['cost_ns'], used=r['used']) for r in failed]))
        calibration.update(table_ns=raised, fallback_ns=max(raised.values()))
        write(STUDY / 'calibration.json', calibration)
        print('Raised', raised, '- run verify again', flush=True)
        sys.exit(2)


if __name__ == '__main__':
    {'measure': measure, 'verify': verify}[sys.argv[1]](*sys.argv[2:])
