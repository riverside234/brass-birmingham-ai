"""Measure the 1.4.65 shared-tree search on the laptop (LOCAL_SHARED_TREE_SEARCH_PLAN.md, stages 2 and 5).

Positions (fixed; no games are played):
- L06: the 10 roots of the 1.4.64 study (per era stage the widest and the median-width action root, plus the widest
  and the median non-action root; scripts/local-game/search-stage/calibrate-search-stage.py `positions`).
- DEC15: the 15 action roots with at least 8 choices of the 2026-12-15 Q-weight probe (per stage up to four, evenly
  spaced by root id), on Beta-Plus. The probe's 4, 8 and 10 s replies are kept in artifacts/shared-tree/dec15-probe.

  measure-shared-tree.py smoke <model>                one search at 3000 simulations
  measure-shared-tree.py layouts                      per-thread vs joint network calls, L06, 3000 simulations
  measure-shared-tree.py settings <layout>            in flight 4/8/12/16 x virtual loss visit/loss, L06, 3000
  measure-shared-tree.py dec15                        chosen settings: DEC15 x 3000/5000/7000/9000 (K16), K32 x 9000
  measure-shared-tree.py summary                      measurement.json from the runs

Workers come from tmp/shared-tree/bin/<model>.exe (a local build of native/), or `--workers <dir>`. Each worker places
itself on the performance cores at High QoS, as in the game.
"""
import copy
import ctypes
import hashlib
import json
import queue
import runpy
import shutil
import statistics
import struct
import subprocess
import sys
import threading
import time
from collections import defaultdict
from ctypes import wintypes
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'src'))
B = runpy.run_path(str(HERE / 'build-shared-tree.py'))
C = runpy.run_path(str(ROOT / 'scripts/local-game/search-stage/calibrate-search-stage.py'))
read, write, sha = B['read'], B['write'], B['sha']
STUDY = B['STUDY']
RUNS = STUDY / 'measure'
SCRATCH = ROOT / 'tmp/shared-tree'
BIN = SCRATCH / 'bin'
PROBE = Path(r'C:/Users/BobXu/AppData/Local/Temp/claude/ac11427a8246e1c8/c8ef4f16-7d0e-4112-8bb2-6ac3c455191f/scratchpad')
PROTOCOL = B['PROTOCOL']


class _Memory(ctypes.Structure):  # PROCESS_MEMORY_COUNTERS
    _fields_ = [('cb', wintypes.DWORD), ('PageFaultCount', wintypes.DWORD)] + [
        (n, ctypes.c_size_t) for n in ('PeakWorkingSetSize', 'WorkingSetSize', 'QuotaPeakPagedPoolUsage',
                                       'QuotaPagedPoolUsage', 'QuotaPeakNonPagedPoolUsage', 'QuotaNonPagedPoolUsage',
                                       'PagefileUsage', 'PeakPagefileUsage')]


def memory(process):
    """(peak working set, peak private bytes) of a running process, in MB."""
    m = _Memory()
    m.cb = ctypes.sizeof(m)
    kernel32 = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel32.K32GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(_Memory), wintypes.DWORD]
    if not kernel32.K32GetProcessMemoryInfo(int(process._handle), ctypes.byref(m), m.cb):
        raise ctypes.WinError(ctypes.get_last_error())
    return round(m.PeakWorkingSetSize / 2**20, 1), round(m.PeakPagefileUsage / 2**20, 1)


class Worker:
    """A local worker on its package (protocol 2.0.0 framing: 4-byte length, JSON)."""

    def __init__(self, package, policy='policy.json'):
        policy = package / policy
        self.p = subprocess.Popen([str(package / 'brass-ai-local.exe'), str(policy), sha(policy)],
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, cwd=package,
                                  creationflags=subprocess.CREATE_NO_WINDOW)
        self.output = queue.Queue()
        self.id = 0

        def reader():
            try:
                while True:
                    h = self.p.stdout.read(4)
                    if len(h) != 4:
                        break
                    n = struct.unpack('<I', h)[0]
                    self.output.put(json.loads(self.p.stdout.read(n)))
            finally:
                self.output.put(None)
        self.reader = threading.Thread(target=reader, daemon=True)
        self.reader.start()
        self.hello = self.recv(120)
        assert self.hello['status'] == 'ready', self.hello
        cpu = self.hello['data']['cpu']
        assert cpu['pinned'] and cpu['high_qos'], cpu

    def send(self, operation):
        operation = copy.deepcopy(operation)
        if 'input' in operation:
            value = json.dumps(operation.pop('input'), separators=(',', ':'))
            operation['input_json'] = value
            operation['ticket']['root_sha256'] = hashlib.sha256(value.encode()).hexdigest()
        self.id += 1
        b = json.dumps(dict(protocol=PROTOCOL, id=self.id, request=operation)).encode()
        self.p.stdin.write(struct.pack('<I', len(b)) + b)
        self.p.stdin.flush()
        return self.id

    def recv(self, timeout=65):
        value = self.output.get(timeout=timeout)
        if value is None:
            raise AssertionError('worker exited: ' + self.p.stderr.read().decode(errors='replace'))
        assert value['protocol'] == PROTOCOL, value
        return value

    def search(self, p, simulations, instance):
        inp = p['input']
        ticket = dict(game_instance=instance, game_id='measure', generation=2, revision=inp['view']['context']['revision'],
                      actor=inp['view']['seat'], profile=inp['context']['profile_id'],
                      source_sha256=self.hello['data']['build']['source_sha256'])
        turn_ms = simulations * B['DEADLINE_MS_PER_SIMULATION'] + 1000
        began = time.perf_counter()
        rid = self.send(dict(op='search', input=inp, ticket=ticket, simulations=simulations, deadline_ms=turn_ms))
        reply = self.recv(turn_ms / 1000 + 30)
        wall = time.perf_counter() - began
        assert reply['id'] == rid, reply
        return reply, wall

    def close(self):
        if self.p.poll() is None:
            self.p.stdin.close()
            try:
                self.p.wait(30)
            except subprocess.TimeoutExpired:
                self.p.kill()
                self.p.wait()
                raise
        self.reader.join(2)


def l06(package):
    """The 1.4.64 study's 10 roots (tmp/local-perf/bench.py `select`)."""
    rows = C['positions'](package)
    chosen = []
    for stage in ('canal_early', 'canal_late', 'rail_early', 'rail_late'):
        actions = sorted((r for r in rows if r['stage'] == stage and r['phase'] == 'action'), key=lambda r: (r['choices'], r['id']))
        if actions:
            chosen += [actions[-1], actions[len(actions) // 2]]
    others = sorted((r for r in rows if r['phase'] != 'action'), key=lambda r: (r['choices'], r['id']))
    chosen += others[-1:] + others[len(others) // 2:len(others) // 2 + 1]
    return chosen


def dec15(package):
    """The 2026-12-15 probe's roots (its budget_probe2.py selection)."""
    positions = [p for p in C['positions'](package) if p['phase'] == 'action' and p['choices'] >= 8]
    by_stage = {}
    for p in sorted(positions, key=lambda p: p['id']):
        by_stage.setdefault(p['stage'], []).append(p)
    chosen = []
    for stage, rows in sorted(by_stage.items()):
        step = max(1, len(rows) // 4)
        chosen += rows[step // 2::step][:4]
    return chosen


def package(model, label, search, k=16, temperature=None):
    """A scratch package: the installed `model` with the local worker build and one shared-tree policy."""
    target = SCRATCH / 'pkg' / f'{model}-{label}'
    if target.exists():
        shutil.rmtree(target)
    old = read(ROOT / 'BrassNative' / model / 'policy.json')
    policy = B['shared_policy'](old, search, k)
    if temperature is not None:
        policy['policy_temperature'] = temperature
    B['package_copy'](model, BIN / f'{model}.exe', target, {'policy.json': policy})
    return target


def record(reply, wall, p, simulations, setting):
    d = reply['data']
    if reply['status'] != 'ok':
        return dict(id=p['id'], stage=p['stage'], choices=p['choices'], simulations=simulations, setting=setting,
                    status=reply['status'], error=d.get('error'))
    m = d.get('shared') or {}
    t = d['timing']
    search_ns = d['replay']['work_stopped_ns'] - t['started_ns']
    return dict(id=p['id'], stage=p['stage'], phase=p['phase'], choices=p['choices'], simulations=simulations,
                setting=setting, status='ok', completed=d['completed'], cap_stopped=d['cap_stopped'],
                provenance=d['provenance'], actions=d['actions'], search_s=search_ns / 1e9, wall_s=wall,
                per_sim_ms=search_ns / 1e6 / max(1, d['completed']), root_ms=t['root_ns'] / 1e6,
                calls=m.get('network_calls'), positions=m.get('network_positions'), max_batch=m.get('max_batch'),
                batch_sizes=m.get('batch_sizes'), max_in_flight=m.get('max_in_flight'), collisions=m.get('collisions'),
                cache_hits=m.get('cache_hits'), terminal=m.get('terminal_leaves'), nodes=m.get('nodes'),
                edges=m.get('edges'), lock_wait_ms=m.get('lock_wait_ns', 0) / 1e6, idle_ms=m.get('idle_ns', 0) / 1e6,
                traversal_ms=m.get('traversal_ns', 0) / 1e6, encoding_ms=m.get('encoding_ns', 0) / 1e6,
                network_ms=m.get('network_ns', 0) / 1e6, publication_ms=m.get('publication_ns', 0) / 1e6,
                inference_ms=t['neural']['inference_ns'] / 1e6, snapshot=d['replay']['snapshot'],
                gumbels=d['replay']['root_gumbels'])


def run(label, model, settings, positions_of, counts, k=16, reps=1):
    """Every (setting, position, count), settings interleaved per position so drift hits each alike."""
    out = RUNS / f'{label}.json'
    assert not out.exists(), f'Preserve {out}'
    workers = {}
    try:
        for name, search in settings.items():
            workers[name] = Worker(package(model, f'{label}-{name}', search, k))
            print(name, 'ready', workers[name].hello['data']['threads'], 'threads', flush=True)
        positions = positions_of(ROOT / 'BrassNative' / model)
        rows = []
        for rep in range(reps):
            for i, p in enumerate(positions):
                for simulations in counts:
                    for name, w in workers.items():
                        reply, wall = w.search(p, simulations, f'{label}-{name}-{rep}-{i}-{simulations}')
                        r = record(reply, wall, p, simulations, name)
                        r['rep'] = rep
                        r['peak_working_set_mb'], r['peak_private_mb'] = memory(w.p)
                        rows.append(r)
                        print(f"{name:14s} {p['stage']:11s} {p['choices']:4d} {simulations:5d} {r['status']} "
                              f"{r.get('completed')} {r.get('search_s', 0):6.2f}s {r.get('per_sim_ms', 0):.3f}ms "
                              f"b{r.get('max_batch')} c{r.get('collisions')} e{r.get('edges')}", flush=True)
    finally:
        for w in workers.values():
            w.close()
    RUNS.mkdir(parents=True, exist_ok=True)
    write(out, dict(label=label, model=model, k=k, settings=settings, counts=counts, power=power(), rows=rows))
    summarize(rows)


def power():
    script = ("$b=Get-CimInstance Win32_Battery -ErrorAction SilentlyContinue;"
              "@{battery_status=$(if($b){$b.BatteryStatus}else{$null})}|ConvertTo-Json -Compress")
    result = subprocess.run(['powershell', '-NoProfile', '-Command', script], capture_output=True, text=True)
    return json.loads(result.stdout or '{}')


def summarize(rows):
    by = defaultdict(list)
    for r in rows:
        if r['status'] == 'ok' and r['completed']:
            by[(r['setting'], r['simulations'])].append(r)
    for (setting, simulations), rs in sorted(by.items()):
        per = [r['per_sim_ms'] for r in rs]
        print(f"{setting:14s} {simulations:5d}: per simulation median {statistics.median(per):.3f} ms, "
              f"mean {statistics.mean(per):.3f}, max {max(per):.3f}; search max {max(r['search_s'] for r in rs):.2f} s; "
              f"collisions {sum(r['collisions'] or 0 for r in rs)}; max edges {max(r['edges'] or 0 for r in rs)}", flush=True)


def per_setting(rows):
    by = defaultdict(list)
    for r in rows:
        if r['status'] == 'ok' and r['completed']:
            by[r['setting']].append(r)
    return {s: dict(searches=len(rs), per_sim_ms_median=round(statistics.median(r['per_sim_ms'] for r in rs), 3),
                    per_sim_ms_mean=round(statistics.mean(r['per_sim_ms'] for r in rs), 3),
                    per_sim_ms_max=round(max(r['per_sim_ms'] for r in rs), 3),
                    search_s_max=round(max(r['search_s'] for r in rs), 2),
                    collisions=sum(r['collisions'] or 0 for r in rs)) for s, rs in by.items()}


def first_moves(rows):
    """{position id: first action} of each reply."""
    return {r['id']: (r['actions'][0] if r.get('actions') else None) for r in rows}


def summary():
    """measurement.json: the chosen settings and what the runs showed, for the release and the difficulty texts."""
    names = ('layouts', 'settings-per_thread', 'dec15', 'dec15-k32')
    runs = {n: read(RUNS / f'{n}.json') for n in names}
    for n in ('dec15', 'dec15-k32'):
        assert runs[n]['settings'] == {'chosen': B['SEARCH']}, f'{n} was not measured with the chosen settings'
    rows = [r for n in ('dec15', 'dec15-k32') for r in runs[n]['rows']]
    assert all(r['status'] == 'ok' and r['completed'] == r['simulations'] and not r['cap_stopped'] for r in rows), \
        'a measured search failed, stopped at its cap or fell short'
    k16 = runs['dec15']['rows']
    thinking, q_weight = {}, {}
    for s in B['SIMULATIONS']:
        rs = [r for r in k16 if r['simulations'] == s]
        times = sorted(r['search_s'] for r in rs)
        thinking[str(s)] = dict(searches=len(rs), min_s=round(times[0], 2), median_s=round(statistics.median(times), 2),
                                max_s=round(times[-1], 2), cap_s=s * B['DEADLINE_MS_PER_SIMULATION'] / 1000,
                                by_stage={st: round(max(r['search_s'] for r in rs if r['stage'] == st), 2)
                                          for st in sorted({r['stage'] for r in rs})})
        c2 = B['C2'][16][s]
        q_weight[str(s)] = round(statistics.median(c2 * (50 + max(r['snapshot']['stats']['count'])) for r in rs), 1)
    # The 1.4.64 replies of the 2026-12-15 probe at 4, 8 and 10 s (two lanes, its own Gumbel draws).
    probe = [r for f in ('probe.json', 'probe8.json') for r in read(STUDY / 'dec15-probe' / f) if r['status'] == 'ok']
    before = {a: {r['id']: (r['data']['actions'][0] if r['data']['actions'] else None) for r in probe if r['allowance'] == a}
              for a in sorted({r['allowance'] for r in probe})}
    decisions = {}
    for s in B['SIMULATIONS']:
        now = first_moves(r for r in k16 if r['simulations'] == s)
        decisions[str(s)] = {f'{a // 1000} s': f'{sum(now[i] == m for i, m in old.items() if i in now)}/{sum(i in now for i in old)}'
                             for a, old in before.items()}
    k32 = runs['dec15-k32']['rows']
    labels = dict(zip(B['SIMULATIONS'], ('easy', 'mid', 'hard', 'max')))
    seconds = {labels[s]: [max(1, int(thinking[str(s)]['min_s'])), int(-(-thinking[str(s)]['max_s'] // 1))] for s in B['SIMULATIONS']}
    out = dict(format='brass-shared-tree-measurement/1.0.0', chosen=B['SEARCH'], max_edges=B['MAX_EDGES'],
               runs={n: sha(RUNS / f'{n}.json') for n in names}, power={n: runs[n]['power'] for n in names},
               layouts=per_setting(runs['layouts']['rows']), settings=per_setting(runs['settings-per_thread']['rows']),
               thinking_k16=thinking, thinking_k32_9000=dict(max_s=round(max(r['search_s'] for r in k32), 2),
                                                           median_s=round(statistics.median(r['search_s'] for r in k32), 2)),
               native_seconds=seconds, q_weight_median=q_weight, same_first_action_as_1464=decisions,
               peak_edges=max(r['edges'] for r in rows), peak_private_mb=max(r['peak_private_mb'] for r in rows),
               note='Search time per searched root (root evaluation to the last backup), Beta-Plus, worker pinned at High '
                    'QoS on the laptop\'s two performance cores; the 1.4.64 replies had their own Gumbel draws, so the same '
                    'move is not expected everywhere.')
    write(STUDY / 'measurement.json', out)
    print(json.dumps({k: v for k, v in out.items() if k not in ('runs', 'power')}, indent=1))


def layout(name, per_thread=4, virtual_loss='visit', most=8):
    return dict(threads=dict(most=most, unpinned=2), in_flight_per_thread=per_thread, virtual_loss=virtual_loss,
                batch=dict(layout=name, flush_us=2000))


def main():
    command = sys.argv[1]
    if command == 'smoke':
        model = sys.argv[2]
        w = Worker(package(model, 'smoke', B['SEARCH']))
        try:
            print(json.dumps({k: v for k, v in w.hello['data'].items() if k not in ('utility_acceptance', 'build')}))
            p = l06(ROOT / 'BrassNative' / model)[0]
            reply, wall = w.search(p, 3000, 'smoke-0')
            print(reply['status'], round(wall, 2), json.dumps({k: v for k, v in reply['data'].items()
                                                                if k not in ('replay', 'ticket', 'shared')})[:3000])
            print(json.dumps(reply['data'].get('shared')))
        finally:
            w.close()
    elif command == 'layouts':
        run('layouts', 'beta-g1290', {'per_thread': layout('per_thread'), 'joint': layout('joint')}, l06, [3000], reps=2)
    elif command == 'settings':
        name = sys.argv[2]
        # This laptop runs two threads (two performance cores): in flight 4, 8, 12 and 16.
        settings = {f'{vl}-{n}': layout(name, n, vl, most=2) for vl in ('visit', 'loss') for n in (2, 4, 6, 8)}
        run(f'settings-{name}', 'beta-g1290', settings, l06, [3000])
    elif command == 'dec15':
        probe = STUDY / 'dec15-probe'
        if not probe.exists():
            probe.mkdir(parents=True)
            for f in ('probe.json', 'probe8.json', 'budget_probe2.py', 'three_budgets.py'):
                shutil.copyfile(PROBE / f, probe / f)
        run('dec15', 'beta2-g1190', {'chosen': B['SEARCH']}, dec15, list(B['SIMULATIONS']))
        run('dec15-k32', 'beta2-g1190', {'chosen': B['SEARCH']}, dec15, [9000], k=32)
    elif command == 'summary':
        summary()
    else:
        raise SystemExit(__doc__)


if __name__ == '__main__':
    main()
