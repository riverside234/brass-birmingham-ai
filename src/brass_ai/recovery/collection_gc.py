"""The garbage collector over a training iteration (g3270 collection window; g3658 iteration policy).

A full CPython collection pauses every thread of the trainer process. In g3268/g3269 all
teacher tables stopped writing at the same moments, 3-4 times per collection for 3-16 s, and
resumed within half a second of each other: the trainer had stopped draining their pipes.
The process keeps large long-lived trees (label views, value rows, replay metadata); a full
pass walks all of them even though none can be garbage during collection.

g3270: at the start of collection the existing objects move to the permanent generation
(gc.freeze), so a collection during the window walks only the objects made since. At the end
they return to the oldest generation (gc.unfreeze) and the normal thresholds apply again.

g3658: freezing alone made full passes more frequent, not rarer. CPython 3.12 starts a full
pass when the objects promoted since the last one exceed a quarter of the old generation, and
after a freeze the old generation is only the window's own survivors. The ingested replay grew
past that quarter again and again: the g3654-g3657 windows paused 39-57 s, 26-39 s of it in
7-18 full passes of 2-5 s each. After the window (unfrozen) the next full passes walked the
whole heap, 11M frozen objects plus the ingested games, and landed wherever they fell:
sampling (+20 s), PPO critic preparation (+21 s), the value phase's replay open (+16 s).

The iteration policy, on by default:
- start (collection begins): freeze the heap and turn automatic collection off. Reference
  counting frees garbage as usual; only cyclic garbage made during the window waits.
- stop (collection ends): freeze again. That is O(1): the window's survivors join the permanent
  generation without any pass. Automatic collection resumes with full passes off, so the rest
  of the iteration runs young passes over objects made after collection only.
- finish (iteration end, after the commit): unfreeze, restore the thresholds and run one full
  pass over everything. It is timed and reports the cyclic garbage it found, so no cycle lives
  longer than one iteration.

g5466: the full pass walked the whole heap, about 14M long-lived objects, for 15-16 s every iteration to free
the ~3.7M objects of cyclic garbage the iteration had made. Two cycles held most of what the fixtures make: every
SearchRows (its rows, era maps and device tensors) through a closure over itself, and every InputAudit with its
per-row proofs through a weakref callback over the audit; both are broken where they are made, so refcounting
frees them. The full pass now runs every FULL_EVERY iterations (BRASS_GC_FULL_EVERY, 1 restores every iteration),
and every iteration again while the last pass found more than GARBAGE_PER_ITERATION cyclic objects per iteration
since the one before. In between the heap stays frozen with young passes only, as in the tail after collection,
and the next collection start refreezes it; cyclic garbage from those iterations waits for the next full pass.

g7258: the lab still freed 3.7M cyclic objects per iteration, so the pass ran every iteration (12-16 s). Each
sealed game was one cycle: its OwnedTree cached every frozen child and every child pointed back at the tree
(admitted_inputs). Owned containers now cache their own children and nothing points back up, so a dropped game is
freed by reference counting and the pass falls back to every FULL_EVERY iterations. A pass that could not run
because another thread was inside a collection (gc.collect() then returns 0 at once) is retried, and is no longer
read as "no garbage" (g7254 froze four iterations of cyclic garbage that way).

g7536: the lab still freed 3.7M objects per iteration after g7258 (the new attempts field showed the new code ran), so
the sealed games were not the source. It was every iteration's prepared PPO rows, held by the replay ingress's
StreamingCollection through a done-callback over itself (ingress), which only showed when sealing outlasted the
callback's registration, as on the lab and not on the fixtures. To find any remaining source without guessing again,
the second pass of a process that still finds more than GARBAGE_PER_ITERATION objects per iteration runs once with
DEBUG_SAVEALL and reports the type census of what it found (full_collection.census); those objects are released at
once and freed by the next pass, which then runs anyway.

g7765: g7635-g7764 still freed 3.9M objects per iteration (11-18 s passes every iteration). Every PPO Dataset was a
cycle through its opening-objective Reference (dataset.opening_reference -> reference.dataset), so the iteration's
learner rows outlived PPO; the Reference now holds its dataset weakly (opening_objective). That census never reached
an export: its iteration's report was compacted by retention, and its 25 most common types could not show a cycle
anchored by one Dataset. It now also lists the project's own types, rarest first, and is written to
<run>/profile-gc/ (persist_census), which every export carries.

BRASS_ITERATION_GC=0 keeps the g3270 window (freeze, unfreeze at the end of collection).
BRASS_COLLECTION_GC_FREEZE=0 keeps the timing and skips any freeze or policy.
"""
from collections import Counter
import gc
import json
import os
from pathlib import Path
import sys
import threading
import time

from brass_ai.learning.contracts import require

SWITCH = 'BRASS_COLLECTION_GC_FREEZE'
POLICY = 'BRASS_ITERATION_GC'
CONTRACT = 'collection-gc-window/1.0.0'
ITERATION_CONTRACT = 'iteration-gc/2.0.0'
FULL_EVERY_SWITCH = 'BRASS_GC_FULL_EVERY'
FULL_EVERY = 5  # iterations between full passes while cyclic garbage stays low
GARBAGE_PER_ITERATION = 500_000  # cyclic objects per iteration above which the full pass runs every iteration
# The oldest generation never reaches this many young collections inside one iteration.
NO_FULL = 2 ** 31 - 1

# (thresholds, window) to restore if an iteration ended without finish() (an exception or a break).
_outstanding = None


def _flag(name):
    value = os.environ.get(name, '1')
    require(value in ('0', '1'), name + ' must be 0 or 1')
    return value == '1'


def enabled():
    return _flag(SWITCH)


def iteration_policy():
    return enabled() and _flag(POLICY)


def full_every():
    value = os.environ.get(FULL_EVERY_SWITCH, str(FULL_EVERY))
    require(value.isdigit() and 1 <= int(value) <= 20, FULL_EVERY_SWITCH + ' must be an integer from 1 to 20')
    return int(value)


BUSY_RETRIES = 50  # 20 ms apart: one second at most while another thread finishes its collection
CENSUS_TYPES = 25  # g7536: type names reported by the once-per-process garbage census
CENSUS_PROJECT_TYPES = 40  # g7765: the project's own types in the census, rarest first
CENSUS_FOLDER = 'profile-gc'  # g7765: run-level folder of census files (exported as performance reports)


def _census(found):
    """The most common types among the objects one full pass found unreachable (g7536), and the project's own types
    among them, rarest first (g7765). A cycle is usually anchored by one or two objects: g7635-g7764's 3.9M objects
    per iteration hung from one PPO Dataset and its opening Reference, which never reach the most common types."""
    counts = Counter(map(type, found))
    def name(kind): return f'{kind.__module__}.{kind.__qualname__}'
    own = sorted(((name(kind), n) for kind, n in counts.items() if str(kind.__module__).startswith('brass_ai')),
                 key=lambda item: (item[1], item[0]))
    return dict(objects=len(found), types=[[name(kind), n] for kind, n in counts.most_common(CENSUS_TYPES)],
                project_types=[[kind, n] for kind, n in own[:CENSUS_PROJECT_TYPES]])


def persist_census(report, run, iteration):
    """g7765: a census also goes to <run>/profile-gc/, which every export carries. It ran once per process, at the
    second full pass, and retention compacts that iteration's report to a summary without it, so the g7635 process's
    census never reached an export. Returns the file, or None when this report has no census."""
    full = (report or {}).get('full_collection') or {}
    if 'census' not in full: return None
    folder = Path(run)/CENSUS_FOLDER; folder.mkdir(parents=True, exist_ok=True)
    path = folder/f'gc-census-g{iteration:04d}-profile.json'
    path.write_text(json.dumps(dict(iteration=iteration, pid=os.getpid(), unreachable=full.get('unreachable'),
                                    census=full['census']), indent=1, sort_keys=True), encoding='utf-8')
    return path


_MALLINFO = None


def _mallinfo():
    """glibc's heap totals (mallinfo2): bytes in use and bytes free inside its arenas, and mmapped bytes; None
    elsewhere."""
    global _MALLINFO
    if _MALLINFO is None:
        try:
            import ctypes
            class Info(ctypes.Structure):
                _fields_ = [(name, ctypes.c_size_t) for name in ('arena', 'ordblks', 'smblks', 'hblks', 'hblkhd',
                            'usmblks', 'fsmblks', 'uordblks', 'fordblks', 'keepcost')]
            call = ctypes.CDLL('libc.so.6').mallinfo2; call.restype = Info; call.argtypes = []
            _MALLINFO = call
        except (OSError, AttributeError):
            _MALLINFO = False
    if not _MALLINFO: return None
    info = _MALLINFO()
    return dict(in_use_bytes=info.uordblks, free_bytes=info.fordblks, mmapped_bytes=info.hblkhd, arena_bytes=info.arena)


def process_snapshot():
    """g7536: the trainer process at an iteration's end, to read process-age drift from the summaries: threads, child
    processes, open files, resident memory and its peak, CPython's allocated blocks, and glibc's heap."""
    out = dict(threads=threading.active_count(), allocated_blocks=sys.getallocatedblocks())
    try:
        with open('/proc/self/status') as status:
            for line in status:
                if line.startswith('VmRSS:'): out['rss_bytes'] = int(line.split()[1]) * 1024
                elif line.startswith('VmHWM:'): out['peak_rss_bytes'] = int(line.split()[1]) * 1024
        out['open_files'] = len(os.listdir('/proc/self/fd'))
    except OSError:
        pass
    try:
        import psutil
        out['child_processes'] = len(psutil.Process().children(recursive=True))
    except Exception:
        pass
    heap = _mallinfo()
    if heap is not None: out['heap'] = heap
    return out


def _full_pass():
    """(unreachable, attempts) of one full pass, or (None, attempts) if none could run.

    g7258: CPython's gc.collect() returns 0 at once, without a pass, while another thread is inside a collection
    (its finalizers can release the GIL). At g7254 that read as "no cyclic garbage", the cadence went to every 5
    iterations, and four iterations of 3.7M cyclic objects each were frozen into the heap (13.9M -> 23.4M frozen).
    A pass ran only if this thread saw its own full collection end (gc.callbacks run in the collecting thread).
    """
    me = threading.get_ident(); ended = []
    def callback(phase, info):
        if phase == 'stop' and info.get('generation') == 2 and threading.get_ident() == me: ended.append(True)
    gc.callbacks.append(callback)
    try:
        for attempt in range(1, BUSY_RETRIES + 1):
            unreachable = gc.collect()
            if ended: return unreachable, attempt
            time.sleep(.02)
        return None, BUSY_RETRIES
    finally:
        gc.callbacks.remove(callback)


def settle():
    """Undo a policy an earlier iteration left in force; the next window starts clean."""
    global _outstanding
    if _outstanding is None: return False
    thresholds, window = _outstanding; _outstanding = None
    window._detach(); window.active = window.tail = False
    gc.set_threshold(*thresholds); gc.unfreeze(); gc.enable()
    return True


class Window:
    def __init__(self):
        self.active = False; self.report = None; self.tail = False
        self._started = None
        self.since_full = 0; self.every_iteration = False  # g5466: full-pass cadence, per trainer process
        self.censused = False; self.carried = 0  # g7536: one garbage census per process; objects it handed back

    def _callback(self, phase, info):
        if phase == 'start':
            self._started = time.perf_counter()
        elif self._started is not None:
            elapsed = time.perf_counter() - self._started; self._started = None
            generation = str(info.get('generation'))
            self._counts[generation] += 1; self._seconds[generation] += elapsed
            self._longest = max(self._longest, elapsed)

    def _reset(self):
        self._counts, self._seconds, self._longest = Counter(), Counter(), 0.

    def _passes(self):
        return dict(collections=dict(self._counts), pause_seconds={k: round(v, 6) for k, v in self._seconds.items()},
                    total_pause_seconds=sum(self._seconds.values()), longest_pause_seconds=self._longest)

    def _detach(self):
        try: gc.callbacks.remove(self._callback)
        except ValueError: pass

    def start(self):
        global _outstanding
        if self.active: self.stop()
        if self.tail: self.finish()
        settle()
        self._reset()
        self.freeze = enabled(); self.policy = iteration_policy(); self.frozen = None; self._began = time.perf_counter()
        gc.callbacks.append(self._callback)
        if self.freeze:
            gc.freeze(); self.frozen = gc.get_freeze_count()
        if self.policy:
            _outstanding = (gc.get_threshold(), self); gc.disable()
        self.active = True

    def stop(self):
        if not self.active: return self.report
        if self.policy:
            # The window's survivors join the frozen heap without a pass; young passes resume, full passes wait for finish().
            young = _outstanding[0]
            gc.freeze(); gc.set_threshold(young[0], young[1], NO_FULL); gc.enable()
        else:
            if self.freeze: gc.unfreeze()
            self._detach()
        self.active = False
        self.report = dict(contract=CONTRACT, freeze=self.freeze, frozen_objects=self.frozen,
            window_seconds=time.perf_counter() - self._began, **self._passes(),
            policy='iteration' if self.policy else 'window',
            scope='Collector passes inside ordinary and teacher collection; every trainer thread waits during each')
        if self.policy:
            self.tail = True; self._tail_began = time.perf_counter(); self._reset()
        return self.report

    def finish(self):
        """Iteration end: the passes since collection, then a timed full pass over the whole heap when one is due
        (g5466: every full_every() iterations, or every iteration while cyclic garbage is high). Otherwise the
        policy stays in force (frozen heap, young passes only) until the next collection start settles it.
        g7536: the report ends with the process snapshot (process_snapshot) taken after the pass."""
        result = self._finish()
        if result is not None: result['process'] = process_snapshot()
        return result

    def _finish(self):
        if not self.tail: return None
        after = dict(seconds=time.perf_counter() - self._tail_began, **self._passes())
        every = full_every(); self.since_full += 1
        scope = ('After collection: young passes only, over objects made since; the heap stays frozen. A full pass '
                 f'every {every} iterations, or every iteration while the last one found more than '
                 f'{GARBAGE_PER_ITERATION} cyclic objects per iteration; unreachable counts the cyclic garbage it freed.')
        if not (self.every_iteration or self.since_full >= every):
            self._detach(); self.tail = False
            return dict(contract=ITERATION_CONTRACT, after_collection=after, scope=scope,
                        full_collection=dict(seconds=0., ran=False, unreachable=None, iterations_since_full=self.since_full,
                                             next_full_in=every - self.since_full))
        settle()
        # g7536: garbage stayed high at the last pass; once per process, see what it is made of.
        census = self.every_iteration and not self.censused
        debug = gc.get_debug(); kept = len(gc.garbage)
        if census: gc.set_debug(debug | gc.DEBUG_SAVEALL)
        began = time.perf_counter()
        try: unreachable, attempts = _full_pass()
        finally:
            if census: gc.set_debug(debug)
        if unreachable is None:
            if census: del gc.garbage[kept:]
            # g7258: another thread was still inside a collection, so no pass ran; keep the schedule for the next one.
            return dict(contract=ITERATION_CONTRACT, after_collection=after, scope=scope,
                        full_collection=dict(seconds=time.perf_counter() - began, ran=False, reason='collector_busy',
                                             attempts=attempts, unreachable=None, iterations_since_full=self.since_full,
                                             next_full_in=1))
        seconds = time.perf_counter() - began
        counted = max(0, unreachable - self.carried); carried = self.carried; self.carried = 0
        per_iteration = counted / self.since_full
        full = dict(seconds=seconds, ran=True, unreachable=unreachable, iterations=self.since_full,
                    unreachable_per_iteration=per_iteration, attempts=attempts)
        if carried: full['census_objects_freed'] = carried
        if census:
            began_census = time.perf_counter(); found = gc.garbage[kept:]; counts = _census(found)
            self.carried = len(found); del found, gc.garbage[kept:]; self.censused = True
            full['census'] = dict(counts, seconds=time.perf_counter() - began_census,
                                  scope='Types of the objects this pass found unreachable, once per process while '
                                        'cyclic garbage stays high; they are freed by the next pass')
        self.every_iteration = per_iteration > GARBAGE_PER_ITERATION or self.carried > 0; self.since_full = 0
        full['next_full_in'] = 1 if self.every_iteration else every
        return dict(contract=ITERATION_CONTRACT, after_collection=after, full_collection=full, scope=scope)
