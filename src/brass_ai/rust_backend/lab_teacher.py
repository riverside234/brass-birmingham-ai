"""Opt-in B04 native teacher collection; returns no ordinary replay records."""
import collections
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, nullcontext
import copy
import json
import os
from pathlib import Path
import queue
import struct
import subprocess
import threading
import time
import traceback

from brass_ai.learning.contracts import digest, require
from brass_ai.recovery.teacher_phase_config import defaults, SCHEDULE, PROFILE
from brass_ai.recovery.search_value_config import FAST_POST_SECONDS
from .lab_contract import admit_search_request, pin
from .lab_teacher_overlay import CONTRACT, source_fingerprint
from .lab_teacher_inference import Client
from .lab_transport import Pipe

LIMIT = 64*1024**2
COUNT_TABLE_SECONDS = 1800
COUNT_TURN_SECONDS = 120
STREAM_TURNS = 'verified-stream/1'
# A killed worker can publish nothing more, but under memory or I/O pressure the
# kernel may need seconds to tear it down. At g2832 a verified table failed when
# that took over 5 s; only a process still alive after this long is stuck.
EXIT_GRACE_SECONDS = 120


def validate_job(job):
    return _validate_job(job,source_fingerprint())


def _validate_job(job,producer):
    require(job['kind'] == 'teacher_phase' and job['ordinary_training'] is False,
            'Teacher jobs cannot be ordinary training games')
    expected = defaults(job['search']['reward'])
    require(digest(job['search']) == digest(expected['search']) and job['unsearched'] == expected['unsearched']
            and job['schedule'] == SCHEDULE, 'Unqualified teacher profile')
    admit_search_request(PROFILE,{k:v for k,v in job['search'].items() if k != 'v205_enabled'})
    if job.get('seating') == 'all-seat-search':
        from brass_ai.recovery.search_value_config import fast_profile
        from brass_ai.learning.search_value import validate_binding
        require(job['fast_search'] == fast_profile(job['search']), 'Fast teacher profile differs')
        validate_binding(job['search_value'])
        require(not job.get('shadow_probe') or job['split']=='heldout', 'From-zero probes must stay held out')
        if job.get('h2h'):
            from brass_ai.learning.search_value import binding
            require(len(job['seat_values']) == 4 and job['seat_values'].count(binding(0)) == 2
                and job['seat_values'].count(binding(1)) == 2, 'Head-to-head needs two main and two corrected seats')
    e = job['expected']
    require(job.get('readiness',{}).get('ready') is True and job['readiness']['reward_id'] == e['reward_id'],
            'Teacher readiness deferred; no local deployment exception')
    require(e['source_fingerprint'] == producer and e['reward_id'] == digest(job['search']['reward'])
            and job['seats'] == [e['model_id']]*4, 'Teacher model/source/reward differs')
    require(job['split'] in ('train','heldout') and type(e['generation']) is int and e['generation'] >= 0
            and type(e['epoch']) is int and e['epoch'] >= 0, 'Invalid teacher attribution')
    from brass_ai.recovery.teacher_phase import reserved_rounds
    require(job['reservations'] == {str(s):reserved_rounds(job['seed'],job['sampling_seed'],s) for s in range(4)},
            'Teacher reservation stream differs')
    from brass_ai.recovery.training_revision_g1491 import validate_job as validate_revision
    validate_revision(job)
    return e


SPOOL = 'BRASS_TEACHER_SPOOL'
SPOOL_POLL_SECONDS = .01
SPOOL_MIN_FREE_BYTES = 256*1024**2


def spool_enabled():
    value = os.environ.get(SPOOL, '1')
    require(value in ('0', '1'), SPOOL+' must be 0 or 1')
    return value == '1'


class Spool:
    """A streamed table's output in an unlinked file, so the worker never waits for Python.

    Through a pipe, a busy trainer process (every thread paused at once, for 3-16 s at
    g3268/g3269) stopped draining 64 KB pipes and every search worker blocked in its write:
    about 22 s of each 65 s table. A regular file never blocks the writer; a reader thread
    tails it. Linux uses /dev/shm (memory) when it has room.
    """
    def __init__(self):
        import tempfile, uuid
        directory = '/dev/shm' if os.path.isdir('/dev/shm') and os.access('/dev/shm', os.W_OK) else tempfile.gettempdir()
        try:
            stat = os.statvfs(directory)
            if stat.f_bavail*stat.f_frsize < SPOOL_MIN_FREE_BYTES:directory = tempfile.gettempdir()
        except (AttributeError, OSError):pass
        self.path = os.path.join(directory, f'brass-teacher-{os.getpid()}-{uuid.uuid4().hex}.out')
        binary = getattr(os, 'O_BINARY', 0)
        self.writer = os.open(self.path, os.O_CREAT|os.O_EXCL|os.O_WRONLY|binary, 0o600)
        try:self.reader = open(os.open(self.path, os.O_RDONLY|binary), 'rb', buffering=0)
        except BaseException:
            os.close(self.writer);os.unlink(self.path);raise
        self.unlinked = False

    def started(self):
        """The child holds its own handle: close ours, and unlink where an open file allows it."""
        os.close(self.writer);self.writer = None
        if os.name != 'nt':
            os.unlink(self.path);self.unlinked = True

    def close(self):
        if self.writer is not None:
            os.close(self.writer);self.writer = None
        self.reader.close()
        if not self.unlinked:
            try:os.unlink(self.path)
            except FileNotFoundError:pass
            self.unlinked = True


class Frames:
    """g12457: length-prefixed frames from a teacher's spool (or pipe); one read takes every byte that has arrived.

    The readers took each frame in two reads at least, its length and then its body. A read gives up the interpreter
    lock and must take it back, and behind the trainer's busy threads each retake can wait a whole switch interval,
    so one group reader serving 27 tables fell behind them. Now a read fills the buffer with all that the spool
    holds, and every frame in it is cut from memory before the next read.
    """
    CHUNK = 4*1024**2  # a group reader's buffer (27 tables); a frame larger than the buffer grows it
    TABLE_CHUNK = 1024**2  # a single table's reader (a table writes about 1 MB/s)

    def __init__(self, source, spooled, process, stop, chunk=None):
        self.source, self.spooled, self.process, self.stop = source, spooled, process, stop
        self.buffer = bytearray(chunk or self.CHUNK); self.start = self.end = 0
        self.reads = self.frames = self.bytes = 0

    def _fill(self, need):
        # Until `need` bytes from `start` are held. The buffer is never resized in place (a view may be live).
        while self.end-self.start < need:
            if self.start:
                held = self.end-self.start
                self.buffer[:held] = self.buffer[self.start:self.end]
                self.start, self.end = 0, held
            if need > len(self.buffer):
                grown = bytearray(need); grown[:self.end] = self.buffer[:self.end]; self.buffer = grown
            got = self.source.readinto(memoryview(self.buffer)[self.end:])
            if not got:
                require(self.spooled, 'Native teacher closed output')
                # A file has no more bytes yet. Bytes written before the worker exited are visible.
                require(not self.stop.is_set(), 'Teacher output reader stopped')
                if self.process.poll() is None:
                    time.sleep(SPOOL_POLL_SECONDS);continue
                got = self.source.readinto(memoryview(self.buffer)[self.end:])
                require(got, 'Native teacher closed output')
            self.end += got; self.reads += 1; self.bytes += got

    def frame(self, low, high, message):
        """The next frame's body, its length first required in (low, high]."""
        self._fill(4)
        n = struct.unpack_from('<I', self.buffer, self.start)[0]
        require(low < n <= high, message)
        self._fill(4+n)
        data = self.buffer[self.start+4:self.start+4+n]
        self.start += 4+n; self.frames += 1
        if self.start == self.end:self.start = self.end = 0
        return data

    def report(self):
        return dict(reads=self.reads, frames=self.frames, bytes=self.bytes)


class Worker:
    """Length-bounded stdout pump permits cancellation even in native traversal.

    A streamed (fixed-count CPU) table writes to a Spool file and its events queue is
    unbounded: verification lag never reaches the search worker (g3270, build step 2).
    """
    def __init__(self, executable, request, client, cancel, cpu=None):
        from .lab_paths import runtime_path
        self.client, self.cancel = client, cancel
        self.job = request.get('job', {})
        # A fixed-count table runs to its quota; only a stall should stop it.
        self.counted = request.get('inference', {}).get('budget', {}).get('mode') == 'count'
        self.stream_turns = request.get('turn_handoff') == STREAM_TURNS
        self.spool = Spool() if self.stream_turns and spool_enabled() else None
        try:
            self.process = subprocess.Popen([str(runtime_path(executable))], stdin=subprocess.PIPE,
                stdout=subprocess.PIPE if self.spool is None else self.spool.writer,
                stderr=subprocess.PIPE, bufsize=0, creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        except BaseException:
            if self.spool is not None:self.spool.close()
            raise
        if self.spool is not None:self.spool.started()
        source = self.process.stdout if self.spool is None else self.spool.reader
        if cpu is not None:
            from .lab_cpu_runtime import pin_child
            pin_child(self.process.pid,cpu)
        self.events = queue.Queue() if self.stream_turns else queue.Queue(2)
        self.stop = threading.Event(); self.stderr = bytearray()
        self.frames = Frames(source, self.spool is not None, self.process, self.stop, chunk=Frames.TABLE_CHUNK)
        def pump():
            try:
                while not self.stop.is_set():
                    data = self.frames.frame(4, LIMIT, 'Teacher frame bound'); size = struct.unpack('<I',data[:4])[0]
                    require(0 < size <= len(data)-4,'Teacher metadata bound')
                    received = time.monotonic()
                    raw = memoryview(data)[4:4+size].tobytes()
                    # g7258: the parsed frame travels with its bytes, so the row helpers parse those instead of a re-encoding.
                    event = (json.loads(raw),memoryview(data)[4+size:].toreadonly(),received,raw)
                    while not self.stop.is_set():
                        try:self.events.put(event,timeout=.1);break
                        except queue.Full:pass
            except BaseException as e:
                while not self.stop.is_set():
                    try:self.events.put(e,timeout=.1);break
                    except queue.Full:pass
        def errors():
            while part := self.process.stderr.read(4096):
                if len(self.stderr) < 32768:self.stderr.extend(part[:32768-len(self.stderr)])
        self.reader = threading.Thread(target=pump,daemon=True); self.reader.start()
        self.err_reader = threading.Thread(target=errors,daemon=True); self.err_reader.start()
        self.requested = time.monotonic()  # g12457: the table's request, as a grouped table's
        try:
            self.send(request)
        except BaseException:
            self.close()
            raise

    def send(self, value):
        data = json.dumps(value,separators=(',',':'),allow_nan=False).encode()
        require(len(data) <= LIMIT,'Teacher input bound')
        view = memoryview(struct.pack('<I',len(data))+data)
        while view:
            n = self.process.stdin.write(view);require(n,'Teacher input closed');view = view[n:]

    def collect(self, expected, core_source, *, calibration=False, verifier=None, turn_probe=False, defer_logits=False,
                on_native_end=None):
        """``on_native_end`` (g12457): called once, as the table's ``finished`` frame arrives and before its remaining
        turns are checked. The native search is over by then, so the caller can give its CPU back."""
        rows = []; values = []; hello = False; started = last = time.monotonic()
        meta = None; self.failure = None; verified_turns = 0; stream_turns = False
        # g12002: streamed turns submitted to the verifier and not yet finished, in arrival order.
        pending = collections.deque(); overlap = getattr(verifier, 'submit', None) is not None

        def finish_turns(block):
            # The head turn first, so turns publish in arrival order. Not blocking, a turn finishes once its
            # rows are back from the helpers; blocking (before the table's last event), every turn does.
            # As before, checking time counts toward neither watchdog.
            nonlocal started, last, verified_turns
            while pending and (block or verifier.ready(pending[0][1])):
                turn, ticket = pending[0]
                began = time.monotonic()
                verifier.finish(ticket)
                pending.popleft()
                spent = time.monotonic()-began
                started += spent; last += spent
                verified_turns += 1
                rows.extend(turn['rows'])
                if turn.get('value_row') is not None: values.append(turn['value_row'])
        try:
            while True:
                require(not self.cancel.is_set(),'Teacher table cancelled; discard unpublished labels')
                counted = getattr(self, 'counted', False)
                require(time.monotonic()-started < (COUNT_TABLE_SECONDS if counted else 420 if getattr(self, 'job', {}).get('h2h') else 180),'Teacher table watchdog; incomplete table discarded')
                require(time.monotonic()-last < (COUNT_TURN_SECONDS if counted else 30),'Stuck native search watchdog; no labels admitted')
                if pending: finish_turns(False)
                try:event = self.events.get(timeout=.05)
                except queue.Empty:continue
                if isinstance(event,BaseException):
                    self.err_reader.join(timeout=.2)
                    raise ValueError(str(event)+': '+self.stderr.decode(errors='replace'))
                meta,payload,*stamp = event; last = time.monotonic()
                received = stamp[0] if stamp else last
                raw = {'raw': stamp[1]} if len(stamp) > 1 and stamp[1] is not None else {}
                kind = meta['event']
                if kind == 'finished':
                    # g12457: when the reader received the frame and when this lane took it up (trainer clock).
                    self.finished_received, self.finished_taken = received, last
                    if on_native_end is not None:
                        # The native search has ended; the checks below run in the trainer and its row helpers.
                        on_native_end(); on_native_end = None
                if pending and kind != 'turn': finish_turns(True)
                if kind == 'hello':
                    require(not hello and not payload and meta['contract'] == CONTRACT and meta['job'] == expected
                        and meta['core']['source_sha256'] == core_source and meta['method'] == 'search_v1'
                        and meta['v205_enabled'] is False,'Native teacher handshake differs')
                    stream_turns = meta.get('turn_handoff') == STREAM_TURNS
                    require(not stream_turns or getattr(self, 'stream_turns', False), 'Unexpected streamed teacher turns')
                    hello = True;continue
                require(hello,'Missing teacher handshake')
                if kind == 'evaluate':
                    require(not stream_turns, 'Streamed CPU teacher requested remote inference')
                    self.send(self.client.evaluate(meta,payload));continue
                require(not payload,'Unexpected teacher binary payload')
                if kind == 'turn':
                    # Long labels: 16 reserved turns, two actions each. A g1491 job
                    # also labels its short searches: all 64 turns.
                    revision = getattr(self, 'job', {}).get('teacher_revision')
                    require(not calibration and verifier is not None and
                            len(rows)+sum(len(m['rows']) for m, _ in pending)+len(meta['rows']) <= (128 if revision else 32),
                            'Unexpected/unverified/excess teacher turn')
                    if stream_turns and overlap:
                        # g12002: the native search does not wait for a streamed turn, so neither does the lane:
                        # the helpers prepare its rows while the table keeps searching (finish_turns above).
                        pending.append((meta, verifier.submit(meta,received,**raw)))
                        ready = time.monotonic()
                        started += ready-last; last = ready
                        continue
                    if stream_turns:
                        verifier.verify(meta,received,**raw)
                    elif counted:
                        # Older binaries require an ACK before the next search.
                        # Verify in order before any table can be admitted.
                        self.send(dict(job=meta['job'],index=meta['index'],status='ok'))
                        verifier.verify(meta,received,**raw)
                    else:self.send(verifier.verify(meta,received,**raw))
                    # Verification is outside the active search/stuck-worker
                    # watchdog. Keep generic search/IPC watchdogs and cancel.
                    ready = time.monotonic()
                    started += ready-last; last = ready
                    verified_turns += 1
                    rows.extend(meta['rows'])
                    if meta.get('value_row') is not None: values.append(meta['value_row'])
                elif kind == 'calibration':
                    require(calibration and meta['completed'] == 8 and meta['elapsed_ns'] > 0,'Incomplete calibration')
                    require(not self.cancel.is_set(),'Teacher calibration cancelled before publication')
                    return meta
                elif kind == 'turn_probe':
                    require(turn_probe and meta['job'] == expected and meta.get('diagnostic') is True
                            and len(meta['metrics']['turns']) == 1 and meta['metrics']['labels'] == len(rows)
                            and not self.cancel.is_set(), 'Incomplete/late/misrouted turn probe')
                    return dict(meta,rows=rows,value_rows=values)
                elif kind == 'finished':
                    require(not calibration and not turn_probe and meta['job'] == expected and meta['ordinary_training'] is False
                            and meta['metrics']['labels'] == len(rows) and meta['metrics']['reserved_turns'] == (64 if getattr(self,'job',{}).get('h2h') else 16),
                            'Incomplete/misrouted teacher table')
                    require(not self.cancel.is_set(),'Teacher table cancelled before publication')
                    if stream_turns:
                        require(meta['value_rows']==[] and type(meta['value_count']) is int and meta['value_count']==len(values),
                                'Incomplete streamed root values')
                        expected_turns = 64 if self.job.get('seating') == 'all-seat-search' else 16
                        require(verified_turns==meta['metrics']['searched_turns']==expected_turns and
                                (len(values)==64 if expected_turns==64 else not values),
                                'Incomplete streamed teacher table')
                    else:
                        require(meta.get('value_rows', []) == values, 'Changed root value stream')
                    revision = getattr(self, 'job', {}).get('teacher_revision')
                    # The worker echoes the revision it ran; a stale binary would label nothing short.
                    require(revision is None or
                            (meta['metrics'].get('cpu_inference') or {}).get('revision', {}).get('job') == revision,
                            'CPU teacher did not run the g1491 revision; rerun scripts/prepare-rust-cpu-inference.py')
                    from brass_ai.recovery.teacher_cotton import validate_receipt
                    validate_receipt((meta['metrics'].get('cpu_inference') or {}).get('revision',{}).get('cotton'),
                                     getattr(self,'job',{}), rows)
                    # Batched model-logit parity of every labelled row, once, as the table ends.
                    if not defer_logits and revision is not None and getattr(verifier,'settle',None) is not None:
                        verifier.settle(expected['job_id'])
                    # g3423: the CPU teacher sends the table's era-end scoring maps once, here.
                    scoring = {'scoring': meta['scoring']} if meta.get('scoring') is not None else {}
                    # g3471: and, when its job asks, the extra decision states (checked at admission).
                    wanted = (revision or {}).get('search_rows') is not None
                    require(not wanted or meta.get('search_rows') is not None,
                            'CPU teacher did not send the expanded search rows; rerun scripts/prepare-rust-cpu-inference.py')
                    if wanted: scoring['search_rows'] = meta['search_rows']
                    return dict(job_id=expected['job_id'],rows=rows,metrics=meta['metrics'],result=meta['result'],
                                value_rows=values, final_spent=meta.get('final_spent'), **scoring)
                else:raise ValueError('Unknown teacher event')
        except BaseException as error:
            self.failure = dict(error=str(error),type=type(error).__name__,last_frame=meta,
                                verified_turns=verified_turns,elapsed_seconds=time.monotonic()-started)
            for _, ticket in pending:
                try:verifier.discard(ticket)
                except BaseException:pass
            raise
        finally:
            try:self.close()
            except BaseException as close_error:
                if self.failure is None:raise
                self.failure['close_error']=str(close_error)
            if self.failure is not None:
                self.failure.update(stderr=getattr(self,'stderr',b'').decode(errors='replace'),
                                    exit_code=getattr(getattr(self,'process',None),'returncode',None))

    def close(self):
        self.stop.set()
        began = time.monotonic()
        if self.process.poll() is None:self.process.kill()
        self.process.wait(timeout=EXIT_GRACE_SECONDS)
        self.exit_seconds = time.monotonic()-began
        self.reader.join(timeout=2);self.err_reader.join(timeout=2)
        self.process.stdin.close();self.process.stderr.close()
        if self.process.stdout is not None:self.process.stdout.close()
        if getattr(self, 'spool', None) is not None:self.spool.close()


GROUP = 'BRASS_TEACHER_GROUP'
GROUP_CONTRACT = 'brass-lab-teacher-group/1.0.0'


def group_enabled():
    value = os.environ.get(GROUP, '1')
    require(value in ('0', '1'), GROUP+' must be 0 or 1')
    return value == '1'


class TableGroup:
    """Streamed CPU count tables sharing one worker process (g4288; lab-native-cpu/src/cpu_group.rs).

    Each table runs the unchanged single-table teacher on its own thread and CPU, and every
    table's ONNX session shares one prepacked copy of the network weights. With a process per
    table, 48 private copies were read at every forward (about 440 GB/s at g4287), and a search
    simulation cost 1.85 ms while all tables ran against 0.48 ms once most had finished.
    One reader thread tails the group's spool and routes each tagged frame to its table, in
    place of one polling reader per table. BRASS_TEACHER_GROUP=0 keeps a process per table.
    ``cpus`` (g7765, NodeGroups): the process is confined to them before its first table starts.
    """
    def __init__(self, executable, cancel, cpus=None):
        from .lab_paths import runtime_path
        self.cancel = cancel
        self.spool = Spool() if spool_enabled() else None
        try:
            self.process = subprocess.Popen([str(runtime_path(executable))], stdin=subprocess.PIPE,
                stdout=subprocess.PIPE if self.spool is None else self.spool.writer,
                stderr=subprocess.PIPE, bufsize=0, creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        except BaseException:
            if self.spool is not None:self.spool.close()
            raise
        if cpus:
            from .lab_cpu_runtime import confine
            try:confine(self.process.pid, cpus)
            except BaseException:
                self.process.kill();self.process.wait()
                if self.spool is not None:self.spool.close()
                raise
        if self.spool is not None:self.spool.started()
        self.source = self.process.stdout if self.spool is None else self.spool.reader
        self.lock = threading.Lock(); self.writing = threading.Lock()
        self.tables = {}; self.done = set(); self.count = 0; self.inputs_closed = False; self.closed = False
        self.stop = threading.Event(); self.stderr = bytearray(); self.exit_seconds = None
        self.frames = Frames(self.source, self.spool is not None, self.process, self.stop)
        self.reader = threading.Thread(target=self.pump, daemon=True, name='teacher-group-reader'); self.reader.start()
        self.err_reader = threading.Thread(target=self.errors, daemon=True); self.err_reader.start()
        try:
            self.write(dict(contract=GROUP_CONTRACT))
        except BaseException:
            self.close(kill=True)
            raise

    def write(self, value):
        data = json.dumps(value,separators=(',',':'),allow_nan=False).encode()
        require(len(data) <= LIMIT,'Teacher input bound')
        view = memoryview(struct.pack('<I',len(data))+data)
        with self.writing:
            while view:
                n = self.process.stdin.write(view);require(n,'Teacher input closed');view = view[n:]

    def pump(self):
        try:
            while not self.stop.is_set():
                data = self.frames.frame(12, LIMIT+8, 'Teacher group frame bound'); index = struct.unpack('<I',data[:4])[0]
                m = struct.unpack('<I',data[4:8])[0]; require(4 < m == len(data)-8,'Teacher frame bound')
                size = struct.unpack('<I',data[8:12])[0]; require(0 < size <= m-4,'Teacher metadata bound')
                received = time.monotonic()
                raw = memoryview(data)[12:12+size].tobytes(); meta = json.loads(raw)
                with self.lock: table = self.tables.get(index)
                require(table is not None,'Teacher group frame for an unknown table')
                if meta.get('event') == 'thread':
                    # The table's thread (Linux): pinned to its CPU, as a table process was.
                    require(type(meta.get('tid')) is int and meta['tid'] > 0,'Invalid teacher table thread')
                    if table.cpu is not None and hasattr(os, 'sched_setaffinity'):
                        os.sched_setaffinity(meta['tid'], {table.cpu})
                        table.pinned_seconds = time.monotonic()-table.requested  # g7765: request to exact pin
                elif meta.get('event') == 'error':
                    table.events.put(ValueError(f"Grouped teacher table {index} failed: {meta.get('error')}"))
                else:
                    # g7258: a turn's frame bytes go along for the row helpers (lab_teacher_rows.RowSession.prepare).
                    table.events.put((meta,memoryview(data)[12+size:].toreadonly(),received,
                                      raw if meta.get('event') == 'turn' else None))
        except BaseException as error:
            with self.lock: waiting = [t for i, t in self.tables.items() if i not in self.done]
            for table in waiting: table.events.put(error)

    def errors(self):
        while part := self.process.stderr.read(4096):
            if len(self.stderr) < 32768:self.stderr.extend(part[:32768-len(self.stderr)])

    def table(self, request, cpu):
        """Start one table on the group's process; its frames reach the returned table's queue."""
        require(cpu is None or (type(cpu) is int and cpu >= 0), 'Invalid teacher table CPU')
        with self.lock:
            require(not self.inputs_closed and not self.closed, 'Teacher group closed')
            index = self.count; self.count += 1
            table = GroupTable(self, index, request, cpu); self.tables[index] = table
        table.requested = time.monotonic()
        self.write(dict(table=index, cpu=cpu, request=request))
        return table

    def finish(self, index):
        with self.lock: self.done.add(index)

    def close(self, *, kill=False):
        """No more tables. A clean group exits once its tables finish; a failed one is killed."""
        if self.closed:return
        self.closed = True
        began = time.monotonic()
        try:
            if not self.inputs_closed:
                self.inputs_closed = True
                try:self.process.stdin.close()
                except OSError:kill = True
            if kill and self.process.poll() is None:self.process.kill()
            try:self.process.wait(timeout=EXIT_GRACE_SECONDS)
            except subprocess.TimeoutExpired:
                self.process.kill();self.process.wait(timeout=EXIT_GRACE_SECONDS)
            require(kill or self.process.returncode == 0,
                    'Teacher group exited with '+str(self.process.returncode)+': '+self.stderr.decode(errors='replace'))
        finally:
            self.exit_seconds = time.monotonic()-began
            self.stop.set()
            self.reader.join(timeout=2);self.err_reader.join(timeout=2)
            self.process.stderr.close()
            if self.process.stdout is not None:self.process.stdout.close()
            if self.spool is not None:self.spool.close()


class NodeGroups:
    """g7765: a collection's grouped tables in one TableGroup per NUMA node, each process confined to its node's CPUs
    before its first table starts.

    In a single group process every table thread started unpinned, and the trainer's reader pinned it only when it
    read the table's `thread` event. A table pinned after its first forwards had already put its ONNX Runtime working
    memory on the node the process happened to run on. At g7763-g7764, 15-16 tables of one socket spent 3.6-4.0 ms per
    forward against 1.85-1.93 ms (tree search per simulation unchanged), and the slowest table set the trainer's
    teacher wait: 9.2 s, against 2.5 s at g7405-g7532. Confined from the start, a node's table threads, their memory,
    its session loader and its prepacked weights stay on that node however late the exact pin comes. Without node
    topology (Windows, unpinned lanes) this is the one unconfined group of before.
    """
    def __init__(self, executable, cancel, cpus):
        from .lab_cpu_runtime import numa_masks
        self.masks = numa_masks(cpus) or {None: (None, None)}
        self.groups = {}
        try:
            for node, mask in sorted(set(self.masks.values()), key=lambda item: (item[0] is None, item[0] or 0)):
                self.groups[node] = TableGroup(executable, cancel, cpus=mask)
        except BaseException:
            self.close(kill=True)
            raise

    def table(self, request, cpu):
        group = self.groups.get(self.masks.get(cpu, (None, None))[0])
        require(group is not None, 'Teacher table CPU outside the node groups')
        return group.table(request, cpu)

    @property
    def count(self):
        return sum(group.count for group in self.groups.values())

    def report(self):
        tables = []
        for group in self.groups.values():
            with group.lock: tables.extend(group.tables.values())
        pins = sorted(t.pinned_seconds for t in tables if t.pinned_seconds is not None)
        return dict(tables=self.count, processes=len(self.groups),
                    nodes={str(node): group.count for node, group in self.groups.items()},
                    pin_seconds=dict(median=pins[len(pins)//2], max=pins[-1]) if pins else None,
                    readers={str(node): group.frames.report() for node, group in self.groups.items()
                             if getattr(group, 'frames', None) is not None},
                    scope='Tables in one worker process per NUMA node (g7765), confined to that node before its first '
                          'table; each process shares one prepacked copy of the network weights. pin_seconds: from a '
                          "table's request to its thread pinned to its own CPU by the trainer. readers (g12457): each "
                          "process's spool reads, the frames cut from them and their bytes")

    def close(self, *, kill=False):
        errors = []
        for group in self.groups.values():
            try:group.close(kill=kill)
            except BaseException as error:errors.append(error)
        if errors:raise errors[0]


class GroupTable(Worker):
    """One table of a TableGroup. Worker.collect reads its frames unchanged."""
    def __init__(self, group, index, request, cpu=None):
        self.group, self.index, self.cpu = group, index, cpu
        self.client, self.cancel = None, group.cancel
        self.job = request.get('job', {})
        self.counted = request.get('inference', {}).get('budget', {}).get('mode') == 'count'
        self.stream_turns = request.get('turn_handoff') == STREAM_TURNS
        require(self.counted and self.stream_turns, 'Teacher groups run streamed CPU count tables only')
        self.spool = None; self.process = group.process
        self.events = queue.Queue(); self.stop = group.stop; self.stderr = group.stderr
        self.reader, self.err_reader = group.reader, group.err_reader
        self.exit_seconds = None
        self.requested = time.monotonic(); self.pinned_seconds = None

    def send(self, value):
        raise ValueError('A grouped teacher table takes no input after its request')

    def close(self):
        self.group.finish(self.index)
        self.exit_seconds = 0.


class TeacherCollector:
    """Explicit frozen-model collector used by the phase collection barrier.

    No legacy allowance/work budget is consulted. Production adoption remains
    gated by B05/B07; this class is also the exact two-table qualification path.
    """
    def __init__(self, executable, core_source, bootstrap, service, calibration, *, lanes=2, cancel=None,
                 model=None, history=(), inference=None, cores=(), core_plan=None, row_workers=0, parity_rows=None,
                 group=False):
        self.executable, self.core_source, self.bootstrap = executable,core_source,bootstrap
        self.service, self.calibration = service, calibration
        require(type(lanes) is int and 1 <= lanes <= 256,'Invalid teacher lanes')
        require(type(row_workers) is int and 0 <= row_workers <= 16,'Invalid teacher row workers')
        self.lanes = lanes;self.cancel = cancel or threading.Event()
        self.model,self.history = model,history
        self.inference,self.cores = inference,tuple(cores)
        self.core_plan = core_plan
        # Helper processes for labelled-row validation and encoding (fixed-count CPU tables only).
        self.row_workers = row_workers
        self.parity_rows = parity_rows  # g3270: model-logit parity on this many rows per table
        self.group = group  # g4288: streamed CPU count tables share one worker process (TableGroup)
        self.verifier = None
        self.failures = []
        self.finalization = {}

    def collect(self, jobs, *, on_result=None):
        if not jobs:return []
        jobs = copy.deepcopy(jobs)
        require(len({j['expected']['job_id'] for j in jobs}) == len(jobs),'Duplicate teacher job')
        producer=source_fingerprint()
        for job in jobs:_validate_job(job,producer)
        require(self.model is not None, 'Frozen independent model required for bounded turn verification')
        from .lab_teacher_finalization import TableLogitBatcher, TurnVerifier
        from .lab_cpu_runtime import count_search_limits
        from brass_ai.recovery.collector_runtime import teacher_job_budget
        row_pool = None
        if self.row_workers and self.inference is not None and self.inference['budget']['mode'] == 'count':
            from .lab_teacher_rows import shared
            row_pool = shared(self.row_workers)
        self.verifier = TurnVerifier(self.model,self.history,jobs,self.cancel,search_limits=count_search_limits(self.inference),
                                     row_pool=row_pool,parity_rows=getattr(self,'parity_rows',None))
        c = self.calibration
        require(c['contract'] == CONTRACT and c['source'] == producer and c['core_source'] == self.core_source
                and c['model_id'] == jobs[0]['expected']['model_id'] and c['export_hash'] == jobs[0]['expected']['export_hash']
                and c['reward_id'] == jobs[0]['expected']['reward_id']
                and c['device'] == ('cpu-ort' if self.inference is not None else str(self.service.device))
                and c['profile'] == digest(jobs[0]['search']) and c['samples'] and c['estimate_ns'] > 0,
                'GPU trajectory calibration identity differs')
        require(all(j['expected']['model_id'] == c['model_id'] and j['expected']['export_hash'] == c['export_hash']
                    and digest(j['search']) == c['profile'] for j in jobs),'Teacher round is not frozen')
        count = min(self.lanes,len(jobs))
        lease = None if self.inference is not None else self.service.channels(count)
        owned = [_CpuLane(self.cores[i] if i < len(self.cores) else None) for i in range(count)] if lease is None else [lease.acquire() for _ in range(count)]
        failure_lock = threading.Lock(); first_failure = []; self.failures = []
        work = iter(enumerate(jobs))
        results = [None] * len(jobs)
        defer_logits = (self.inference is not None and
                        self.inference['budget']['mode'] == 'count' and all(j.get('teacher_revision') for j in jobs))
        batcher = TableLogitBatcher(self.verifier, len(jobs), pending=2*count) if defer_logits else None
        # g4288: streamed CPU count tables share one worker process and one prepacked copy of the weights;
        # g7765: one such process per NUMA node, confined to it before its first table (NodeGroups).
        group = (NodeGroups(self.executable, self.cancel, [getattr(e, 'cpu', None) for e in owned])
                 if defer_logits and getattr(self, 'group', False) else None)
        began = time.monotonic()
        search_ended = 0.
        self.finalization = {}
        calibration_id = digest(c)

        def release_core(endpoint):
            core = getattr(endpoint, 'cpu', None)
            if self.core_plan is not None and core is not None:
                self.core_plan.release(core)

        def failed(job, worker, error):
            # Record the initiating exception before waking sibling work.
            with failure_lock:
                primary = not first_failure
                self.failures.append(dict(job_id=job['expected']['job_id'],split=job['split'],seed=job['seed'],
                    error=str(error),type=type(error).__name__,traceback=traceback.format_exc(),
                    worker=getattr(worker,'failure',None),primary=primary))
                if primary:first_failure.append((error,error.__traceback__))
                self.cancel.set()
            if primary and self.core_plan is not None:self.core_plan.fail(error)

        def complete(job, result):
            require(not self.cancel.is_set(), 'Teacher collection cancelled before publication')
            if on_result is not None:
                result['metrics']['shadow_cache_seconds'] = on_result(result,job)
            return result

        def finalize(job, worker, result, checked):
            try:
                checked.result()
                return complete(job, result)
            except BaseException as error:
                failed(job, worker, error)
                raise
            finally:
                batcher.release()

        def claim():
            with failure_lock:
                return next(work, None)

        def one(job, endpoint, reserved):
            nonlocal search_ended
            worker = None
            # g12457: the table holds its CPU ticket from before its bootstrap until its native search reports
            # `finished`. Its remaining turn checks run in the trainer and the row helpers, so the ticket, and the
            # core when no further table follows on this lane, go back to ordinary collection then (native_end),
            # not after those checks. Before, a lane kept both about 20 s past its search (the g12457 review).
            lease = None; released = []; claimed = []; freed = []
            lane_began = time.monotonic()

            def give_back(at_native_end):
                nonlocal lease
                held, lease = lease, None
                if held is not None:
                    releasing = time.monotonic()
                    held.__exit__(None, None, None)
                    done = time.monotonic()
                    released.append((done, at_native_end, done-releasing))

            def follow():
                # The lane's next table, claimed once; without one, the lane's core is free.
                if not claimed:
                    claimed.append(claim())
                    if claimed[0] is None:
                        releasing = time.monotonic()
                        release_core(endpoint)
                        done = time.monotonic()
                        freed.append((done, done-releasing))
                return claimed[0]

            def native_end():
                give_back(True)
                follow()

            try:
                from brass_ai.recovery.telemetry import Timings
                timings=Timings()
                admission = self.service.cpu.acquire(1,timings)
                admission.__enter__(); lease = admission
                try:
                    require(not self.cancel.is_set(),'Teacher collection cancelled')
                    mono_began = time.monotonic()
                    with Pipe(self.bootstrap,binary=False) as bootstrap:origin = bootstrap.call('init',seed=job['seed'])
                    mono_seconds = time.monotonic()-mono_began
                    request = dict(contract=CONTRACT,op='run',job=job,origin=origin,core_source=self.core_source,
                                   estimate_ns=c['estimate_ns'],calibration_id=calibration_id)
                    if self.inference is not None:
                        budget = self.inference['budget']
                        table_budget = teacher_job_budget(budget, job)
                        request['inference'] = (self.inference if table_budget is budget else
                                                dict(self.inference, budget=table_budget))
                        if table_budget['mode'] == 'count':
                            request['turn_handoff'] = STREAM_TURNS
                    client = Client(endpoint,job['expected'],self.cancel,job.get('search_value'),job.get('seat_values'))
                    if group is not None and request.get('turn_handoff') == STREAM_TURNS:
                        # g4288: the table runs in the collection's shared worker process.
                        worker = group.table(request,getattr(endpoint,'cpu',None))
                    else:
                        worker = Worker(self.executable,request,client,self.cancel,cpu=getattr(endpoint,'cpu',None))
                    result = worker.collect(job['expected'],self.core_source,verifier=self.verifier,on_native_end=native_end,
                                            **({'defer_logits': True} if defer_logits else {}))
                finally:
                    give_back(False)
                ended = time.monotonic()
                with failure_lock:
                    search_ended = max(search_ended, ended)
                following = follow()
                result['metrics']['mono_bootstrap_seconds'] = mono_seconds
                if getattr(worker, 'exit_seconds', None) is not None:
                    result['metrics']['worker_exit_seconds'] = worker.exit_seconds
                result['metrics']['python_gpu_wait_seconds'] = client.wait_seconds
                result['metrics']['cpu_admission'] = timings.report()
                # g12457: trainer-clock times from the collection's start (the native times count from the table's);
                # table_times() below reads them.
                def since(at):
                    return None if at is None else at-began
                result['metrics'].update(
                    lane_began_seconds=lane_began-began,
                    requested_seconds=since(getattr(worker, 'requested', None)),
                    finished_received_seconds=since(getattr(worker, 'finished_received', None)),
                    finished_taken_seconds=since(getattr(worker, 'finished_taken', None)),
                    ticket_released_seconds=released[0][0]-began,
                    ticket_released_at_native_end=released[0][1],
                    ticket_release_spent_seconds=released[0][2],
                    core_released_seconds=freed[0][0]-began if freed else None,
                    core_release_spent_seconds=freed[0][1] if freed else None,
                    lane_end_seconds=ended-began)
                if batcher is None:
                    return complete(job, result), following
                checked = batcher.submit(job['expected']['job_id'])
                pending = finalizers.submit(finalize, job, worker, result, checked)
                reserved = False
                return pending, following
            except BaseException as error:
                failed(job, worker, error)
                raise
            finally:
                if reserved:
                    batcher.release()

        def lane(endpoint):
            item = claim()
            try:
                while item is not None and not self.cancel.is_set():
                    if batcher is not None:
                        batcher.reserve()
                    index, job = item
                    results[index], item = one(job, endpoint, batcher is not None)
            finally:
                release_core(endpoint)

        try:
            try:
                from .lab_families import _failure_scope
                finalization_pool = (ThreadPoolExecutor(max_workers=min(4,count),thread_name_prefix='teacher-publish')
                                     if batcher is not None else nullcontext())
                with batcher or nullcontext(), finalization_pool as finalizers, \
                        ThreadPoolExecutor(max_workers=len(owned),thread_name_prefix='rust-teacher') as pool, \
                        _failure_scope(self.cancel,None):
                    list(pool.map(lane,owned))
                    require(not self.cancel.is_set() and all(r is not None for r in results),
                            'Teacher collection cancelled before publication')
                    if batcher is not None:
                        results = [future.result() for future in results]
            except BaseException as interruption:
                if isinstance(interruption,Exception) and first_failure:
                    error,tb=first_failure[0]
                    raise error.with_traceback(tb)
                raise
            require(not self.cancel.is_set(),'Teacher collection cancelled before publication')
            if batcher is not None:
                self.finalization = dict(batcher.metrics, last_search_seconds=search_ended-began,
                                         tables_published_seconds=time.monotonic()-began)
                releases = sorted(r['metrics']['ticket_released_seconds'] for r in results
                                  if 'ticket_released_seconds' in r.get('metrics', {}))
                if releases:
                    self.finalization['ticket_release'] = dict(
                        median_seconds=releases[len(releases)//2], last_seconds=releases[-1],
                        at_native_end=sum(bool(r['metrics'].get('ticket_released_at_native_end')) for r in results),
                        scope='g12457: when each table gave its CPU ticket back, from the collection start; at_native_end '
                              'counts the tables that did so as their native search reported finished, before their turn '
                              'checks ended (last_search_seconds still marks the last lane end)')
                spans = table_times(results)
                if spans is not None:
                    self.finalization['table_times'] = spans
                if row_pool is not None:
                    self.finalization['row_preparation'] = self.verifier.rows.report()
                if group is not None:
                    self.finalization['table_group'] = group.report()
            return results
        finally:
            close_errors = []
            if group is not None:
                try:group.close(kill=bool(first_failure) or self.cancel.is_set())
                except BaseException as error:close_errors.append(error)
            for e in owned:
                try:e.close()
                except BaseException as error:close_errors.append(error)
            if lease is not None:
                try:self.service.release_channels(lease)
                except BaseException as error:close_errors.append(error)
            if close_errors:
                if first_failure:
                    self.failures[0]['endpoint_cleanup_errors'] = [str(e) for e in close_errors]
                else:raise close_errors[0]


TABLE_TIMES = ('lane_began_seconds', 'requested_seconds', 'finished_received_seconds', 'finished_taken_seconds',
               'ticket_released_seconds', 'lane_end_seconds')


def table_times(results):
    """g12457: where the teacher tables' time went on the trainer's clock, from their recorded times.

    Each table's span from its lane's start to its lane's end, cut at its recorded times: ticket_and_bootstrap (the
    CPU ticket wait and the bootstrap), native_and_reader (the native table, whose own clock gives elapsed_ns, plus
    the reader's delay: reader_lag is the rest), lane_pickup (the received `finished` frame waiting for its lane),
    release (to its ticket given back; release_spent and core_release_spent are the two releases' own times) and
    turn_checks (its remaining turns checked). Median and maximum over the tables, and the whole timeline of the
    table whose lane ended last. None without recorded times.
    """
    spans = collections.defaultdict(list); last = None
    for result in results:
        m = result.get('metrics') or {}
        t = {k: m.get(k) for k in TABLE_TIMES}
        if not all(isinstance(v, float) for v in t.values()):
            continue
        native = m.get('elapsed_ns')
        native = native/1e9 if type(native) is int else None
        row = dict(ticket_and_bootstrap=t['requested_seconds']-t['lane_began_seconds'],
                   native_and_reader=t['finished_received_seconds']-t['requested_seconds'],
                   reader_lag=None if native is None else t['finished_received_seconds']-t['requested_seconds']-native,
                   lane_pickup=t['finished_taken_seconds']-t['finished_received_seconds'],
                   release=t['ticket_released_seconds']-t['finished_taken_seconds'],
                   release_spent=m.get('ticket_release_spent_seconds'),
                   core_release_spent=m.get('core_release_spent_seconds'),
                   turn_checks=t['lane_end_seconds']-t['ticket_released_seconds'])
        for key, value in row.items():
            if isinstance(value, float):
                spans[key].append(value)
        if last is None or t['lane_end_seconds'] > last['lane_end_seconds']:
            last = dict(t, native_seconds=native, job_id=result.get('job_id'),
                        ticket_release_spent_seconds=m.get('ticket_release_spent_seconds'),
                        core_released_seconds=m.get('core_released_seconds'))
    if last is None:
        return None
    summary = {}
    for key, values in spans.items():
        values = sorted(values)
        summary[key] = dict(median=values[len(values)//2], max=values[-1])
    return dict(tables=len(spans['turn_checks']), spans=summary, last_table=last,
                scope='g12457: trainer-clock spans of each teacher table (lab_teacher.table_times), seconds; '
                      'last_table: the times of the table whose lane ended last, from the collection start')


class _CpuLane:
    """A search lane with no GPU reply channel; workers evaluate in process."""
    def __init__(self, cpu):self.cpu = cpu
    def close(self):pass


def count_calibration(core_source, job):
    """Fixed-count searches freeze N from their budget; no time estimate exists."""
    return dict(contract=CONTRACT,source=source_fingerprint(),core_source=core_source,
        model_id=job['expected']['model_id'],export_hash=job['expected']['export_hash'],reward_id=job['expected']['reward_id'],
        device='cpu-ort',profile=digest(job['search']),estimate_ns=1000,samples=['fixed-count'],root_medians_ns=[],
        rule='not-applicable-fixed-count')


def calibrate_cpu(executable, core_source, origins, job, inference, cores):
    """Time trajectories on every lane at once, matching collection load."""
    validate_job(job);cancel = threading.Event();samples = []
    def one(index):
        lane = []
        for root_index, origin in enumerate(origins):
            for repetition in range(4):
                request = dict(contract=CONTRACT,op='calibrate',job=job,origin=origin,core_source=core_source,inference=inference)
                worker = Worker(executable,request,None,cancel,cpu=cores[index] if index < len(cores) else None)
                sample = worker.collect(job['expected'],core_source,calibration=True)
                lane.append(dict(sample,root_index=root_index,warmup=repetition == 0,lane=index))
        return lane
    with ThreadPoolExecutor(max_workers=len(cores) or 1,thread_name_prefix='rust-teacher-calibrate') as pool:
        for lane in pool.map(one,range(len(cores) or 1)):samples.extend(lane)
    import statistics
    medians = [statistics.median((s['elapsed_ns']+7)//8 for s in samples
               if s['root_index'] == i and not s['warmup']) for i in range(len(origins))]
    return dict(contract=CONTRACT,source=source_fingerprint(),core_source=core_source,
        model_id=job['expected']['model_id'],export_hash=job['expected']['export_hash'],reward_id=job['expected']['reward_id'],
        device='cpu-ort',profile=digest(job['search']),estimate_ns=int(max(medians)),samples=samples,root_medians_ns=medians,
        rule='concurrent-all-lanes; exclude-one-warmup-per-root; median; max-root-median')


def calibrate(executable, core_source, origins, job, service):
    validate_job(job);lease = service.channels(1);e = lease.acquire();cancel = threading.Event();samples = []
    try:
        for root_index, origin in enumerate(origins):
            for repetition in range(4):
                request = dict(contract=CONTRACT,op='calibrate',job=job,origin=origin,core_source=core_source)
                client = Client(e,job['expected'],cancel,job.get('search_value'),job.get('seat_values'))
                sample = Worker(executable,request,client,cancel).collect(job['expected'],core_source,calibration=True)
                samples.append(dict(sample, root_index=root_index, warmup=repetition == 0))
    finally:
        e.close();service.release_channels(lease)
    require(samples,'No GPU calibration samples')
    # Per-root warmup is measured but excluded. Freeze the slower root median;
    # a single cold CUDA allocation can no longer halve K for an entire run.
    import statistics
    medians = [statistics.median((s['elapsed_ns']+7)//8 for s in samples
               if s['root_index'] == i and not s['warmup']) for i in range(len(origins))]
    estimate = int(max(medians))
    return dict(contract=CONTRACT,source=source_fingerprint(),core_source=core_source,
        model_id=job['expected']['model_id'],export_hash=job['expected']['export_hash'],reward_id=job['expected']['reward_id'],
        device=str(service.device),profile=digest(job['search']),estimate_ns=estimate,samples=samples,root_medians_ns=medians,
        rule='exclude-one-warmup-per-root; median-of-three-warm; max-root-median')


def collect_barrier(phase, state, model, *, export_hash, epoch, backend, ordinary_jobs=(), ordinary_collect=None):
    """Teacher jobs precede ordinary jobs; labels never reach ordinary callbacks."""
    jobs = phase.begin(state,model,export_hash=export_hash,epoch=epoch,native_source=source_fingerprint())
    results = backend.collect(jobs) if jobs else []
    phase.admit_collection(results,model,verifier=backend.verifier if jobs else None)
    ordinary = ordinary_collect(ordinary_jobs) if ordinary_jobs and ordinary_collect is not None else []
    return ordinary, results


def turn_probes(executable, core_source, origins, job, service, calibration, model, history, *, profile="full"):
    """Two bounded typical/wide 4s/K16 turns; diagnostic rows cannot train."""
    from .lab_teacher_finalization import TurnVerifier
    validate_job(job)
    lease=service.channels(1);endpoint=lease.acquire();cancel=threading.Event();results=[]
    try:
        require(profile in ('full','fast'), 'Unknown probe profile')
        for origin in origins:
            verifier=TurnVerifier(model,history,[job],cancel,diagnostic=True)
            request=dict(contract=CONTRACT,op='turn_probe',job=job,origin=origin,core_source=core_source,probe_profile=profile,
                estimate_ns=calibration['estimate_ns'],calibration_id=digest(calibration))
            client=Client(endpoint,job['expected'],cancel,job.get('search_value'),job.get('seat_values'))
            result=Worker(executable,request,client,cancel).collect(job['expected'],core_source,
                verifier=verifier,turn_probe=True)
            result['verification']=verifier.cache[job['expected']['job_id']]['timings']
            results.append(result)
    finally:
        endpoint.close();service.release_channels(lease)
    return dict(passed=True,diagnostic=True,turns=results,search_seconds=.8 if profile=='fast' else 4.,post_search_seconds=FAST_POST_SECONDS if profile=='fast' else 1.,k=4 if profile=='fast' else 16,
                scope='Fixed-root timing and verification probes; no full games or training labels')
