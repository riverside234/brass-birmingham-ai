"""Teacher label-row preparation in helper processes.

A streamed teacher turn is verified in the trainer process. Its schema
validation and feature encoding are pure functions of the turn's rows and the
frozen job identity, but in the trainer every one of them competes for the same
interpreter lock as the other tables' turns and ordinary collection. With 36
tables the native searches then wait for that lock instead of searching.

Here that work runs in a few spawned processes. Each table always goes to the
same process, so its validation cache stays warm as in a single process. The
trainer keeps its own frozen rows and receives exactly the arrays prepare_rows
computes in process; identity, legality, turn, logit and publication checks
are unchanged and stay in the trainer.

g12457: at g12457 the helpers, not the searches, set the teacher's pace (about
10 turns a second each). Two things held them back. A hash of the job id gave
some helpers far more tables than others, and the busiest set the end; tables
now go to the helpers in turn, by their order in the collection (54 tables:
14/14/13/13). And on Linux each helper's call and result pipes held 64 KB, so
a turn of a few hundred KB took several writes and reads, and between them the
helper waited for the trainer's queue threads to get the interpreter lock;
those pipes are now 1 MB (PIPE_BYTES), room for a whole turn either way.
"""
import atexit
from collections import OrderedDict
from concurrent.futures import ProcessPoolExecutor, TimeoutError as FutureTimeout
from concurrent.futures.process import BrokenProcessPool
import hashlib
import json
import multiprocessing
import sys
import threading
import time
import uuid

from brass_ai.learning.contracts import require

WORKERS = 4
SESSIONS = 8
# g12457: a helper's call and result pipe size on Linux (64 KB by default). 1 MB is the most an unprivileged process
# may set by default (/proc/sys/fs/pipe-max-size); a refused size leaves the pipe as it was.
PIPE_BYTES = 1 << 20

_encoder = None
_sessions = OrderedDict()


def _initialize():
    import signal
    # The trainer owns shutdown; an interrupt reaches it and retires the pool.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    try:
        import torch
        torch.set_num_threads(1)
    except ImportError:
        pass


def _instance():
    global _encoder
    if _encoder is None:
        from brass_ai.recovery.encoding import PreparedEncoder
        _encoder = PreparedEncoder()
    return _encoder


def _warm():
    import os
    from brass_ai.recovery.inputs import split_validators
    from brass_ai.recovery import teacher_labels  # noqa: F401
    split_validators()
    _instance()
    return os.getpid()


def _configure(key, history, sources):
    _sessions[key] = (history, frozenset(sources))
    _sessions.move_to_end(key)
    while len(_sessions) > SESSIONS:
        _sessions.popitem(last=False)
    return key


def _line(row):
    """The label shard's encoding of one row (teacher_buffer.publish); None leaves it to the trainer (and its error)."""
    try:
        return json.dumps(row, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    except ValueError:
        return None


def _prepare(key, expected, rows, raw=False):
    """``raw``: ``rows`` is the turn's whole metadata frame, the bytes the trainer itself parsed (g7258)."""
    from brass_ai.recovery.teacher_labels import prepare_indexed
    require(key in _sessions, 'Teacher row session is not configured')
    history, sources = _sessions[key]
    began = time.perf_counter()
    parsed = json.loads(rows)['rows'] if raw else json.loads(rows)
    # g7258: encoded before validation can touch the private rows; only accepted rows' lines go back.
    lines = [_line(row) for row in parsed]
    accepted, rejected = prepare_indexed(parsed, expected=expected, history=history,
                                         admitted_sources=sources, encoder=_instance(), private=True)
    arrays = [(index, row.encoded.state, row.encoded.actions, row.encoded.stable_to_relative,
               row.encoded.choice_ids, row.encoded.feature_version, lines[index]) for index, row in accepted]
    return arrays, rejected, time.perf_counter() - began


def _widen(executor):
    """g12457: the executor's call and result pipes at PIPE_BYTES; their sizes after, or None off Linux.

    A pipe's size belongs to the pipe, so setting it on the trainer's end also covers the helper's end.
    """
    if not sys.platform.startswith('linux'):
        return None
    import fcntl
    grow, size = getattr(fcntl, 'F_SETPIPE_SZ', 1031), getattr(fcntl, 'F_GETPIPE_SZ', 1032)
    sizes = {}
    for name in ('call', 'result'):
        try:
            fd = getattr(executor, '_' + name + '_queue')._writer.fileno()
            try:
                fcntl.fcntl(fd, grow, PIPE_BYTES)
            except OSError:
                pass  # Refused (pipe-max-size, or the user's pipe budget): the pipe keeps its size.
            sizes[name] = fcntl.fcntl(fd, size)
        except (AttributeError, OSError, ValueError):
            sizes[name] = None
    return sizes


class RowPool:
    """Persistent single-process executors; a table is always prepared by the same one."""
    def __init__(self, workers):
        require(type(workers) is int and 1 <= workers <= 16, 'Invalid teacher row worker count')
        context = multiprocessing.get_context('spawn')
        self.executors = [ProcessPoolExecutor(max_workers=1, mp_context=context, initializer=_initialize)
                          for _ in range(workers)]
        self.pipe_bytes = [_widen(executor) for executor in self.executors]
        self.ready = [executor.submit(_warm) for executor in self.executors]
        self.broken = False

    def shutdown(self):
        for executor in self.executors:
            executor.shutdown(wait=False, cancel_futures=True)


_pool = None
_lock = threading.Lock()
_registered = False


def shared(workers=WORKERS):
    """The process-wide pool, created and warmed on first use; None if helpers cannot start."""
    global _pool, _registered
    with _lock:
        if _pool is not None and (_pool.broken or len(_pool.executors) != workers):
            _pool.shutdown()
            _pool = None
        if _pool is None:
            try:
                _pool = RowPool(workers)
            except (OSError, RuntimeError, BrokenProcessPool) as error:
                # Rows are then prepared in the trainer, exactly as before.
                print(f'Teacher row helpers unavailable; preparing rows in process: {error}', flush=True)
                return None
            if not _registered:
                atexit.register(close)
                _registered = True
        return _pool


def close():
    global _pool
    with _lock:
        if _pool is not None:
            _pool.shutdown()
            _pool = None


def route(identity, count):
    """A table outside the session's order (none in a collection): its helper by a hash of its job id."""
    return int(hashlib.sha256(identity.encode()).hexdigest()[:8], 16) % count


class RowSession:
    """One frozen collection's history and admitted sources in every helper process.

    If a helper dies, ``unavailable`` is set and the caller prepares the rest of
    the collection in process (identical results); the next collection starts
    a new pool.

    ``order`` (g12457): the collection's job ids in order; table i always goes to helper i % helpers.
    """
    def __init__(self, pool, history, sources, cancel, order=()):
        self.pool, self.cancel = pool, cancel
        self.key = uuid.uuid4().hex
        self.unavailable = False
        self.lock = threading.Lock()
        count = len(pool.executors)
        self.assigned = {identity: position % count for position, identity in enumerate(order)}
        self.metrics = dict(turns=0, rows=0, worker_seconds=0., wait_seconds=0., turn_seconds=0., fallback=False,
                            helper_turns=[0]*count, helper_seconds=[0.]*count)
        lineage = [dict(generation=e['generation'], model_id=e['model_id']) for e in history]
        try:
            self.configured = [executor.submit(_configure, self.key, lineage, sorted(sources))
                               for executor in pool.executors]
        except (BrokenProcessPool, RuntimeError):
            self._broken()

    def _broken(self):
        self.pool.broken = True
        self.unavailable = True
        with self.lock:
            self.metrics['fallback'] = True

    def _wait(self, future):
        while True:
            require(not self.cancel.is_set(), 'Turn verification cancelled')
            try:
                return future.result(timeout=.05)
            except FutureTimeout:
                continue

    def _unusable(self, error):
        """A dead or shut-down pool sends the caller to in-process preparation; any other error is the turn's own."""
        if isinstance(error, RuntimeError) and not isinstance(error, BrokenProcessPool) and \
                'after shutdown' not in str(error):
            raise error
        self._broken()

    def submit(self, identity, expected, rows, *, raw=None):
        """g12002: hand a turn to its table's helper and return at once; collect() takes its rows back.

        A lane submits each streamed turn as it arrives and keeps reading, so a table's turns are prepared while it
        searches instead of one after another behind it. Each helper is one process and takes its turns in order.
        None if the helpers are gone: the caller then prepares the turn in process (identical rows).
        """
        if self.unavailable:
            return None
        index = self.assigned.get(identity)
        if index is None:
            index = route(identity, len(self.pool.executors))
        began = time.perf_counter()
        try:
            self._wait(self.configured[index])
            if raw is not None:
                future = self.pool.executors[index].submit(_prepare, self.key, dict(expected), bytes(raw), True)
            else:
                payload = json.dumps(list(rows), separators=(',', ':'))
                future = self.pool.executors[index].submit(_prepare, self.key, dict(expected), payload)
        except (BrokenProcessPool, RuntimeError) as error:
            self._unusable(error)
            return None
        return dict(future=future, rows=rows, began=began, blocked=time.perf_counter() - began, helper=index)

    @staticmethod
    def ready(ticket):
        return ticket is None or ticket['future'].done()

    @staticmethod
    def discard(ticket):
        """A failed or cancelled table's turns that no helper has started yet are dropped."""
        if ticket is not None:
            ticket['future'].cancel()

    def collect(self, ticket):
        """Accepted LabelRows over the caller's own frozen rows and rejection counts; None if helpers died.

        g7258: each accepted row comes back with its label-shard line (canonical_inputs.attach_row), so publication
        does not encode it on the trainer.
        """
        from brass_ai.learning.features import Encoded
        from brass_ai.recovery.canonical_inputs import attach_row
        from brass_ai.recovery.teacher_labels import LabelRow
        if ticket is None:
            return None
        began = time.perf_counter()
        try:
            arrays, rejected, spent = self._wait(ticket['future'])
        except (BrokenProcessPool, RuntimeError) as error:
            self._unusable(error)
            return None
        rows = ticket['rows']
        accepted = []
        for position, state, actions, mapping, ids, version, line in arrays:
            for array in (state, actions, mapping):
                array.setflags(write=False)
            if line is not None:
                attach_row(rows[position], line)
            accepted.append(LabelRow(rows[position], Encoded(state, actions, mapping, tuple(ids), version)))
        ended = time.perf_counter()
        with self.lock:
            self.metrics['turns'] += 1
            self.metrics['rows'] += len(rows)
            self.metrics['worker_seconds'] += spent
            self.metrics['wait_seconds'] += ticket['blocked'] + ended - began
            self.metrics['turn_seconds'] += ended - ticket['began']
            helper = ticket.get('helper')
            if helper is not None:
                self.metrics['helper_turns'][helper] += 1
                self.metrics['helper_seconds'][helper] += spent
        return accepted, rejected

    def prepare(self, identity, expected, rows, *, raw=None):
        """One turn submitted and collected at once (acknowledged turns, and callers without a lane).

        g7258 ``raw``: the turn's metadata frame exactly as the caller parsed it into ``rows``; the helper parses
        those bytes itself instead of the trainer encoding the rows again.
        """
        return self.collect(self.submit(identity, expected, rows, raw=raw))

    def report(self):
        count = len(self.pool.executors)
        tables = [0]*count
        for index in self.assigned.values():
            tables[index] += 1
        with self.lock:
            return dict(self.metrics, workers=count,
                        helper_turns=list(self.metrics['helper_turns']),
                        helper_seconds=list(self.metrics['helper_seconds']),
                        helper_tables=tables, pipe_bytes=getattr(self.pool, 'pipe_bytes', None),
                        scope='Schema validation and feature encoding of labelled teacher turns in helper processes; '
                              'wait_seconds is the time a lane was blocked on them (g12002: streamed turns are '
                              'submitted on arrival and collected later); turn_seconds runs from each submission to '
                              'its rows back (the former wait_seconds). g12457: helper_tables, the tables given to '
                              'each helper in turn by collection order; helper_turns and helper_seconds, the turns '
                              'each prepared and its own time on them; pipe_bytes, each helper\'s call and result '
                              'pipe sizes (null off Linux)')
