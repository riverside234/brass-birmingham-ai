"""g12457: the teacher's reader takes every arrived frame in one read; row helpers get tables in turn, with 1 MB pipes."""
from concurrent.futures import Future, ProcessPoolExecutor
import multiprocessing
import os
import struct
import subprocess
import sys
import tempfile
import textwrap
import threading
import time
import unittest
from types import SimpleNamespace
from unittest import mock

from brass_ai.rust_backend import lab_teacher as T
from brass_ai.rust_backend import lab_teacher_rows as W


def frame(body):
    return struct.pack('<I', len(body)) + body


class Running:
    def __init__(self):
        self.code = None

    def poll(self):
        return self.code


class Frames(unittest.TestCase):
    def spool(self, spooled=True):
        directory = tempfile.mkdtemp(); self.addCleanup(lambda: os.rmdir(directory))
        path = os.path.join(directory, 'spool'); self.addCleanup(lambda: os.path.exists(path) and os.unlink(path))
        writer = open(path, 'wb', buffering=0); self.addCleanup(writer.close)
        reader = open(path, 'rb', buffering=0); self.addCleanup(reader.close)
        self.process, self.stop = Running(), threading.Event()
        return writer, T.Frames(reader, spooled, self.process, self.stop)

    def test_one_read_takes_every_frame_that_has_arrived(self):
        writer, frames = self.spool()
        bodies = [bytes([i])*(100+i) for i in range(5)]
        writer.write(b''.join(frame(b) for b in bodies))
        self.assertEqual([bytes(frames.frame(4, 1000, 'bound')) for _ in bodies], bodies)
        self.assertEqual(frames.report(), dict(reads=1, frames=5, bytes=sum(4+len(b) for b in bodies)))

    def test_a_frame_cut_by_the_writer_waits_for_its_rest(self):
        writer, frames = self.spool()
        whole = frame(b'x'*5000) + frame(b'y'*10)
        writer.write(whole[:3000])
        got = []
        reader = threading.Thread(target=lambda: got.extend(bytes(frames.frame(4, 10**6, 'bound')) for _ in range(2)))
        reader.start(); time.sleep(.1)
        self.assertEqual(got, [])
        writer.write(whole[3000:]); reader.join(10)
        self.assertEqual(got, [b'x'*5000, b'y'*10])
        self.assertEqual(frames.report()['reads'], 2)

    def test_a_frame_larger_than_the_buffer_grows_it(self):
        with mock.patch.object(T.Frames, 'CHUNK', 64):
            writer, frames = self.spool()
            writer.write(frame(b'z'*1000) + frame(b'w'*3))
            self.assertEqual(bytes(frames.frame(1, 10**6, 'bound')), b'z'*1000)
            self.assertEqual(bytes(frames.frame(1, 10**6, 'bound')), b'w'*3)

    def test_bounds_an_exited_writer_a_stop_and_a_closed_pipe(self):
        writer, frames = self.spool()
        writer.write(struct.pack('<I', 4))
        with self.assertRaisesRegex(ValueError, 'frame bound'):frames.frame(4, 100, 'Teacher frame bound')
        writer, frames = self.spool()
        writer.write(frame(b'ab')[:4])
        self.process.code = 0
        with self.assertRaisesRegex(ValueError, 'closed output'):frames.frame(1, 100, 'bound')
        writer, frames = self.spool()
        self.stop.set()
        with self.assertRaisesRegex(ValueError, 'reader stopped'):frames.frame(1, 100, 'bound')
        writer, frames = self.spool(spooled=False)
        with self.assertRaisesRegex(ValueError, 'closed output'):frames.frame(1, 100, 'bound')


GROUP_CHILD = textwrap.dedent('''
    import json, struct, sys
    inp, out = sys.stdin.buffer, sys.stdout.buffer
    def read():
        n = struct.unpack('<I', inp.read(4))[0]; return json.loads(inp.read(n))
    read()  # the group contract
    tables = [read()['table'] for _ in range(2)]
    def frame(index, meta, payload=b''):
        m = json.dumps(meta).encode(); body = struct.pack('<I', len(m)) + m + payload
        tagged = struct.pack('<I', index) + struct.pack('<I', len(body)) + body
        return struct.pack('<I', len(tagged)) + tagged
    frames = [frame(t, dict(event='turn', index=i), b'p' * (i * 1000)) for i in range(1, 4) for t in tables]
    out.write(b''.join(frames) + b''.join(frame(t, dict(event='finished')) for t in tables)); out.flush()
    inp.read()  # until the trainer closes the group
''')


class Group(unittest.TestCase):
    """A real TableGroup reads a scripted group process's tagged frames and routes them to their tables."""
    def run_group(self):
        real = subprocess.Popen
        def popen(args, **kwargs): return real([sys.executable, '-c', GROUP_CHILD], **kwargs)
        request = dict(job={}, inference=dict(budget=dict(mode='count')), turn_handoff=T.STREAM_TURNS)
        with mock.patch.object(T.subprocess, 'Popen', popen):
            group = T.TableGroup('teacher', threading.Event())
        try:
            tables = [group.table(request, None) for _ in range(2)]
            for table in tables:
                events = [table.events.get(timeout=30) for _ in range(4)]
                for event in events:
                    if isinstance(event, BaseException):raise event
                self.assertEqual([e[0]['event'] for e in events], ['turn']*3 + ['finished'])
                self.assertEqual([len(e[1]) for e in events], [1000, 2000, 3000, 0])
                self.assertIsNotNone(events[0][3]); self.assertIsNone(events[3][3])  # a turn's raw metadata travels
            report = group.frames.report()
            self.assertEqual(report['frames'], 8)
            self.assertLessEqual(report['reads'], 8)
        finally:
            group.close()
        return group

    def test_frames_reach_their_tables_through_the_spool(self):
        self.assertIsNotNone(self.run_group().spool)

    def test_and_through_a_pipe(self):
        with mock.patch.dict(os.environ, {'BRASS_TEACHER_SPOOL': '0'}):
            self.assertIsNone(self.run_group().spool)


class Executor:
    def __init__(self):
        self.calls = []

    def submit(self, fn, *args):
        self.calls.append(fn.__name__)
        future = Future(); future.set_result(None)
        return future


class HelperOrder(unittest.TestCase):
    def session(self, order):
        pool = SimpleNamespace(executors=[Executor() for _ in range(4)], broken=False, pipe_bytes=[None]*4)
        return pool, W.RowSession(pool, [], [], threading.Event(), order=order)

    def test_tables_go_to_the_helpers_in_turn_by_collection_order(self):
        order = ['job-%d' % i for i in range(54)]
        pool, session = self.session(order)
        for _ in range(2):
            for identity in order:
                ticket = session.submit(identity, dict(job=identity), [], raw=b'{"rows":[]}')
                self.assertEqual(ticket['helper'], order.index(identity) % 4)
        self.assertEqual([e.calls.count('_prepare') for e in pool.executors], [28, 28, 26, 26])
        report = session.report()
        self.assertEqual(report['helper_tables'], [14, 14, 13, 13])
        self.assertEqual(report['pipe_bytes'], [None]*4)

    def test_a_table_outside_the_order_goes_by_its_hash(self):
        _, session = self.session(['a', 'b'])
        self.assertEqual(session.submit('other', {}, [], raw=b'{}')['helper'], W.route('other', 4))

    def test_collected_turns_count_toward_their_helper(self):
        _, session = self.session(['a', 'b'])
        future = Future(); future.set_result(([], {}, .5))
        self.assertEqual(session.collect(dict(future=future, rows=[], began=time.perf_counter(), blocked=0., helper=1)),
                         ([], {}))
        report = session.report()
        self.assertEqual((report['helper_turns'], report['helper_seconds']), ([0, 1, 0, 0], [0., .5, 0., 0.]))


class Pipes(unittest.TestCase):
    def executor(self):
        executor = ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context('spawn'))
        self.addCleanup(executor.shutdown)
        return executor

    @unittest.skipUnless(sys.platform.startswith('linux'), 'Linux pipes')
    def test_call_and_result_pipes_hold_a_megabyte_on_linux(self):
        executor = self.executor()
        self.assertEqual(W._widen(executor), dict(call=W.PIPE_BYTES, result=W.PIPE_BYTES))
        payload = os.urandom(3*W.PIPE_BYTES//4)
        self.assertEqual(executor.submit(bytes, payload).result(timeout=60), payload)

    @unittest.skipIf(sys.platform.startswith('linux'), 'off Linux only')
    def test_other_platforms_keep_their_pipes(self):
        self.assertIsNone(W._widen(self.executor()))


if __name__ == '__main__':
    unittest.main()
