"""g7258: sealed games without reference cycles, a full GC pass that knows when it did not run, and teacher label
shards built from lines the row helpers encode.

- A dropped sealed (owned) game is freed by reference counting: none of its owned containers wait for the full pass
  (before: one cycle per game, about 900 objects per read row on this fixture; 3.7M cyclic objects per lab iteration).
- Owned containers return the same frozen child on every access and stay immutable.
- While another thread is inside a collection, gc.collect() returns 0 without a pass; the full pass retries, and if
  it still cannot run it reports so and stays due, instead of reading "no garbage" (g7254).
- The helper's line for a row is the trainer's own canonical encoding; a shard joins those lines and encodes the
  rest, byte for byte the old formula; a raw frame handed to a real helper comes back as such lines.
"""
import copy
import gc
import gzip
import json
import os
import pickle
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

from brass_ai.learning.contracts import SOURCE_ROOT
from brass_ai.recovery import canonical_inputs as C
from brass_ai.recovery import collection_gc
from brass_ai.recovery.admitted_inputs import FrozenDict, OwnedDict, OwnedList, OwnedTree, _freeze
from brass_ai.recovery.teacher_buffer import shard_content
from brass_ai.recovery.teacher_labels import LabelRow
from brass_ai.rust_backend import lab_teacher_rows as W


def plain_content(rows):
    """teacher_buffer.publish's shard text before g7258."""
    return ''.join(json.dumps(r.row, sort_keys=True, separators=(',', ':'), allow_nan=False) + '\n'
                   for r in rows).encode('utf-8')


class OwnedGames(unittest.TestCase):
    @classmethod
    def setUpClass(cls): torch.set_num_threads(1)

    def test_a_dropped_sealed_game_waits_for_no_full_pass(self):
        from brass_ai.rust_backend import lab_admission as A
        from test_b03 import family_fixture
        family, admission, _ = family_fixture(decisions=8)
        with tempfile.TemporaryDirectory(dir=SOURCE_ROOT / 'artifacts') as temp:
            path = Path(temp) / 'replay.gz'; record = A.publish(path, family, admission)
            gc.collect(); gc.collect(); gc.set_debug(gc.DEBUG_SAVEALL)
            def read_and_drop():
                game = A.read(path, record['native_admission'])
                self.assertIsInstance(game['records'][0], OwnedDict)
                for row in game['records']:
                    for key in row: row[key]
                    for choice in row['choices']: dict(choice)
                    for value in row['view'].values():
                        if isinstance(value, list): list(value)
            try:
                read_and_drop()
                gc.collect()
                owned = [o for o in gc.garbage if type(o) in (OwnedDict, OwnedList, OwnedTree)]
            finally:
                gc.set_debug(0); gc.garbage.clear(); gc.collect()
        self.assertEqual(owned, [])

    def test_owned_children_are_stable_immutable_and_plain_when_copied(self):
        source = {'rows': [{'items': [1, 2]}, {'items': [3]}], 'meta': {'a': [1.5, None]}}
        value = OwnedTree().freeze(json.loads(json.dumps(source)))
        rows = value['rows']
        self.assertIs(value['rows'], rows); self.assertIs(value.get('rows'), rows)
        self.assertIs(rows[0], rows[0]); self.assertIs(rows[-1], rows[1]); self.assertIs(rows[True], rows[1])
        self.assertEqual([id(x) for x in rows], [id(rows[0]), id(rows[1])])
        self.assertIs(next(reversed(rows)), rows[1]); self.assertIs(dict(value.items())['meta'], value['meta'])
        for container in (value, rows, rows[0], rows[0]['items'], value['meta']):
            with self.assertRaises(TypeError):
                if isinstance(container, dict): container['x'] = 1
                else: container.append(1)
        self.assertEqual(json.dumps(value, sort_keys=True), json.dumps(source, sort_keys=True))
        restored = pickle.loads(pickle.dumps(value)); restored['rows'][0]['items'].append(9)
        self.assertEqual(value['rows'][0]['items'], [1, 2]); self.assertIs(type(restored), dict)
        with self.assertRaises(IndexError): rows[2]


class _Blocking:
    """Cyclic garbage whose finalizer holds a collection open (releasing the GIL) until `release` is set."""
    def __init__(self, started, release):
        self.started, self.release, self.me = started, release, self

    def __del__(self):
        self.started.set(); self.release.wait(10)


class FullPass(unittest.TestCase):
    def setUp(self):
        self.thresholds = gc.get_threshold(); gc.unfreeze(); gc.collect()

    def tearDown(self):
        collection_gc.settle(); gc.unfreeze(); gc.enable(); gc.set_threshold(*self.thresholds)

    def busy(self):
        """A collection running on another thread, held open until the returned event is set."""
        started, release = threading.Event(), threading.Event()
        def collect():
            _Blocking(started, release); gc.collect()
        thread = threading.Thread(target=collect, daemon=True); thread.start()
        self.assertTrue(started.wait(10)); self.addCleanup(thread.join, 10); self.addCleanup(release.set)
        ended = []
        def callback(phase, info):
            if phase == 'stop' and threading.get_ident() == threading.main_thread().ident: ended.append(1)
        gc.callbacks.append(callback)
        try: gc.collect()
        finally: gc.callbacks.remove(callback)
        if ended:
            release.set(); self.skipTest('This interpreter runs a second collection beside a running one')
        return release

    def test_a_full_pass_waits_for_another_threads_collection(self):
        release = self.busy()
        threading.Timer(.15, release.set).start()
        unreachable, attempts = collection_gc._full_pass()
        self.assertIsNotNone(unreachable); self.assertGreater(attempts, 1)

    @mock.patch.dict(os.environ, {'BRASS_GC_FULL_EVERY': '1'})
    def test_a_pass_that_cannot_run_stays_due(self):
        window = collection_gc.Window()
        window.start(); window.stop()
        release = self.busy()
        with mock.patch.object(collection_gc, 'BUSY_RETRIES', 2):
            full = window.finish()['full_collection']
        self.assertEqual((full['ran'], full['reason'], full['next_full_in'], full['unreachable']),
                         (False, 'collector_busy', 1, None))
        release.set(); time.sleep(.05)
        window.start(); window.stop()
        again = window.finish()['full_collection']
        self.assertTrue(again['ran']); self.assertEqual(again['iterations'], 2); self.assertEqual(again['attempts'], 1)


TRICKY = dict(teacher=dict(target=[0.1, 1 / 3, 1e-300, -0.0, 5e-324], legal_ids=[2 ** 60, -7], tag='é "\\'),
              view=dict(history=[dict(kind='build', at=[1, 2]), dict()], board=[[], {}], flag=True, none=None),
              choices=[dict(id='a', b=[0.5]), dict(id='c')], seat=3)


class TeacherSeal(unittest.TestCase):
    def test_a_helper_line_is_the_trainer_encoding_of_the_parsed_frame(self):
        rows = [TRICKY, dict(TRICKY, seat=1, extra={'z': 1, 'a': [1.0e16, 123456789.123456789]})]
        raw = json.dumps(dict(event='turn', index=1, rows=rows), separators=(',', ':')).encode()
        trainer = [_freeze(row) for row in json.loads(raw)['rows']]  # what TurnVerifier.verify keeps
        helper = [W._line(row) for row in json.loads(raw)['rows']]  # what _prepare returns
        self.assertEqual(helper, [C.dumps(row) for row in trainer])
        self.assertIsNone(W._line(dict(x=float('nan'))))  # left to the trainer, which raises as before

    def test_a_shard_joins_carried_lines_and_encodes_the_rest(self):
        rows = [LabelRow(_freeze(dict(TRICKY, seat=s)), None) for s in range(4)]
        for r in rows[1:3]: self.assertTrue(C.attach_row(r.row, W._line(json.loads(json.dumps(r.row)))))
        self.assertFalse(C.attach_row(rows[1].row, b'{}'))  # a row's line is set once
        self.assertFalse(C.attach_row(dict(TRICKY), b'{}'))  # only frozen rows hold one
        self.assertEqual(C.row_line(rows[0].row), None); self.assertIsNotNone(C.row_line(rows[1].row))
        self.assertEqual(shard_content(rows), plain_content(rows))
        self.assertEqual(gzip.decompress(gzip.compress(shard_content(rows), mtime=0, compresslevel=1)), plain_content(rows))
        wrong = LabelRow(_freeze(dict(TRICKY, seat=9)), None); C.attach_row(wrong.row, C.dumps(rows[0].row))
        with self.assertRaisesRegex(ValueError, 'differs from its helper line'): shard_content([wrong] + rows)
        self.assertEqual(C.row_line(dict(TRICKY)), None)


class HelperFrames(unittest.TestCase):
    """A real helper process: the raw frame in, the arrays and each accepted row's line back."""
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2); cls.pool = W.RowPool(1)

    @classmethod
    def tearDownClass(cls):
        cls.pool.shutdown()

    def test_raw_frames_reach_the_helper_and_lines_come_back(self):
        from test_teacher_rows import RowPreparation
        _, job, inline, meta = RowPreparation.fixture(self)
        _, _, pooled, _ = RowPreparation.fixture(self, self.pool)
        raw = json.dumps(meta, separators=(',', ':')).encode()
        parsed = json.loads(raw)
        self.assertEqual(inline.verify(copy.deepcopy(meta), time.monotonic())['status'], 'ok')
        self.assertEqual(pooled.verify(parsed, time.monotonic(), raw=raw)['status'], 'ok')
        key = job['expected']['job_id']
        want, got = inline.cache[key]['accepted'], pooled.cache[key]['accepted']
        self.assertEqual(len(want), len(got)); self.assertTrue(got)
        for a, b in zip(want, got, strict=True):
            self.assertEqual(a.identity, b.identity)
            np.testing.assert_array_equal(a.encoded.actions, b.encoded.actions)
            self.assertIsNone(C.row_line(a.row))  # in-process rows carry no line
            self.assertEqual(C.row_line(b.row), C.dumps(b.row))
        self.assertIs(got[0].row, parsed['rows'][0])  # verify() keeps its own frozen rows in the frame
        self.assertIsInstance(got[0].row, FrozenDict)
        self.assertEqual(shard_content(got), plain_content(got))


if __name__ == '__main__':
    unittest.main()
