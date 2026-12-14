"""g12002: a streamed table hands each turn to the row helpers on arrival and finishes its turns in order."""
import copy
import queue
import threading
import time
import unittest
from unittest import mock

from brass_ai.rust_backend import lab_teacher as T
from brass_ai.rust_backend.lab_teacher_overlay import CONTRACT


EXPECTED = {'job_id': 'frozen', 'model_id': 'm'}
CORE = 'c'*64
TURNS = 16


def worker(events):
    w = T.Worker.__new__(T.Worker)
    w.client, w.cancel, w.job, w.counted, w.stream_turns = None, threading.Event(), {}, True, True
    w.events, w.stop, w.stderr = queue.Queue(), threading.Event(), bytearray()
    w.process = mock.Mock(**{'poll.return_value': 0})
    w.reader, w.err_reader = mock.Mock(), mock.Mock()
    w.send = lambda value: (_ for _ in ()).throw(AssertionError('a streamed turn is never acknowledged'))
    for meta in events:
        w.events.put((meta, b'', 0., b'frame'))
    return w


def table():
    events = [dict(event='hello', contract=CONTRACT, job=EXPECTED, core=dict(source_sha256=CORE),
                   method='search_v1', v205_enabled=False, turn_handoff=T.STREAM_TURNS)]
    events += [dict(event='turn', job=EXPECTED, index=i, rows=[dict(turn=i)], value_row=None) for i in range(1, TURNS+1)]
    events.append(dict(event='finished', job=EXPECTED, ordinary_training=False, result={}, value_rows=[], value_count=0,
                       metrics=dict(labels=TURNS, reserved_turns=16, searched_turns=TURNS)))
    return events


class Verifier:
    """Rows come back from the helpers when `released` allows; finish() publishes, as TurnVerifier's does."""
    def __init__(self, released=0, fail_at=None):
        self.log, self.released, self.fail_at, self.discarded = [], released, fail_at, []

    def submit(self, meta, received, *, raw=None):
        self.log.append(('submit', meta['index']))
        return dict(index=meta['index'], meta=meta, raw=raw)

    def ready(self, ticket):
        return ticket['index'] <= self.released

    def finish(self, ticket):
        self.log.append(('finish', ticket['index']))
        if ticket['index'] == self.fail_at:
            raise ValueError('Teacher target differs')
        ticket['meta']['rows'] = [dict(row, frozen=True) for row in ticket['meta']['rows']]

    def discard(self, ticket):
        self.discarded.append(ticket['index'])

    def verify(self, meta, received, *, raw=None):
        raise AssertionError('a streamed turn is submitted, not verified at once')


class Overlap(unittest.TestCase):
    def test_turns_are_submitted_on_arrival_and_published_in_order_before_the_result(self):
        w = worker(table())
        check = Verifier()
        result = w.collect(EXPECTED, CORE, verifier=check)
        # Nothing was ready while the turns arrived, so every turn reached the helpers before the first finished.
        self.assertEqual(check.log, [('submit', i) for i in range(1, TURNS+1)] + [('finish', i) for i in range(1, TURNS+1)])
        self.assertEqual(result['rows'], [dict(turn=i, frozen=True) for i in range(1, TURNS+1)])
        self.assertEqual(check.log.count(('finish', 1)), 1)

    def test_a_turn_whose_rows_are_back_finishes_while_the_table_still_searches(self):
        events = table()
        w = worker(events[:4])  # hello and three turns; the rest arrive later
        check = Verifier(released=2)
        done = {}
        thread = threading.Thread(target=lambda: done.setdefault('result', w.collect(EXPECTED, CORE, verifier=check)))
        thread.start()
        deadline = time.monotonic() + 10
        while ('finish', 2) not in check.log and time.monotonic() < deadline:
            time.sleep(.01)
        time.sleep(.2)  # the lane keeps polling; turn 3 must still wait
        self.assertEqual(sorted(check.log), [('finish', 1), ('finish', 2), ('submit', 1), ('submit', 2), ('submit', 3)])
        self.assertLess(check.log.index(('finish', 1)), check.log.index(('finish', 2)))
        self.assertTrue(thread.is_alive())  # the table has not ended, yet turns 1 and 2 are published
        for meta in events[4:]:
            w.events.put((meta, b'', 0., b'frame'))
        thread.join(timeout=30)
        self.assertEqual([i for kind, i in check.log if kind == 'finish'], list(range(1, TURNS+1)))
        self.assertEqual(len(done['result']['rows']), TURNS)

    def test_a_refused_turn_stops_the_table_and_drops_the_turns_behind_it(self):
        w = worker(table())
        check = Verifier(fail_at=3)
        with self.assertRaisesRegex(ValueError, 'Teacher target'):
            w.collect(EXPECTED, CORE, verifier=check)
        self.assertEqual([i for kind, i in check.log if kind == 'finish'], [1, 2, 3])
        self.assertEqual(check.discarded, list(range(3, TURNS+1)))  # the refused one and every later turn
        self.assertEqual(w.failure['verified_turns'], 2)

    def test_an_excess_turn_is_refused_on_arrival_counting_the_unfinished_ones(self):
        events = table()
        events.insert(-1, dict(event='turn', job=EXPECTED, index=TURNS+1, rows=[dict(turn=0)] * 17, value_row=None))
        with self.assertRaisesRegex(ValueError, 'excess teacher turn'):
            worker(events).collect(EXPECTED, CORE, verifier=Verifier())


class RowHelpers(unittest.TestCase):
    """The real TurnVerifier and helper pool: submit() then finish() admits exactly what verify() admits."""
    @classmethod
    def setUpClass(cls):
        import torch
        from brass_ai.rust_backend import lab_teacher_rows as W
        torch.set_num_threads(2)
        cls.pool = W.RowPool(2)

    @classmethod
    def tearDownClass(cls):
        cls.pool.shutdown()

    def fixture(self, row_pool=None):
        from test_teacher_rows import RowPreparation
        return RowPreparation.fixture(self, row_pool)

    def test_submit_then_finish_equals_verify(self):
        import numpy as np
        _, job, once, meta = self.fixture(self.pool)
        _, _, split, again = self.fixture(self.pool)
        self.assertEqual(once.verify(meta, time.monotonic())['status'], 'ok')
        ticket = split.submit(again, time.monotonic())
        self.assertNotIn(job['expected']['job_id'], split.cache)  # nothing publishes before finish()
        deadline = time.monotonic() + 60
        while not split.ready(ticket) and time.monotonic() < deadline:
            time.sleep(.01)
        self.assertTrue(split.ready(ticket))
        self.assertEqual(split.finish(ticket)['status'], 'ok')
        key = job['expected']['job_id']
        want, got = once.cache[key], split.cache[key]
        self.assertEqual(dict(want['rejected']), dict(got['rejected']))
        for a, b in zip(want['accepted'], got['accepted'], strict=True):
            self.assertEqual(a.identity, b.identity)
            np.testing.assert_array_equal(a.encoded.state, b.encoded.state)
            np.testing.assert_array_equal(a.encoded.actions, b.encoded.actions)
        self.assertIs(got['accepted'][0].row, again['rows'][0])
        report = split.rows.report()
        self.assertEqual(report['turns'], 1)
        self.assertGreaterEqual(report['turn_seconds'], report['worker_seconds'])

    def test_turns_finish_only_in_order(self):
        _, _, verifier, meta = self.fixture(self.pool)
        later = copy.deepcopy(meta); later['index'] = 2
        ticket = verifier.submit(later, time.monotonic())
        with self.assertRaisesRegex(ValueError, 'out-of-order'):
            verifier.finish(ticket)

    def test_without_helpers_a_submitted_turn_is_prepared_at_finish(self):
        _, job, inline, meta = self.fixture()
        ticket = inline.submit(meta, time.monotonic())
        self.assertIsNone(ticket['prepared'])
        self.assertTrue(inline.ready(ticket))
        self.assertEqual(inline.finish(ticket)['status'], 'ok')
        self.assertEqual(inline.cache[job['expected']['job_id']]['last'], 1)


if __name__ == '__main__':
    unittest.main()
