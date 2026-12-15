"""g12457: a teacher table gives its CPU ticket and core back when its native search ends, not after its turn checks."""
from contextlib import contextmanager
import threading
import time
import unittest
from types import SimpleNamespace
from unittest import mock

from brass_ai.learning.contracts import digest
from brass_ai.rust_backend.lab_cpu_runtime import CorePlan
from brass_ai.rust_backend import lab_teacher as T
from brass_ai.rust_backend.lab_teacher_overlay import CONTRACT
from test_teacher_turn_overlap_g12002 import EXPECTED, CORE, TURNS, Verifier, table, worker


class NativeEnd(unittest.TestCase):
    """Worker.collect signals the end of the native search before it finishes the table's pending turns."""
    def test_signalled_once_as_finished_arrives_before_the_pending_turns_are_checked(self):
        check = Verifier()  # no rows come back before the table ends
        seen = []
        result = worker(table()).collect(EXPECTED, CORE, verifier=check,
                                          on_native_end=lambda: seen.append(list(check.log)))
        self.assertEqual(len(seen), 1)
        self.assertEqual(seen[0], [('submit', i) for i in range(1, TURNS+1)])  # every turn submitted, none finished
        self.assertEqual([i for kind, i in check.log if kind == 'finish'], list(range(1, TURNS+1)))
        self.assertEqual(len(result['rows']), TURNS)

    def test_a_turn_refused_during_the_search_ends_the_table_without_a_signal(self):
        seen = []
        check = Verifier(released=TURNS, fail_at=3)  # rows come back at once, so turn 3 is refused mid-search
        with self.assertRaisesRegex(ValueError, 'Teacher target'):
            worker(table()).collect(EXPECTED, CORE, verifier=check, on_native_end=lambda: seen.append(1))
        self.assertEqual(seen, [])
        self.assertEqual([i for kind, i in check.log if kind == 'finish'], [1, 2, 3])

    def test_a_refused_turn_after_the_native_end_still_fails_the_table(self):
        seen = []
        with self.assertRaisesRegex(ValueError, 'Teacher target'):
            worker(table()).collect(EXPECTED, CORE, verifier=Verifier(fail_at=TURNS), on_native_end=lambda: seen.append(1))
        self.assertEqual(seen, [1])


class Admission:
    """CPU admission that counts tickets in use and logs each acquire and release."""
    def __init__(self):
        self.used, self.log, self.lock = 0, [], threading.Lock()

    @contextmanager
    def acquire(self, workers, timings):
        with self.lock:
            self.used += workers; self.log.append('acquire')
        try:
            yield
        finally:
            with self.lock:
                self.used -= workers; self.log.append('release')
                assert self.used >= 0, 'CPU lease underflow'


class Collector(unittest.TestCase):
    """The real TeacherCollector; each fake table ends its native search, then waits for its turn checks."""
    def collect(self, count, lanes, *, signal=True, fail=None, defer=False):
        search = dict(profile=1)
        jobs = [dict(expected=dict(job_id=str(i), model_id='m', export_hash='e', reward_id='r'), search=search,
                     split='train', seed=i) for i in range(count)]
        if defer:
            for job in jobs:job['teacher_revision'] = {'test': True}
        calibration = dict(contract=CONTRACT, source='producer', core_source='core', model_id='m', export_hash='e',
                           reward_id='r', device='cpu-ort', profile=digest(search), samples=[1], estimate_ns=1)
        plan = CorePlan((10, 11, 12)[:lanes])
        self.cores = []
        plan.attach(self.cores.append, lambda error: None)
        self.native = {str(i): threading.Event() for i in range(count)}
        self.reached = {str(i): threading.Event() for i in range(count)}
        self.checks = {str(i): threading.Event() for i in range(count)}
        self.order = []
        test = self

        class Worker:
            def __init__(self, executable, request, client, cancel, cpu=None):
                self.job = request['job']; self.failure = None; self.requested = time.monotonic()

            def collect(self, expected, core, verifier=None, defer_logits=False, on_native_end=None):
                key = self.job['expected']['job_id']
                test.order.append(('start', key))
                test.native[key].wait(10)
                # Windows' monotonic clock ticks every ~15.6 ms: the sleeps below are long against it.
                self.finished_received = time.monotonic(); time.sleep(.05); self.finished_taken = time.monotonic()
                if signal and on_native_end is not None:
                    on_native_end()
                test.reached[key].set()
                test.checks[key].wait(10)  # the table's turn checks
                if fail == key:
                    raise ValueError('Teacher target differs')
                return dict(job_id=key, rows=[], metrics=dict(elapsed_ns=1_000_000), result={}, value_rows=[],
                            final_spent=None)

        class Bootstrap:
            def __init__(self, *args, **kwargs):pass
            def __enter__(self):return self
            def __exit__(self, *args):return False
            def call(self, op, seed):return {}

        self.admission = Admission()
        service = SimpleNamespace(cpu=self.admission, device='cuda')
        collector = T.TeacherCollector('binary', 'core', ['bootstrap'], service, calibration, lanes=lanes, model=object(),
                                       history=[], inference=dict(budget=dict(mode='count', full=64, fast=24)),
                                       cores=(10, 11, 12)[:lanes], core_plan=plan)

        def verifier(model, history, jobs, cancel, **kwargs):
            from contextlib import nullcontext
            row = SimpleNamespace(label={'legal_ids': ['pass']})
            return SimpleNamespace(cache={job['expected']['job_id']: dict(deferred=[row]) for job in jobs},
                                   cancel=cancel, model=model, _policy_lock=nullcontext, _check_model=lambda: None)

        for patcher in (mock.patch.object(T, 'Worker', Worker), mock.patch.object(T, 'Pipe', Bootstrap),
                        mock.patch.object(T, '_validate_job', lambda job, source: None),
                        mock.patch.object(T, 'source_fingerprint', lambda: 'producer'),
                        mock.patch.object(T, 'Client', lambda *args: SimpleNamespace(wait_seconds=0.)),
                        mock.patch('brass_ai.rust_backend.lab_teacher_finalization.check_logits', lambda *a, **k: None),
                        mock.patch('brass_ai.rust_backend.lab_teacher_finalization.TurnVerifier', verifier)):
            patcher.start(); self.addCleanup(patcher.stop)
        self.collector = collector
        self.result, self.error = [], []

        def run():
            try:
                self.result.extend(collector.collect(jobs))
            except BaseException as error:
                self.error.append(error)
        thread = threading.Thread(target=run)
        thread.start()
        self.addCleanup(lambda: [event.set() for event in (*self.native.values(), *self.checks.values())])
        return thread

    def test_the_ticket_and_core_return_at_the_native_end_while_the_checks_still_run(self):
        thread = self.collect(1, 1)
        self.native['0'].set()
        self.assertTrue(self.reached['0'].wait(10))
        self.assertEqual(self.admission.log, ['acquire', 'release'])
        self.assertEqual(self.admission.used, 0)
        self.assertEqual(self.cores, [10])
        self.assertTrue(thread.is_alive())  # the turn checks have not ended
        self.checks['0'].set()
        thread.join(10)
        self.assertEqual(self.error, [])
        metrics = self.result[0]['metrics']
        self.assertTrue(metrics['ticket_released_at_native_end'])
        self.assertLessEqual(metrics['ticket_released_seconds'], metrics['lane_end_seconds'])
        self.assertEqual(self.admission.log, ['acquire', 'release'])  # released once
        self.assertEqual(self.cores, [10])

    def test_a_following_table_keeps_the_core_but_its_ticket_is_taken_again(self):
        thread = self.collect(2, 1)
        self.native['0'].set()
        self.assertTrue(self.reached['0'].wait(10))
        self.assertEqual(self.admission.log, ['acquire', 'release'])
        self.assertEqual(self.cores, [])  # table 1 still needs this lane's core
        self.assertEqual(self.order, [('start', '0')])  # and starts only after table 0's checks
        self.checks['0'].set()
        self.native['1'].set()
        self.checks['1'].set()
        thread.join(10)
        self.assertEqual(self.error, [])
        self.assertEqual(self.order, [('start', '0'), ('start', '1')])
        self.assertEqual(self.admission.log, ['acquire', 'release', 'acquire', 'release'])
        self.assertEqual(self.cores, [10])
        self.assertEqual([r['job_id'] for r in self.result], ['0', '1'])

    def test_a_check_failing_after_the_native_end_releases_once_and_fails_the_collection(self):
        thread = self.collect(1, 1, fail='0')
        self.native['0'].set()
        self.assertTrue(self.reached['0'].wait(10))
        self.checks['0'].set()
        thread.join(10)
        self.assertEqual(len(self.error), 1)
        self.assertIn('Teacher target', str(self.error[0]))
        self.assertEqual(self.admission.log, ['acquire', 'release'])
        self.assertEqual(self.admission.used, 0)
        self.assertEqual(self.collector.failures[0]['error'], 'Teacher target differs')

    def test_a_table_that_never_signals_releases_as_its_lane_ends(self):
        thread = self.collect(1, 1, signal=False)
        self.native['0'].set()
        self.assertTrue(self.reached['0'].wait(10))
        self.assertEqual(self.admission.log, ['acquire'])  # held through the checks, as before g12457
        self.assertEqual(self.cores, [])
        self.checks['0'].set()
        thread.join(10)
        self.assertEqual(self.admission.log, ['acquire', 'release'])
        self.assertFalse(self.result[0]['metrics']['ticket_released_at_native_end'])
        self.assertEqual(self.cores, [10])

    def test_the_finalization_reports_when_the_tickets_went_back(self):
        thread = self.collect(2, 2, defer=True)
        for key in ('0', '1'):
            self.native[key].set()
            self.assertTrue(self.reached[key].wait(10))
            self.checks[key].set()
        thread.join(10)
        self.assertEqual(self.error, [])
        release = self.collector.finalization['ticket_release']
        self.assertEqual(release['at_native_end'], 2)
        self.assertLessEqual(release['median_seconds'], release['last_seconds'])
        self.assertLessEqual(release['last_seconds'], self.collector.finalization['last_search_seconds'])

    def test_each_table_records_its_times_in_order_and_the_finalization_names_the_last(self):
        thread = self.collect(2, 2, defer=True)
        self.native['0'].set(); self.assertTrue(self.reached['0'].wait(10)); self.checks['0'].set()
        self.native['1'].set(); self.assertTrue(self.reached['1'].wait(10))
        time.sleep(.1); self.checks['1'].set()  # table 1's checks end last
        thread.join(10)
        self.assertEqual(self.error, [])
        for result in self.result:
            m = result['metrics']
            times = [m[k] for k in T.TABLE_TIMES]
            self.assertEqual(times, sorted(times))
            self.assertGreaterEqual(m['ticket_release_spent_seconds'], 0.)
            self.assertLessEqual(m['ticket_released_seconds'], m['core_released_seconds'])  # one table per lane
            self.assertGreaterEqual(m['core_release_spent_seconds'], 0.)
        spans = self.collector.finalization['table_times']
        self.assertEqual(spans['tables'], 2)
        self.assertEqual(set(spans['spans']), {'ticket_and_bootstrap', 'native_and_reader', 'reader_lag', 'lane_pickup',
                                               'release', 'release_spent', 'core_release_spent', 'turn_checks'})
        self.assertGreaterEqual(spans['spans']['lane_pickup']['median'], .03)
        self.assertEqual(spans['last_table']['job_id'], '1')
        self.assertGreaterEqual(spans['spans']['turn_checks']['max'], .07)


class TableTimes(unittest.TestCase):
    def test_spans_between_the_recorded_times_and_the_last_table(self):
        def table(job, began, end):
            return dict(job_id=job, metrics=dict(elapsed_ns=10_000_000_000, lane_began_seconds=began,
                requested_seconds=began+1., finished_received_seconds=began+11.5, finished_taken_seconds=began+12.,
                ticket_released_seconds=began+12.25, ticket_release_spent_seconds=.25, lane_end_seconds=end,
                core_release_spent_seconds=None))
        unrecorded = dict(job_id='c', metrics=dict(lane_began_seconds=0., requested_seconds=None))
        spans = T.table_times([table('a', 0., 20.), table('b', 2., 30.), unrecorded])
        self.assertEqual(spans['tables'], 2)
        s = spans['spans']
        self.assertEqual(s['ticket_and_bootstrap'], dict(median=1., max=1.))
        self.assertEqual(s['native_and_reader'], dict(median=10.5, max=10.5))
        self.assertAlmostEqual(s['reader_lag']['max'], .5)
        self.assertEqual(s['lane_pickup'], dict(median=.5, max=.5))
        self.assertEqual(s['release'], dict(median=.25, max=.25))
        self.assertEqual(s['turn_checks'], dict(median=15.75, max=15.75))  # sorted [7.75, 15.75]: median index 1
        self.assertNotIn('core_release_spent', s)
        self.assertEqual(spans['last_table']['job_id'], 'b')
        self.assertEqual(spans['last_table']['native_seconds'], 10.)
        self.assertIsNone(T.table_times([unrecorded]))


if __name__ == '__main__':
    unittest.main()
