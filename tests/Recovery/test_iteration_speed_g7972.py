"""g7972: the iteration's datasets and rows freed during the next collection, and a quieter full-pass cadence.

- Since g7765 reference counting frees an iteration's PPO datasets and learner rows where the iteration drops them, in
  its final diagnostics (0.76 -> 2.93 s every iteration). collection_gc.Deferred holds them and frees them on a
  background thread during the next collection, in pieces, and never changes an object something else still holds.
- A full pass that finds almost no cyclic garbage stretches the cadence to quiet_every() iterations; heap or device
  growth past that pass runs the next one at once; an explicit BRASS_GC_FULL_EVERY keeps its fixed cadence.
- usage_since reports the main thread's CPU share, faults and switches over a phase.
"""
import gc
import os
import unittest
import weakref
from types import SimpleNamespace
from unittest import mock

from brass_ai.recovery import collection_gc
from brass_ai.recovery.actor_value import TrainingPhases
from brass_ai.recovery.league import finish_training_diagnostics


class Marker:
    pass


class Owned:
    """Stands for one of the project's plain objects (an updates.Dataset): freed attribute by attribute."""


Owned.__module__ = 'brass_ai.recovery.fixture'


def rows(count):
    return [(dict(seat=i % 4, marker=Marker()), dict(vp=float(i)), None, [i, i + 1]) for i in range(count)]


class Release(unittest.TestCase):
    def test_held_datasets_and_rows_are_freed_on_the_thread_in_pieces(self):
        learner = rows(5000)
        dataset = Owned(); dataset.data = learner; dataset.rows = [d[0] for d in learner]
        dataset.proofs = {i: (Marker(), i) for i in range(3000)}; dataset.marker = Marker()
        watched = [weakref.ref(d[0]['marker']) for d in learner[::97]] + [weakref.ref(dataset.marker),
                   weakref.ref(dataset.proofs[2999][0])]
        deferred = collection_gc.Deferred()
        deferred.hold(dataset, None, learner)
        del dataset, learner
        self.assertTrue(all(w() is not None for w in watched))  # held, not freed at the hold
        progress = deferred.start(); deferred.join()
        self.assertTrue(all(w() is None for w in watched))
        report = deferred.report()
        self.assertEqual((report['objects'], report['complete'], report['shared']), (2, True, 1))  # `data` is the rows' list
        self.assertEqual(report['attributes'], 4)
        # The dataset's own list and dict, then the learner list, each freed SLICE entries at a time.
        self.assertGreaterEqual(report['pieces'], 2 * 5000 // collection_gc.Deferred.SLICE + 3)
        self.assertIs(progress['complete'], True); self.assertGreater(report['seconds'], 0)

    def test_an_object_held_elsewhere_is_never_changed(self):
        keep = rows(3000); shared = Owned(); shared.rows = keep; shared.name = 'kept'
        deferred = collection_gc.Deferred()
        deferred.hold(keep, shared); deferred.start(); deferred.join()
        self.assertEqual(len(keep), 3000); self.assertIs(shared.rows, keep); self.assertEqual(shared.name, 'kept')
        self.assertEqual(deferred.report()['shared'], 2)

    def test_nothing_held_starts_nothing(self):
        deferred = collection_gc.Deferred()
        self.assertIsNone(deferred.start()); self.assertIsNone(deferred.report()); deferred.join()
        deferred.hold(rows(10)); deferred.start(); deferred.join()
        self.assertEqual(deferred.report()['objects'], 1)
        self.assertIsNone(deferred.start()); self.assertIsNone(deferred.report())  # a later start reports its own


class PhasesRelease(unittest.TestCase):
    def test_release_returns_what_it_dropped_and_drops_device_rows_at_once(self):
        ppo = SimpleNamespace(_device_rows=object()); critic = SimpleNamespace(_device_rows=object())
        snapshot = rows(3); probe = object()
        phases = SimpleNamespace(dataset=ppo, critic_dataset=critic, snapshot_data=snapshot, ppo_probe=probe,
                                 probe_ids=[1])
        dropped = TrainingPhases.release(phases)
        self.assertEqual(dropped, (ppo, critic, snapshot, probe))
        self.assertIsNone(ppo._device_rows); self.assertIsNone(critic._device_rows)
        self.assertEqual((phases.dataset, phases.critic_dataset, phases.snapshot_data, phases.ppo_probe, phases.probe_ids),
                         (None, None, [], None, None))
        same = SimpleNamespace(_device_rows=object())  # no snapshot rows: the critic dataset is the PPO dataset
        phases = SimpleNamespace(dataset=same, critic_dataset=same, snapshot_data=[], ppo_probe=None, probe_ids=None)
        self.assertEqual(TrainingPhases.release(phases)[:2], (same, same)); self.assertIsNone(same._device_rows)

    def test_final_diagnostics_hands_the_datasets_to_the_holder(self):
        held = []
        phases = SimpleNamespace(release=lambda: ('ppo', 'critic', [], None))
        self.assertIsNone(finish_training_diagnostics(None, phases, None, hold=lambda *o: held.extend(o)))
        self.assertEqual(held, ['ppo', 'critic', [], None])
        self.assertIsNone(finish_training_diagnostics(None, phases, None))  # without a holder they are only dropped


class Cadence(unittest.TestCase):
    def setUp(self):
        self.thresholds = gc.get_threshold(); gc.unfreeze(); gc.collect()
        patcher = mock.patch.dict(os.environ); patcher.start(); self.addCleanup(patcher.stop)
        os.environ.pop(collection_gc.FULL_EVERY_SWITCH, None); os.environ[collection_gc.QUIET_EVERY_SWITCH] = '7'

    def tearDown(self):
        collection_gc.settle(); gc.unfreeze(); gc.enable(); gc.set_threshold(*self.thresholds)

    def iteration(self, window, cycles=0, device_bytes=None):
        window.start()
        for _ in range(cycles):
            cycle = []; cycle.append(cycle)
        cycle = None
        window.stop()
        return window.finish(device_bytes=device_bytes)['full_collection']

    def test_a_quiet_pass_waits_quiet_every_iterations(self):
        window = collection_gc.Window(); window.since_full = 4
        first = self.iteration(window)
        self.assertTrue(first['ran']); self.assertEqual((first['cadence'], first['quiet'], first['next_full_in']), (5, True, 7))
        waits = [self.iteration(window) for _ in range(6)]
        self.assertEqual([(w['ran'], w['next_full_in'], w['cadence']) for w in waits], [(False, n, 7) for n in range(6, 0, -1)])
        self.assertTrue(self.iteration(window)['ran'])

    def test_garbage_above_the_quiet_bound_keeps_the_ordinary_cadence(self):
        window = collection_gc.Window(); window.since_full = 4
        with mock.patch.object(collection_gc, 'QUIET_GARBAGE_PER_ITERATION', 50):
            full = self.iteration(window, cycles=500)
        self.assertTrue(full['ran']); self.assertEqual((full['quiet'], full['next_full_in']), (False, 5))
        self.assertFalse(self.iteration(window)['ran'])

    def test_heap_growth_past_a_quiet_pass_runs_the_next_pass_at_once(self):
        window = collection_gc.Window(); window.since_full = 4
        self.assertTrue(self.iteration(window)['quiet'])
        with mock.patch.object(collection_gc, 'GROWTH_BLOCKS', 1000):
            kept = [Marker() for _ in range(5000)]
            grown = self.iteration(window)
        self.assertTrue(grown['ran']); self.assertEqual(grown['reason'], 'heap_growth')
        self.assertGreater(grown['growth']['blocks'], 1000); self.assertEqual(grown['iterations'], 1)
        del kept

    def test_device_growth_past_a_quiet_pass_runs_the_next_pass_at_once(self):
        device = [10 << 30]; read = lambda: device[0]
        window = collection_gc.Window(); window.since_full = 4
        self.assertTrue(self.iteration(window, device_bytes=read)['quiet'])
        self.assertFalse(self.iteration(window, device_bytes=read)['ran'])
        device[0] += collection_gc.GROWTH_DEVICE_BYTES + 1
        grown = self.iteration(window, device_bytes=read)
        self.assertEqual((grown['ran'], grown['reason'], grown['growth']), (True, 'heap_growth',
                         dict(device_bytes=collection_gc.GROWTH_DEVICE_BYTES + 1)))
        failing = lambda: 1 // 0  # a failing device reading never fails the iteration
        self.assertFalse(self.iteration(window, device_bytes=failing)['ran'])

    def test_explicit_full_every_keeps_its_fixed_cadence_and_bounds_are_checked(self):
        self.assertEqual(collection_gc.quiet_every(), 7)
        os.environ[collection_gc.QUIET_EVERY_SWITCH] = '4'; self.assertEqual(collection_gc.quiet_every(), 5)  # never below full_every()
        del os.environ[collection_gc.QUIET_EVERY_SWITCH]; self.assertEqual(collection_gc.quiet_every(), collection_gc.QUIET_EVERY)
        os.environ[collection_gc.QUIET_EVERY_SWITCH] = '20'; self.assertEqual(collection_gc.quiet_every(), 20)
        os.environ[collection_gc.FULL_EVERY_SWITCH] = '3'; self.assertEqual(collection_gc.quiet_every(), 3)
        del os.environ[collection_gc.FULL_EVERY_SWITCH]
        for value in ('0', '101', 'x'):
            os.environ[collection_gc.QUIET_EVERY_SWITCH] = value
            with self.assertRaisesRegex(ValueError, 'integer from 1 to 100'):
                collection_gc.quiet_every()


class HostUsage(unittest.TestCase):
    def test_usage_since_reports_the_phase_and_cpu_pressure(self):
        before = dict(user_seconds=1., system_seconds=.5, major_faults=2, minor_faults=10, involuntary_switches=3,
                      voluntary_switches=7, wall_seconds=100.)
        after = dict(user_seconds=4., system_seconds=1., major_faults=5, minor_faults=30, involuntary_switches=13,
                     voluntary_switches=8, wall_seconds=104.)
        with mock.patch.object(collection_gc, 'thread_usage', lambda: dict(after)), \
             mock.patch.object(collection_gc, '_cpu_pressure', lambda: dict(avg10=12.5, avg60=3., avg300=1.)):
            usage = collection_gc.usage_since(before)
        self.assertEqual(usage, dict(user_seconds=3., system_seconds=.5, major_faults=3, minor_faults=20,
                                     involuntary_switches=10, voluntary_switches=1, wall_seconds=4., cpu_share=.875,
                                     cpu_pressure=dict(avg10=12.5, avg60=3., avg300=1.)))
        reading = {k: v for k, v in before.items() if k != 'wall_seconds'}
        with mock.patch.object(collection_gc, '_rusage', lambda who: dict(reading)):
            self.assertEqual(set(collection_gc.thread_usage()), set(before))
        with mock.patch.object(collection_gc, '_rusage', lambda who: None):
            self.assertIsNone(collection_gc.thread_usage()); self.assertIsNone(collection_gc.usage_since(before))


if __name__ == '__main__':
    unittest.main()
