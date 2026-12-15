"""g12457: ordinary rows reach the trainer by page, and collection runs at a 1 ms switch interval.

A fresh publisher names each prepared row's feature page in the family's shared export (lab_shared.Page) instead of
pickling ~60 KB of arrays per row; the trainer copies the pages from its own lease and seals read-only views without a
second numerical pass (lab_shared.Registry.attach), then releases the lease.
"""
import copy
import multiprocessing
from multiprocessing.reduction import ForkingPickler
from pathlib import Path
import pickle
import sys
import tempfile
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from brass_ai.learning.contracts import SOURCE_ROOT
from brass_ai.learning.features import Encoded
from brass_ai.recovery import collection_gc, replay_binding
from brass_ai.rust_backend import lab_shared as S
from brass_ai.rust_backend.lab_transport import decode_arrays

FIELDS = ('state', 'actions', 'stable_to_relative')


def feature_pages(counts, seed=0):
    """Pages in the native layout: a distinct state per page, empty selectors, seats 0-3."""
    rng = np.random.default_rng(seed)
    return [rng.random(3128, dtype=np.float32).astype('<f4').tobytes() + np.zeros((count, 327), '<f4').tobytes()
            + np.arange(4, dtype='<i8').tobytes() for count in counts]


def roundtrip(value):
    """As a result crosses connection.send / recv."""
    return ForkingPickler.loads(ForkingPickler.dumps(value))


def fixtures():
    sys.path.insert(0, str(SOURCE_ROOT/'scripts/legacy/rust-lab'))
    from test_b03 import family_fixture
    from test_collector_performance import exported
    from brass_ai.recovery.utility import reward_spec
    f, _, c = family_fixture(decisions=32)
    job, part = f['frozen_job'], f['parent']
    arguments = (job['provenance']['learner_behavior']['policy_id'], {part['game']['setup_group']: job['provenance']['kind']},
                 c.get('insolvency'), reward_spec(c))
    return f, c, job, exported(copy.deepcopy(part)), arguments


def assert_rows_equal(case, rows, cold):
    case.assertEqual(len(rows), len(cold))
    for (row, target, identity, e), (cold_row, cold_target, cold_identity, cold_e) in zip(rows, cold, strict=True):
        np.testing.assert_equal(row, cold_row); np.testing.assert_equal(target, cold_target)
        case.assertEqual(identity, cold_identity); case.assertEqual(e.choice_ids, cold_e.choice_ids)
        for field in FIELDS:np.testing.assert_array_equal(getattr(e, field), getattr(cold_e, field))


def shared_cpu_actors(connections, root, build, execution, mono, lease, cpu, stop, directory, inference, core, started):
    """A spawned CPU-style lane that answers each job with the fixture family's export, written to the job's lease."""
    import time
    from concurrent.futures import ThreadPoolExecutor
    from brass_ai.rust_backend import lab_shared
    part = lab_shared.Export(*pickle.loads(Path(build['export']).read_bytes()))

    def lane(connection):
        connection.send(dict(ready=True, startup=dict(spawn_seconds=.1, python_import_seconds=.2, lane_wait_seconds=0.,
            lease_seconds=0., session_import_seconds=.01, mono_spawn_seconds=.01, mono_bootstrap_seconds=.15,
            total_seconds=.5, ready_time=time.time())))
        while not stop.is_set():
            if not connection.poll(.05):continue
            command = connection.recv()
            if command is None:return
            offered = command.get('shared_lease')
            result = lab_shared.write(part, lease=offered) if offered is not None else None
            if result is None:
                def allocate(size):
                    connection.send(dict(shared_allocate=dict(size=size)))
                    return connection.recv()['shared_lease']
                result = lab_shared.write(part, allocate)
            connection.send(dict(result=result))
    with ThreadPoolExecutor(max_workers=len(connections)) as pool:
        list(pool.map(lane, connections))


class Pages(unittest.TestCase):
    def setUp(self):
        self.registry = S.Registry(threading.Event()); self.addCleanup(self.registry.close)
        chunk = patch.object(S, 'CHUNK', 4096); chunk.start(); self.addCleanup(chunk.stop)  # pages span chunks

    def export(self, counts):
        pages = feature_pages(counts)
        handle = S.write(S.Export(dict(branch_expected=False), [(dict(wire='x'), b'r'*1000)], pages), self.registry.allocate)
        return pages, handle

    def published(self, counts):
        """The publisher's prepared rows: sealed over the decoded pages' own views, plus one row with its own arrays."""
        pages, handle = self.export(counts)
        export = S.read(handle)
        choices = [[dict(id=f'p{i}c{k}') for k in range(count)] for i, count in enumerate(counts)]
        arrays = [decode_arrays(raw, chosen) for raw, chosen in zip(export.features, choices, strict=True)]
        game = SimpleNamespace(_native_arrays=arrays, _native_offsets=export.feature_offsets)
        rows = [(dict(seat=i % 4, n=i), dict(t=float(i)), f'id{i}', replay_binding.seal_encoded(e)) for i, e in enumerate(arrays)]
        own = arrays[0]
        rows.append((dict(seat=0, n=-1), dict(t=-1.), 'own', Encoded(own.state.copy(), own.actions.copy(),
                                                                    own.stable_to_relative.copy(), own.choice_ids)))
        return handle, ([dict(game_id='g')], rows, dict(d=1), dict(m=1)), S.page_index((dict(game=game), None))

    def test_read_names_each_feature_page_by_its_offset_in_the_lease(self):
        pages, handle = self.export([1, 3, 40])
        export = S.read(handle)
        self.assertEqual(len(export.feature_offsets), 3)
        for raw, offset in zip(pages, export.feature_offsets, strict=True):
            self.assertEqual(self.registry._copy(handle, offset, offset + len(raw)), raw)

    def test_rows_by_page_come_back_as_sealed_read_only_views_without_a_second_check(self):
        handle, prepared, index = self.published([1, 3, 40])
        named = S.by_page(prepared, index)
        self.assertEqual([type(r[3]) for r in named[1]], [S.Page]*3 + [Encoded])
        self.assertLess(len(ForkingPickler.dumps(named)), len(ForkingPickler.dumps(prepared)) // 3)
        before = replay_binding.report()
        rebuilt = self.registry.attach((handle, None), roundtrip(named))
        checks = replay_binding.since(before)
        self.assertNotIn('array_validation_executed', checks)  # no second numerical pass
        self.assertNotIn('array_detached_bytes', checks)  # views of the copy, not copies
        self.registry.release(handle)  # the rows' copy outlives the lease
        for (row, target, identity, e), original in zip(rebuilt[1], prepared[1], strict=True):
            self.assertEqual((row, target, identity), original[:3])
            for field in FIELDS:np.testing.assert_array_equal(getattr(e, field), getattr(original[3], field))
            self.assertEqual(e.choice_ids, original[3].choice_ids)
        for _, _, _, e in rebuilt[1][:3]:
            self.assertTrue(replay_binding.checked_encoded(e)); self.assertIs(replay_binding.seal_encoded(e), e)
            self.assertFalse(e.actions.flags.writeable)
        self.assertIs(type(rebuilt[1][3][3]), Encoded)  # crossed with its arrays; the trainer seals it as before
        self.assertEqual(rebuilt[0], prepared[0]); self.assertEqual(rebuilt[2:], prepared[2:])
        pages = self.registry.report()['pages']
        self.assertEqual((pages['families'], pages['rows'], pages['rows_with_arrays']), (1, 3, 1))
        self.assertGreater(pages['bytes'], 0)

    def test_only_the_decoded_pages_own_views_are_named(self):
        handle, prepared, index = self.published([2, 5])
        derived = prepared[1][1][3]
        state = derived.state.copy(); state.setflags(write=False)  # a context-derived state keeps the page's actions
        rows = [prepared[1][0], (*prepared[1][1][:3], Encoded(state, derived.actions, derived.stable_to_relative, derived.choice_ids))]
        named = S.by_page((prepared[0], rows, *prepared[2:]), index)
        self.assertEqual([type(r[3]) for r in named[1]], [S.Page, Encoded])

    def test_a_page_outside_its_lease_or_after_release_is_refused(self):
        _, handle = self.export([2])
        def attach(page):
            return self.registry.attach((handle, None), ([], [(dict(), None, 'x', page)], {}, {}))
        with self.assertRaisesRegex(ValueError, 'outside its lease'):attach(S.Page(0, handle['size'] - 10, ('a', 'b')))
        with self.assertRaisesRegex(ValueError, 'without its lease'):attach(S.Page(1, 0, ('a',)))
        with self.assertRaisesRegex(ValueError, 'no family part'):attach(S.Page(2, 0, ('a',)))
        self.registry.release(handle)
        with self.assertRaisesRegex(ValueError, 'Unknown shared lease'):attach(S.Page(0, 0, ('a', 'b')))


class Publication(unittest.TestCase):
    def test_a_fresh_publisher_names_every_page_and_the_trainer_rebuilds_the_cold_rows(self):
        from brass_ai.recovery import ingress
        from brass_ai.rust_backend import lab_pool as P
        f, c, job, export, arguments = fixtures()
        registry = S.Registry(threading.Event()); self.addCleanup(registry.close)
        handle = S.write(export, registry.allocate)
        with tempfile.TemporaryDirectory(dir=SOURCE_ROOT/'artifacts') as out:
            publisher = P.Publisher(Path(out), f['producer'], c, 'ordinary'); publisher.results_pickled = True
            record, prepared = publisher.publish(job, handle, None, preparation=arguments, published=lambda:None)
            self.assertTrue(prepared[1]); self.assertTrue(all(type(r[3]) is S.Page for r in prepared[1]))
            rebuilt = registry.attach((handle, None), roundtrip(prepared))
            registry.release(handle)
            cold = ingress._prepare_inner(([record], *arguments))
            self.assertEqual(rebuilt[0], cold[0])
            assert_rows_equal(self, rebuilt[1], cold[1])
            with ingress.StreamingCollection(None, 1, *arguments) as stream:
                stream.submit([record], prepared=rebuilt)
                _, data, _ = stream.finish([record], {})
            self.assertEqual(len(data), len(cold[1]))

    def test_an_in_process_publisher_keeps_the_arrays(self):
        from brass_ai.rust_backend import lab_pool as P
        f, c, job, export, arguments = fixtures()
        registry = S.Registry(threading.Event()); self.addCleanup(registry.close)
        handle = S.write(export, registry.allocate); self.addCleanup(registry.release, handle)
        with tempfile.TemporaryDirectory(dir=SOURCE_ROOT/'artifacts') as out:
            _, prepared = P.Publisher(Path(out), f['producer'], c, 'ordinary').publish(
                job, handle, None, preparation=arguments, published=lambda:None)
        self.assertFalse(any(type(r[3]) is S.Page for r in prepared[1]))


class Pool(unittest.TestCase):
    def test_spawned_publishers_send_pages_and_the_pool_attaches_them_before_releasing_the_lease(self):
        from brass_ai.recovery import collector_runtime as R, ingress
        from brass_ai.recovery.resources import CPUAdmission
        from brass_ai.rust_backend import lab_pool as P
        f, c, job, export, arguments = fixtures()
        with tempfile.TemporaryDirectory(dir=SOURCE_ROOT/'artifacts') as directory:
            out = Path(directory); job['path'] = str(out/'job.jsonl.gz')
            (out/'export.pkl').write_bytes(pickle.dumps((export.metadata, [(m, bytes(r)) for m, r in export.records],
                                                         [bytes(x) for x in export.features])))
            cpu = CPUAdmission(multiprocessing.get_context('spawn'), 4, 1)
            service = SimpleNamespace(cpu=cpu, error=None, channels=Mock(side_effect=AssertionError('CPU lanes lease no channels')),
                                      release_channels=Mock())
            execution = dict(processes=1, hosts_per_process=1, worker_threads=1, cpu_budget=4, cpu_reserve=1)
            build = dict(_receipt_sha256=f['producer']['build_sha256'], b01={'sha256': f['producer']['b01_sha256']},
                         export=str(out/'export.pkl'))
            settings = dict(contract=R.CPU_CONTRACT, pinning='none', model_cache=8, runtime=dict(path='runtime', sha256='0'*64),
                            bundles={}, exported_bundles=0)
            pool = P.NativePool(SOURCE_ROOT, service, execution, build, c, f['producer']['signature'], scope='ordinary', cpu=settings)
            with patch.object(P, '_actors', shared_cpu_actors), ingress.StreamingCollection(None, 1, *arguments) as stream:
                records = pool.collect([job], ingress=stream)
                _, data, _ = stream.finish(records, {})
            report = pool.last_collection_report['shared_buffers']
            self.assertEqual(report['active_leases'], 0)
            pages = report['pages']
            self.assertEqual((pages['families'], pages['rows'], pages['rows_with_arrays']), (1, len(data), 0))
            cold = ingress._prepare_inner(([records[0]], *arguments))
            assert_rows_equal(self, data, cold[1])


class SwitchInterval(unittest.TestCase):
    def test_collection_runs_at_the_short_interval_and_restores_the_previous_one(self):
        before = sys.getswitchinterval(); self.addCleanup(sys.setswitchinterval, before)
        sys.setswitchinterval(.004)
        with patch.dict('os.environ', {collection_gc.SWITCH: '0'}):
            window = collection_gc.Window(); window.start()
            self.assertAlmostEqual(sys.getswitchinterval(), collection_gc.SWITCH_INTERVAL)
            report = window.stop()
        self.assertAlmostEqual(sys.getswitchinterval(), .004)
        self.assertEqual(report['switch_interval_seconds'], collection_gc.SWITCH_INTERVAL)


if __name__ == '__main__':
    unittest.main()
