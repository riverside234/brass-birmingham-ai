"""g7536: the prepared-rows reference cycle, the once-per-process garbage census, the run-local cleanup scan and
the run's own copies of the weights it trains with.

- StreamingCollection: when a shard's sealing finishes after its done-callback is registered (as on the lab), the
  iteration's prepared rows are freed by reference counting once the caller drops them; before g7536 the callback
  referred back to the collection, and every row waited for the full GC pass (3.7M objects per lab iteration).
- collection_gc: a process whose last full pass found high cyclic garbage runs its next pass once with DEBUG_SAVEALL
  and reports the garbage's type census; those objects are freed by the pass after it, and no other census runs.
- retention: the trainer's cleanup reads only its own run plus the outside pins its process recorded once, and pins
  exactly what the scan of every run pins; a manifest naming no file is not parsed; history checkpoints that are
  not on disk are skipped without a path check; a size-verified cleanup journals in one batch.
- run_imports: weights the live state names in other runs are placed in the run's population/ and every live
  reference follows them; records keep their paths, and a second start changes nothing.
"""
import copy
import gc
import hashlib
import json
import os
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

from brass_ai.bank import read
from brass_ai.learning.contracts import SOURCE_ROOT
from brass_ai.recovery import collection_gc, retention
from brass_ai.recovery import ingress as I
from brass_ai.recovery.config import RETENTION
from brass_ai.recovery.run_imports import import_dependencies
from brass_ai.step5.league import write_json


class Marker:
    """A tracked object inside each prepared row, to find the rows among the garbage."""


def prepared_shard(job, rows=50):
    """The (headers, data, diagnostics, metrics) a publisher returns for one game."""
    headers = [dict(game_id=f'g{job}', split='train', marker=Marker())]
    data = [(dict(seat=i % 4, marker=Marker(), choices=[dict(id='a', cards=['x'])]), dict(target=[1., 0.]),
             ('identity', job, i), ('encoded', job, i)) for i in range(rows)]
    return headers, data, {}, dict(worker_cpu_seconds=0., worker_elapsed_seconds=0., binding_checks={})


class PreparedRows(unittest.TestCase):
    def test_rows_are_freed_by_reference_counting_when_sealing_outlasts_the_callback(self):
        release = threading.Event(); real = I._seal_part

        def slow(future):
            release.wait(10)  # the done-callback is registered while sealing still runs, as on the lab
            return real(future)
        records = [dict(path=f'shard-{j}', job=j, game_id=f'g{j}') for j in range(3)]
        with mock.patch.object(I, '_seal_part', slow), mock.patch.object(I, 'merge_summaries', lambda parts: {}), \
                mock.patch('brass_ai.recovery.replay_binding.enabled', lambda: False):
            gc.collect()
            collection = I.StreamingCollection(None, 2, 'policy', {}, None, None)
            with collection:
                for record in records: collection.submit([record], prepared=prepared_shard(record['job']))
                release.set()
                games, data, _ = collection.finish(records, None)
            self.assertEqual((len(games), len(data)), (3, 150))
            self.assertEqual(collection.sealed, {})
            gc.set_debug(gc.DEBUG_SAVEALL)
            try:
                del games, data, collection
                gc.collect()
                left = [type(o).__name__ for o in gc.garbage if type(o) in (Marker, I.StreamingCollection)]
            finally:
                gc.set_debug(0); gc.garbage.clear(); gc.collect()
        self.assertEqual(left, [])


def cycles(count):
    """`count` objects of cyclic garbage."""
    for _ in range(count):
        marker = Marker(); marker.me = marker


class Census(unittest.TestCase):
    def setUp(self):
        self.thresholds = gc.get_threshold(); gc.unfreeze(); gc.collect()

    def tearDown(self):
        collection_gc.settle(); gc.unfreeze(); gc.enable(); gc.set_threshold(*self.thresholds)

    def iteration(self, window, garbage):
        window.start(); cycles(garbage); window.stop()
        return window.finish()['full_collection']

    @mock.patch.dict(os.environ, {'BRASS_GC_FULL_EVERY': '5'})
    def test_high_garbage_is_named_once_and_freed_by_the_next_pass(self):
        window = collection_gc.Window()
        with mock.patch.object(collection_gc, 'GARBAGE_PER_ITERATION', 100):
            window.since_full = 4  # the process's first pass is due
            first = self.iteration(window, 2000)
            self.assertTrue(first['ran']); self.assertNotIn('census', first); self.assertEqual(first['next_full_in'], 1)
            second = self.iteration(window, 2000)
            census = second['census']
            self.assertEqual(census['types'][0], [f'{__name__}.Marker', 2000])
            self.assertGreaterEqual(census['objects'], 2000); self.assertEqual(second['next_full_in'], 1)
            third = self.iteration(window, 0)  # the census's objects are freed here, and count for no iteration
            self.assertNotIn('census', third); self.assertEqual(third['census_objects_freed'], census['objects'])
            self.assertGreaterEqual(third['unreachable'], 2000); self.assertLess(third['unreachable_per_iteration'], 100)
            self.assertEqual(third['next_full_in'], 5)
            window.since_full = 4
            fourth = self.iteration(window, 2000)
            window.start(); cycles(2000); window.stop(); report = window.finish(); fifth = report['full_collection']
            self.assertNotIn('census', fourth); self.assertNotIn('census', fifth)  # one census per process
        self.assertEqual(gc.get_debug(), 0); self.assertEqual(gc.garbage, [])
        self.assertEqual(report['process']['threads'], threading.active_count())
        self.assertGreater(report['process']['allocated_blocks'], 0)


LEAGUE = 'step5-recovery-league/2.2.0'


def sha(data):
    return hashlib.sha256(data).hexdigest()


class Project:
    """A project root with this run and another run that pins one of this run's population files."""
    def __init__(self, case):
        temp = tempfile.TemporaryDirectory(dir=SOURCE_ROOT / 'artifacts'); case.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve(); self.run = self.root / 'artifacts/step5/run'
        self.other = self.root / 'artifacts/step5/other'; rel = 'artifacts/step5/run'
        for path, data in ((f'{rel}/generation-0003.pt', b'old'), (f'{rel}/generation-0009.pt', b'resume-9'),
                           (f'{rel}/generation-0010.pt', b'resume-10'), (f'{rel}/population/weights-a.pt', b'outside'),
                           (f'{rel}/population/weights-b.pt', b'retired'), (f'{rel}/population/weights-c.pt', b'pinned')):
            (self.root / path).parent.mkdir(parents=True, exist_ok=True); (self.root / path).write_bytes(data)
        from brass_ai.recovery.ratings import ARCHIVE_FORMAT
        archive = json.dumps(dict(format=ARCHIVE_FORMAT, slots=[], games=[])).encode()
        name = f'{rel}/ratings/history-{sha(archive)}.json'
        (self.root / name).parent.mkdir(parents=True); (self.root / name).write_bytes(archive)
        history = [dict(path=f'{rel}/generation-{i:04d}.pt', generation=i) for i in range(11)]
        write_json(self.run / 'state.json', dict(format=LEAGUE, iteration=10, history=history, resume=history[-2:],
            population=[], ratings=dict(archive=dict(path=name, sha256=sha(archive))), signature=dict(config={})))
        write_json(self.run / 'pins.json', dict(keep=[f'{rel}/population/weights-c.pt']))
        self.other.mkdir(parents=True)
        other_archive = f'artifacts/step5/other/ratings/history-{"0" * 64}.json'
        (self.root / other_archive).parent.mkdir(parents=True)
        (self.root / other_archive).write_text(json.dumps(dict(format=ARCHIVE_FORMAT, slots=[], games=[])))
        write_json(self.other / 'state.json', dict(format=LEAGUE, iteration=3, history=[], signature=dict(config={}),
            population=[dict(path=f'{rel}/population/weights-a.pt')], ratings=dict(archive=dict(path=other_archive))))
        self.config = dict(RETENTION, quarantine_hours=0)

    def forget(self):
        retention._recorded.pop(self.run, None)


class RunLocalCleanup(unittest.TestCase):
    def test_the_run_scope_pins_what_the_scan_of_every_run_pins_without_reading_other_runs(self):
        p = Project(self); self.addCleanup(p.forget)
        everything = retention.references(p.root, p.run)
        self.assertIn(p.run / 'population/weights-a.pt', everything)
        retention.record_outside_pins(p.root, p.run)
        reads = []; original = retention.read
        def recorded(path):
            reads.append(Path(path).resolve()); return original(path)
        with mock.patch.object(retention, 'read', recorded):
            local = retention.references(p.root, p.run, scope='run')
        self.assertEqual(set(local), set(everything))
        self.assertTrue(local[p.run / 'population/weights-a.pt'].startswith('outside: '))
        self.assertFalse([r for r in reads if r.is_relative_to(p.other)])
        self.assertEqual(set(retention.references(p.root, p.run, scope='outside')), {p.run / 'population/weights-a.pt'})

    def test_the_trainer_cleanup_reads_only_its_run_and_keeps_what_others_pin(self):
        p = Project(self); self.addCleanup(p.forget)
        scans = []; references = retention.references; checked = []; safe = retention.safe
        def counted(*args, **kwargs):
            scans.append(kwargs.get('scope', 'all')); return references(*args, **kwargs)
        def watched(run, path):
            checked.append(Path(path).name); return safe(run, path)
        with mock.patch.object(retention, 'references', counted), mock.patch.object(retention, 'safe', watched):
            with retention.BackgroundPurge() as background:
                result = retention.scheduled_prune(p.root, p.run, p.config, background=background)
                purged = background.join()
            again = retention.prune(p.root, p.run, p.config, apply=True, automatic=True)
        self.assertEqual(scans, ['outside', 'run', 'run'])
        self.assertEqual((result['reference_scope'], result['outside_pins']['pins']), ('run', 1))
        self.assertEqual(purged['permanently_deleted_files'], 2); self.assertEqual(again['entries'], [])
        left = sorted(str(q.relative_to(p.run)).replace('\\', '/') for q in p.run.rglob('*.pt'))
        self.assertEqual(left, ['generation-0009.pt', 'generation-0010.pt', 'population/weights-a.pt',
                                'population/weights-c.pt'])
        self.assertFalse({f'generation-{i:04d}.pt' for i in (0, 1, 2, 4, 5, 6, 7, 8)} & set(checked))

    def test_a_size_verified_cleanup_journals_its_moves_in_one_batch(self):
        p = Project(self); self.addCleanup(p.forget)
        for i in range(retention.JOURNAL_BATCH + 40):
            (p.run / f'population/weights-old-{i:04d}.pt').write_bytes(b'x')
        writes = []; original = retention.write_json
        def counted(path, value, **kwargs):
            if Path(path).name.startswith('cleanup-'): writes.append(value.get('status'))
            return original(path, value, **kwargs)
        with mock.patch.object(retention, 'write_json', counted):
            result = retention.prune(p.root, p.run, p.config, apply=True, defer_purge=True, automatic=True)
        self.assertEqual(len(result['entries']), retention.JOURNAL_BATCH + 42)
        self.assertEqual(len(writes), 4)  # the plan, the batch's intents, its moves, quarantined
        purged = retention.purge(p.root, p.run, p.config, automatic=True, known=result['known_pins'])
        self.assertEqual(purged['permanently_deleted_files'], retention.JOURNAL_BATCH + 42)

    def test_a_manifest_that_names_no_file_is_not_parsed(self):
        with tempfile.TemporaryDirectory(dir=SOURCE_ROOT / 'artifacts') as temp:
            plain = Path(temp) / 'plain.json'; plain.write_text(json.dumps(dict(games=[[1, 2]] * 100, name='x.ptx')))
            named = Path(temp) / 'named.json'; named.write_text(json.dumps(dict(files=['a/b.pt'])))
            cut = Path(temp) / 'cut.json'; cut.write_text(json.dumps(dict(games=[1, 2]))[:-3])
            with mock.patch.object(retention.json, 'loads', side_effect=AssertionError('parsed')):
                self.assertIsNone(retention._read_manifest(plain))
            self.assertEqual(retention._read_manifest(named), dict(files=['a/b.pt']))
            with self.assertRaisesRegex(ValueError, 'Unreadable retention manifest'): retention._read_manifest(cut)


class RunImports(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(dir=SOURCE_ROOT / 'artifacts'); self.addCleanup(temp.cleanup)
        self.root = root = Path(temp.name).resolve(); self.run = root / 'artifacts/step5/run'
        files = {'artifacts/step5/source/population/weights-x.pt': b'x-weights',
                 'artifacts/step5/source/seed/weights-s.pt': b'seed-weights',
                 'artifacts/step5/source/population/weights-same.pt': b'same',
                 'artifacts/step5/source/population/weights-clash.pt': b'theirs',
                 'artifacts/step5/run/population/weights-same.pt': b'same',
                 'artifacts/step5/run/population/weights-clash.pt': b'ours'}
        for path, data in files.items():
            (root / path).parent.mkdir(parents=True, exist_ok=True); (root / path).write_bytes(data)
        def ref(path, generation=1):
            return dict(path=path, sha256=sha(files[path]), model_id='m-' + Path(path).stem, generation=generation,
                        weights_only=True)
        seed = ref('artifacts/step5/source/seed/weights-s.pt', 1290)
        self.state = dict(format=LEAGUE, iteration=7536, history=[dict(path='artifacts/step5/run/generation-0001.pt')],
            origin=dict(seed_checkpoint=seed),
            ratings=dict(agents={
                'source-generation-006610': dict(kind='model', checkpoint=ref('artifacts/step5/source/population/weights-x.pt')),
                'trained-start-baseline': dict(kind='model', checkpoint=dict(seed, generation=0)),
                'generation-0': dict(kind='model', checkpoint=ref('artifacts/step5/source/population/weights-same.pt')),
                'source-generation-006630': dict(kind='model', checkpoint=ref('artifacts/step5/source/population/weights-clash.pt'))}),
            quality_pool=dict(members=[], events=[dict(evicted=ref('artifacts/step5/source/population/weights-x.pt'))]),
            signature=dict(config=dict(source=dict(checkpoint='artifacts/step5/source/population/weights-x.pt'))))
        write_json(self.run / 'state.json', self.state)

    def test_live_weights_move_in_and_records_keep_their_paths(self):
        state = copy.deepcopy(self.state)
        summary = import_dependencies(self.root, self.run, state)
        self.assertEqual((summary['imported'], summary['reused'], summary['moved']), (2, 1, 3))
        self.assertEqual([item['path'] for item in summary['left']], ['artifacts/step5/source/population/weights-clash.pt'])
        agents = state['ratings']['agents']; rel = 'artifacts/step5/run/population/'
        self.assertEqual(agents['source-generation-006610']['checkpoint']['path'], rel + 'weights-x.pt')
        self.assertEqual(agents['generation-0']['checkpoint']['path'], rel + 'weights-same.pt')
        self.assertEqual(agents['source-generation-006630']['checkpoint']['path'],
                         'artifacts/step5/source/population/weights-clash.pt')
        # The seed baseline and the origin keep naming one file (ratings.seed_reference compares them).
        self.assertEqual(agents['trained-start-baseline']['checkpoint'], dict(state['origin']['seed_checkpoint'], generation=0))
        self.assertEqual(state['origin']['seed_checkpoint']['path'], rel + 'weights-s.pt')
        self.assertEqual((self.run / 'population/weights-x.pt').read_bytes(), b'x-weights')
        self.assertEqual((self.root / 'artifacts/step5/source/population/weights-x.pt').read_bytes(), b'x-weights')
        self.assertEqual(state['quality_pool']['events'][0]['evicted']['path'], 'artifacts/step5/source/population/weights-x.pt')
        self.assertEqual(state['signature'], self.state['signature'])
        self.assertEqual(read(self.run / 'state.json'), state)
        self.assertEqual(read(self.run / 'configuration-history/run-imports-g7536/state-before.json'), self.state)
        log = read(self.run / '.retention/imported-dependencies.json')
        self.assertEqual(len(log['imports']), 1); self.assertEqual(len(log['imports'][0]['entries']), 3)
        again = import_dependencies(self.root, self.run, state)
        self.assertEqual((again['imported'], again['reused'], again.get('moved', 0)), (0, 0, 0))
        self.assertEqual(len(again['left']), 1)
        self.assertEqual(len(read(self.run / '.retention/imported-dependencies.json')['imports']), 1)

    def test_a_new_run_moves_its_weights_before_its_first_commit(self):
        (self.run / 'state.json').unlink(); state = copy.deepcopy(self.state)
        summary = import_dependencies(self.root, self.run, state)
        self.assertEqual(summary['moved'], 3)
        self.assertEqual(state['origin']['seed_checkpoint']['path'], 'artifacts/step5/run/population/weights-s.pt')
        self.assertFalse((self.run / 'state.json').exists())  # the first commit writes the rewritten state
        self.assertFalse((self.run / 'configuration-history').exists())
        self.assertIsNone(read(self.run / '.retention/imported-dependencies.json')['imports'][0]['backup'])


if __name__ == '__main__':
    unittest.main()
