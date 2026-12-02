"""g7160: source-generation-006890 rejoins the history pool by the user's choice (pool_readmission): it starts at the
PFSP prior, the eviction rule keeps the capacity, its probe probabilities are computed once, and a resumed trainer
replays the readmission from the backup until the next commit binds the new pool."""
import copy
import json
import unittest
from unittest import mock

import numpy as np

from brass_ai.bank import read
from brass_ai.recovery import pfsp_pool as p
from brass_ai.recovery import pool_distinctness as D
from brass_ai.recovery import pool_readmission as A
from brass_ai.recovery import quality_pool as q
from brass_ai.recovery import training_revision_g7119 as R
from brass_ai.recovery.resume import prepare_opponent_pool
from brass_ai.step5.league import write_json

import test_g6370_pool_revision as base
import test_g7119_restart as restart_tests

NAME = 'generation-1'  # the source in the test ratings: rank 2, behind the protected best member
plain = lambda value: json.loads(json.dumps(value))


class Readmission(unittest.TestCase):
    """The restarted test pool (cap 4: the source left at g101, nothing trimmed) 29 iterations later, full."""
    load = restart_tests.Restart.load; finish = restart_tests.Restart.finish; trim = restart_tests.Restart.trim
    restart = restart_tests.Restart.restart; ratings = restart_tests.Restart.ratings

    def setUp(self):
        restart_tests.Restart.setUp(self)
        for row in self.narrow['max_scored_members']: row['max'] = 4
        self.source, self.best = self.old[-1], self.old[0]
        restarted, receipt = self.restart(ratings=self.ratings(self.best['model_id']), source=self.source['model_id'])
        self.assertEqual((receipt['trimmed'], receipt['members']), ([], 4))
        self.rated = self.ratings(self.best['model_id'], self.source['model_id'])
        pool = copy.deepcopy(restarted); pool['generation'] = 130
        for member in pool['members']: member.update(S=8., C=20.)  # compared since the restart
        p.seal(pool); q.validate_state(pool, self.narrow, 130)
        self.pool = pool
        self.ids = {self.source['path']: self.source['model_id']}; self.loads.clear()

    def readmit(self, pool=None, name=NAME):
        pool = self.pool if pool is None else pool
        return D.readmit(self.root, self.run, pool, 130, pool['games_done'], self.rated, name=name, reason='test')

    def test_the_source_rejoins_at_the_prior_and_the_rule_keeps_the_capacity(self):
        before = copy.deepcopy(self.pool)
        result, receipt = self.readmit()
        self.assertEqual(self.pool, before)  # pure
        names = [m['model_id'] for m in result['members']]
        newest = max(self.old[:-1], key=lambda m: m['admitted_iteration'])['model_id']
        victim = receipt['evicted']['model_id']
        self.assertEqual(len(names), 4); self.assertIn(self.source['model_id'], names); self.assertNotIn(victim, names)
        self.assertNotIn(victim, (self.best['model_id'], 'new', newest))  # PL-protected and the two newest stay
        member = result['members'][-1]
        self.assertEqual((member['model_id'], member['generation'], member['admitted_iteration']),
                         (self.source['model_id'], self.source['generation'], 130))
        self.assertEqual((member['S'], member['C'], member['alarm_streak']), (5., 10., 0))
        health = member['admission_health']
        self.assertEqual((health['route'], health['rating'], health['rank'], health['points']), ('user', NAME, 2, 299.))
        event = result['events'][-1]
        self.assertEqual((event['kind'], event['route'], event['reason'], event['admitted'], event['evicted']['model_id']),
                         ('readmission', 'user', 'user_request', True, victim))
        self.assertEqual(event['protected_top_rated'], [self.best['model_id']])
        self.assertGreater(event['minimum_kl'], 0.)
        self.assertEqual((receipt['contract'], receipt['capacity'], receipt['members'], receipt['protected']),
                         (D.READMIT, 4, 4, [self.best['model_id']]))
        self.assertEqual((receipt['from_digest'], receipt['to_digest']), (q.state_digest(self.pool), q.state_digest(result)))
        # Nothing else moves: config, the others' rates, the health window, the threshold and its clock.
        self.assertEqual((result['config'], result['health_window'], result['distinctness']),
                         (self.pool['config'], self.pool['health_window'], self.pool['distinctness']))
        kept = {m['model_id']: (m['S'], m['C']) for m in self.pool['members'] if m['model_id'] != victim}
        self.assertEqual({m['model_id']: (m['S'], m['C']) for m in result['members'][:-1]}, kept)
        q.validate_state(result, self.narrow, 130)
        plan = q.distribution(result)
        self.assertEqual(plan['N'], 4); self.assertAlmostEqual(sum(r['p'] for r in plan['members']), 1.)
        self.assertIn(self.source['model_id'], [r['model_id'] for r in plan['members']])
        D._DRAWS.clear(); D._PROBES.clear()  # a resumed trainer replays it from the files
        again, replayed = self.readmit(pool=plain(self.pool))
        self.assertEqual((q.state_digest(again), plain(replayed)), (q.state_digest(result), plain(receipt)))

    def test_the_probabilities_are_computed_once(self):
        chunks = self.pool['distinctness']['probe']['chunks']; probe = D.probe_for(self.root, chunks)
        stored = D.stored_values(self.root, chunks, probe, self.source['model_id'])
        self.assertIsNotNone(stored)  # kept from its membership before the restart
        checkpoint = self.rated['agents'][NAME]['checkpoint']
        self.assertEqual(A.store_values(self.root, self.pool, checkpoint, base.UPDATE, 'cpu'), 0)
        (D._chunk_directory(self.root, chunks[-1]) / 'members' / (self.source['model_id'] + '.npz')).unlink()
        with self.assertRaisesRegex(ValueError, 'not stored'): self.readmit()
        with mock.patch('brass_ai.learning.checkpoint.load_checkpoint', side_effect=self.load):
            self.assertEqual(A.store_values(self.root, self.pool, checkpoint, base.UPDATE, 'cpu'), 1)
        self.assertEqual(self.loads, [self.source['path']])
        np.testing.assert_allclose(D.stored_values(self.root, chunks, probe, self.source['model_id']), stored, rtol=1e-6)

    def test_refusals(self):
        result, _ = self.readmit()
        with self.assertRaisesRegex(ValueError, 'already a pool member'): self.readmit(pool=result)
        with self.assertRaisesRegex(ValueError, 'not a rated model checkpoint'): self.readmit(name='generation-9')
        young = copy.deepcopy(self.pool)
        for member in young['members']: member.update(S=5., C=10.)  # below the eviction rule's comparisons
        p.seal(young)
        with self.assertRaisesRegex(ValueError, 'No member is evictable'): self.readmit(pool=young)

    def test_an_imported_source_keeps_its_import_record(self):
        """The lab's source: imported from the g4970 run (g6890, history through g6969) and stored there."""
        checkpoint = dict(path='artifacts/step5/src/population/weights-d.pt', sha256='2' * 64, model_id='d' * 64,
                          generation=6890, weights_only=True)
        agent = dict(kind='model', checkpoint=checkpoint, imported_from=dict(contract='rating-import-g6190/1.0.0',
                     run='artifacts/step5/src', name='generation-006890', history_through=6969))
        member = D.strength_member(self.root, self.run, dict(agents={R.SOURCE_NAME: agent}),
                                   dict(name=R.SOURCE_NAME, points=None, rank=None), 7160, self.pool['config'], None)
        self.assertEqual(member['generation'], -80)  # as the member the g7119 restart removed
        self.assertEqual(member['imported_from'], dict(contract='imported-pfsp-member/1.0.0', source_run='artifacts/step5/src',
                         source_generation=6890, source_model_id='d' * 64, history_through=6969))
        self.assertNotIn('weights_only', member)  # copied into this run's population at the state write

    def test_the_preparation_writes_once_and_a_resumed_trainer_replays_it(self):
        checkpoint = dict(path='artifacts/step5/run/generation-0130.pt', sha256='0' * 64, model_id='e' * 64, generation=130)
        state = plain(dict(iteration=130, games_done=self.pool['games_done'], history=[checkpoint], resume=[checkpoint],
                           signature=dict(config=dict(update=base.UPDATE, population=dict(recent=2, anchors=14))),
                           ratings=self.rated, quality_pool=self.pool))
        write_json(self.run / 'state.json', state)
        weights = self.root / self.source['path']; weights.parent.mkdir(parents=True, exist_ok=True)
        weights.write_bytes(b'source weights')  # stored values exist, so they are not loaded

        def populate(root, run, value, config):
            value['population'] = [q.reference(m) for m in value['quality_pool']['members']]
            return value
        with mock.patch('brass_ai.recovery.retention.update_population', side_effect=populate):
            written, summary = A.prepare(self.root, self.run, 130, name=NAME, reason='test', device='cpu')
            with self.assertRaisesRegex(ValueError, 'already prepared'):
                A.prepare(self.root, self.run, 130, name=NAME, reason='test', device='cpu')
        self.assertEqual(read(self.run / 'state.json'), plain(written))
        self.assertEqual(read(self.root / summary['backup']), state)
        record, = written[A.KEY]
        self.assertEqual((record['contract'], record['checkpoint'], record['probe_chunks_computed']), (A.CONTRACT, checkpoint, 0))
        expected, receipt = self.readmit(pool=state['quality_pool'])
        self.assertEqual(plain(record['opponent_pool']), plain(receipt))
        self.assertEqual(len(written['population']), 4)

        # The checkpoint still binds the old pool: the resume replays the readmission from the backup and the files.
        D._DRAWS.clear(); D._PROBES.clear()
        raw = dict(training=dict(quality_pool_digest=q.state_digest(state['quality_pool'])))
        config = dict(opponent_pool=state['quality_pool']['config'])
        pool, migration = prepare_opponent_pool(self.root, self.run, read(self.run / 'state.json'), raw, config)
        self.assertIsNone(migration); self.assertEqual(q.state_digest(pool), q.state_digest(expected))
        tampered = read(self.run / 'state.json'); tampered[A.KEY][0]['reason'] = 'other'
        with self.assertRaisesRegex(ValueError, 'cannot be reproduced'):
            prepare_opponent_pool(self.root, self.run, tampered, raw, config)
        forgotten = read(self.run / 'state.json'); forgotten.pop(A.KEY)
        with self.assertRaisesRegex(ValueError, 'differs from the committed checkpoint'):
            prepare_opponent_pool(self.root, self.run, forgotten, raw, config)
        # After the next commit the checkpoint binds the new pool and the record is history only.
        later = read(self.run / 'state.json'); later['history'].append(dict(checkpoint, generation=131))
        self.assertFalse(A.replayed(self.root, self.run, later, 'x', 'y'))


if __name__ == '__main__':
    unittest.main()
