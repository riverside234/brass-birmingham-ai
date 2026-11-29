"""g6370 pool revision: history-pool admission by symmetric KL on a rolling probe of the run's own learner decisions
with a threshold recalibrated from the pool's own drift, a PL strength route, and no IL member in the pool."""
import copy
import json
import random
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

from brass_ai.recovery import pfsp_pool as p
from brass_ai.recovery import pool_distinctness as D
from brass_ai.recovery import quality_pool as q
from brass_ai.recovery import training_revision_g6190 as g6190
from brass_ai.recovery import training_revision_g6370 as R
from brass_ai.recovery.quality_config import OPPONENT_POOL, maximum_members, validate_pool


def recipe():
    """The g6190 restart run's recipe at g6370."""
    from test_g6190_restart import SOURCE, current_recipe
    return g6190.configure(current_recipe(), 6190, source=SOURCE)


def distinct_config(base=OPPONENT_POOL, cap=None):
    c = copy.deepcopy(base); c['pinned'] = []; c.pop('admit_min_kl'); c['distinctness'] = copy.deepcopy(D.SETTINGS)
    if cap is not None:
        for row in c['max_scored_members']: row['max'] = cap
    return c


def old_pool(size=5, generation=100):
    from test_pfsp_pool import pool
    return pool(size, generation)


class Recipe(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.current = recipe(); cls.after = R.configure(cls.current, 6370)

    def test_only_the_pool_changes_and_the_previous_recipe_comes_back(self):
        from brass_ai.recovery.config import validate_config
        from brass_ai.rust_backend.lab_teacher_activation import is_on
        current, after = self.current, validate_config(copy.deepcopy(self.after))
        self.assertEqual(sorted(k for k in set(current) | set(after) if current.get(k) != after.get(k)),
                         ['g6370_pool_revision', 'opponent_pool'])
        pool = after['opponent_pool']
        self.assertEqual((pool['pinned'], pool['max_scored_members'][-1]['max'], 'admit_min_kl' in pool), ([], 25, False))
        self.assertEqual(pool['distinctness'], D.SETTINGS)
        self.assertEqual(maximum_members(pool), 25); self.assertEqual(sum(after['population'].values()), 25)
        self.assertEqual(R.previous(after), current); self.assertTrue(is_on(after))
        self.assertEqual(R.configure(after, 6400), after)  # kept, not re-adopted
        self.assertEqual(R.tag(after), 'pool-selfplay-kl-pl-top3-no-il'); self.assertEqual(R.summary(after)['from_generation'], 6370)

    def test_refusals(self):
        with self.assertRaisesRegex(ValueError, 'admission boundary'): R.configure(self.current, 6371)
        for change in (dict(pinned=['generation-0']), dict(distinctness=dict(D.SETTINGS, positions=1024)),
                       dict(distinctness=dict(D.SETTINGS, chunks=2))):
            with self.subTest(change=change), self.assertRaises(ValueError):
                validate_pool(dict(self.after['opponent_pool'], **change))
        wide = copy.deepcopy(self.after['opponent_pool']); wide['max_scored_members'][-1]['max'] = 26
        with self.assertRaises(ValueError): validate_pool(wide)
        bare = copy.deepcopy(self.current['opponent_pool']); bare['pinned'] = []
        with self.assertRaises(ValueError): validate_pool(bare)  # no IL pin needs the distinctness rule
        from brass_ai.recovery.config import validate_config
        bad = copy.deepcopy(self.after); bad['opponent_pool']['max_scored_members'][-1]['max'] = 24
        with self.assertRaises(ValueError): validate_config(bad)

    def test_transitions_adopt_once_and_keep_it(self):
        from brass_ai.rust_backend.lab_shadow_config import signature_transition
        from test_g6190_restart import signature
        self.assertTrue(signature_transition(signature(self.current), signature(self.after)))
        self.assertTrue(signature_transition(signature(self.after), signature(self.after)))
        self.assertFalse(signature_transition(signature(self.after), signature(self.current)))


class Pool(unittest.TestCase):
    def test_migration_removes_il_and_planning_has_no_il(self):
        old = old_pool(); new = distinct_config()
        migrated, receipt = D.migrate(old, new, 100, old['games_done'])
        self.assertEqual(receipt['removed']['model_id'], 'model-0'); self.assertEqual(receipt['contract'], D.MIGRATION)
        self.assertEqual([m['generation'] for m in migrated['members']], [1, 2, 3, 4])
        self.assertTrue(all('probe' not in m for m in migrated['members']))
        self.assertEqual(migrated['distinctness'], dict(contract=D.CONTRACT, probe=None, pending=[], threshold=None,
                                                         calibration=None, last_distinct_admission=4))
        q.validate_state(migrated, new, 100)
        plan = q.distribution(migrated)
        self.assertEqual((plan['N'], plan['il_share'], 'il_probability' in plan), (4, 0., False))
        self.assertEqual(q.distribution(migrated, il_gate=dict(anything=True)), plan)  # the retired-panel gate is moot
        rng = random.Random(3)
        self.assertFalse(any(q.draw(migrated, plan, rng)[1]['source'] == 'IL' for _ in range(200)))
        from test_pfsp_pool import tick
        updated, report = tick(migrated, ids=(1, 2))
        self.assertIsNone(report['il']); q.validate_state(updated, new, 101)
        with self.assertRaisesRegex(ValueError, 'only the IL pin'):
            D.migrate(old, dict(new, uniform_floor=.3), 100, old['games_done'])
        with self.assertRaisesRegex(ValueError, 'no IL member'):
            bad = copy.deepcopy(migrated); bad['members'].append(dict(bad['members'][0], model_id='il', generation=0))
            p.validate_state(p.seal(bad), new, 100)

    def test_draws_are_proportional_deterministic_and_skip_cotton_tables(self):
        def row(i, era, phase, table='selfplay', choices=3, branch=False, cotton=False, game=None):
            behavior = dict(probability=.5, **(dict(cotton_exploration=.2) if cotton else {}))
            return (dict(view=dict(context=dict(era=era, phase=phase)), choices=[{}] * choices, chosen=0, behavior=behavior,
                         _table_kind=table, **(dict(_branch=True) if branch else {})), None, (game or f'g{i}', i), f'e{i}')
        data = ([row(i, 'CanalEra', 'action') for i in range(40)]
                + [row(100 + i, 'CanalEra', 'action', 'historical') for i in range(20)]
                + [row(200 + i, 'RailEra', 'action') for i in range(30)]
                + [row(300 + i, 'RailEra', 'payment') for i in range(10)]
                + [row(400, 'CanalEra', 'action', choices=1), row(401, 'CanalEra', 'action', branch=True)]
                # One cotton seat makes the whole table ineligible, its other seats too.
                + [row(500, 'RailEra', 'action', cotton=True, game='cotton'), row(501, 'RailEra', 'action', game='cotton')])
        state = random.getstate(), torch.get_rng_state()
        first = D.sample_positions(data, D.SETTINGS, 6375, 20)
        self.assertEqual(random.getstate(), state[0]); self.assertTrue(torch.equal(torch.get_rng_state(), state[1]))
        self.assertEqual(first, D.sample_positions(data, D.SETTINGS, 6375, 20))
        self.assertNotEqual(first, D.sample_positions(data, D.SETTINGS, 6380, 20))
        strata = [(r['_table_kind'], r['view']['context']['era'], r['view']['context']['phase']) for r, _, _ in first]
        counts = [strata.count(k) for k in (('selfplay', 'CanalEra', 'action'), ('historical', 'CanalEra', 'action'),
                                           ('selfplay', 'RailEra', 'action'), ('selfplay', 'RailEra', 'payment'))]
        self.assertEqual(counts, [8, 4, 6, 2])
        self.assertEqual(strata, sorted(strata))  # ordered by stratum, so dealing chunks keeps the mixture
        self.assertFalse({400, 401, 500, 501} & {identity[1] for _, identity, _ in first})
        self.assertEqual(len(D.sample_positions(data, D.SETTINGS, 6375, 1000)), 100)

    def test_divergence_is_symmetric(self):
        offsets = np.array([0, 2, 5]); a = np.array([.5, .5, .2, .3, .5]); b = np.array([.9, .1, .6, .2, .2])
        self.assertAlmostEqual(D.divergence(a, b, offsets, 1e-6), D.divergence(b, a, offsets, 1e-6))
        self.assertEqual(D.divergence(a, a, offsets, 1e-6), 0.); self.assertGreater(D.divergence(a, b, offsets, 1e-6), 0.)


SMALL = dict(D.SETTINGS, positions=16, chunks=2, draw_positions=4, refresh_every_iterations=10)
UPDATE = dict(microbatch_size=3, max_candidate_cells=100)
STRONG = 'c' * 64


def policy(shift):
    """Three actions; `shift` moves the logits of every position the same way."""
    from test_auto_il_kl import ToyPolicy
    model = ToyPolicy()
    with torch.no_grad(): model.bias.copy_(torch.tensor([0., shift, -shift]))
    return model


def decisions(generation, count=24):
    """`count` encoded learner decisions of one iteration (both eras, two phases, two table kinds)."""
    from brass_ai.learning.features import Encoded
    from test_mlp_v11 import inputs
    x, a, _, mapping = inputs(count, 3); rows = []
    for i in range(count):
        context = dict(era='CanalEra' if i % 2 else 'RailEra', phase='action' if i % 3 else 'continuation')
        choices = [dict(id=k, kind=k) for k in ('sell', 'pass', 'loan')]
        row = dict(view=dict(context=context), choices=choices, chosen=0, behavior=dict(probability=.5),
                   _table_kind='historical' if i % 4 == 0 else 'selfplay')
        encoded = Encoded(x[i].numpy(), a[i].numpy(), mapping[i].numpy(), tuple(c['id'] for c in choices))
        rows.append((row, {}, (f'game-{generation}-{i // 4}', i), encoded))
    return rows


class Admission(unittest.TestCase):
    """Members' logits drift linearly with their generation (10..50); the probe and its files are real."""
    def setUp(self):
        from brass_ai.learning.contracts import SOURCE_ROOT
        patcher = mock.patch.object(D, 'SETTINGS', SMALL); patcher.start(); self.addCleanup(patcher.stop)
        D._DRAWS.clear(); D._PROBES.clear()
        self.temporary = tempfile.TemporaryDirectory(dir=SOURCE_ROOT / 'artifacts'); self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name); self.run = self.root / 'artifacts/step5/run'
        (self.run / 'population').mkdir(parents=True)
        old = old_pool(6, 100)  # IL and members 1..5
        for m in old['members']:
            if m['generation']:
                m['generation'] = m['admitted_iteration'] = 10 * m['generation']  # 10..50
                m.update(S=10., C=20.)  # old enough to be evicted
        self.pool, _ = D.migrate(p.seal(old), distinct_config(cap=5), 100, old['games_done'])
        self.shift = {m['path']: .02 * m['generation'] for m in self.pool['members']}
        self.extra_ids = {}; self.loads = []

    def load(self, path, device='cpu', **_):
        name = Path(path).relative_to(self.root).as_posix(); self.loads.append(name)
        return policy(self.shift[name]), dict(model_id=self.ids[name])

    def finish(self, pool, shift, generation, *, ratings=None, candidate='new'):
        pool = copy.deepcopy(pool); pool['generation'] = generation
        self.shift[f'generation-{generation}.pt'] = shift  # the candidate's checkpoint, should it be admitted
        self.ids = dict({m['path']: m['model_id'] for m in pool['members'] if 'path' in m}, **self.extra_ids)
        positions = None
        if D.draw_due(pool, generation):
            positions = D.sample_positions(decisions(generation), D.SETTINGS, generation, D.draw_size(pool))
        with mock.patch('brass_ai.learning.checkpoint.load_checkpoint', side_effect=self.load):
            return D.finish(self.root, self.run, pool, policy(shift),
                            dict(model_id=candidate, generation=generation, path=f'generation-{generation}.pt'),
                            UPDATE, dict(health=dict(ok=True)), positions=positions, ratings=ratings)

    def test_the_first_probe_calibrates_and_later_boundaries_only_draw(self):
        pool, event = self.finish(self.pool, 2., 100)
        refresh = event['refresh']
        self.assertEqual((refresh['kind'], refresh['positions'], refresh['calibration']['pairs']), ('first', 16, 10))
        self.assertEqual(sorted(self.loads), [f'population/{i}.pt' for i in range(1, 6)])  # one load per member
        self.assertEqual((event['admitted'], event['route']), (True, 'distinct'))
        shortlist = event['eviction']['shortlist']  # full at 5: equal rates, so the most redundant eligible one leaves
        self.assertEqual(sorted(shortlist), ['model-1', 'model-2', 'model-3'])
        self.assertEqual(event['evicted']['model_id'], min(shortlist, key=shortlist.get))
        state = pool['distinctness']
        self.assertEqual([k['positions'] for k in state['probe']['chunks']], [8, 8])
        self.assertTrue(all(m['probe']['probe_hash'] == state['probe']['probe_hash'] for m in pool['members']))
        q.validate_state(pool, pool['config'], 100)
        self.loads.clear()
        later, event = self.finish(pool, 2.01, 105, candidate='newer')
        self.assertEqual((self.loads, event['reason']), ([], 'insufficient_distinctness'))
        self.assertNotIn('refresh', event); self.assertEqual(event['probe']['pending'], 1)
        self.assertEqual(later['distinctness']['probe'], state['probe'])  # the probe holds until the next refresh
        q.validate_state(later, later['config'], 105)
        D._DRAWS.clear(); D._PROBES.clear()  # a restarted trainer reads the same probe back from its files
        _, again = self.finish(pool, 2.01, 105, candidate='newer')
        self.assertAlmostEqual(again['minimum_kl'], event['minimum_kl'], places=6)

    def test_a_refresh_rolls_in_one_chunk_and_reports_the_shift(self):
        pool, _ = self.finish(self.pool, 2., 100)
        pool, _ = self.finish(pool, 2.01, 105, candidate='b')
        self.loads.clear()
        rolled, event = self.finish(pool, 2.02, 110, candidate='c')
        refresh = event['refresh']; old, new = pool['distinctness']['probe'], rolled['distinctness']['probe']
        self.assertEqual(refresh['kind'], 'rolling'); self.assertEqual(refresh['draws'], [105, 110])
        self.assertEqual(new['chunks'][0], old['chunks'][1])  # the newer first chunk stays, the older one leaves
        self.assertEqual(refresh['replaced'], [old['chunks'][0]['id']]); self.assertAlmostEqual(refresh['kept_share'], .5)
        self.assertEqual(rolled['distinctness']['pending'], [])
        self.assertEqual(len(self.loads), len(pool['members']))  # each member loaded once, for the new chunk only
        for side in ('before', 'after'):
            self.assertGreater(refresh['shift'][side]['threshold'], 0.)
            self.assertGreater(refresh['shift'][side]['minimum_kl'], 0.)
        q.validate_state(rolled, rolled['config'], 110)

    def test_identical_members_never_give_a_zero_threshold(self):
        self.shift = {path: .4 for path in self.shift}
        pool, event = self.finish(self.pool, .4, 100)  # every pair at divergence 0: the reported reproduction
        calibration = event['refresh']['calibration']
        self.assertEqual((calibration['measured_threshold'], calibration['source'], calibration['threshold']),
                         (0., 'degenerate_none', None))
        self.assertIsNone(pool['distinctness']['threshold']); q.validate_state(pool, pool['config'], 100)
        self.assertEqual((event['admitted'], event['reason']), (True, 'healthy_and_distinct'))  # 50 iterations waited
        chunks = pool['distinctness']['probe']['chunks']; probe = D.probe_for(self.root, chunks)
        members = [m for m in pool['members'] if m['generation'] <= 50]
        cache = {m['model_id']: D.load_values(self.root, m, chunks, probe) for m in members}
        kept = D.calibrate(members, cache, probe, D.SETTINGS, .01)
        self.assertEqual((kept['threshold'], kept['source']), (.01, 'degenerate_previous'))
        bad = copy.deepcopy(pool); bad['distinctness']['threshold'] = 0.
        with self.assertRaisesRegex(ValueError, 'threshold'): q.validate_state(bad, bad['config'], 100)

    def test_a_close_checkpoint_waits_and_a_stalled_pool_relaxes(self):
        pool, event = self.finish(self.pool, 1.01, 55, candidate='a')
        tau = event['calibrated_threshold']
        self.assertEqual(event['reason'], 'insufficient_distinctness'); self.assertLess(event['minimum_kl'], tau)
        self.assertEqual(event['nearest'], ('own', 50))
        _, event = self.finish(pool, 1.01, 80, candidate='b')
        self.assertTrue(event['relaxed']); self.assertAlmostEqual(event['threshold'], tau * .5)

    def test_strength_route_admits_a_top_rated_checkpoint_once(self):
        report = self.run / 'ratings/report.json'; report.parent.mkdir(parents=True)
        source_path = 'artifacts/step5/source/population/weights-s.pt'
        (self.root / source_path).parent.mkdir(parents=True); (self.root / source_path).write_bytes(b'w')
        agents = {'generation-0': dict(kind='model', checkpoint=dict(generation=0, model_id='model-0', path='il.pt')),
                  'generation-000030': dict(kind='model', checkpoint=dict(generation=30, model_id='model-3', path='x.pt')),
                  'source-generation-000070': dict(kind='model', imported_from=dict(contract='rating-import-g6190/1.0.0',
                      run='artifacts/step5/source', name='generation-000070', history_through=90),
                      checkpoint=dict(generation=70, model_id=STRONG, path=source_path, sha256='s' * 64, weights_only=True)),
                  'generation-000060': dict(kind='model', checkpoint=dict(generation=60, model_id='gone', path='missing.pt'))}
        report.write_text(json.dumps(dict(generation=90, ratings={'generation-0': dict(points=300.),
            'generation-000030': dict(points=250.), 'source-generation-000070': dict(points=240.),
            'generation-000060': dict(points=230.)})))
        ratings = dict(agents=agents, latest_report=dict(path=report.relative_to(self.root).as_posix()))
        self.shift[source_path] = 1.6; self.extra_ids = {source_path: STRONG}
        pool, event = self.finish(self.pool, 1., 100, ratings=ratings)  # the new checkpoint equals g50
        self.assertEqual((event['admitted'], event['route']), (True, 'strength'))
        self.assertEqual({r['name']: r['status'] for r in event['strength']['candidates']},
                         {'source-generation-000070': 'admitted', 'generation-000060': 'weights_removed'})
        member = pool['members'][-1]
        self.assertEqual((member['model_id'], member['generation'], member['admitted_iteration']), (STRONG, 70 - 90 - 1, 100))
        self.assertEqual(member['imported_from']['source_generation'], 70); self.assertNotIn('weights_only', member)
        self.assertEqual(member['admission_health']['route'], 'strength'); self.assertEqual((member['S'], member['C']), (5., 10.))
        self.assertEqual(pool['distinctness']['last_distinct_admission'], 50)  # the wait clock is the distinct route's
        q.validate_state(pool, pool['config'], 100)
        evicted = copy.deepcopy(self.pool); evicted['events'].append(dict(evicted=dict(model_id=STRONG)))
        _, event = self.finish(evicted, 1., 100, ratings=ratings)
        self.assertFalse(event['admitted'])
        self.assertEqual({r['name']: r['status'] for r in event['strength']['candidates']}['source-generation-000070'],
                         'evicted_before')

    def test_off_boundary_iterations_only_extend_the_health_window(self):
        pool = copy.deepcopy(self.pool); pool['generation'] = 101
        result, event = D.finish(self.root, self.run, pool, policy(0.), dict(model_id='new'), UPDATE,
                                 dict(health=dict(ok=True)))
        self.assertEqual(event['reason'], 'not_due'); self.assertEqual(result['events'], pool['events'])
        self.assertFalse(D.draw_due(self.pool, 101)); self.assertTrue(D.draw_due(self.pool, 105))
        self.assertEqual(D.draw_size(self.pool), 16)
        with self.assertRaisesRegex(ValueError, 'learner decisions'):
            D.finish(self.root, self.run, dict(pool, generation=105), policy(0.), dict(model_id='new'), UPDATE,
                     dict(health=dict(ok=True)))


if __name__ == '__main__':
    unittest.main()
