"""g6430 pool revision: v4 out of the history pool, 18 scored members (the pool's own eviction rule trims it once),
and the latest PL fit's top-rated members never evicted."""
import copy
import json
import unittest
from unittest import mock

from brass_ai.learning.contracts import digest
from brass_ai.recovery import pfsp_pool as p
from brass_ai.recovery import pool_distinctness as D
from brass_ai.recovery import quality_pool as q
from brass_ai.recovery import training_revision_g6370 as g6370
from brass_ai.recovery import training_revision_g6430 as R
from brass_ai.recovery import v4_history as H
from brass_ai.recovery.quality_config import maximum_members, validate_pool

import test_g6370_pool_revision as base
from test_g6370_pool_revision import recipe


class Recipe(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.current = g6370.configure(recipe(), 6370); cls.after = R.configure(cls.current, 6430)

    def test_only_the_pool_and_population_change_and_the_previous_recipe_comes_back(self):
        from brass_ai.recovery.config import validate_config
        from brass_ai.rust_backend.lab_teacher_activation import is_on
        current, after = self.current, validate_config(copy.deepcopy(self.after))
        self.assertEqual(sorted(k for k in set(current) | set(after) if current.get(k) != after.get(k)),
                         ['g6430_pool_revision', 'opponent_pool', 'population'])
        pool = after['opponent_pool']
        self.assertEqual([r['max'] for r in pool['max_scored_members']], [18, 18])
        self.assertEqual(pool['evict']['protect_top_rated'], 3)
        self.assertEqual(after['population'], dict(recent=2, anchors=16)); self.assertEqual(maximum_members(pool), 18)
        self.assertEqual({k: v for k, v in pool.items() if k not in ('max_scored_members', 'evict')},
                         {k: v for k, v in current['opponent_pool'].items() if k not in ('max_scored_members', 'evict')})
        self.assertEqual(R.previous(after), current); self.assertTrue(is_on(after))
        self.assertEqual(R.configure(after, 6435), after)  # kept, not re-adopted
        self.assertEqual(R.tag(after), 'pool18-no-v4-pl-protect'); self.assertEqual(R.summary(after)['from_generation'], 6430)

    def test_refusals(self):
        from brass_ai.recovery.config import validate_config
        with self.assertRaisesRegex(ValueError, 'admission boundary'): R.configure(self.current, 6431)
        with self.assertRaisesRegex(ValueError, '25-member g6370 pool'): R.configure(recipe(), 6430)
        bare = copy.deepcopy(recipe()['opponent_pool']); bare['evict']['protect_top_rated'] = 3
        with self.assertRaises(ValueError): validate_pool(bare)  # PL protection needs a distinctness pool
        for value in (0, 11, 1.):
            bad = copy.deepcopy(self.after['opponent_pool']); bad['evict']['protect_top_rated'] = value
            with self.subTest(value=value), self.assertRaises(ValueError): validate_pool(bad)
        for edit in (lambda c: c['opponent_pool']['max_scored_members'][-1].update(max=25),
                     lambda c: c['population'].update(anchors=23),
                     lambda c: c['opponent_pool']['evict'].pop('protect_top_rated'),
                     lambda c: c.pop('g6370_pool_revision')):
            bad = copy.deepcopy(self.after); edit(bad)
            with self.assertRaises(ValueError): validate_config(bad)

    def test_transitions_adopt_once_and_keep_it(self):
        from brass_ai.rust_backend.lab_shadow_config import signature_transition
        from test_g6190_restart import signature
        self.assertTrue(signature_transition(signature(self.current), signature(self.after)))
        self.assertTrue(signature_transition(signature(self.after), signature(self.after)))
        self.assertFalse(signature_transition(signature(self.after), signature(self.current)))


POLICIES = {f'bank-3dc65253a610191d66a5/profile-{i}': dict(kind='lab-legacy', parent=f'profile-{i}', policy_id=f'fast-{i}',
                                                          search_free=True) for i in range(5)}


def with_v4(pool, generation=20):
    """`pool` with the v4 rule-bot member moved in by the manual override at `generation`."""
    pool = copy.deepcopy(pool)
    pool[H.KEY] = dict(config=dict(H.DEFAULT, manual_generation=generation), origin=generation, window=[],
        activated=dict(source='manual_override', generation=generation, games_done=0, initial_S=5., initial_C=10.,
                       measured_win_share=None, authority='user', reason='test', initial_probability=.1),
        policies=copy.deepcopy(POLICIES))
    pool['members'].insert(0, dict(kind='v4-history', model_id='v4-history-' + digest(POLICIES), generation=generation,
        admitted_iteration=generation, S=19.9, C=20., alarm_streak=0, policies=copy.deepcopy(POLICIES), profile_seats=7,
        admission_health=None))
    return p.seal(pool)


def trimmed_config(config, cap=3, protect=1):
    config = copy.deepcopy(config)
    for row in config['max_scored_members']: row['max'] = cap
    config['evict']['protect_top_rated'] = protect
    return config


class Trim(unittest.TestCase):
    """The g6370 test pool (members 10..50 plus the admitted g100 checkpoint) with a real probe and v4."""
    load = base.Admission.load; finish = base.Admission.finish

    def setUp(self):
        base.Admission.setUp(self)
        pool, event = self.finish(self.pool, 2., 100)
        self.first_eviction = event['evicted']['model_id']
        self.full = with_v4(pool); q.validate_state(self.full, self.full['config'], 100)

    def ratings(self, *ranked):
        report = self.run / 'ratings/report.json'; report.parent.mkdir(parents=True, exist_ok=True)
        members = {m['model_id']: m for m in self.full['members'] if not H.bot(m)}
        agents = {f'generation-{i}': dict(kind='model', checkpoint=dict(generation=members[mid]['generation'], model_id=mid,
                  path=members[mid].get('path', 'x.pt'))) for i, mid in enumerate(ranked)}
        report.write_text(json.dumps(dict(generation=100, ratings={f'generation-{i}': dict(points=300. - i)
                                                                   for i in range(len(ranked))})))
        return dict(agents=agents, latest_report=dict(path=report.relative_to(self.root).as_posix()))

    def trim(self, pool, config, ratings):
        return D.trim(self.root, pool, config, 100, pool['games_done'], ratings)

    def unprotected_victims(self):
        config = trimmed_config(self.full['config']); config['evict']['protect_top_rated'] = 1
        result, receipt = self.trim(self.full, config, None)
        return [t['model_id'] for t in receipt['trimmed']]

    def test_v4_leaves_and_the_eviction_rule_trims_to_the_capacity(self):
        victims = self.unprotected_victims(); self.assertEqual(len(victims), 2)
        ratings = self.ratings(victims[0])  # the first member the rule would remove is now the PL best
        config = trimmed_config(self.full['config']); before = copy.deepcopy(self.full)
        result, receipt = self.trim(self.full, config, ratings)
        self.assertEqual(self.full, before)  # pure
        self.assertEqual(receipt['contract'], D.TRIM); self.assertEqual(receipt['protected'], [victims[0]])
        self.assertEqual(receipt['v4_removed'], 'v4-history-' + digest(POLICIES))
        names = [m['model_id'] for m in result['members']]
        self.assertEqual(len(names), 3); self.assertIn(victims[0], names); self.assertFalse(any(H.bot(m) for m in result['members']))
        self.assertIn('new', names)  # the newest two are never evicted
        trims = [e for e in result['events'] if e.get('kind') == 'g6430_trim']
        self.assertEqual([e['evicted']['model_id'] for e in trims], [t['model_id'] for t in receipt['trimmed']])
        for event in trims:  # each step is the unchanged rule: the most redundant of the shortlist, protected ones excluded
            shortlist = event['eviction']['shortlist']
            self.assertNotIn(victims[0], shortlist); self.assertEqual(event['protected_top_rated'], [victims[0]])
            self.assertEqual(event['evicted']['model_id'], min(shortlist, key=shortlist.get))
        removed = result[H.KEY]['removed']
        self.assertEqual((removed['contract'], removed['generation'], removed['profile_seats']), (H.REMOVED, 100, 7))
        self.assertTrue(H.active(result) and H.removed(result))  # the v4 tables stay retired
        q.validate_state(result, config, 100)
        plan = q.distribution(result); self.assertEqual(plan['N'], 3)
        self.assertAlmostEqual(sum(r['p'] for r in plan['members']), 1.)
        self.assertEqual((receipt['from_digest'], receipt['to_digest']), (q.state_digest(self.full), q.state_digest(result)))
        D._DRAWS.clear(); D._PROBES.clear()  # a resumed trainer replays the transition from its backup and files
        again, replayed = self.trim(json.loads(json.dumps(self.full)), config, ratings)
        plain = lambda value: json.loads(json.dumps(value))  # as the resume reads them back
        self.assertEqual((q.state_digest(again), plain(replayed)), (q.state_digest(result), plain(receipt)))
        report = p.report_finish(dict(alarms=[]), result, dict(admitted=False))
        self.assertIsNone(report['v4_history']['probability']); self.assertEqual(report['v4_history']['removed'], removed)
        self.assertTrue(p.console(dict(report, contract=p.OPPONENT_POOL['contract'])).endswith(' v4=removed'))
        self.assertIn('v4 left the pool', q.sampling_description(result))
        with self.assertRaisesRegex(ValueError, 'without PL protection'): self.trim(result, config, ratings)

    def test_refusals_and_v4_removal_receipts(self):
        config = trimmed_config(self.full['config'])
        with self.assertRaisesRegex(ValueError, 'only the capacity'):
            self.trim(self.full, dict(config, uniform_floor=.3), None)
        without = copy.deepcopy(self.full); without['members'] = without['members'][1:]; del without[H.KEY]
        with self.assertRaisesRegex(ValueError, 'one v4 member'): self.trim(p.seal(without), config, None)
        with self.assertRaisesRegex(ValueError, 'evictable'):  # protect every old member: nothing may leave
            ratings = self.ratings(*[m['model_id'] for m in self.full['members'] if not H.bot(m)])
            self.trim(self.full, trimmed_config(self.full['config'], cap=2, protect=5), ratings)
        result, _ = self.trim(self.full, config, None)
        bad = copy.deepcopy(result); bad['members'].insert(0, copy.deepcopy(self.full['members'][0]))
        bad['members'].pop()  # a removal record with the member still present
        with self.assertRaisesRegex(ValueError, 'member mismatch'): p.validate_state(p.seal(bad), config, 100)
        bad = copy.deepcopy(result); bad[H.KEY]['removed']['authority'] = 'measured'
        with self.assertRaisesRegex(ValueError, 'removal'): p.validate_state(bad, config, 100)

    def test_an_admission_never_evicts_a_top_rated_member(self):
        pool = copy.deepcopy(self.full); pool['members'] = [m for m in pool['members'] if not H.bot(m)]
        del pool[H.KEY]; pool['config']['evict']['protect_top_rated'] = 1; p.seal(pool)
        _, event = self.finish(pool, 3., 105, candidate='far')
        victim = event['evicted']['model_id']; self.assertEqual(event['protected_top_rated'], [])
        _, event = self.finish(pool, 3., 105, candidate='far', ratings=self.ratings(victim))
        self.assertEqual((event['admitted'], event['route'], event['protected_top_rated']), (True, 'distinct', [victim]))
        self.assertNotEqual(event['evicted']['model_id'], victim); self.assertNotIn(victim, event['eligible_members'])


if __name__ == '__main__':
    unittest.main()
