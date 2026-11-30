"""g6690 pool revision: the history pool's cap back up to 24 (population 2 + 22); membership unchanged at adoption,
the pool grows by its own admissions."""
import copy
import json
import unittest

from brass_ai.recovery import pool_distinctness as D
from brass_ai.recovery import quality_pool as q
from brass_ai.recovery import training_revision_g6370 as g6370
from brass_ai.recovery import training_revision_g6430 as g6430
from brass_ai.recovery import training_revision_g6690 as R
from brass_ai.recovery.quality_config import maximum_members

import test_g6430_pool_trim as trim_tests
from test_g6370_pool_revision import recipe


class Recipe(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.current = g6430.configure(g6370.configure(recipe(), 6370), 6430); cls.after = R.configure(cls.current, 6690)

    def test_only_the_cap_and_population_change_and_the_previous_recipe_comes_back(self):
        from brass_ai.recovery.config import validate_config
        from brass_ai.rust_backend.lab_teacher_activation import is_on
        current, after = self.current, validate_config(copy.deepcopy(self.after))
        self.assertEqual(sorted(k for k in set(current) | set(after) if current.get(k) != after.get(k)),
                         ['g6690_pool_revision', 'opponent_pool', 'population'])
        pool = after['opponent_pool']
        self.assertEqual([r['max'] for r in pool['max_scored_members']], [18, 24])
        self.assertEqual(pool['evict'], current['opponent_pool']['evict'])  # PL protection kept
        self.assertEqual(after['population'], dict(recent=2, anchors=22)); self.assertEqual(maximum_members(pool), 24)
        self.assertEqual(R.previous(after), current); self.assertTrue(is_on(after))
        self.assertEqual(R.configure(after, 6695), after)  # kept, not re-adopted
        self.assertEqual((R.tag(after), R.summary(after)['from_generation']), ('pool24', 6690))

    def test_refusals(self):
        from brass_ai.recovery.config import validate_config
        with self.assertRaisesRegex(ValueError, 'admission boundary'): R.configure(self.current, 6691)
        with self.assertRaisesRegex(ValueError, '18-member g6430 pool'): R.configure(g6370.configure(recipe(), 6370), 6690)
        for edit in (lambda c: c['opponent_pool']['max_scored_members'][-1].update(max=18),
                     lambda c: c['population'].update(anchors=16),
                     lambda c: c.pop('g6430_pool_revision')):
            bad = copy.deepcopy(self.after); edit(bad)
            with self.assertRaises(ValueError): validate_config(bad)

    def test_transitions_adopt_once_and_keep_it(self):
        from brass_ai.rust_backend.lab_shadow_config import signature_transition
        from test_g6190_restart import signature
        self.assertTrue(signature_transition(signature(self.current), signature(self.after)))
        self.assertTrue(signature_transition(signature(self.after), signature(self.after)))
        self.assertFalse(signature_transition(signature(self.after), signature(self.current)))


class Resize(unittest.TestCase):
    """The trimmed g6430 test pool (3 members, PL protection), raised to 5 (the g6430 fixture, not its tests)."""
    load = trim_tests.Trim.load; finish = trim_tests.Trim.finish; trim = trim_tests.Trim.trim

    def setUp(self):
        trim_tests.Trim.setUp(self)
        config = trim_tests.trimmed_config(self.full['config'])
        self.trimmed, _ = self.trim(self.full, config, None)
        self.wide = copy.deepcopy(config)  # the test pool is below 100k games, so both rows apply here
        for row in self.wide['max_scored_members']: row['max'] = 5

    def test_membership_is_unchanged_and_admissions_evict_nothing_until_full(self):
        before = copy.deepcopy(self.trimmed)
        grown, receipt = D.resize(self.trimmed, self.wide, 100, self.trimmed['games_done'])
        self.assertEqual(self.trimmed, before)  # pure
        self.assertEqual((receipt['contract'], receipt['capacity'], receipt['members']), (D.RESIZE, dict(before=3, after=5), 3))
        self.assertEqual(grown['members'], self.trimmed['members']); self.assertEqual(grown['distinctness'], self.trimmed['distinctness'])
        q.validate_state(grown, self.wide, 100)
        self.assertEqual((receipt['from_digest'], receipt['to_digest']), (q.state_digest(self.trimmed), q.state_digest(grown)))
        again, replayed = D.resize(json.loads(json.dumps(self.trimmed)), self.wide, 100, self.trimmed['games_done'])
        self.assertEqual((q.state_digest(again), replayed), (q.state_digest(grown), receipt))
        pool, event = self.finish(grown, 3., 105, candidate='far')
        self.assertEqual((event['admitted'], event['route'], event['evicted']), (True, 'distinct', None))
        self.assertEqual(len(pool['members']), 4)

    def test_refusals(self):
        games = self.trimmed['games_done']
        narrow = copy.deepcopy(self.wide)
        for row in narrow['max_scored_members']: row['max'] = 2
        with self.assertRaisesRegex(ValueError, 'only raises'): D.resize(self.trimmed, narrow, 100, games)
        with self.assertRaisesRegex(ValueError, 'only raises'): D.resize(self.trimmed, dict(self.wide, uniform_floor=.3), 100, games)
        with self.assertRaisesRegex(ValueError, 'g6430 distinctness pool'): D.resize(self.full, self.wide, 100, games)


if __name__ == '__main__':
    unittest.main()
