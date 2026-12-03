"""g7979 PPG floor revision: value_phase.beta_clone_min .125 -> .1875, and the restored beta set to .1875 once."""
import copy
import tempfile
import unittest
from pathlib import Path

import torch

from brass_ai.learning.contracts import SOURCE_ROOT
from brass_ai.recovery import ppg_g210 as P
from brass_ai.recovery import training_revision_g3658 as g3658
from brass_ai.recovery import training_revision_g7770 as g7770
from brass_ai.recovery import training_revision_g7979 as R

import test_g7770_ppg_revision as eighth


def current_recipe():
    """The g6190 run's recipe shape at g7979: g7770's .125 floor and PPG clip 2.4 on g7272 and the g7119 restart."""
    return g7770.configure(eighth.current_recipe(), 7770, gradient_norms=eighth.NORMS)


class Recipe(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.current = current_recipe(); cls.after = R.configure(cls.current, 7979)

    def test_only_the_ppg_floor_changes_and_the_previous_recipe_comes_back(self):
        from brass_ai.recovery.config import validate_config
        from brass_ai.rust_backend.lab_teacher_activation import is_on
        current, after = self.current, validate_config(copy.deepcopy(self.after))
        self.assertEqual(sorted(k for k in set(current) | set(after) if current.get(k) != after.get(k)),
                         [R.KEY, 'value_phase'])
        self.assertEqual({k for k in current['value_phase'] if current['value_phase'][k] != after['value_phase'][k]},
                         {'beta_clone_min'})
        self.assertEqual((current['value_phase']['beta_clone_min'], after['value_phase']['beta_clone_min']), (.125, .1875))
        P.validate(after['value_phase'])  # a reviewed PPG option value
        self.assertEqual(g7770.ppg_grad_clip(after), 2.4)  # the clip stays
        self.assertEqual(R.previous(after), current); self.assertTrue(is_on(after)); self.assertTrue(R.raises_ppg_floor(after))
        self.assertFalse(g7770.lowers_ppg_floor(after))
        self.assertTrue(g3658.applied(current) and g3658.applied(after))  # the floor lineage stays on
        self.assertEqual(g3658.previous(after)['value_phase']['beta_clone_min'], .25)
        self.assertEqual(R.configure(after, 7985), after)  # kept, not re-adopted
        self.assertEqual((R.tag(after), R.summary(after)['from_generation']), ('ppgfloor01875', 7979))

    def test_refusals(self):
        from brass_ai.recovery.config import validate_config
        with self.assertRaisesRegex(ValueError, '.125 PPG floor'): R.configure(eighth.current_recipe(), 7979)
        for edit in (lambda c: c['value_phase'].update(beta_clone_min=.125), lambda c: c.pop(g7770.KEY),
                     lambda c: c[R.KEY].update(ppg_beta_floor=.25)):
            bad = copy.deepcopy(self.after); edit(bad)
            with self.assertRaises(ValueError): validate_config(bad)
        bad = copy.deepcopy(self.current); bad['value_phase']['beta_clone_min'] = .1875  # not without the revision
        with self.assertRaises(ValueError): validate_config(bad)

    def test_transitions_adopt_once_and_keep_it(self):
        from brass_ai.rust_backend.lab_shadow_config import signature_transition
        signature = eighth.signature
        self.assertTrue(signature_transition(signature(self.current), signature(self.after)))
        self.assertTrue(signature_transition(signature(self.after), signature(self.after)))
        self.assertFalse(signature_transition(signature(self.after), signature(self.current)))


class Restore(unittest.TestCase):
    @classmethod
    def setUpClass(cls): torch.set_num_threads(2)

    def test_the_first_resume_sets_beta_to_three_sixteenths_and_keeps_the_trips(self):
        from brass_ai.recovery.actor_value import TrainingPhases, KEY
        from test_gae_value_phase import finish
        from test_ppg_g210 import config, prepare
        from test_value_buffer import commit
        m, _, c = config()
        c['value_phase'] = dict(P.KL_STOP_DEFAULT, max_epochs=1, batch_size=4, clone_rows=64, clone_batch_size=8,
                                beta_clone_min=.125)
        recipe = R.configure(current_recipe(), 7979)
        high = copy.deepcopy(c); high['value_phase']['beta_clone_min'] = .1875
        high[R.KEY] = dict(recipe[R.KEY], from_generation=1)
        update = dict(categorical_probe=dict(categorical_kl=0.), controller_warmup_done=True, optimizer_steps=1, kl_early_stop=False, gae={})
        with tempfile.TemporaryDirectory(dir=SOURCE_ROOT / 'artifacts') as tmp:
            run = Path(tmp); p = TrainingPhases(m, c, root=SOURCE_ROOT, run=run)
            prepare(m, p, 1); p.fit(m); finish(p, update, 1)
            p.beta = .125; payload = p.payload(); commit(run, p, 1)
            q = TrainingPhases(m, high, raw=dict(training={KEY: payload}), generation=1, root=SOURCE_ROOT, run=run)
            migration = q.ppg_schedule_migration
            self.assertEqual((q.beta, q.trips), (.1875, p.trips))
            self.assertEqual((migration['contract'], migration['beta_before'], migration['beta_after']), (R.FLOOR_MIGRATION, .125, .1875))
            kept = TrainingPhases(m, c, raw=dict(training={KEY: payload}), generation=1, root=SOURCE_ROOT, run=run)
            self.assertEqual(kept.beta, .125)  # without the revision nothing changes
            above = dict(payload, beta_clone=1.)  # the hot fix sets .1875 from any restored beta
            self.assertEqual(TrainingPhases(m, high, raw=dict(training={KEY: above}), generation=1, root=SOURCE_ROOT, run=run).beta, .1875)

    def test_beta_halves_only_down_to_three_sixteenths(self):
        options = dict(P.KL_STOP_DEFAULT, max_epochs=1, beta_clone_min=.1875)
        clean = dict(kl_guard_tripped=False, optimizer_steps=16, probe_kl=.0001)
        self.assertEqual(P.beta_after_phase(.375, [], clean, options)[0], .1875)
        self.assertEqual(P.beta_after_phase(.28125, [], clean, options)[0], .1875)  # after one early trip
        self.assertEqual(P.beta_after_phase(.1875, [], clean, options)[2]['reason'], 'at_minimum')


if __name__ == '__main__':
    unittest.main()
