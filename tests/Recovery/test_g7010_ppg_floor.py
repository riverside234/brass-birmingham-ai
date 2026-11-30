"""g7010 PPG floor revision: value_phase.beta_clone_min .125 -> .25, and the restored beta set to .25 once."""
import copy
import tempfile
import unittest
from pathlib import Path

import torch

from brass_ai.learning.contracts import SOURCE_ROOT
from brass_ai.recovery import ppg_g210 as P
from brass_ai.recovery import training_revision_g6806 as g6806
from brass_ai.recovery import training_revision_g7010 as R

import test_g6806_ppg_floor as eighth


def current_recipe():
    """The g6190 run's recipe shape at g7010 (g6806's .125 floor on the g6670 revision and the pool revisions)."""
    return g6806.configure(eighth.current_recipe(), 6806)


class Recipe(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.current = current_recipe(); cls.after = R.configure(cls.current, 7010)

    def test_only_the_ppg_floor_changes_and_the_previous_recipe_comes_back(self):
        from brass_ai.recovery.config import validate_config
        from brass_ai.rust_backend.lab_teacher_activation import is_on
        current, after = self.current, validate_config(copy.deepcopy(self.after))
        self.assertEqual(sorted(k for k in set(current) | set(after) if current.get(k) != after.get(k)),
                         ['g7010_ppg_floor_revision', 'value_phase'])
        self.assertEqual({k for k in current['value_phase'] if current['value_phase'][k] != after['value_phase'][k]},
                         {'beta_clone_min'})
        self.assertEqual((current['value_phase']['beta_clone_min'], after['value_phase']['beta_clone_min']), (.125, .25))
        self.assertEqual(R.previous(after), current); self.assertTrue(is_on(after)); self.assertTrue(R.raises_ppg_floor(after))
        self.assertFalse(g6806.lowers_ppg_floor(after))
        self.assertEqual(R.configure(after, 7015), after)  # kept, not re-adopted
        self.assertEqual((R.tag(after), R.summary(after)['from_generation']), ('ppgfloor025', 7010))

    def test_refusals(self):
        from brass_ai.recovery.config import validate_config
        with self.assertRaisesRegex(ValueError, '.125 PPG floor'): R.configure(eighth.current_recipe(), 7010)
        for edit in (lambda c: c['value_phase'].update(beta_clone_min=.125), lambda c: c.pop('g6806_ppg_floor_revision')):
            bad = copy.deepcopy(self.after); edit(bad)
            with self.assertRaises(ValueError): validate_config(bad)

    def test_transitions_adopt_once_and_keep_it(self):
        from brass_ai.rust_backend.lab_shadow_config import signature_transition
        from test_g6190_restart import signature
        self.assertTrue(signature_transition(signature(self.current), signature(self.after)))
        self.assertTrue(signature_transition(signature(self.after), signature(self.after)))
        self.assertFalse(signature_transition(signature(self.after), signature(self.current)))


class Restore(unittest.TestCase):
    @classmethod
    def setUpClass(cls): torch.set_num_threads(2)

    def test_the_first_resume_sets_beta_to_a_quarter_and_keeps_the_trips(self):
        from brass_ai.recovery.actor_value import TrainingPhases, KEY
        from test_gae_value_phase import finish
        from test_ppg_g210 import config, prepare
        from test_value_buffer import commit
        m, _, c = config()
        c['value_phase'] = dict(P.KL_STOP_DEFAULT, max_epochs=1, batch_size=4, clone_rows=64, clone_batch_size=8,
                                beta_clone_min=.125)
        recipe = R.configure(current_recipe(), 7010)
        c[g6806.KEY] = dict(recipe[g6806.KEY], from_generation=0)  # the run carries g6806 (and g6670) already
        high = copy.deepcopy(c); high['value_phase']['beta_clone_min'] = .25
        high[R.KEY] = dict(recipe[R.KEY], from_generation=1)
        update = dict(categorical_probe=dict(categorical_kl=0.), controller_warmup_done=True, optimizer_steps=1, kl_early_stop=False, gae={})
        with tempfile.TemporaryDirectory(dir=SOURCE_ROOT / 'artifacts') as tmp:
            run = Path(tmp); p = TrainingPhases(m, c, root=SOURCE_ROOT, run=run)
            prepare(m, p, 1); p.fit(m); finish(p, update, 1)
            p.beta = .125; payload = p.payload(); commit(run, p, 1)
            q = TrainingPhases(m, high, raw=dict(training={KEY: payload}), generation=1, root=SOURCE_ROOT, run=run)
            migration = q.ppg_schedule_migration
            self.assertEqual((q.beta, q.trips), (.25, p.trips))
            self.assertEqual((migration['contract'], migration['beta_before'], migration['beta_after']), (R.FLOOR_MIGRATION, .125, .25))
            kept = TrainingPhases(m, c, raw=dict(training={KEY: payload}), generation=1, root=SOURCE_ROOT, run=run)
            self.assertEqual(kept.beta, .125)  # without the revision nothing changes
            above = dict(payload, beta_clone=1.)  # the hot fix sets .25 from any restored beta
            self.assertEqual(TrainingPhases(m, high, raw=dict(training={KEY: above}), generation=1, root=SOURCE_ROOT, run=run).beta, .25)

    def test_beta_halves_only_down_to_a_quarter(self):
        options = dict(P.KL_STOP_DEFAULT, max_epochs=1, beta_clone_min=.25)
        clean = dict(kl_guard_tripped=False, optimizer_steps=16, probe_kl=.0001)
        self.assertEqual(P.beta_after_phase(.5, [], clean, options)[0], .25)
        self.assertEqual(P.beta_after_phase(.25, [], clean, options)[2]['reason'], 'at_minimum')


if __name__ == '__main__':
    unittest.main()
