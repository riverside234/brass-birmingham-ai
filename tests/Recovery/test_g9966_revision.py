"""g9966 revision: the adaptive teacher beta steps .05 of the way to its desired value per iteration (was .1), over the
g9680 recipe."""
import copy
import unittest

import torch

from brass_ai.recovery import adaptive_teacher_beta as adaptive
from brass_ai.recovery import training_revision_g9966 as R
from brass_ai.recovery.teacher_term import TeacherTerm

import test_g9680_revision as before
import test_g9403_revision as older

AT = 9966


def state(config, generation=AT, **kwargs):
    return before.state(config, generation, **kwargs)


class Recipe(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        before.Recipe.setUpClass()
        cls.current = before.Recipe.after  # the g9680 recipe (PL 80 checkpoints, 192-game slots, 12 opponents)
        cls.after = R.configure(cls.current, state(cls.current))

    def test_only_the_block_changes_and_eta_reads_05(self):
        from brass_ai.recovery.config import validate_config
        current, after = self.current, validate_config(copy.deepcopy(self.after))
        self.assertEqual(sorted(k for k in set(current) | set(after) if current.get(k) != after.get(k)), [R.KEY])
        self.assertEqual(after[R.KEY], dict(contract=R.CONTRACT, teacher_beta_eta=.05, from_generation=AT))
        self.assertEqual(after['teacher_phase'][adaptive.KEY], adaptive.settings())  # the reviewed controller stays
        self.assertEqual((R.teacher_beta_eta(current), R.teacher_beta_eta(after)), (.1, .05))
        self.assertEqual(R.previous(after), current)
        self.assertEqual((R.tag(after), R.tag(current)), ('betaeta005', 'none'))
        self.assertEqual(R.configure(after, state(current, AT + 20)), after)  # kept unchanged afterwards

    def test_the_controller_steps_half_as_far(self):
        saved = dict(beta=.0247, actor_ema=3.04, teacher_ema=8.0, updates=4992, basis=[.065, None, None])
        desired = .065 / ((7.3 * .1 + 8.0 * .9 + adaptive.EPSILON) / (2.91 * .1 + 3.04 * .9))
        reviewed = adaptive.advance(saved, 2.91, 7.3, .065)
        revised = adaptive.advance(saved, 2.91, 7.3, .065, eta=.05)
        self.assertAlmostEqual(reviewed['beta'], .9 * .0247 + .1 * desired, places=12)
        self.assertAlmostEqual(revised['beta'], .95 * .0247 + .05 * desired, places=12)
        self.assertAlmostEqual(revised['beta'] - saved['beta'], (reviewed['beta'] - saved['beta']) / 2, places=12)
        self.assertEqual({k: revised[k] for k in ('actor_ema', 'teacher_ema', 'updates')},
                         {k: reviewed[k] for k in ('actor_ema', 'teacher_ema', 'updates')})  # rho .9 unchanged
        for eta in (0, .2, -.05):
            with self.assertRaises(ValueError): adaptive.advance(saved, 2.91, 7.3, .065, eta=eta)

    def test_the_teacher_term_uses_the_step(self):
        phase = copy.deepcopy(self.after['teacher_phase'])
        controller = dict(beta=.0247, actor_ema=3.04, teacher_ema=8.0, updates=4992,
                          basis=[phase['term']['share_target'], None, None])
        model = torch.nn.Linear(1, 1)

        def run(eta):
            saved = dict(beta=.0247, calibrated=True, **{adaptive.KEY: copy.deepcopy(controller)})
            term = TeacherTerm(model, phase, [], seed=7, generation=AT + 1, state=saved, beta_eta=eta)
            self.assertEqual(term.adaptive, controller)  # the saved controller resumes as it is
            term.steps = [dict(actor_norm=2.91, raw_teacher_norm=7.3)]
            term.finish_beta()
            return term

        reviewed, revised = run(None), run(R.teacher_beta_eta(self.after))
        self.assertEqual((reviewed.beta_eta, revised.beta_eta), (.1, .05))
        self.assertEqual((reviewed.beta_report[adaptive.KEY]['eta'], revised.beta_report[adaptive.KEY]['eta']), (.1, .05))
        self.assertAlmostEqual(revised.beta - .0247, (reviewed.beta - .0247) / 2, places=12)

    def test_refusals(self):
        from brass_ai.recovery.config import validate_config
        with self.assertRaisesRegex(ValueError, 'g9680'):
            R.configure(older.Recipe.after, state(older.Recipe.after))
        off = copy.deepcopy(self.current); off['teacher_phase'].pop(adaptive.KEY)
        with self.assertRaisesRegex(ValueError, 'g9680'):
            R.configure(off, state(self.current))
        for edit in (lambda c: c[R.KEY].update(teacher_beta_eta=.1),
                     lambda c: c[R.KEY].update(teacher_beta_eta=.025),
                     lambda c: c[R.KEY].update(from_generation=str(AT)),
                     lambda c: c[R.KEY].pop('contract'),
                     lambda c: c['teacher_phase'][adaptive.KEY].update(eta=.05),
                     lambda c: c['teacher_phase'].pop(adaptive.KEY)):
            bad = copy.deepcopy(self.after); edit(bad)
            with self.assertRaises(ValueError): validate_config(bad)

    def test_transitions_adopt_once_and_keep_it(self):
        from brass_ai.rust_backend.lab_shadow_config import signature_transition
        from test_g6190_restart import signature
        self.assertTrue(signature_transition(signature(self.current), signature(self.after)))
        self.assertTrue(signature_transition(signature(self.after), signature(self.after)))
        self.assertFalse(signature_transition(signature(self.after), signature(self.current)))
        moved = copy.deepcopy(self.after); moved[R.KEY]['from_generation'] = AT + 20
        self.assertFalse(signature_transition(signature(self.after), signature(moved)))

    def test_the_wrappers_pass_the_flag(self):
        from pathlib import Path
        from brass_ai.learning.contracts import SOURCE_ROOT
        scripts = Path(SOURCE_ROOT) / 'scripts'
        self.assertEqual((scripts / 'continue-rust-g6190.py').read_text().count("'--teacher-beta-eta-005'"), 2)
        self.assertIn("'--teacher-beta-eta-005'", (scripts / 'continue-rust-g1491.py').read_text())
        shadow = (scripts / 'continue-rust-shadow.py').read_text()
        self.assertIn("kwargs['teacher_beta_eta_005']=True", shadow)
        self.assertLess(shadow.index('g9680.configure(config,state)'), shadow.index('g9966.configure(config,state)'))


if __name__ == '__main__':
    unittest.main()
