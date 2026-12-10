"""g10336 revision: the adaptive teacher beta's norm averages keep .95 of their last value per iteration (was .9), over
the g9966 recipe (eta .05)."""
import copy
import unittest

import torch

from brass_ai.recovery import adaptive_teacher_beta as adaptive
from brass_ai.recovery import training_revision_g10336 as R
from brass_ai.recovery import training_revision_g9966 as g9966
from brass_ai.recovery.teacher_term import TeacherTerm

import test_g9680_revision as older
import test_g9966_revision as before

AT = 10336


def state(config, generation=AT, **kwargs):
    return before.state(config, generation, **kwargs)


class Recipe(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        before.Recipe.setUpClass()
        cls.current = before.Recipe.after  # the g9966 recipe (eta .05)
        cls.after = R.configure(cls.current, state(cls.current))

    def test_only_the_block_changes_and_rho_reads_095(self):
        from brass_ai.recovery.config import validate_config
        current, after = self.current, validate_config(copy.deepcopy(self.after))
        self.assertEqual(sorted(k for k in set(current) | set(after) if current.get(k) != after.get(k)), [R.KEY])
        self.assertEqual(after[R.KEY], dict(contract=R.CONTRACT, teacher_beta_rho=.95, from_generation=AT))
        self.assertEqual(after['teacher_phase'][adaptive.KEY], adaptive.settings())  # the reviewed controller stays
        self.assertEqual((R.teacher_beta_rho(current), R.teacher_beta_rho(after)), (.9, .95))
        self.assertEqual(g9966.teacher_beta_eta(after), .05)
        self.assertEqual(R.previous(after), current)
        self.assertEqual((R.tag(after), R.tag(current)), ('betarho095', 'none'))
        self.assertEqual(R.configure(after, state(current, AT + 20)), after)  # kept unchanged afterwards

    def test_the_teacher_term_uses_rho_and_eta(self):
        phase = copy.deepcopy(self.after['teacher_phase'])
        target = phase['term']['share_target']
        controller = dict(beta=.0236, actor_ema=3.07, teacher_ema=8.56, updates=5362, basis=[target, None, None])
        saved = dict(beta=.0236, calibrated=True, **{adaptive.KEY: copy.deepcopy(controller)})
        for config, rho in ((self.current, .9), (self.after, .95)):
            term = TeacherTerm(torch.nn.Linear(1, 1), phase, [], seed=7, generation=AT + 1, state=copy.deepcopy(saved),
                               beta_eta=g9966.teacher_beta_eta(config), beta_rho=R.teacher_beta_rho(config))
            self.assertEqual(term.adaptive, controller)  # the saved controller resumes as it is
            term.steps = [dict(actor_norm=3.28, raw_teacher_norm=9.24)]
            term.finish_beta()
            actor, teacher = rho * 3.07 + (1 - rho) * 3.28, rho * 8.56 + (1 - rho) * 9.24
            self.assertAlmostEqual(term.adaptive['actor_ema'], actor, places=12)
            self.assertAlmostEqual(term.adaptive['teacher_ema'], teacher, places=12)
            self.assertAlmostEqual(term.beta, .95 * .0236 + .05 * target / ((teacher + adaptive.EPSILON) / actor), places=12)
            report = term.beta_report[adaptive.KEY]
            self.assertEqual((report['eta'], report['rho']), (.05, rho))
        for rho in (.5, 1., 1.1):
            with self.assertRaises(ValueError): adaptive.advance(controller, 3.28, 9.24, target, rho=rho)

    def test_refusals(self):
        from brass_ai.recovery.config import validate_config
        with self.assertRaisesRegex(ValueError, 'g9966'):
            R.configure(older.Recipe.after, state(older.Recipe.after))
        for edit in (lambda c: c[R.KEY].update(teacher_beta_rho=.9),
                     lambda c: c[R.KEY].update(from_generation=str(AT)),
                     lambda c: c[R.KEY].pop('contract'),
                     lambda c: c.pop(g9966.KEY),
                     lambda c: c['teacher_phase'][adaptive.KEY].update(rho=.95)):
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
        self.assertEqual((scripts / 'continue-rust-g6190.py').read_text().count("'--teacher-beta-rho-095'"), 2)
        self.assertIn("'--teacher-beta-rho-095'", (scripts / 'continue-rust-g1491.py').read_text())
        shadow = (scripts / 'continue-rust-shadow.py').read_text()
        self.assertIn("kwargs['teacher_beta_rho_095']=True", shadow)
        self.assertLess(shadow.index('g9966.configure(config,state)'), shadow.index('g10336.configure(config,state)'))


if __name__ == '__main__':
    unittest.main()
