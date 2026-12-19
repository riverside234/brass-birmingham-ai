"""g9403 revision: the PPO entropy weight .00064 -> .0005 of every group from the generation after the adoption (a
third coefficient step), over the g8994 recipe; with the same request's soft head weight 3 -> 4.5, the soft block's own
reviewed weight change."""
import copy
import unittest

from brass_ai.recovery import entropy_schedule as S
from brass_ai.recovery import training_revision_g3423 as soft
from brass_ai.recovery import training_revision_g8994 as g8994
from brass_ai.recovery import training_revision_g9403 as R
from brass_ai.recovery.training_revision_g6190 import soft_block_at

import test_g8564_revision as base
import test_g8994_revision as before

AT = 9403
FIRST, SECOND, THIRD = base.AT + 1, before.AT + 1, AT + 1
OLD, MID, NEW = (dict.fromkeys(S.GROUPS, w) for w in (.0008, .00064, .0005))


def state(config, generation=AT, **kwargs):
    return base.state(config, generation, **kwargs)


class Recipe(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        before.Recipe.setUpClass()
        cls.current = before.Recipe.after  # the g8994 recipe (soft weight 3)
        cls.soft45 = soft.set_weight(cls.current, 4.5, AT)  # --soft-policy-weight 4.5 runs first in prepare
        cls.after = R.configure(cls.soft45, state(cls.current))

    def test_only_the_entropy_step_the_soft_weight_and_the_block_change(self):
        from brass_ai.recovery.config import validate_config
        from brass_ai.rust_backend.lab_teacher_activation import is_on
        current, after = self.current, validate_config(copy.deepcopy(self.after))
        self.assertEqual(sorted(k for k in set(current) | set(after) if current.get(k) != after.get(k)),
                         [R.KEY, soft.KEY, 'update'])
        self.assertEqual([k for k in after['update'] if after['update'][k] != current['update'][k]], [S.KEY])
        schedule = after['update'][S.KEY]
        self.assertEqual(schedule[S.CHANGE], dict(contract=S.STEPS_CONTRACT, steps=[
            dict(start_generation=FIRST, final=dict.fromkeys(S.GROUPS, .0008)),
            dict(start_generation=SECOND, final=MID), dict(start_generation=THIRD, final=NEW)]))
        self.assertEqual({k: v for k, v in schedule.items() if k != S.CHANGE},
                         {k: v for k, v in current['update'][S.KEY].items() if k != S.CHANGE})
        block = after[soft.KEY]
        self.assertEqual((block['weight'], block['weight_change']['generation'], block['weight_change']['before']),
                         (4.5, AT, 3.))
        self.assertEqual(soft.previous_settings(block), current[soft.KEY])  # the head's stamp at g9403
        self.assertEqual(soft_block_at(block, AT - 1), current[soft.KEY])
        self.assertEqual(soft_block_at(block, 8136)['weight'], 3.)  # the g8136 restart's check still holds
        self.assertEqual(after['opponent_pool'], current['opponent_pool'])
        self.assertTrue(g8994.readmit_evicted(after))
        self.assertEqual(R.previous(after), self.soft45); self.assertTrue(is_on(after))
        self.assertEqual(R.summary(after)['from_generation'], AT)
        self.assertEqual(R.tag(after), 'entropy00005')
        self.assertEqual(R.configure(after, state(current, AT + 3)), after)  # kept unchanged afterwards
        self.assertEqual(soft.set_weight(after, 4.5, AT + 3), after)  # the run's weight passed again: no change

    def test_the_entropy_weight_steps_again_from_the_next_generation(self):
        new = self.after['update'][S.KEY]
        self.assertEqual([S.weights(new, 100, g) for g in (SECOND - 1, SECOND, AT, THIRD, THIRD + 40)],
                         [OLD, MID, MID, NEW, NEW])
        saved = base.committed(self.current, AT)  # the committed schedule holds g8994's two steps
        self.assertEqual(saved['applied'], MID)
        s = S.restore(self.after, saved, AT)
        self.assertEqual(s['applied'], NEW); self.assertEqual(s['config'], new)
        self.assertEqual({k: s[k] for k in ('progress', 'held', 'insolvency', 'insolvency_steps_applied', 'started_at')},
                         {k: saved[k] for k in ('progress', 'held', 'insolvency', 'insolvency_steps_applied', 'started_at')})
        self.assertEqual(S.restore(self.after, s, AT), s)  # a retry before the first commit
        update = self.after['update']
        self.assertEqual(S.behavior_weights(update, base.Behavior(update, THIRD, 100, NEW)), NEW)
        self.assertEqual(S.behavior_weights(update, base.Behavior(update, AT, 100, MID)), MID)
        later, report = S.advance(s, self.after, generation=THIRD, healthy=True)
        self.assertEqual((report['effective_alpha'], report['next_alpha'], report['reason']), (NEW, NEW, 'complete'))
        change = report[S.CHANGE]
        self.assertEqual((change['active'], change['start_generation'], change['final'], len(change['steps'])),
                         (True, THIRD, NEW, 3))

    def test_the_step_is_prospective_and_earlier_steps_are_kept(self):
        with self.assertRaisesRegex(ValueError, 'prospectively'):
            S.restore(self.after, base.committed(self.current, AT + 1), AT + 1)
        adopted = S.restore(self.after, base.committed(self.current, AT), AT)
        with self.assertRaisesRegex(ValueError, 'silently alter'):
            S.restore(self.current, adopted, AT)  # the step cannot be dropped
        moved = copy.deepcopy(self.after); moved['update'][S.KEY][S.CHANGE]['steps'][1]['start_generation'] += 1
        with self.assertRaisesRegex(ValueError, 'silently alter'):
            S.restore(moved, base.committed(self.current, AT), AT)  # nor g8994's step changed with it

    def test_refusals(self):
        from brass_ai.recovery.config import validate_config
        with self.assertRaisesRegex(ValueError, 'g8994'):
            R.configure(before.Recipe.current, state(before.Recipe.current))
        for edit in (lambda c: c[R.KEY].update(entropy_weight=.00064),
                     lambda c: c[R.KEY].update(from_generation=AT + 1),
                     lambda c: c['update'][S.KEY].update({S.CHANGE: g8994.entropy_change(c, c[g8994.KEY])}),
                     lambda c: c['update'][S.KEY][S.CHANGE]['steps'][2]['final'].update(canal_action=.00064),
                     lambda c: c['update'][S.KEY][S.CHANGE]['steps'].pop(1),
                     lambda c: c.pop(g8994.KEY)):
            bad = copy.deepcopy(self.after); edit(bad)
            with self.assertRaises(ValueError): validate_config(bad)
        with self.assertRaisesRegex(ValueError, 'reviewed soft policy weights'):
            soft.set_weight(self.current, 5.5, AT)

    def test_transitions_adopt_once_and_keep_it(self):
        from brass_ai.rust_backend.lab_shadow_config import signature_transition
        from test_g6190_restart import signature
        self.assertTrue(signature_transition(signature(self.current), signature(self.after)))
        self.assertTrue(signature_transition(signature(self.current), signature(self.soft45)))
        self.assertTrue(signature_transition(signature(self.after), signature(self.after)))
        self.assertFalse(signature_transition(signature(self.after), signature(self.current)))
        self.assertFalse(signature_transition(signature(self.after), signature(self.soft45)))
        changed = copy.deepcopy(self.after); changed['update'][S.KEY][S.CHANGE]['steps'][2]['start_generation'] = AT + 2
        self.assertFalse(signature_transition(signature(self.current), signature(changed)))

    def test_the_wrappers_pass_the_flags(self):
        import ast
        import re
        from pathlib import Path
        from brass_ai.learning.contracts import SOURCE_ROOT
        scripts = Path(SOURCE_ROOT) / 'scripts'
        g6190 = (scripts / 'continue-rust-g6190.py').read_text()
        self.assertEqual(g6190.count("'--entropy-0005'"), 2)
        choices = re.search(r"'--soft-policy-weight', type=float, choices=(\([^)]*\))", g6190).group(1)
        self.assertIn(4.5, ast.literal_eval(choices))
        self.assertIn("'--entropy-0005'", (scripts / 'continue-rust-g1491.py').read_text())
        shadow = (scripts / 'continue-rust-shadow.py').read_text()
        self.assertIn("kwargs['entropy_0005']=True", shadow)
        self.assertLess(shadow.index('g3423.set_weight(config,soft_policy_weight'), shadow.index('g9403.configure(config,state)'))


if __name__ == '__main__':
    unittest.main()
