"""Soft policy head weight 5 x beta (the user's request at g12582): 5 is a reviewed weight, set by the soft block's own
--soft-policy-weight change over the g10336 recipe (soft weight 4 from g12002)."""
import ast
import copy
import re
import unittest
from pathlib import Path

from brass_ai.learning.contracts import SOURCE_ROOT
from brass_ai.recovery import training_revision_g3423 as soft

import test_g10336_revision as before

AT = 12582


class Weight5(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        before.Recipe.setUpClass()
        cls.current = soft.set_weight(before.Recipe.after, 4, 12002)  # the run's weight since g12002
        cls.after = soft.set_weight(cls.current, 5, AT)

    def test_only_the_soft_weight_changes(self):
        from brass_ai.recovery.config import validate_config
        current, after = self.current, validate_config(copy.deepcopy(self.after))
        self.assertIn(5., soft.WEIGHTS)
        self.assertEqual(sorted(k for k in set(current) | set(after) if current.get(k) != after.get(k)), [soft.KEY])
        block = after[soft.KEY]
        self.assertEqual((block['weight'], block['weight_change']['generation'], block['weight_change']['before']),
                         (5., AT, 4.))
        self.assertEqual(soft.previous_settings(block), current[soft.KEY])  # the head's committed stamp before
        self.assertEqual(soft.set_weight(after, 5, AT + 3), after)  # the run's weight passed again: no change
        with self.assertRaises(ValueError): soft.set_weight(after, 5.5, AT + 3)

    def test_the_transition_is_accepted_once(self):
        from brass_ai.rust_backend.lab_shadow_config import signature_transition
        from test_g6190_restart import signature
        self.assertTrue(signature_transition(signature(self.current), signature(self.after)))
        self.assertTrue(signature_transition(signature(self.after), signature(self.after)))

    def test_the_wrappers_accept_5(self):
        scripts = Path(SOURCE_ROOT) / 'scripts'
        for name in ('continue-rust-g6190.py', 'continue-rust-g1491.py', 'continue-rust-g4970.py'):
            text = (scripts / name).read_text()
            choices = re.search(r"'--soft-policy-weight', type=float, choices=(\([^)]*\))", text).group(1)
            self.assertEqual(ast.literal_eval(choices), soft.WEIGHTS, name)


if __name__ == '__main__':
    unittest.main()
