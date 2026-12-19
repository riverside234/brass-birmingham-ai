"""Soft policy weight 5 -> 4.5 at g13414 (the user's request): 4.5 was the weight of the g10336 stage, so the plain
tag would name that stage's recipe file ('Existing shadow config differs'); a returning weight names its change."""
import unittest

from brass_ai.recovery import training_revision_g3423 as soft

import test_g10336_revision as before


class ReturningWeight(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        before.Recipe.setUpClass()
        cls.g10336 = before.Recipe.after
        cls.g12582 = soft.set_weight(soft.set_weight(cls.g10336, 4, 12002), 5, 12582)
        cls.g13414 = soft.set_weight(cls.g12582, 4.5, 13414)

    def test_the_returning_weight_gets_its_own_file_name(self):
        self.assertEqual(self.g10336[soft.KEY]['weight'], 4.5)
        self.assertEqual(soft.tag(self.g10336), 'soft-t4-w4.5-s1')
        self.assertEqual(soft.tag(self.g13414), 'soft-t4-w4.5-g13414-s1')

    def test_first_time_weights_keep_the_plain_name(self):
        self.assertEqual(soft.tag(self.g12582), 'soft-t4-w5-s1')  # the stage the run is on keeps its file
        self.assertEqual(soft.tag(soft.set_weight(self.g12582, 16, 13414)), 'soft-t4-w16-s1')


if __name__ == '__main__':
    unittest.main()
