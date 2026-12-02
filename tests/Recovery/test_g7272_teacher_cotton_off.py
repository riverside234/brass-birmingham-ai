"""g7272 teacher cotton off: the recipe block on the g7119 restart, the teacher's planned tables (none with cotton,
training or held-out; every other job unchanged), the kept buffer identity, and the reviewed transition."""
import copy
import unittest

from brass_ai.recovery import teacher_cotton as C
from brass_ai.recovery import training_revision_g1491 as g1491
from brass_ai.recovery import training_revision_g7119 as g7119
from brass_ai.recovery import training_revision_g7272 as R

from test_g7119_restart import SOURCE, current_recipe


def restarted():
    return g7119.configure(current_recipe(), 7119, source=SOURCE)


class Recipe(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.current = restarted(); cls.after = R.configure(cls.current, 7272)

    def test_only_the_block_changes_and_the_labels_and_beta_stay(self):
        from brass_ai.recovery.config import validate_config
        from brass_ai.recovery.teacher_phase_config import buffer_identity
        from brass_ai.rust_backend.lab_teacher_activation import is_on
        after = validate_config(copy.deepcopy(self.after))
        self.assertEqual(sorted(k for k in set(self.current) | set(after) if self.current.get(k) != after.get(k)),
                         [R.KEY])
        self.assertEqual(R.summary(after), dict(contract='training-revision-g7272/1.0.0',
                                                teacher_cotton_tables=dict(train=0, heldout=0), from_generation=7272))
        self.assertEqual(buffer_identity(after), buffer_identity(self.current))  # labels and beta kept
        self.assertEqual(R.previous(after), self.current); self.assertTrue(is_on(after))
        self.assertEqual(R.configure(after, 7280), after)  # kept, not moved
        self.assertEqual((R.no_cotton_tables(self.current), R.no_cotton_tables(after)), (False, True))
        self.assertEqual(R.tag(after), 'teachercotton0')

    def test_refusals(self):
        from brass_ai.recovery.config import validate_config
        with self.assertRaisesRegex(ValueError, 'g7119'): R.configure(current_recipe(), 7272)
        bad = copy.deepcopy(current_recipe()); bad[R.KEY] = copy.deepcopy(self.after[R.KEY])
        with self.assertRaisesRegex(ValueError, 'g7119'): validate_config(bad)
        for edit in (lambda b: b['teacher_cotton_tables'].update(heldout=1), lambda b: b.update(from_generation='7272'),
                     lambda b: b.update(extra=1)):
            bad = copy.deepcopy(self.after); edit(bad[R.KEY])
            with self.assertRaises(ValueError): validate_config(bad)

    def test_the_transition_adopts_and_keeps_the_block_forward_only(self):
        from brass_ai.rust_backend.lab_shadow_config import signature_transition
        from test_g6190_restart import signature
        self.assertTrue(signature_transition(signature(self.current), signature(self.after)))
        self.assertTrue(signature_transition(signature(self.after), signature(self.after)))
        self.assertFalse(signature_transition(signature(self.after), signature(self.current)))
        moved = copy.deepcopy(self.after); moved[R.KEY]['from_generation'] = 7280
        self.assertFalse(signature_transition(signature(self.after), signature(moved)))


class Tables(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.current = restarted(); cls.after = R.configure(cls.current, 7272)

    def plan(self, config, generation):
        from brass_ai.recovery.teacher_phase import plan_jobs
        state = dict(iteration=generation, signature=dict(config=config), search_value=dict(stage='C', w=1.))
        return plan_jobs(config, state, model_id='m' * 64, export_hash='e' * 64, epoch=generation, ready=True)

    def test_no_cotton_table_and_every_other_job_unchanged(self):
        from brass_ai.recovery.training_revision_g3270 import tables
        counts = tables(self.after)
        seen = dict(train=0, heldout=0)
        for generation in range(7272, 7282):
            before, cursor = self.plan(self.current, generation)
            after, after_cursor = self.plan(self.after, generation)
            self.assertEqual((len(after), after_cursor), (len(before), cursor))  # same tables, same seed stream
            self.assertFalse(any(C.enabled(job) for job in after))
            for old, new in zip(before, after, strict=True):
                g1491.validate_job(new)
                self.assertEqual((old['split'], old['seed']), (new['split'], new['seed']))
                if C.enabled(old): seen[old['split']] += 1
                else: self.assertEqual(new, old)  # the other 9 in 10 are the very same jobs
        # The g7119 plan had 1 in 10 of each over these ten iterations (on the lab 50 of 500 and 4 of 40).
        self.assertEqual(seen, dict(train=counts['train'], heldout=counts['held_out']))


if __name__ == '__main__':
    unittest.main()
