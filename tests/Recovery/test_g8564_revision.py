"""g8564 revision: the PPG clip 3.1 -> 3.0 with the PPG Adam kept, and the PPO entropy weight .001 -> .0008 of every
group from the generation after the adoption (entropy_schedule's coefficient_change), over the g8136 restart's recipe."""
import copy
import unittest

from brass_ai.recovery import entropy_schedule as S
from brass_ai.recovery import training_revision_g8136 as g8136
from brass_ai.recovery import training_revision_g8564 as R

import test_g8136_restart as restart

AT = 8564
OLD, NEW = dict.fromkeys(S.GROUPS, .001), dict.fromkeys(S.GROUPS, .0008)


def committed(config, generation, progress=None):
    """The run's committed entropy schedule at `generation`: the anneal complete (or at `progress`), no step waiting."""
    c = config['update'][S.KEY]
    return S.seal(dict(contract=S.STATE, config=copy.deepcopy(c), started_at=c['start_generation'],
                       progress=c['ramp_iterations'] if progress is None else progress, held=0,
                       last_generation=generation, insolvency=copy.deepcopy(config['insolvency']),
                       insolvency_steps_applied=S.step_count(c, config['insolvency']), reset_count=0))


def state(config, generation=AT, **kwargs):
    return dict(iteration=generation, exploration={S.KEY: committed(config, generation, **kwargs)})


class Behavior:
    def __init__(self, update, generation, progress, alphas):
        setattr(self, S.KEY, dict(contract=update[S.KEY]['contract'], config_id=S.digest(update[S.KEY]),
                                  generation=generation, progress=progress, alphas=alphas))
        self.entropy_alphas = alphas


class Recipe(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.current = g8136.configure(restart.current_recipe(), 8136, source=restart.SOURCE)
        cls.after = R.configure(cls.current, state(cls.current))

    def test_only_the_entropy_change_and_the_block_change_and_the_previous_recipe_comes_back(self):
        from brass_ai.recovery.config import validate_config
        from brass_ai.recovery.teacher_phase_config import buffer_identity
        from brass_ai.rust_backend.lab_teacher_activation import is_on
        current, after = self.current, validate_config(copy.deepcopy(self.after))
        self.assertEqual(sorted(k for k in set(current) | set(after) if current.get(k) != after.get(k)), [R.KEY, 'update'])
        self.assertEqual([k for k in after['update'] if after['update'][k] != current['update'][k]], [S.KEY])
        schedule = after['update'][S.KEY]
        self.assertEqual(schedule[S.CHANGE], dict(contract=S.CHANGE_CONTRACT, start_generation=AT + 1, final=NEW))
        self.assertEqual({k: v for k, v in schedule.items() if k != S.CHANGE}, current['update'][S.KEY])
        self.assertEqual((after['update']['entropy_weight'], after['update']['fixed_entropy']),
                         (current['update']['entropy_weight'], current['update']['fixed_entropy']))  # the .005 preset
        self.assertEqual((R.ppg_grad_clip(current), R.ppg_grad_clip(after), g8136.ppg_grad_clip(after)), (3.1, 3., 3.1))
        self.assertEqual(after['value_phase'], current['value_phase'])
        self.assertEqual(after['soft_policy'], current['soft_policy'])
        self.assertEqual(buffer_identity(after), buffer_identity(current))
        self.assertEqual(R.previous(after), current); self.assertTrue(is_on(after))
        self.assertEqual(R.summary(after)['from_generation'], AT)
        self.assertEqual(R.tag(after), 'ppgclip30-entropy00008')
        self.assertEqual(R.configure(after, state(current, AT + 3)), after)  # kept unchanged afterwards

    def test_the_ppg_phase_reads_the_new_clip_and_the_ppg_adam_is_not_rescaled(self):
        import inspect
        from brass_ai.recovery import ppg_g210
        from brass_ai.recovery.training_revision_g6190 import fresh_adam_receipts
        self.assertIn('training_revision_g8564 import ppg_grad_clip', inspect.getsource(ppg_g210.fit))
        self.assertNotIn('g8564', inspect.getsource(ppg_g210.initialize))  # no one-time moment rescale
        before, receipts = fresh_adam_receipts(self.current, AT + 1), fresh_adam_receipts(self.after, AT + 1)
        self.assertEqual({k: set(v) for k, v in receipts.items()}, {k: set(v) for k, v in before.items()})
        self.assertEqual({r['clip'] for r in receipts['ppg'].values()}, {3.})  # a later restart's new PPG Adam

    def test_the_entropy_weight_changes_from_the_next_generation(self):
        old, new = self.current['update'][S.KEY], self.after['update'][S.KEY]
        self.assertEqual([S.weights(new, 100, g) for g in (AT, AT + 1, AT + 40)], [OLD, NEW, NEW])
        self.assertEqual(S.weights(old, 100, AT + 1), OLD)
        saved = committed(self.current, AT)
        s = S.restore(self.after, saved, AT)
        self.assertEqual(s['applied'], NEW); self.assertEqual(s['config'], new)
        self.assertEqual({k: s[k] for k in ('progress', 'held', 'insolvency', 'insolvency_steps_applied', 'started_at')},
                         {k: saved[k] for k in ('progress', 'held', 'insolvency', 'insolvency_steps_applied', 'started_at')})
        self.assertEqual(S.restore(self.after, s, AT), s)  # a retry before the first commit
        # The first iteration after the adoption trains with .0008; one collected before it still checks at .001.
        self.assertEqual(S.behavior_weights(self.after['update'], Behavior(self.after['update'], AT + 1, 100, NEW)), NEW)
        self.assertEqual(S.behavior_weights(self.after['update'], Behavior(self.after['update'], AT, 100, OLD)), OLD)
        with self.assertRaisesRegex(ValueError, 'differ'):
            S.behavior_weights(self.after['update'], Behavior(self.after['update'], AT + 1, 100, OLD))
        later, report = S.advance(s, self.after, generation=AT + 1, healthy=True)
        self.assertEqual((report['effective_alpha'], report['next_alpha'], report['reason']), (NEW, NEW, 'complete'))
        self.assertEqual(report[S.CHANGE]['active'], True); self.assertEqual(later['progress'], 100)

    def test_the_change_is_prospective_after_the_completed_anneal_and_is_kept(self):
        with self.assertRaisesRegex(ValueError, 'prospectively'):
            S.restore(self.after, committed(self.current, AT, progress=99), AT)
        with self.assertRaisesRegex(ValueError, 'prospectively'):
            S.restore(self.after, committed(self.current, AT + 1), AT + 1)
        adopted = S.restore(self.after, committed(self.current, AT), AT)
        with self.assertRaisesRegex(ValueError, 'silently alter'):
            S.restore(self.current, adopted, AT)
        with self.assertRaisesRegex(ValueError, 'prospectively'):
            R.configure(self.current, state(self.current, progress=99))

    def test_refusals(self):
        from brass_ai.recovery.config import validate_config
        with self.assertRaisesRegex(ValueError, 'g8136'): R.configure(restart.current_recipe(), state(self.current))
        for edit in (lambda c: c[R.KEY].update(ppg_grad_clip=3.1),
                     lambda c: c[R.KEY].update(entropy_weight=.001),
                     lambda c: c[R.KEY].update(from_generation=AT + 1),
                     lambda c: c['update'][S.KEY].pop(S.CHANGE),
                     lambda c: c['update'][S.KEY][S.CHANGE]['final'].update(canal_action=.001),
                     lambda c: c['update'][S.KEY][S.CHANGE]['final'].update(rail_other=.006),
                     lambda c: c.pop(g8136.KEY)):
            bad = copy.deepcopy(self.after); edit(bad)
            with self.assertRaises(ValueError): validate_config(bad)

    def test_transitions_adopt_once_and_keep_it(self):
        from brass_ai.rust_backend.lab_shadow_config import signature_transition
        from test_g6190_restart import signature
        self.assertTrue(signature_transition(signature(self.current), signature(self.after)))
        self.assertTrue(signature_transition(signature(self.after), signature(self.after)))
        self.assertFalse(signature_transition(signature(self.after), signature(self.current)))
        changed = copy.deepcopy(self.after); changed['update'][S.KEY][S.CHANGE]['start_generation'] = AT + 2
        self.assertFalse(signature_transition(signature(self.current), signature(changed)))

    def test_the_wrappers_pass_the_flag(self):
        from pathlib import Path
        from brass_ai.learning.contracts import SOURCE_ROOT
        scripts = Path(SOURCE_ROOT) / 'scripts'
        self.assertEqual((scripts / 'continue-rust-g6190.py').read_text().count("'--ppg-clip-30-entropy-0008'"), 2)
        self.assertIn("'--ppg-clip-30-entropy-0008'", (scripts / 'continue-rust-g1491.py').read_text())
        self.assertIn("kwargs['ppg_clip_30_entropy_0008']=True", (scripts / 'continue-rust-shadow.py').read_text())


if __name__ == '__main__':
    unittest.main()
