"""g9680 revision: the PL rating keeps the latest 80 rated checkpoints (was 64 from g6670), over the g9403 recipe."""
import copy
import unittest

from brass_ai.recovery import training_revision_g6670 as g6670
from brass_ai.recovery import training_revision_g9680 as R
from brass_ai.recovery.plackett_luce import IL, V4
from brass_ai.recovery.rating_coverage import SEED
from brass_ai.recovery.ratings import retire_checkpoints

import test_g8994_revision as older
import test_g9403_revision as before

AT = 9680


def state(config, generation=AT, **kwargs):
    return before.state(config, generation, **kwargs)


def rating(generations):
    """A rating registry with the references and one rated checkpoint per generation (stored in this run)."""
    def model(g): return dict(kind='model', checkpoint=dict(generation=g, model_id=f'{g:064d}',
                                                             path=f'artifacts/step5/run/population/weights-{g}.pt'))
    agents = {IL: model(0), V4: dict(kind='v4', policy={}), SEED: model(0)}
    agents.update({f'generation-{g:06d}': model(g) for g in generations})
    return dict(agents=agents)


class Recipe(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        before.Recipe.setUpClass()
        cls.current = before.Recipe.after  # the g9403 recipe (entropy .0005, soft weight 4.5)
        cls.after = R.configure(cls.current, state(cls.current))

    def test_only_the_block_changes_and_the_window_reads_80(self):
        from brass_ai.recovery.config import validate_config
        current, after = self.current, validate_config(copy.deepcopy(self.after))
        self.assertEqual(sorted(k for k in set(current) | set(after) if current.get(k) != after.get(k)), [R.KEY])
        self.assertEqual(after[R.KEY], dict(contract=R.CONTRACT, rating_checkpoints=80, from_generation=AT))
        self.assertEqual(g6670.rating_window(current), dict(checkpoints=64, games=40960))
        self.assertEqual(g6670.rating_window(after), dict(checkpoints=80, games=40960))  # the game window is kept
        self.assertEqual(after[g6670.KEY], current[g6670.KEY])  # g6670's block stays as history
        self.assertEqual(R.previous(after), current)
        self.assertEqual((R.tag(after), R.tag(current)), ('pl80', 'none'))
        self.assertEqual(R.configure(after, state(current, AT + 20)), after)  # kept unchanged afterwards

    def test_nothing_retires_until_80_are_kept(self):
        window = g6670.rating_window(self.after)['checkpoints']
        kept = rating(range(8410, 9671, 20))  # the 64 kept at g9680
        self.assertEqual(retire_checkpoints(kept, window), [])
        grown = rating(range(8410, 9991, 20))  # 16 slots later: 80 kept
        self.assertEqual(retire_checkpoints(grown, window), [])
        self.assertEqual(sum(1 for a in grown['agents'] if a not in (IL, V4, SEED)), 80)
        full = rating(range(8410, 10011, 20))  # the 81st retires the oldest
        self.assertEqual(retire_checkpoints(full, window), ['generation-008410'])
        self.assertEqual(set(full['agents']) & {IL, V4, SEED}, {IL, V4, SEED})  # references stay
        old = rating(range(8410, 9691, 20))  # without the revision the g9690 slot would retire g8410
        self.assertEqual(retire_checkpoints(old, g6670.rating_window(self.current)['checkpoints']), ['generation-008410'])

    def test_refusals(self):
        from brass_ai.recovery.config import validate_config
        with self.assertRaisesRegex(ValueError, 'g9403'):
            R.configure(older.Recipe.after, state(older.Recipe.after))
        off = copy.deepcopy(self.current); off['rating']['enabled'] = False
        with self.assertRaisesRegex(ValueError, 'g9403'):
            R.configure(off, state(self.current))
        for edit in (lambda c: c[R.KEY].update(rating_checkpoints=96),
                     lambda c: c[R.KEY].update(from_generation=str(AT)),
                     lambda c: c[R.KEY].pop('contract'),
                     lambda c: c['rating'].update(enabled=False)):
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
        self.assertEqual((scripts / 'continue-rust-g6190.py').read_text().count("'--pl-checkpoints-80'"), 2)
        self.assertIn("'--pl-checkpoints-80'", (scripts / 'continue-rust-g1491.py').read_text())
        shadow = (scripts / 'continue-rust-shadow.py').read_text()
        self.assertIn("kwargs['pl_checkpoints_80']=True", shadow)
        self.assertLess(shadow.index('g9403.configure(config,state)'), shadow.index('g9680.configure(config,state)'))


if __name__ == '__main__':
    unittest.main()
