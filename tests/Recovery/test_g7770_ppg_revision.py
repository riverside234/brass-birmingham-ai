"""g7770 PPG revision: value_phase.beta_clone_min .25 -> .125 with the restored beta set to .125 once, and the PPG clip
3.0 -> 2.4 with a one-time PPG Adam rescale (both factors below 1)."""
import copy
import tempfile
import unittest
from pathlib import Path

import torch

from brass_ai.learning.contracts import SOURCE_ROOT
from brass_ai.recovery import ppg_g210 as P
from brass_ai.recovery import training_revision_g5466 as g5466
from brass_ai.recovery import training_revision_g5685 as g5685
from brass_ai.recovery import training_revision_g6230 as g6230
from brass_ai.recovery import training_revision_g6670 as g6670
from brass_ai.recovery import training_revision_g6806 as g6806
from brass_ai.recovery import training_revision_g7010 as g7010
from brass_ai.recovery import training_revision_g7272 as g7272
from brass_ai.recovery import training_revision_g7770 as R

# g7740-g7769 of the g7770 export (value_phase.gradient_clipping): iteration, steps, steps above 3.0, mean and P98.
LOGGED = [
    (7740, 32, 1, 1.5959443841129541, 3.2183317852020257), (7741, 54, 3, 1.5304600342556283, 3.117966237068176),
    (7742, 16, 0, 1.2180376797914505, 1.6394810318946837), (7743, 16, 0, 1.322876587510109, 2.0838871240615844),
    (7744, 54, 2, 1.5177430455331449, 3.035029716491699), (7745, 16, 0, 1.2729604057967663, 2.118015360832214),
    (7746, 16, 0, 1.2739381790161133, 1.8488302350044248), (7747, 16, 0, 1.307009793817997, 1.6828461050987242),
    (7748, 16, 0, 1.3255987465381622, 1.6828623175621034), (7749, 54, 0, 1.3355027669005923, 2.5227556657791133),
    (7750, 16, 0, 1.3242639973759651, 2.2514728784561155), (7751, 32, 0, 1.4280392788350582, 2.369126453399658),
    (7752, 16, 1, 1.4854307919740677, 2.7095328569412223), (7753, 16, 0, 1.5069917812943459, 2.5132523536682125),
    (7754, 54, 1, 1.261354930974819, 2.39003389596939), (7755, 16, 1, 1.5474560037255287, 2.9672121524810784),
    (7756, 54, 0, 1.4681546721193526, 2.440736036300659), (7757, 16, 0, 1.2058746628463268, 1.828754127025604),
    (7758, 16, 0, 1.092212688177824, 1.4008877754211424), (7759, 32, 2, 1.6456620320677757, 3.0488538551330566),
    (7760, 16, 0, 1.1372319422662258, 1.837102973461151), (7761, 32, 0, 1.2271261177957058, 1.6271691179275511),
    (7762, 54, 0, 1.3370419961434823, 2.6266855478286733), (7763, 54, 1, 1.485362966855367, 2.894353499412536),
    (7764, 54, 0, 1.3030425729574981, 2.1258557558059685), (7765, 54, 0, 1.4295777987550806, 2.754342494010925),
    (7766, 32, 0, 1.4477062840014696, 2.632593808174133), (7767, 16, 1, 1.515827503055334, 3.3367608308792107),
    (7768, 16, 0, 1.7813529148697853, 2.54326536655426), (7769, 16, 0, 1.6630036942660809, 2.7907556533813476),
]
NORMS = [dict(iteration=i, steps=n, clipped_steps=c, mean=m, p98=q) for i, n, c, m, q in LOGGED]


def current_recipe():
    """The g6190 run's recipe shape at g7770: g7272 on the g7119 restart (g7010's .25 floor, g6670's PPG clip 3.0)."""
    from test_g7272_teacher_cotton_off import restarted
    return g7272.configure(restarted(), 7272)


def signature(config):
    from test_g6190_restart import signature as sign
    return sign(config)


class Recipe(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.current = current_recipe(); cls.after = R.configure(cls.current, 7770, gradient_norms=NORMS)

    def test_the_ppg_floor_and_clip_change_and_the_previous_recipe_comes_back(self):
        from brass_ai.recovery.config import validate_config
        from brass_ai.rust_backend.lab_teacher_activation import is_on
        current, after = self.current, validate_config(copy.deepcopy(self.after))
        self.assertEqual(sorted(k for k in set(current) | set(after) if current.get(k) != after.get(k)),
                         [R.KEY, 'value_phase'])
        self.assertEqual({k for k in current['value_phase'] if current['value_phase'][k] != after['value_phase'][k]},
                         {'beta_clone_min'})
        self.assertEqual((current['value_phase']['beta_clone_min'], after['value_phase']['beta_clone_min']), (.25, .125))
        self.assertEqual((R.ppg_grad_clip(current), R.ppg_grad_clip(after)), (3., 2.4))
        self.assertEqual(after['update'], current['update'])  # the PPO clip (5.9) stays
        self.assertEqual(R.previous(after), current); self.assertTrue(is_on(after))
        self.assertTrue(R.lowers_ppg_floor(after)); self.assertFalse(g7010.raises_ppg_floor(after))
        self.assertEqual(R.configure(after, 7780, gradient_norms=None), after)  # kept, not re-adopted
        self.assertEqual((R.tag(after), R.summary(after)['from_generation']), ('ppgfloor0125-ppgclip24', 7770))

    def test_refusals(self):
        from brass_ai.recovery.config import validate_config
        from test_g7010_ppg_floor import current_recipe as g6806_recipe
        with self.assertRaisesRegex(ValueError, 'g7010'): R.configure(g6806_recipe(), 7770, gradient_norms=NORMS)
        early = [dict(r, iteration=r['iteration'] - 700) for r in NORMS]  # before the g7119 restart's new PPG Adam
        with self.assertRaisesRegex(ValueError, 'current PPG Adam'): R.configure(self.current, 7770, gradient_norms=early)
        for edit in (lambda c: c['value_phase'].update(beta_clone_min=.25), lambda c: c.pop(g7010.KEY),
                     lambda c: c[R.KEY].update(ppg_grad_clip=2.5),
                     lambda c: c[R.KEY]['ppg_adam_rescale'].update(first_moment=1.)):
            bad = copy.deepcopy(self.after); edit(bad)
            with self.assertRaises(ValueError): validate_config(bad)

    def test_transitions_adopt_once_and_keep_it(self):
        from brass_ai.rust_backend.lab_shadow_config import signature_transition
        self.assertTrue(signature_transition(signature(self.current), signature(self.after)))
        self.assertTrue(signature_transition(signature(self.after), signature(self.after)))
        self.assertFalse(signature_transition(signature(self.after), signature(self.current)))


class PpgClip(unittest.TestCase):
    def test_the_rescale_fits_the_logged_norms_and_shrinks_the_moments(self):
        r = R.ppg_adam_rescale(NORMS)
        self.assertEqual((r['steps'], r['old_clip'], r['new_clip']), (902, 3., 2.4))
        self.assertAlmostEqual(r['logged_clipped_percent'], 100. * 13 / 902)
        self.assertAlmostEqual(r['predicted_clipped_percent'], r['logged_clipped_percent'], delta=1.)
        self.assertAlmostEqual(r['first_moment'], .98929, places=4)
        self.assertAlmostEqual(r['second_moment'], .96592, places=4)

    def test_the_norms_must_have_clipped_at_3(self):
        from test_soft_head_revision_g6230 import clipping
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            state = dict(iteration=7770, recent_training=[dict(iteration=r['iteration'], value_phase=dict(
                gradient_clipping=clipping(r, 3.))) for r in NORMS])
            self.assertEqual(R.committed_ppg_norms(run, state), NORMS)
            state['recent_training'][3]['value_phase']['gradient_clipping'] = clipping(NORMS[3], 2.5)
            with self.assertRaisesRegex(ValueError, 'clipped PPG at 3.0'): R.committed_ppg_norms(run, state)

    def test_the_ppg_adam_is_rescaled_once_after_the_restart_receipts(self):
        from brass_ai.recovery.training_revision_g6190 import fresh_adam_receipts
        config = R.configure(current_recipe(), 7770, gradient_norms=NORMS)
        torch.manual_seed(0); model = torch.nn.Linear(3, 2); optimizer = torch.optim.Adam(model.parameters(), lr=1e-6)
        for _ in range(3):
            for p in model.parameters(): p.grad = torch.randn_like(p)
            optimizer.step()
        group = optimizer.param_groups[0]  # the g7119 restart's new PPG Adam carries the moot earlier receipts
        group.update(fresh_adam_receipts(current_recipe(), 7119)['ppg'])
        for earlier in (g5466.rescale_ppg, g5685.rescale_ppg, g6230.rescale_ppg, g6670.rescale_ppg):
            self.assertIsNone(earlier(optimizer, config, 7770))
        moments = copy.deepcopy(optimizer.state_dict()['state'])
        receipt = R.rescale_ppg(optimizer, config, 7770)
        s = config[R.KEY]['ppg_adam_rescale']
        self.assertEqual((receipt['old_clip'], receipt['new_clip'], receipt['contract']), (3., 2.4, R.CONTRACT))
        for i, state in optimizer.state_dict()['state'].items():
            torch.testing.assert_close(state['exp_avg'], moments[i]['exp_avg'] * s['first_moment'])
            torch.testing.assert_close(state['exp_avg_sq'], moments[i]['exp_avg_sq'] * s['second_moment'])
        self.assertIsNone(R.rescale_ppg(optimizer, config, 7770))  # once
        self.assertIsNone(R.rescale_ppg(optimizer, R.previous(config), 7770))
        fresh = optimizer.param_groups[0].copy(); fresh.update(fresh_adam_receipts(config, 7800)['ppg'])
        self.assertEqual(fresh[R.PPG_GROUP_KEY]['generation'], 7770)  # a later restart's new Adam is not rescaled


class Floor(unittest.TestCase):
    @classmethod
    def setUpClass(cls): torch.set_num_threads(2)

    def test_the_first_resume_sets_beta_to_an_eighth_and_keeps_the_trips(self):
        from brass_ai.recovery.actor_value import TrainingPhases, KEY
        from test_gae_value_phase import finish
        from test_ppg_g210 import config, prepare
        from test_value_buffer import commit
        m, _, c = config()
        c['value_phase'] = dict(P.KL_STOP_DEFAULT, max_epochs=1, batch_size=4, clone_rows=64, clone_batch_size=8,
                                beta_clone_min=.25)
        recipe = R.configure(current_recipe(), 7770, gradient_norms=NORMS)
        # The run carries g6806 and g7010 (on g6670) already.
        c[g6806.KEY] = dict(recipe[g6806.KEY], from_generation=0); c[g7010.KEY] = dict(recipe[g7010.KEY], from_generation=0)
        low = copy.deepcopy(c); low['value_phase']['beta_clone_min'] = .125
        low[R.KEY] = dict(recipe[R.KEY], from_generation=1)
        update = dict(categorical_probe=dict(categorical_kl=0.), controller_warmup_done=True, optimizer_steps=1, kl_early_stop=False, gae={})
        with tempfile.TemporaryDirectory(dir=SOURCE_ROOT / 'artifacts') as tmp:
            run = Path(tmp); p = TrainingPhases(m, c, root=SOURCE_ROOT, run=run)
            prepare(m, p, 1); p.fit(m); finish(p, update, 1)
            p.beta = .5; payload = p.payload(); commit(run, p, 1)
            q = TrainingPhases(m, low, raw=dict(training={KEY: payload}), generation=1, root=SOURCE_ROOT, run=run)
            migration = q.ppg_schedule_migration
            self.assertEqual((q.beta, q.trips), (.125, p.trips))
            # This revision's own branch, not g6806's matching .25 -> .125 one.
            self.assertEqual((migration['contract'], migration['beta_before'], migration['beta_after']), (R.FLOOR_MIGRATION, .5, .125))
            self.assertEqual((q.ppg_adam_rescale['contract'], q.ppg_adam_rescale['new_clip']), (R.CONTRACT, 2.4))
            kept = TrainingPhases(m, c, raw=dict(training={KEY: payload}), generation=1, root=SOURCE_ROOT, run=run)
            self.assertEqual((kept.beta, kept.ppg_adam_rescale), (.5, None))  # without the revision nothing changes

    def test_beta_halves_down_to_an_eighth(self):
        options = dict(P.KL_STOP_DEFAULT, max_epochs=1, beta_clone_min=.125)
        clean = dict(kl_guard_tripped=False, optimizer_steps=16, probe_kl=.0001)
        self.assertEqual(P.beta_after_phase(.25, [], clean, options)[0], .125)
        self.assertEqual(P.beta_after_phase(.125, [], clean, options)[2]['reason'], 'at_minimum')


if __name__ == '__main__':
    unittest.main()
