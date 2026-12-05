"""g8136 restart from generation-007570 again: the recipe (the g8135 recipe with the PPG clip 3.1 and the soft weight 3),
the g7570 soft head taken at the weight change, the teacher beta warm-up (.024 then .030 over the adaptive controller),
the pool swap (the source in, one named member out, a third lineage break) and the cleanup of the run's own buffers."""
import copy
import json
import tempfile
import unittest
from pathlib import Path

from brass_ai.recovery import pfsp_pool as p
from brass_ai.recovery import pool_distinctness as D
from brass_ai.recovery import quality_pool as q
from brass_ai.recovery import training_revision_g3423 as soft
from brass_ai.recovery import training_revision_g7770 as g7770
from brass_ai.recovery import training_revision_g8031 as g8031
from brass_ai.recovery import training_revision_g8136 as R

import test_g7119_restart as restart_tests
import test_g8031_restart as previous_restart

SOURCE = dict(name=R.SOURCE_NAME, generation=7570, model_id='7' * 64,
              checkpoint='artifacts/step5/joint7-v11-2-g6190-soft8-unmasked/population/weights-7.pt')
plain = lambda value: json.loads(json.dumps(value))


def current_recipe():
    """The g6190 run's recipe shape at g8135: the g8031 restart on g7979, g7770, g7272 and the g7119 restart."""
    return g8031.configure(previous_restart.current_recipe(), 8031, source=previous_restart.SOURCE)


class Recipe(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.current = current_recipe(); cls.after = R.configure(cls.current, 8136, source=SOURCE)

    def test_only_the_soft_weight_and_the_block_change_and_the_previous_recipe_comes_back(self):
        from brass_ai.recovery.config import validate_config
        from brass_ai.recovery.teacher_phase_config import buffer_identity
        from brass_ai.rust_backend.lab_teacher_activation import is_on
        current, after = self.current, validate_config(copy.deepcopy(self.after))
        self.assertEqual(sorted(k for k in set(current) | set(after) if current.get(k) != after.get(k)),
                         [R.KEY, 'soft_policy'])
        block = after['soft_policy']
        self.assertEqual((block['weight'], block['weight_change']['generation'], block['weight_change']['before']),
                         (3., 8136, 4.))
        self.assertEqual(soft.previous_settings(block), current['soft_policy'])  # the g7570 head's stamp
        self.assertEqual((R.ppg_grad_clip(current), R.ppg_grad_clip(after), g7770.ppg_grad_clip(after)), (2.4, 3.1, 2.4))
        self.assertEqual(after['value_phase'], current['value_phase'])  # the PPG floor stays .25 (g8031)
        self.assertEqual(after[g8031.KEY], current[g8031.KEY])
        self.assertEqual(buffer_identity(after), buffer_identity(current))
        self.assertEqual(R.previous(after), current); self.assertTrue(is_on(after))
        self.assertEqual(R.summary(after)['source'], SOURCE)
        self.assertEqual(R.tag(after), 'restart8136-g7570-ppgclip31-soft3')

    def test_the_new_adams_and_the_ppg_phase_use_the_new_clip(self):
        import inspect
        from brass_ai.recovery import ppg_g210
        from brass_ai.recovery.training_revision_g6190 import fresh_adam_receipts
        receipts = fresh_adam_receipts(self.after, 8136)
        self.assertIn(g7770.PPG_GROUP_KEY, receipts['ppg'])  # no rescale at the first resume
        self.assertEqual({r['clip'] for r in receipts['ppg'].values()}, {3.1})
        self.assertIn('training_revision_g8564 import ppg_grad_clip', inspect.getsource(ppg_g210.fit))  # 3.1 through g8564's reader

    def test_the_teacher_beta_warmup_is_two_iterations(self):
        self.assertEqual([R.teacher_beta(self.after, g) for g in (8135, 8136, 8137, 8138)], [None, .024, .03, None])
        self.assertEqual([R.restart_teacher_beta(self.after, g) for g in (8031, 8032, 8100, 8136, 8137)],
                         [.01, .015, None, .024, .03])
        self.assertIsNone(R.teacher_beta(self.current, 8136))

    def test_the_g7570_soft_head_is_taken_at_the_weight_change(self):
        from brass_ai.recovery.soft_policy import SoftPolicy, carry
        from test_gae_value_phase import fixture
        model = fixture(games=1)[0]
        four = soft.settings(self.current); start = four['from_generation']
        state = SoftPolicy(model, four, None, generation=start).finish()  # stamped under weight 4
        head = SoftPolicy(model, soft.settings(self.after), carry(state, 8136), generation=8136)
        self.assertEqual(head.weight, 3.)
        self.assertEqual(SoftPolicy(model, soft.settings(self.after), head.finish(), generation=8137).weight, 3.)
        with self.assertRaisesRegex(ValueError, 'settings/progress'):
            SoftPolicy(model, soft.settings(self.after), carry(state, 8137), generation=8137)

    def test_refusals(self):
        from brass_ai.recovery.config import validate_config
        with self.assertRaisesRegex(ValueError, 'already'): R.configure(self.after, 8137, source=SOURCE)
        with self.assertRaisesRegex(ValueError, 'g8031'): R.configure(previous_restart.current_recipe(), 8136, source=SOURCE)
        with self.assertRaisesRegex(ValueError, 'source'):
            R.configure(self.current, 8136, source=dict(SOURCE, name='generation-007560'))
        with self.assertRaisesRegex(ValueError, 'Invalid restart generation'): R.configure(self.current, 7500, source=SOURCE)
        for edit in (lambda c: c['soft_policy'].update(weight=4.),
                     lambda c: c[R.KEY].update(ppg_grad_clip=2.4),
                     lambda c: c[R.KEY].update(teacher_beta_warmup=[.024, .02]),
                     lambda c: c[R.KEY].update(soft_weight=4.),
                     lambda c: c.pop(g8031.KEY)):
            bad = copy.deepcopy(self.after); edit(bad)
            with self.assertRaises(ValueError): validate_config(bad)

    def test_transitions_keep_the_block_and_never_adopt_or_drop_it(self):
        from brass_ai.rust_backend.lab_shadow_config import signature_transition
        from test_g6190_restart import signature
        self.assertTrue(signature_transition(signature(self.after), signature(self.after)))
        self.assertFalse(signature_transition(signature(self.current), signature(self.after)))
        self.assertFalse(signature_transition(signature(self.after), signature(self.current)))

    def test_the_wrapper_offers_the_reviewed_soft_weights(self):
        import ast
        import re
        from brass_ai.learning.contracts import SOURCE_ROOT
        text = (Path(SOURCE_ROOT) / 'scripts' / 'continue-rust-g6190.py').read_text()
        choices = re.search(r"'--soft-policy-weight', type=float, choices=(\([^)]*\))", text).group(1)
        self.assertEqual(ast.literal_eval(choices), soft.WEIGHTS)
        self.assertIn(3., soft.WEIGHTS)


class Warmup(previous_restart.Warmup):
    """teacher_phase.prepare writes .024, then .030, over the adaptive controller's beta; the g8031 block stays."""

    def build(self, generation, beta=.018):
        p = super().build(generation, beta)
        p.config = dict(p.config, **{R.KEY: dict(from_generation=8136, teacher_beta_warmup=[.024, .03])})
        return p

    def test_the_two_warmup_iterations_and_then_the_controller(self):
        for generation, expected in ((8136, .024), (8137, .03), (8138, .018)):
            with self.subTest(generation=generation):
                p = self.build(generation)
                before = copy.deepcopy(p.weight)
                term = p.prepare(self.model)
                self.assertEqual(term.beta_used, expected)
                self.assertEqual(p.weight, before)
                if expected != .018:
                    self.assertEqual(p.metrics['restart_beta_warmup'],
                                     dict(generation=generation, beta=expected, controller_beta=.018))
                else:
                    self.assertNotIn('restart_beta_warmup', p.metrics)

    def test_a_warmup_without_the_adaptive_controller_is_refused(self):
        p = self.build(8136); p.weight = dict(beta=.018, calibrated=True)
        with self.assertRaisesRegex(ValueError, 'adaptive'): p.prepare(self.model)


class Pool(unittest.TestCase):
    """The restarted test pool (cap 4: the source left at g101) 29 iterations later, full; the swap at g131 puts the
    source back in place of a named member."""
    load = restart_tests.Restart.load; finish = restart_tests.Restart.finish; trim = restart_tests.Restart.trim
    restart = restart_tests.Restart.restart; ratings = restart_tests.Restart.ratings

    def setUp(self):
        restart_tests.Restart.setUp(self)
        for row in self.narrow['max_scored_members']: row['max'] = 4
        self.source, self.best = self.old[-1], self.old[0]
        restarted, _ = self.restart(ratings=self.ratings(self.best['model_id']), source=self.source['model_id'])
        pool = copy.deepcopy(restarted); pool['generation'] = 130
        for member in pool['members']: member.update(S=8., C=20.)
        p.seal(pool); q.validate_state(pool, self.narrow, 130)
        self.pool = pool
        self.victim = next(m for m in pool['members'] if m['model_id'] not in (self.best['model_id'], 'new'))
        self.rated = self.ratings(self.best['model_id'], self.source['model_id'], self.victim['model_id'])

    def swap(self, pool=None, generation=131, admit='generation-1', remove='generation-2', label='g8136'):
        pool = self.pool if pool is None else pool
        return D.restart_swap(self.root, self.run, pool, generation, pool['games_done'], self.rated, admit=admit,
                              remove=remove, reason='test swap', label=label)

    def test_the_source_replaces_the_named_member_and_the_rates_restart(self):
        before = copy.deepcopy(self.pool)
        result, receipt = self.swap()
        self.assertEqual(self.pool, before)  # pure
        names = [m['model_id'] for m in result['members']]
        self.assertEqual(len(names), 4); self.assertIn(self.source['model_id'], names)
        self.assertNotIn(self.victim['model_id'], names)
        self.assertTrue(all((m['S'], m['C'], m['alarm_streak']) == (5., 10., 0) for m in result['members']))
        member = result['members'][-1]
        self.assertEqual((member['model_id'], member['generation'], member['admitted_iteration']),
                         (self.source['model_id'], self.source['generation'], 131))
        health = member['admission_health']
        self.assertEqual((health['route'], health['rating'], health['rank'], health['points']),
                         ('user', 'generation-1', 2, 299.))
        self.assertEqual([e['kind'] for e in result['events'][-2:]], ['g8136_restart', 'g8136_readmission'])
        self.assertEqual(result['events'][-2]['evicted']['model_id'], self.victim['model_id'])
        self.assertEqual((result['generation'], result['config'], result['health_window']), (131, self.pool['config'], []))
        self.assertEqual(result['distinctness'][D.LINEAGE_BREAK], [101, 131])
        self.assertEqual((receipt['contract'], receipt['removed']['rating'], receipt['removed']['protected_top_rated'],
                          receipt['admitted']['rating'], receipt['members'], receipt['lineage_break']),
                         (D.SWAP, 'generation-2', False, 'generation-1', 4, 131))
        self.assertGreater(receipt['admitted']['minimum_kl'], 0.)
        q.validate_state(result, self.narrow, 131)
        plan = q.distribution(result)
        self.assertEqual(plan['N'], 4); self.assertEqual(len({round(r['p'], 12) for r in plan['members']}), 1)
        D._DRAWS.clear(); D._PROBES.clear()
        again, replayed = self.swap(pool=plain(self.pool))
        self.assertEqual((q.state_digest(again), plain(replayed)), (q.state_digest(result), plain(receipt)))
        # (ratings() rewrites the test PL report, so this comes after the replay.)
        rows, _ = D.strength_candidates(self.root, result, self.ratings(self.victim['model_id']), 3)
        self.assertEqual([r['status'] for r in rows], ['evicted_before'])  # never re-admitted

    def test_refusals(self):
        result, _ = self.swap()
        with self.assertRaisesRegex(ValueError, 'once'): self.swap(pool=result, generation=132, admit='generation-2',
                                                                   remove='generation-0')
        with self.assertRaisesRegex(ValueError, 'next generation'): self.swap(generation=130)
        with self.assertRaisesRegex(ValueError, 'already a pool member'): self.swap(admit='generation-0')
        with self.assertRaisesRegex(ValueError, 'not a pool member'): self.swap(remove='generation-1')
        with self.assertRaisesRegex(ValueError, 'not a rated model checkpoint'): self.swap(remove='generation-9')
        chunks = self.pool['distinctness']['probe']['chunks']
        (D._chunk_directory(self.root, chunks[-1]) / 'members' / (self.source['model_id'] + '.npz')).unlink()
        with self.assertRaisesRegex(ValueError, 'not stored'): self.swap()


class Buffers(unittest.TestCase):
    """The run's own replay buffers go once, before the first iteration after the g8136 restart; the g8031 cleanup
    does nothing then."""

    def test_the_buffer_folders_are_emptied_once_after_the_second_restart(self):
        from brass_ai.recovery import restart_g6190, restart_g8031, restart_g8136 as S
        from brass_ai.step5.league import write_json
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); run = root / 'artifacts' / 'step5' / 'run'
            for name in restart_g6190.BUFFERS:
                path = run / name / 'a.json.gz'; path.parent.mkdir(parents=True, exist_ok=True); path.write_bytes(b'x' * 10)
            state = dict(format='step5-recovery-league/2.2.0', iteration=8136, recent_training=[],
                         signature=dict(config={g8031.KEY: dict(from_generation=8031),
                                                R.KEY: dict(from_generation=8136)}),
                         teacher_phase=dict(buffer=dict(receipts=[], retired=[])))
            write_json(run / 'state.json', state)
            write_json(run / '.retention' / restart_g8031.CLEANUP_RECEIPT, dict(status='done'))
            self.assertIsNone(restart_g8031.clean_buffers(root, run))  # done at g8031
            summary = S.clean_buffers(root, run)
            self.assertEqual((summary['removed_files'], summary['kept_pinned']), (4, 0))
            self.assertIsNone(S.clean_buffers(root, run))  # once


if __name__ == '__main__':
    unittest.main()
