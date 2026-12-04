"""g8031 restart from generation-007570: the recipe (the g8030 recipe with the PPG floor .25), the teacher beta warm-up
(.010 then .015 over the adaptive controller), the pool's second restart with its second lineage break, and the
cleanup of the run's own buffers (a pins.json pin kept)."""
import copy
import tempfile
import unittest
from pathlib import Path

from brass_ai.recovery import pool_distinctness as D
from brass_ai.recovery import quality_pool as q
from brass_ai.recovery import training_revision_g3658 as g3658
from brass_ai.recovery import training_revision_g7979 as g7979
from brass_ai.recovery import training_revision_g8031 as R

import test_g7119_restart as restart_tests
import test_g7979_ppg_floor as sixteenths

SOURCE = dict(name=R.SOURCE_NAME, generation=7570, model_id='7' * 64,
              checkpoint='artifacts/step5/joint7-v11-2-g6190-soft8-unmasked/population/weights-7.pt')


def current_recipe():
    """The g6190 run's recipe shape at g8030: g7979's .1875 floor on g7770, g7272 and the g7119 restart."""
    return g7979.configure(sixteenths.current_recipe(), 7979)


class Recipe(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.current = current_recipe(); cls.after = R.configure(cls.current, 8031, source=SOURCE)

    def test_only_the_ppg_floor_changes_and_the_previous_recipe_comes_back(self):
        from brass_ai.recovery import ppg_g210 as P
        from brass_ai.recovery.config import validate_config
        from brass_ai.recovery.teacher_phase_config import buffer_identity
        from brass_ai.rust_backend.lab_teacher_activation import is_on
        current, after = self.current, validate_config(copy.deepcopy(self.after))
        self.assertEqual(sorted(k for k in set(current) | set(after) if current.get(k) != after.get(k)),
                         [R.KEY, 'value_phase'])
        self.assertEqual({k for k in current['value_phase'] if current['value_phase'][k] != after['value_phase'][k]},
                         {'beta_clone_min'})
        self.assertEqual((current['value_phase']['beta_clone_min'], after['value_phase']['beta_clone_min']), (.1875, .25))
        P.validate(after['value_phase'])
        self.assertTrue(g3658.applied(after))  # the floor lineage stays on at .25
        self.assertFalse(g7979.raises_ppg_floor(after))  # no .125 -> .1875 migration with the new PPG phase
        self.assertEqual(buffer_identity(after), buffer_identity(current))
        self.assertEqual(R.previous(after), current); self.assertTrue(is_on(after))
        self.assertEqual((R.ppg_beta_floor(current), R.ppg_beta_floor(after)), (None, .25))
        self.assertEqual(R.summary(after)['source'], SOURCE)
        self.assertEqual(R.tag(after), 'restart8031-g7570-ppgfloor025')

    def test_the_teacher_beta_warmup_is_two_iterations(self):
        self.assertEqual([R.teacher_beta(self.after, g) for g in (8030, 8031, 8032, 8033)], [None, .01, .015, None])
        self.assertIsNone(R.teacher_beta(self.current, 8031))

    def test_refusals(self):
        from brass_ai.recovery.config import validate_config
        with self.assertRaisesRegex(ValueError, 'already'): R.configure(self.after, 8032, source=SOURCE)
        with self.assertRaisesRegex(ValueError, 'g7979'): R.configure(sixteenths.current_recipe(), 8031, source=SOURCE)
        with self.assertRaisesRegex(ValueError, 'source'):
            R.configure(self.current, 8031, source=dict(SOURCE, generation=7560))
        with self.assertRaisesRegex(ValueError, 'Invalid restart generation'): R.configure(self.current, 7500, source=SOURCE)
        for edit in (lambda c: c['value_phase'].update(beta_clone_min=.1875),
                     lambda c: c[R.KEY].update(teacher_beta_warmup=[.01, .02]),
                     lambda c: c[R.KEY].update(ppg_beta_floor=.5),
                     lambda c: c.pop(g7979.KEY)):
            bad = copy.deepcopy(self.after); edit(bad)
            with self.assertRaises(ValueError): validate_config(bad)

    def test_transitions_keep_the_block_and_never_adopt_or_drop_it(self):
        from brass_ai.rust_backend.lab_shadow_config import signature_transition
        from test_g6190_restart import signature
        self.assertTrue(signature_transition(signature(self.after), signature(self.after)))
        self.assertFalse(signature_transition(signature(self.current), signature(self.after)))
        self.assertFalse(signature_transition(signature(self.after), signature(self.current)))

    def test_the_backend_teacher_receipt_follows_the_new_ppg_floor(self):
        """The first lab call stopped on 'Teacher stage schedule activation receipt changed': the activation receipt
        binds the PPG floor, which the restart moves .1875 -> .25 (lab_teacher_activation.validate_backend)."""
        from brass_ai.learning.contracts import digest
        from brass_ai.recovery.restart_g6190 import bound_backend as config_only
        from brass_ai.recovery.restart_g8031 import bound_backend
        schedule = self.after['teacher_phase']['search_value']['schedule']
        teacher = dict(contract='brass-native-teacher-activation/1.0.0', beta=.0118, generation=7979,
                       stage_schedule=digest(schedule), ppg_beta_floor=.1875)
        state = dict(native_backend=dict(mode='rust', config_sha256='old', teacher=teacher))
        before = copy.deepcopy(state)
        backend = bound_backend(state, self.after)
        self.assertEqual(state, before)
        self.assertEqual(backend['config_sha256'], digest(self.after))
        self.assertEqual(backend['teacher'], dict(teacher, ppg_beta_floor=.25))  # only the floor moves
        checked = lambda b: (b['teacher']['stage_schedule'] == digest(schedule)
                             and b['teacher']['ppg_beta_floor'] == self.after['value_phase']['beta_clone_min'])
        self.assertEqual((checked(config_only(state, self.after)), checked(backend)), (False, True))
        self.assertNotIn('teacher', bound_backend(dict(native_backend=dict(mode='rust')), self.after))


class Warmup(unittest.TestCase):
    """teacher_phase.prepare writes .010, then .015, over the adaptive controller's beta; the controller goes on."""

    @classmethod
    def setUpClass(cls):
        from test_soft_head_revision_g6230 import Phase as G6230Phase
        G6230Phase.setUpClass.__func__(cls)
        cls.phase = G6230Phase.phase

    def build(self, generation, beta=.0243):
        from brass_ai.recovery import adaptive_teacher_beta as adaptive
        config = dict(seed=5, teacher_revision=1, **{R.KEY: dict(from_generation=8031, teacher_beta_warmup=[.01, .015])})
        p = self.phase(config)
        p.options = dict(copy.deepcopy(p.options), **{adaptive.KEY: adaptive.settings()})
        target = p.options['term']['share_target']
        p.weight = dict(beta=beta, calibrated=True, adaptive_beta=dict(beta=beta, actor_ema=3., teacher_ema=8., updates=7,
                                                                       basis=[target, None, None]))
        p.generation = generation
        return p

    def test_the_two_warmup_iterations_and_then_the_controller(self):
        for generation, expected in ((8031, .01), (8032, .015), (8033, .0243)):
            with self.subTest(generation=generation):
                p = self.build(generation)
                before = copy.deepcopy(p.weight)
                term = p.prepare(self.model)
                self.assertEqual(term.beta_used, expected)
                self.assertEqual(p.weight, before)  # the committed weight is not edited in place
                if expected != .0243:
                    self.assertEqual(p.metrics['restart_beta_warmup'],
                                     dict(generation=generation, beta=expected, controller_beta=.0243))
                    state = term.finish()  # the controller moves on from the warm-up value
                    self.assertEqual(state['adaptive_beta']['updates'], 8 if term.steps else 7)
                else:
                    self.assertNotIn('restart_beta_warmup', p.metrics)

    def test_a_warmup_without_the_adaptive_controller_is_refused(self):
        p = self.build(8031); p.weight = dict(beta=.0243, calibrated=True)
        with self.assertRaisesRegex(ValueError, 'adaptive'): p.prepare(self.model)


class Pool(unittest.TestCase):
    """A second restart on the g6430 test pool: its own label, a second lineage break, rates from the prior again."""
    load = restart_tests.Restart.load; finish = restart_tests.Restart.finish; trim = restart_tests.Restart.trim
    ratings = restart_tests.Restart.ratings

    def setUp(self):
        restart_tests.Restart.setUp(self)

    def restart(self, pool, generation, source, label):
        return D.restart(self.root, pool, self.narrow, generation, pool['games_done'], None, source=source,
                         reason='test restart', label=label)

    def test_a_second_restart_adds_a_lineage_break(self):
        first, _ = self.restart(self.pool, 101, self.old[-1]['model_id'], 'g7119')
        self.assertEqual(first['distinctness'][D.LINEAGE_BREAK], 101)
        source = next(m for m in first['members'] if m['model_id'] != 'new')['model_id']
        second, receipt = self.restart(first, 102, source, 'g8031')
        self.assertEqual(second['distinctness'][D.LINEAGE_BREAK], [101, 102])
        self.assertEqual((receipt['removed']['model_id'], receipt['lineage_break'], receipt['trimmed']), (source, 102, []))
        self.assertEqual([e['kind'] for e in second['events'][-1:]], ['g8031_restart'])
        self.assertNotIn(source, [m['model_id'] for m in second['members']])
        q.validate_state(second, self.narrow, 102)
        with self.assertRaisesRegex(ValueError, 'once'): self.restart(second, 103, 'new', 'g8031')
        with self.assertRaisesRegex(ValueError, 'once'): self.restart(first, 102, 'new', 'g7119')

    def test_each_own_checkpoint_is_on_the_line_of_the_latest_restart_before_it(self):
        own = lambda g: dict(model_id=f'm{g}', generation=g)
        self.assertEqual([D.lineage(own(g), [7119, 8031]) for g in (7000, 7119, 7500, 8031, 8040)],
                         [('own', 7000), ('own', 7119), ('own-from-g7119', 7500), ('own-from-g7119', 8031),
                          ('own-from-g8031', 8040)])
        self.assertEqual(D.lineage(own(7500), 7119), ('own-from-g7119', 7500))  # one break as before
        for value in ([101], [102, 101], [101, 300], [101, '102']):
            bad = copy.deepcopy(self.pool); bad['distinctness'][D.LINEAGE_BREAK] = value
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, 'lineage break'): D.validate_state(bad)


class Buffers(unittest.TestCase):
    """The run's own replay buffers go once, before the first iteration after the g8031 restart; another run's pin and
    a pins.json pin inside the run stay."""

    def test_the_four_buffer_folders_are_emptied_once(self):
        from brass_ai.bank import read
        from brass_ai.recovery import restart_g6190, restart_g8031 as S
        from brass_ai.step5.league import write_json
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); step5 = root / 'artifacts' / 'step5'
            run, other = step5 / 'run', step5 / 'other'
            for name in restart_g6190.BUFFERS:
                for f in ('a.json.gz', 'sub/b.npz'):
                    path = run / name / f; path.parent.mkdir(parents=True, exist_ok=True); path.write_bytes(b'x' * 10)
            other.mkdir(parents=True)
            write_json(other / 'state.json', dict(format='step5-recovery-league/2.2.0',
                                                  teacher_phase=dict(buffer=['artifacts/step5/run/search-values/sub/b.npz'])))
            write_json(run / 'pins.json', dict(files=['artifacts/step5/run/teacher-labels/sub/b.npz']))
            state = dict(format='step5-recovery-league/2.2.0', iteration=8031, recent_training=[],
                         signature=dict(config={R.KEY: dict(from_generation=8031)}),
                         teacher_phase=dict(buffer=dict(receipts=[], retired=[])))
            write_json(run / 'state.json', state)
            summary = S.clean_buffers(root, run)
            self.assertEqual((summary['removed_files'], summary['removed_bytes'], summary['kept_pinned']), (6, 60, 2))
            self.assertEqual(sorted(p.relative_to(run).as_posix() for p in run.rglob('*') if p.is_file()
                                    and p.parts[-2] != '.retention' and p.name not in ('state.json', 'pins.json')),
                             ['search-values/sub/b.npz', 'teacher-labels/sub/b.npz'])
            self.assertEqual(read(run / '.retention' / S.CLEANUP_RECEIPT)['status'], 'done')
            self.assertIsNone(S.clean_buffers(root, run))  # once
            (run / '.retention' / S.CLEANUP_RECEIPT).unlink()
            write_json(run / 'state.json', dict(state, iteration=8032, recent_training=[dict(iteration=8031)]))
            self.assertIn('trained', S.clean_buffers(root, run)['skipped'])  # never after training
            write_json(run / 'state.json', dict(state, signature=dict(config={})))
            (run / '.retention' / S.CLEANUP_RECEIPT).unlink()
            self.assertIsNone(S.clean_buffers(root, run))  # not this restart


if __name__ == '__main__':
    unittest.main()
