"""g7119 restart from source-generation-006890: the recipe (source soft head at weight 4 with visited-only targets,
teacher cotton 1 in 10 at .15, PPO clip 5.9, 16-member pool at PFSP power 3), the teacher's cotton jobs, the masked
soft training, the pool's restart trim with its lineage break, and the cleanup of the run's own buffers."""
import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from brass_ai.learning.contracts import digest
from brass_ai.recovery import pfsp_pool as p
from brass_ai.recovery import pool_distinctness as D
from brass_ai.recovery import quality_pool as q
from brass_ai.recovery import teacher_cotton as C
from brass_ai.recovery import training_revision_g1491 as g1491
from brass_ai.recovery import training_revision_g3423 as g3423
from brass_ai.recovery import training_revision_g6230 as g6230
from brass_ai.recovery import training_revision_g7010 as g7010
from brass_ai.recovery import training_revision_g7119 as R
from brass_ai.recovery.quality_config import maximum_members

import test_g6430_pool_trim as trim_tests

SOURCE = dict(run='artifacts/step5/joint7-v11-2-g4970-rail025-soft8-beta0.02', name=R.SOURCE_NAME, generation=6890,
              model_id='d' * 64, checkpoint='artifacts/step5/joint7-v11-2-g6190-soft8-unmasked/population/weights-d.pt')


def current_recipe():
    """The g6190 run's recipe shape at g7118 (g7010 on g6806, the pool revisions and the g6190 restart), with the
    g3528 retimed cotton the run has (the shared fixture is from before g3471)."""
    from brass_ai.recovery import training_revision_g3528 as g3528
    from brass_ai.recovery.config import validate_config
    from test_g7010_ppg_floor import current_recipe as before_g7010
    return validate_config(g3528.configure(g7010.configure(before_g7010(), 7010)))


class Recipe(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.current = current_recipe(); cls.after = R.configure(cls.current, 7119, source=SOURCE)

    def test_the_source_soft_head_cotton_clip_and_pool_change_and_the_previous_recipe_comes_back(self):
        from brass_ai.recovery.config import validate_config
        from brass_ai.rust_backend.lab_teacher_activation import is_on
        current, after = self.current, validate_config(copy.deepcopy(self.after))
        self.assertEqual(sorted(k for k in set(current) | set(after) if current.get(k) != after.get(k)),
                         ['g7119_restart', 'opponent_pool', 'population', 'soft_policy', 'update'])
        # The soft block exactly as the source run committed it (its own 8 -> 4 change at g6547).
        self.assertEqual(after['soft_policy'], g3423.set_weight(current, 4., 6547)['soft_policy'])
        self.assertEqual((after['soft_policy']['weight'], after['soft_policy']['weight_change']['generation']), (4., 6547))
        self.assertEqual((g6230.masked_soft_targets(current), g6230.masked_soft_targets(after)), (False, True))
        self.assertEqual((g6230.masked_soft_heldout(current), g6230.masked_soft_heldout(after)), (True, True))
        self.assertIsNone(g6230.soft_rate(after, 7119))  # the PPO step rate
        self.assertEqual((current['update']['grad_clip'], after['update']['grad_clip']), (6.5, 5.9))
        self.assertEqual({k: v for k, v in after['update'].items() if k != 'grad_clip'},
                         {k: v for k, v in current['update'].items() if k != 'grad_clip'})
        pool = after['opponent_pool']
        self.assertEqual(([r['max'] for r in pool['max_scored_members']], pool['weighting']), ([16, 16], dict(function='hard', power=3)))
        self.assertEqual((after['population'], maximum_members(pool)), (dict(recent=2, anchors=14), 16))
        self.assertEqual({k: v for k, v in pool.items() if k not in ('max_scored_members', 'weighting')},
                         {k: v for k, v in current['opponent_pool'].items() if k not in ('max_scored_members', 'weighting')})
        self.assertEqual(after['teacher_phase'], current['teacher_phase'])  # the marker keeps the g3528 recipe
        self.assertEqual(R.previous(after), current); self.assertTrue(is_on(after))
        self.assertEqual(R.tag(after), 'restart7119-g6890-soft4-masked-cotton15-pool16')
        self.assertEqual(R.summary(after)['source'], SOURCE)
        # A later reviewed soft weight change stays possible.
        validate_config(g3423.set_weight(after, 6., 7200))

    def test_refusals(self):
        from brass_ai.recovery.config import validate_config
        with self.assertRaisesRegex(ValueError, 'already'): R.configure(self.after, 7120, source=SOURCE)
        with self.assertRaisesRegex(ValueError, 'g6190 run'):
            from test_g6190_restart import current_recipe as g4970_recipe
            R.configure(g4970_recipe(), 7119, source=SOURCE)
        with self.assertRaisesRegex(ValueError, 'Invalid g7119 restart source'):
            R.configure(self.current, 7119, source=dict(SOURCE, generation=6880))
        for edit in (lambda c: c['update'].update(grad_clip=6.5),
                     lambda c: c['opponent_pool']['max_scored_members'][-1].update(max=24),
                     lambda c: c['opponent_pool']['weighting'].update(power=2),
                     lambda c: c['population'].update(anchors=22),
                     lambda c: c.update(soft_policy=g3423.previous_settings(c['soft_policy'])),
                     lambda c: c[R.KEY].update(ppo_grad_clip=6.)):
            bad = copy.deepcopy(self.after); edit(bad)
            with self.assertRaises(ValueError): validate_config(bad)

    def test_transitions_keep_the_block_and_never_adopt_or_drop_it(self):
        from brass_ai.rust_backend.lab_shadow_config import signature_transition
        from test_g6190_restart import signature
        self.assertTrue(signature_transition(signature(self.after), signature(self.after)))
        self.assertFalse(signature_transition(signature(self.current), signature(self.after)))
        self.assertFalse(signature_transition(signature(self.after), signature(self.current)))


class Cotton(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.current = current_recipe(); cls.after = R.configure(cls.current, 7119, source=SOURCE)

    def test_one_in_ten_cotton_tables_at_fifteen_percent(self):
        half = C.settings(contract=C.RETIMED_15_NETWORK_CONTRACT)
        self.assertEqual(half, dict(C.settings(contract=C.RETIMED_NETWORK_CONTRACT),
                                    contract='teacher-cotton-exploration/11.0.0', probability=.15))  # the Rust twin's test
        self.assertEqual(C.TIMINGS[C.RETIMED_15_NETWORK_CONTRACT], C.TIMINGS[C.RETIMED_NETWORK_CONTRACT])
        self.assertIn(C.RETIMED_15_NETWORK_CONTRACT, C.RAIL_LEVEL_CONTRACTS)
        train = [R.cotton_table(self.after, 'train', g, i, 50) for g in range(7119, 7129) for i in range(50)]
        self.assertEqual(sum(train), 50)  # 5 of 50 every iteration
        self.assertTrue(all(sum(train[k * 50:(k + 1) * 50]) == 5 for k in range(10)))
        heldout = [R.cotton_table(self.after, 'heldout', g, i, 4) for g in range(7119, 7139) for i in range(4)]
        self.assertEqual(sum(heldout), 8)  # 2 of every 20 held-out tables
        self.assertIsNone(R.cotton_table(self.current, 'train', 7119, 0, 50))

    def test_the_jobs_carry_the_new_contract_and_pass_job_review(self):
        from brass_ai.learning.search_value import binding
        from brass_ai.recovery.teacher_phase_config import buffer_identity
        from brass_ai.step5.policy import cotton_seats
        for config, contract in ((self.current, C.RETIMED_NETWORK_CONTRACT), (self.after, C.RETIMED_15_NETWORK_CONTRACT)):
            seats = cotton_seats(12345, 1, contract)
            revision = g1491.job_block(config, split='train', cotton_table=True, stage='C', seats=seats)
            cotton = revision['exploration']['cotton']
            self.assertEqual((cotton['contract'], 'table_fraction' in cotton), (contract, False))
            weight = revision.get(g1491.TEACHER_SEARCH_HEAD_WEIGHT)
            job = dict(split='train', seating='all-seat-search', sampling_seed=12345, teacher_revision=revision,
                       **({'search_value': binding(weight)} if weight is not None else {}))
            self.assertEqual(g1491.validate_job(job), revision)
        self.assertEqual(g1491.job_block(self.after, split='train', cotton_table=True, stage='C',
                                         seats=cotton_seats(1, 1, contract))['exploration']['cotton']['probability'], .15)
        self.assertNotEqual(buffer_identity(self.after), buffer_identity(self.current))  # a new label set


class Phase(unittest.TestCase):
    """After the g7119 restart the soft head trains on visited-only targets again (weight 0 with at most one visited
    action), on the PPO step rate, with the same held-out check before and after PPO."""

    @classmethod
    def setUpClass(cls):
        from test_soft_head_revision_g6230 import Phase as G6230Phase
        G6230Phase.setUpClass.__func__(cls)
        cls.phase = G6230Phase.phase

    def test_the_soft_head_trains_on_visited_actions_again(self):
        from test_soft_policy_g3423 import soft_settings
        from brass_ai.recovery import soft_policy
        from brass_ai.recovery.value_preservation import TrunkGradients
        config = dict(seed=5, teacher_revision=1, soft_policy=soft_settings(), soft_head_revision=dict(from_generation=3000),
                      g6190_restart={}, g7119_restart={})
        p = self.phase(config)
        calls = []
        masked = soft_policy.SoftPolicy.heldout_masked
        with mock.patch.object(soft_policy.SoftPolicy, 'heldout_masked', lambda s, *a: calls.append('masked') or masked(s, *a)):
            term = p.prepare(self.model); term.plan(2)
            self.assertTrue(p.soft.masked)
            for step in (1, 2):
                term.apply(self.model, TrunkGradients(self.model), step); self.model.zero_grad(set_to_none=True)
            p.after_ppo(self.model)
            report = p.finish(self.model, {})
        self.assertEqual(calls, ['masked', 'masked'])
        targets = report['term']['soft']['masked_targets']
        self.assertGreater(targets['skipped_rows'] if 'skipped_rows' in targets else targets.get('weight_zero_rows', 1), 0)
        self.assertFalse(str(report['term']['soft']['learning_rate'].get('source')).startswith('g6230'))


class Restart(unittest.TestCase):
    """The g6430 test pool without v4 (5 members, PL protection) restarted at g101 to 3 members at power 3."""
    load = trim_tests.Trim.load; finish = trim_tests.Trim.finish; trim = trim_tests.Trim.trim
    ratings = trim_tests.Trim.ratings

    def setUp(self):
        trim_tests.Trim.setUp(self)
        self.wide = trim_tests.trimmed_config(self.full['config'], cap=5, protect=1)
        self.pool, _ = self.trim(self.full, self.wide, None)
        self.narrow = copy.deepcopy(self.wide); self.narrow['weighting']['power'] = 3
        for row in self.narrow['max_scored_members']: row['max'] = 3
        self.old = sorted((m for m in self.pool['members'] if m['model_id'] != 'new'), key=lambda m: m['generation'])

    def restart(self, pool=None, config=None, generation=101, ratings=None, source=None):
        pool = self.pool if pool is None else pool
        return D.restart(self.root, pool, self.narrow if config is None else config, generation, pool['games_done'],
                         ratings, source=source or self.old[-1]['model_id'], reason='test restart')

    def test_the_source_leaves_the_rule_trims_and_the_rates_restart(self):
        source, best = self.old[-1], self.old[0]
        ratings = self.ratings(best['model_id'])
        before = copy.deepcopy(self.pool)
        result, receipt = self.restart(ratings=ratings, source=source['model_id'])
        self.assertEqual(self.pool, before)  # pure
        names = [m['model_id'] for m in result['members']]
        self.assertEqual(len(names), 3); self.assertNotIn(source['model_id'], names)
        self.assertIn(best['model_id'], names); self.assertIn('new', names)  # protected and newest
        self.assertEqual((receipt['contract'], receipt['removed']['model_id'], receipt['protected']),
                         (D.RESTART, source['model_id'], [best['model_id']]))
        self.assertEqual((len(receipt['trimmed']), receipt['weighting_power'], receipt['members']), (1, dict(before=2, after=3), 3))
        self.assertTrue(all((m['S'], m['C'], m['alarm_streak']) == (5., 10., 0) for m in result['members']))
        self.assertEqual((result['generation'], result['health_window'], result['distinctness'][D.LINEAGE_BREAK]), (101, [], 101))
        kinds = [e.get('kind') for e in result['events'][-2:]]
        self.assertEqual(kinds, ['g7119_restart', 'g7119_trim'])
        q.validate_state(result, self.narrow, 101)
        plan = q.distribution(result)
        self.assertEqual(plan['N'], 3); self.assertAlmostEqual(sum(r['p'] for r in plan['members']), 1.)
        self.assertEqual(len({round(r['p'], 12) for r in plan['members']}), 1)  # all at the prior
        rows, _ = D.strength_candidates(self.root, result, self.ratings(source['model_id']), 3)
        self.assertEqual([r['status'] for r in rows], ['evicted_before'])  # never re-admitted
        D._DRAWS.clear(); D._PROBES.clear()
        again, replayed = self.restart(pool=json.loads(json.dumps(self.pool)), ratings=ratings, source=source['model_id'])
        plain = lambda value: json.loads(json.dumps(value))
        self.assertEqual((q.state_digest(again), plain(replayed)), (q.state_digest(result), plain(receipt)))
        # The next admission boundary: the probe step and calibration run; five healthy iterations come first.
        pool = copy.deepcopy(result); pool['generation'] = 104; p.seal(pool)
        pool, event = self.finish(pool, 3., 105, candidate='far')
        self.assertEqual((event['admitted'], event['reason']), (False, 'five_healthy_iterations_required'))

    def test_the_lineage_break_keeps_calibration_pairs_on_one_line(self):
        own = lambda g: dict(model_id=f'm{g}', generation=g)
        imported = dict(model_id='i', generation=-5, imported_from=dict(source_run='src', source_generation=6890))
        self.assertEqual([D.lineage(own(g), 101) for g in (50, 101, 105)], [('own', 50), ('own', 101), ('own-from-g101', 105)])
        self.assertEqual(D.lineage(own(105)), ('own', 105)); self.assertEqual(D.lineage(imported, 101), ('src', 6890))

        class Probe:
            arrays = dict(offsets=[0, 2]); config = dict(probability_floor=1e-6)
        members = [own(g) for g in (90, 100, 106, 116)]
        cache = {m['model_id']: None for m in members}
        with mock.patch.object(D, 'divergence', lambda a, b, offsets, floor: .01):
            settings = dict(D.SETTINGS, calibration=dict(D.SETTINGS['calibration'], min_pairs=1))
            pairs = lambda brk: [tuple(x['generations']) for x in
                                 D.calibrate(members, cache, Probe, settings, None, brk)['shortest_pairs']]
            self.assertEqual(sorted(pairs(None)), [(90, 100), (90, 106), (90, 116), (100, 106), (100, 116), (106, 116)])
            self.assertEqual(sorted(pairs(101)), [(90, 100), (106, 116)])
        bad = copy.deepcopy(self.pool); bad['distinctness'][D.LINEAGE_BREAK] = 200
        with self.assertRaisesRegex(ValueError, 'lineage break'): D.validate_state(bad)

    def test_refusals(self):
        with self.assertRaisesRegex(ValueError, 'only the capacity and PFSP power'):
            self.restart(config=dict(self.narrow, uniform_floor=.3))
        with self.assertRaisesRegex(ValueError, 'not a pool member'): self.restart(source='e' * 64)
        with self.assertRaisesRegex(ValueError, 'next generation'): self.restart(generation=105)
        with self.assertRaisesRegex(ValueError, 'g6430 distinctness pool'): self.restart(pool=self.full)
        result, _ = self.restart()
        with self.assertRaisesRegex(ValueError, 'once'): self.restart(pool=result, generation=102, source='new')


class EraHeads(unittest.TestCase):
    """The source's era heads move to g7119 with both warm-up records (the lab's first call stopped on the Rail-end
    one, which branch_restart.rollback_companion leaves at the source generation)."""

    def test_both_warmup_stamps_move_and_nothing_else(self):
        from brass_ai.recovery import local_scoring_warmup as warmup
        from brass_ai.recovery.branch_restart import rollback_companion
        from brass_ai.recovery.local_scoring_auxiliary import bundle_id
        from brass_ai.recovery.restart_g7119 import move_companion
        config = dict(head_only_iterations=2, minimum_fitting_steps=32, ramp_iterations=5)
        stamp = lambda q, steps, released: dict(warmup.initial(), generation=6890, qualifying_iterations=q,
                                                fitting_steps=steps, released_at=released, encoder_stage=5)
        saved = dict(config=config, origin=dict(generation=0, model_id='o' * 64), seed=3, generation=6890, age=6890,
                     heads=dict(w=[1.]), optimizers=dict(ppo={}, ppg={}), retained_steps=dict(ppo=4, ppg=9000),
                     retained_samples=dict(rows=1), warmup=stamp(6000, 9000, 2), rail_end_warmup=stamp(2100, 4000, 2),
                     replacement=dict(generation=3140))
        saved['identity'] = bundle_id(saved)
        moved = move_companion(saved, 7119, 6890)
        self.assertEqual((moved['generation'], moved['age'], moved['warmup']['generation'],
                          moved['rail_end_warmup']['generation']), (7119, 7119, 7119, 7119))
        for key in R_WARMUPS:
            warmup.validate(moved[key], config, 7119)
            self.assertEqual({k: v for k, v in moved[key].items() if k != 'generation'},
                             {k: v for k, v in saved[key].items() if k != 'generation'})
        self.assertEqual({k: v for k, v in moved.items() if k not in ('generation', 'age', 'identity', *R_WARMUPS)},
                         {k: v for k, v in saved.items() if k not in ('generation', 'age', 'identity', *R_WARMUPS)})
        self.assertEqual(moved['identity'], bundle_id({k: v for k, v in moved.items() if k != 'identity'}))
        old = rollback_companion(saved, 7119, learner=6890)  # what the first lab call built
        with self.assertRaisesRegex(ValueError, 'Invalid auxiliary fitting counters'):
            warmup.validate(old['rail_end_warmup'], config, 7119)
        with self.assertRaisesRegex(ValueError, 'source generation'): move_companion(saved, 7119, 6889)


R_WARMUPS = ('warmup', 'rail_end_warmup')


class Buffers(unittest.TestCase):
    """The run's own replay buffers go once, before the first iteration after the restart; another run's pin stays."""

    def test_the_four_buffer_folders_are_emptied_once(self):
        from brass_ai.bank import read
        from brass_ai.recovery import restart_g6190, restart_g7119 as S
        from brass_ai.step5.league import write_json
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); step5 = root / 'artifacts' / 'step5'
            run, other = step5 / 'run', step5 / 'other'
            for name in restart_g6190.BUFFERS:
                for f in ('a.json.gz', 'sub/b.npz'):
                    path = run / name / f; path.parent.mkdir(parents=True, exist_ok=True); path.write_bytes(b'x' * 10)
            pinned = 'artifacts/step5/run/search-values/sub/b.npz'
            other.mkdir(parents=True)
            write_json(other / 'state.json', dict(format='step5-recovery-league/2.2.0', teacher_phase=dict(buffer=[pinned])))
            state = dict(format='step5-recovery-league/2.2.0', iteration=7119, recent_training=[],
                         signature=dict(config={R.KEY: dict(from_generation=7119)}),
                         teacher_phase=dict(buffer=dict(receipts=[], retired=[])))
            write_json(run / 'state.json', state)
            summary = S.clean_buffers(root, run)
            self.assertEqual((summary['removed_files'], summary['removed_bytes'], summary['kept_pinned']), (7, 70, 1))
            self.assertEqual(sorted(p.relative_to(run).as_posix() for p in run.rglob('*') if p.is_file()
                                    and p.parts[-2] != '.retention' and p.name != 'state.json'),
                             ['search-values/sub/b.npz'])
            self.assertTrue(all((run / n).is_dir() for n in restart_g6190.BUFFERS))  # the trainer refills them
            self.assertEqual(read(run / '.retention' / S.CLEANUP_RECEIPT)['status'], 'done')
            self.assertIsNone(S.clean_buffers(root, run))  # once
            (run / '.retention' / S.CLEANUP_RECEIPT).unlink()
            write_json(run / 'state.json', dict(state, iteration=7120, recent_training=[dict(iteration=7119)]))
            self.assertIn('trained', S.clean_buffers(root, run)['skipped'])  # never after training: nothing removed
            self.assertTrue((run / 'teacher-labels').is_dir())
            write_json(run / 'state.json', dict(state, signature=dict(config={})))
            (run / '.retention' / S.CLEANUP_RECEIPT).unlink()
            self.assertIsNone(S.clean_buffers(root, run))  # not a restart


if __name__ == '__main__':
    unittest.main()
