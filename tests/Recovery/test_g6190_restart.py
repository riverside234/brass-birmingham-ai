"""g6190 restart: the source run's recipe with the soft head back at weight 8 over all legal actions and one more pool
member (the g6630 hot fix), new PPO and PPG Adam whose clip rescales are moot, imported rated checkpoints that are
opponents only, the source's buffer cleanup, and the restart's pass over its source run's rating registry writing
nothing."""
import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

from brass_ai.recovery import training_revision_g3423 as g3423
from brass_ai.recovery import training_revision_g5466 as g5466
from brass_ai.recovery import training_revision_g5685 as g5685
from brass_ai.recovery import training_revision_g6230 as g6230
from brass_ai.recovery import training_revision_g6670 as g6670
from brass_ai.recovery import training_revision_g6190 as R

SOURCE = dict(run='artifacts/step5/joint7-v11-2-g4970-rail025-soft8-beta0.02', generation=6190, model_id='a' * 64,
              checkpoint='artifacts/step5/joint7-v11-2-g4970-rail025-soft8-beta0.02/population/weights-a.pt')


def current_recipe():
    """The source run's recipe shape at its latest commit: g6670 on g6230, soft weight 8 -> 4 at g6547."""
    from test_g6670_revision import NORMS, before_recipe
    return g3423.set_weight(g6670.configure(before_recipe(), 6670, gradient_norms=NORMS), 4., 6547)


def signature(config):
    from test_training_g3140 import signature as sign
    return sign(config)


class Recipe(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.current = current_recipe(); cls.after = R.configure(cls.current, 6190, source=SOURCE)

    def test_the_soft_head_rolls_back_the_pool_grows_by_one_and_nothing_else_changes(self):
        from brass_ai.recovery.config import validate_config
        from brass_ai.rust_backend.lab_teacher_activation import is_on
        current, after = self.current, validate_config(copy.deepcopy(self.after))
        changed = sorted(k for k in set(current) | set(after) if current.get(k) != after.get(k))
        self.assertEqual(changed, ['g6190_restart', 'opponent_pool', 'population', 'soft_policy'])
        self.assertEqual([r['max'] for r in after['opponent_pool']['max_scored_members']][-1], 24)
        self.assertEqual(sum(after['population'].values()), 25)
        before = R.previous(after)
        self.assertEqual((before['opponent_pool'], before['population']), (current['opponent_pool'], current['population']))
        self.assertEqual(after['soft_policy'], g3423.previous_settings(current['soft_policy']))  # the block at g6190
        self.assertEqual(after['soft_policy']['weight'], 8.); self.assertNotIn('weight_change', after['soft_policy'])
        self.assertEqual((g6230.masked_soft_targets(current), g6230.masked_soft_targets(after)), (True, False))
        self.assertEqual((g6230.masked_soft_heldout(current), g6230.masked_soft_heldout(after)), (True, True))
        self.assertEqual((g6230.soft_rate(current, 6250), g6230.soft_rate(after, 6250)), (1e-4, None))
        self.assertEqual(g6670.ppg_grad_clip(after), 3.); self.assertEqual(after['update']['grad_clip'], 6.5)
        self.assertTrue(is_on(after)); self.assertEqual(R.tag(after), 'restart6190-soft8-unmasked')
        self.assertEqual(R.summary(after)['source'], SOURCE)
        self.assertNotIn(R.KEY, R.previous(after))

    def test_refusals(self):
        from brass_ai.recovery.config import validate_config
        with self.assertRaisesRegex(ValueError, 'already a g6190 restart'):
            R.configure(self.after, 6190, source=SOURCE)
        with self.assertRaisesRegex(ValueError, 'through the g6670 revision'):
            R.configure(g6670.previous(self.current), 6190, source=SOURCE)
        from test_g6670_revision import NORMS, before_recipe
        six = g3423.set_weight(g6670.configure(g3423.set_weight(before_recipe(), 6., 6000), 6670, gradient_norms=NORMS),
                               4., 6547)  # weight 6 at g6190
        with self.assertRaisesRegex(ValueError, 'not at weight 8'):
            R.configure(six, 6190, source=SOURCE)
        with self.assertRaisesRegex(ValueError, 'Invalid g6190 restart source'):
            R.configure(self.current, 6190, source=dict(SOURCE, generation=6191))
        bad = copy.deepcopy(self.after); bad[R.KEY]['soft_policy']['weight'] = 4.
        with self.assertRaisesRegex(ValueError, 'Invalid g6190 restart'):
            validate_config(bad)
        bad = copy.deepcopy(self.after); bad['opponent_pool']['max_scored_members'][-1]['max'] = 23
        bad['population']['anchors'] -= 1
        with self.assertRaises(ValueError):  # recipe recognition refuses it first (the pool no longer peels to 23)
            validate_config(bad)
        grown = copy.deepcopy(self.current); grown['opponent_pool']['max_scored_members'][-1]['max'] = 24
        grown['population']['anchors'] += 1
        with self.assertRaisesRegex(ValueError, 'adds one member'):
            R.configure(grown, 6190, source=SOURCE)
        bad = copy.deepcopy(self.after); bad['soft_policy'] = copy.deepcopy(self.current['soft_policy'])
        bad['soft_policy']['weight_change']['generation'] = 6100  # weight 4 already in force at g6190
        with self.assertRaisesRegex(ValueError, 'soft weight 8 at its restart generation'):
            validate_config(bad)
        validate_config(g3423.set_weight(self.after, 6., 6300))  # a later reviewed weight change on the new run

    def test_transitions_keep_the_block(self):
        from brass_ai.rust_backend.lab_shadow_config import signature_transition
        after = self.after
        self.assertTrue(signature_transition(signature(after), signature(after)))
        self.assertTrue(signature_transition(signature(after), signature(g3423.set_weight(after, 6., 6300))))
        self.assertFalse(signature_transition(signature(self.current), signature(after)))  # a new run, not a transition
        self.assertFalse(signature_transition(signature(after), signature(R.previous(after))))


class FreshAdam(unittest.TestCase):
    """The revisions' one-time rescales find their receipts in the new Adam groups and do nothing."""

    @classmethod
    def setUpClass(cls):
        cls.config = R.configure(current_recipe(), 6190, source=SOURCE)
        cls.receipts = R.fresh_adam_receipts(cls.config, 6190)

    def test_one_receipt_per_rescale_at_its_revisions_adoption(self):
        r = self.receipts
        self.assertEqual({k: (v['revision'], v['generation'], v['clip']) for k, v in r['ppg'].items()},
                         {g5466.GROUP_KEY: ('g5466', self.config[g5466.KEY]['from_generation'], 3.),
                          g5685.PPG_GROUP_KEY: ('g5685', 5685, 3.), g6230.PPG_GROUP_KEY: ('g6230', 6230, 3.),
                          g6670.PPG_GROUP_KEY: ('g6670', 6670, 3.)})
        self.assertEqual({k: (v['revision'], v['clip']) for k, v in r['ppo'].items()}, {g5685.PPO_GROUP_KEY: ('g5685', 6.5)})
        self.assertTrue(all(v['first_moment'] == v['second_moment'] == 1. and v['restart_generation'] == 6190
                            for p in r.values() for v in p.values()))

    def test_the_rescale_chains_are_no_ops_on_the_stamped_adams(self):
        from brass_ai.recovery.branch_restart import ppo_optimizer
        from brass_ai.recovery.restart_g6190 import stamp_adam
        from brass_ai.recovery.resume import apply_optimizer_config
        model = torch.nn.Linear(3, 2)
        ppg = stamp_adam(torch.optim.Adam(model.parameters()).state_dict(), self.receipts['ppg'])
        ppo = stamp_adam(ppo_optimizer(self.config, model), self.receipts['ppo'])
        for generation in (6190, 6191, 6700):
            adam = torch.optim.Adam(model.parameters()); adam.load_state_dict(copy.deepcopy(ppg))
            chain = (g5466.rescale_ppg, g5685.rescale_ppg, g6230.rescale_ppg, g6670.rescale_ppg)
            self.assertEqual([f(adam, self.config, generation) for f in chain], [None] * 4)
            adamw = torch.optim.AdamW(model.parameters()); adamw.load_state_dict(copy.deepcopy(ppo))
            applied = apply_optimizer_config(adamw, self.config, generation)
            self.assertNotIn('optimizer_revision', applied); self.assertNotIn('clip_revision', applied)
            from brass_ai.recovery.learning_rate import KEY as WARMUP
            self.assertEqual(adamw.param_groups[0][WARMUP]['base_lr'], self.config['learning_rate'])  # warm-up restarts
        with self.assertRaisesRegex(ValueError, 'runs once'):
            g5466.rescale_ppg(torch.optim.Adam(model.parameters()), self.config, 6191)  # an unstamped new Adam
        with self.assertRaisesRegex(ValueError, 'one new Adam group'):
            adam = torch.optim.Adam(model.parameters()); model(torch.ones(1, 3)).sum().backward(); adam.step()
            stamp_adam(adam.state_dict(), self.receipts['ppg'])  # a trained Adam is never stamped


class Phase(unittest.TestCase):
    """The teacher phase after the restart: training over all legal actions, no fixed soft rate, and the soft held-out
    check of g6230-g6969 (visited-only targets, before and after PPO) for a comparable measure."""

    @classmethod
    def setUpClass(cls):
        from test_soft_head_revision_g6230 import Phase as G6230Phase
        G6230Phase.setUpClass.__func__(cls)
        cls.phase = G6230Phase.phase

    def test_the_soft_head_trains_over_all_legal_actions_and_keeps_the_g6969_check(self):
        from test_soft_policy_g3423 import soft_settings
        from brass_ai.recovery import soft_policy
        from brass_ai.recovery.value_preservation import TrunkGradients
        config = dict(seed=5, teacher_revision=1, soft_policy=soft_settings(), soft_head_revision=dict(from_generation=3270),
                      g6190_restart={})
        p = self.phase(config)
        calls = []
        heldout, masked = soft_policy.SoftPolicy.heldout, soft_policy.SoftPolicy.heldout_masked
        with mock.patch.object(soft_policy.SoftPolicy, 'heldout', lambda s, *a: calls.append('all') or heldout(s, *a)), \
                mock.patch.object(soft_policy.SoftPolicy, 'heldout_masked', lambda s, *a: calls.append('masked') or masked(s, *a)):
            term = p.prepare(self.model); term.plan(2)
            self.assertFalse(p.soft.masked)
            for step in (1, 2):
                term.apply(self.model, TrunkGradients(self.model), step); self.model.zero_grad(set_to_none=True)
            p.after_ppo(self.model)
            report = p.finish(self.model, {})
        self.assertEqual(calls, ['masked', 'masked'])  # before and after PPO, not after PPG, as at g6969
        soft = report['heldout']['soft']
        self.assertEqual(set(soft) - {'scope'}, {'before', 'after_ppo', 'ppo_delta', 'after_ppo_seconds'})
        self.assertEqual((soft['before']['rows'], soft['before']['skipped_rows']), (4, 2))
        self.assertNotIn('masked_targets', report['term']['soft'])  # the training targets are not masked
        self.assertFalse(str(report['term']['soft']['learning_rate'].get('source')).startswith('g6230'))


class SourceCleanup(unittest.TestCase):
    """The restart's one-time rating cleanup over runs it shares checkpoints with: names the source already retired
    itself are skipped, and nothing is written into the source run."""

    def test_nothing_planned_writes_nothing_there(self):
        from brass_ai.bank import read
        from brass_ai.recovery import rating_parent_cleanup as C
        from test_g6670_revision import ParentCleanup
        with tempfile.TemporaryDirectory() as tmp:
            root, parent, child, state = ParentCleanup.tree(None, tmp)
            first = C.cleanup(root, child, state, generation=6671)  # the source's own g6670 pass
            self.assertEqual(first['parents']['artifacts/step5/parent']['removed'], 3)
            backup = parent / 'configuration-history/g6670-rating-cleanup/state-before.json'
            backup.unlink(); before = (parent / 'state.json').read_bytes()
            restart = root / 'artifacts/step5/restart'; restart.mkdir()
            again = copy.deepcopy(state); again['iteration'] = 6191
            summary = C.cleanup(root, restart, again, generation=6191)
            item = summary['parents']['artifacts/step5/parent']
            self.assertEqual((summary['status'], item['planned'], item['removed']), ('done', 0, 0))
            self.assertFalse(backup.exists()); self.assertEqual((parent / 'state.json').read_bytes(), before)
            self.assertIsNone(C.cleanup(root, restart, again, generation=6192))
            self.assertNotIn('backup', read(restart / '.retention' / C.RECEIPT)['parents']['artifacts/step5/parent'])



class Imported(unittest.TestCase):
    """The source's checkpoints rated after the restart are opponents and fit parameters, never this run's previous
    rated checkpoint or the alerts' candidate."""

    def test_the_previous_checkpoint_and_the_candidate_are_this_runs_own(self):
        from brass_ai.recovery.rating_coverage import imported
        from brass_ai.recovery.ratings import alerts
        self.assertTrue(imported('source-generation-006950')); self.assertFalse(imported('generation-006190'))
        agents = {n: dict(kind='model', checkpoint=dict(generation=g, model_id=n)) for n, g in
                  (('generation-006190', 6190), ('generation-006210', 6210), ('source-generation-006950', 6950))}
        point = lambda p: dict(points=p, points_ci95=None, theta=p / 173.7)
        report = dict(ratings={'generation-006190': point(220.), 'generation-006210': point(210.),
                               'source-generation-006950': point(250.)})
        panel = dict(panels={'v4-panel': dict(learner_win_share=None)})
        out = alerts(report, dict(agents=agents), panel, [])
        self.assertEqual((out['candidate'], out['best']), ('generation-006210', 'source-generation-006950'))


class SourceBuffers(unittest.TestCase):
    """The source run's own replay buffers go once the new run is prepared; another run's pin keeps a file."""

    def test_the_four_buffer_folders_go_and_a_pinned_file_stays(self):
        from brass_ai.bank import read
        from brass_ai.recovery import restart_g6190 as S
        from brass_ai.step5.league import write_json
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); step5 = root / 'artifacts' / 'step5'
            source, run, other = step5 / 'source', step5 / 'restart', step5 / 'other'
            for name in S.BUFFERS:
                for f in ('a.json.gz', 'sub/b.npz'):
                    path = source / name / f; path.parent.mkdir(parents=True, exist_ok=True); path.write_bytes(b'x' * 10)
            keep = source / 'population' / 'weights-a.pt'; keep.parent.mkdir(parents=True); keep.write_bytes(b'w')
            own = 'artifacts/step5/source/teacher-labels/a.json.gz'
            write_json(source / 'state.json', dict(format='step5-recovery-league/2.2.0', teacher_phase=dict(buffer=[own])))
            pinned = 'artifacts/step5/source/search-values/sub/b.npz'
            other.mkdir(parents=True)
            write_json(other / 'state.json', dict(format='step5-recovery-league/2.2.0', teacher_phase=dict(buffer=[pinned])))
            with self.assertRaisesRegex(ValueError, 'not prepared'):
                S.clean_source_buffers(root, source, run)
            run.mkdir(parents=True); write_json(run / 'state.json', dict(format='step5-recovery-league/2.2.0'))
            summary = S.clean_source_buffers(root, source, run)
            self.assertEqual((summary['removed_files'], summary['removed_bytes'], summary['kept_pinned']), (7, 70, 1))
            self.assertEqual([n for n in S.BUFFERS if (source / n).exists()], ['search-values'])
            self.assertEqual(sorted(p.name for p in (source / 'search-values').rglob('*') if p.is_file()), ['b.npz'])
            self.assertTrue(keep.is_file())  # weights, states and evidence are not buffers
            receipt = read(source / '.retention' / S.CLEANUP_RECEIPT)
            self.assertEqual(receipt['status'], 'done'); self.assertIn(pinned, receipt['folders']['search-values']['kept_pinned'])
            self.assertIsNone(S.clean_source_buffers(root, source, run))  # once
            self.assertTrue(S.source_buffers_removed(source))



class Backend(unittest.TestCase):
    """The run's backend record is the source's latest one bound to the restart recipe (lab_backend.validate_state)."""

    def test_a_run_prepared_with_the_snapshots_record_is_rebound_once(self):
        from brass_ai.bank import read, sha
        from brass_ai.learning.contracts import digest
        from brass_ai.recovery import restart_g6190 as S
        from brass_ai.step5.league import write_json
        config = R.configure(current_recipe(), 6190, source=SOURCE)
        latest = dict(contract='brass-ordinary-backend/1.0.0', mode='rust', implementation='q' * 64,
                      config_sha256='c' * 64, teacher=dict(generation=6670, ppg_beta_floor=.25))
        snapshot = dict(latest, config_sha256='s' * 64, teacher=dict(generation=4970, ppg_beta_floor=.2))
        bound = S.bound_backend(dict(native_backend=latest), config)
        self.assertEqual(bound, dict(latest, config_sha256=digest(config)))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); source, run = root / 'artifacts/step5/source', root / 'artifacts/step5/restart'
            source.mkdir(parents=True); run.mkdir(parents=True)
            write_json(source / 'state.json', dict(native_backend=latest))
            output = run / 'generation-6190.pt'
            torch.save(dict(model_id='m' * 64, training=dict(native_backend=snapshot, native_backend_execution='old')),
                       output)
            entry = dict(path=output.relative_to(root).as_posix(), sha256=sha(output), generation=6190, model_id='m' * 64)
            state = dict(format='step5-recovery-league/2.2.0', iteration=6190, signature=dict(config=config),
                         native_backend=snapshot, history=[dict(entry, generation=6170), entry], resume=[entry],
                         recent_training=[])
            write_json(run / 'state.json', state)
            with mock.patch.object(S, 'execution', lambda: 'now'):
                summary = S.rebind_backend(root, source, run)
                self.assertEqual(summary, dict(checkpoint=entry['path'], config_bound=False, teacher_receipt_changed=True))
                after = read(run / 'state.json')
                saved = torch.load(output, weights_only=True)['training']
                self.assertEqual((after['native_backend'], saved['native_backend'], saved['native_backend_execution']),
                                 (bound, bound, 'now'))
                self.assertEqual(after['history'][-1]['sha256'], sha(output)); self.assertEqual(after['resume'], after['history'][-1:])
                self.assertEqual(after['history'][0], state['history'][0])
                self.assertIsNone(S.rebind_backend(root, source, run))  # once
                # A trained run's later transitions (g6370 onwards) rebind the record to their own recipe: no repair.
                for trained in (dict(recent_training=[dict(generation=6191)]), dict(iteration=6430)):
                    changed = dict(after, native_backend=snapshot, **trained)
                    write_json(run / 'state.json', changed)
                    self.assertIsNone(S.rebind_backend(root, source, run))
                    self.assertEqual(read(run / 'state.json'), changed)
                write_json(run / 'state.json', dict(after, native_backend=snapshot, resume=[]))
                with self.assertRaisesRegex(ValueError, 'not trained yet'):
                    S.rebind_backend(root, source, run)


if __name__ == '__main__':
    unittest.main()
