"""g8994 revision: the history pool's strength route readmits evicted top-3 checkpoints, and the PPO entropy weight
.0008 -> .00064 of every group from the generation after the adoption (a second coefficient step), over the g8564
recipe; and the per-call GPU memory cap (gpu_memory) with its training floor."""
import copy
import inspect
import unittest
from unittest import mock

import torch

from brass_ai.recovery import entropy_schedule as S
from brass_ai.recovery import gpu_memory as M
from brass_ai.recovery import pool_distinctness as D
from brass_ai.recovery import training_revision_g8564 as g8564
from brass_ai.recovery import training_revision_g8994 as R

import test_g8564_revision as before
import test_g6370_pool_revision as pool_tests

AT = 8994
FIRST, SECOND = before.AT + 1, AT + 1
OLD, MID, NEW = dict.fromkeys(S.GROUPS, .001), dict.fromkeys(S.GROUPS, .0008), dict.fromkeys(S.GROUPS, .00064)


def state(config, generation=AT, **kwargs):
    return before.state(config, generation, **kwargs)


class Recipe(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        before.Recipe.setUpClass()
        cls.current = before.Recipe.after  # the g8564 recipe
        cls.after = R.configure(cls.current, state(cls.current))

    def test_only_the_entropy_step_and_the_block_change_and_the_previous_recipe_comes_back(self):
        from brass_ai.recovery.config import validate_config
        from brass_ai.rust_backend.lab_teacher_activation import is_on
        current, after = self.current, validate_config(copy.deepcopy(self.after))
        self.assertEqual(sorted(k for k in set(current) | set(after) if current.get(k) != after.get(k)), [R.KEY, 'update'])
        self.assertEqual([k for k in after['update'] if after['update'][k] != current['update'][k]], [S.KEY])
        schedule = after['update'][S.KEY]
        self.assertEqual(schedule[S.CHANGE], dict(contract=S.STEPS_CONTRACT, steps=[
            dict(start_generation=FIRST, final=MID), dict(start_generation=SECOND, final=NEW)]))
        self.assertEqual({k: v for k, v in schedule.items() if k != S.CHANGE},
                         {k: v for k, v in current['update'][S.KEY].items() if k != S.CHANGE})
        self.assertEqual(after['opponent_pool'], current['opponent_pool'])  # the pool rule is in the block
        self.assertEqual((R.readmit_evicted(current), R.readmit_evicted(after)), (False, True))
        self.assertEqual(g8564.ppg_grad_clip(after), 3.)
        self.assertEqual(R.previous(after), current); self.assertTrue(is_on(after))
        self.assertEqual(R.summary(after)['from_generation'], AT)
        self.assertEqual(R.tag(after), 'top3readmit-entropy000064')
        self.assertEqual(R.configure(after, state(current, AT + 3)), after)  # kept unchanged afterwards

    def test_the_entropy_weight_steps_again_from_the_next_generation(self):
        new = self.after['update'][S.KEY]
        self.assertEqual([S.weights(new, 100, g) for g in (FIRST - 1, FIRST, AT, SECOND, SECOND + 40)],
                         [OLD, MID, MID, NEW, NEW])
        saved = before.committed(self.current, AT)  # the committed schedule holds g8564's one step
        self.assertEqual(saved['applied'], MID)
        s = S.restore(self.after, saved, AT)
        self.assertEqual(s['applied'], NEW); self.assertEqual(s['config'], new)
        self.assertEqual({k: s[k] for k in ('progress', 'held', 'insolvency', 'insolvency_steps_applied', 'started_at')},
                         {k: saved[k] for k in ('progress', 'held', 'insolvency', 'insolvency_steps_applied', 'started_at')})
        self.assertEqual(S.restore(self.after, s, AT), s)  # a retry before the first commit
        update = self.after['update']
        self.assertEqual(S.behavior_weights(update, before.Behavior(update, SECOND, 100, NEW)), NEW)
        self.assertEqual(S.behavior_weights(update, before.Behavior(update, AT, 100, MID)), MID)
        with self.assertRaisesRegex(ValueError, 'differ'):
            S.behavior_weights(update, before.Behavior(update, SECOND, 100, MID))
        later, report = S.advance(s, self.after, generation=SECOND, healthy=True)
        self.assertEqual((report['effective_alpha'], report['next_alpha'], report['reason']), (NEW, NEW, 'complete'))
        change = report[S.CHANGE]
        self.assertEqual((change['active'], change['start_generation'], change['final'], len(change['steps'])),
                         (True, SECOND, NEW, 2))
        self.assertEqual(later['progress'], 100)
        _, report = S.advance(saved, self.current, generation=AT + 1, healthy=True)  # the 1.0.0 report is unchanged
        self.assertEqual(report[S.CHANGE], dict(contract=S.CHANGE_CONTRACT, start_generation=FIRST, final=MID, active=True))

    def test_the_step_is_prospective_and_earlier_steps_are_kept(self):
        with self.assertRaisesRegex(ValueError, 'prospectively'):
            S.restore(self.after, before.committed(self.current, AT + 1), AT + 1)
        with self.assertRaisesRegex(ValueError, 'prospectively'):
            S.restore(self.after, before.committed(self.current, AT, progress=99), AT)
        adopted = S.restore(self.after, before.committed(self.current, AT), AT)
        with self.assertRaisesRegex(ValueError, 'silently alter'):
            S.restore(self.current, adopted, AT)  # the step cannot be dropped
        moved = copy.deepcopy(self.after); moved['update'][S.KEY][S.CHANGE]['steps'][0]['start_generation'] = FIRST + 1
        with self.assertRaisesRegex(ValueError, 'silently alter'):
            S.restore(moved, before.committed(self.current, AT), AT)  # nor g8564's step changed with it
        with self.assertRaisesRegex(ValueError, 'after the last'):
            S.later_change(self.current['update'][S.KEY][S.CHANGE], FIRST, .00064)

    def test_refusals(self):
        from brass_ai.recovery.config import validate_config
        with self.assertRaisesRegex(ValueError, 'g8564'): R.configure(before.Recipe.current, state(before.Recipe.current))
        for edit in (lambda c: c[R.KEY].update(entropy_weight=.0008),
                     lambda c: c[R.KEY]['pool_strength'].update(readmit_evicted=False),
                     lambda c: c[R.KEY].update(from_generation=AT + 1),
                     lambda c: c['update'][S.KEY].update({S.CHANGE: g8564.entropy_change(c[g8564.KEY])}),
                     lambda c: c['update'][S.KEY][S.CHANGE]['steps'][1]['final'].update(canal_action=.0008),
                     lambda c: c['update'][S.KEY][S.CHANGE]['steps'].reverse(),
                     lambda c: c.pop(g8564.KEY)):
            bad = copy.deepcopy(self.after); edit(bad)
            with self.assertRaises(ValueError): validate_config(bad)

    def test_transitions_adopt_once_and_keep_it(self):
        from brass_ai.rust_backend.lab_shadow_config import signature_transition
        from test_g6190_restart import signature
        self.assertTrue(signature_transition(signature(self.current), signature(self.after)))
        self.assertTrue(signature_transition(signature(self.after), signature(self.after)))
        self.assertFalse(signature_transition(signature(self.after), signature(self.current)))
        changed = copy.deepcopy(self.after); changed['update'][S.KEY][S.CHANGE]['steps'][1]['start_generation'] = AT + 2
        self.assertFalse(signature_transition(signature(self.current), signature(changed)))

    def test_the_wrappers_pass_the_flags(self):
        from pathlib import Path
        from brass_ai.learning.contracts import SOURCE_ROOT
        from brass_ai.recovery import league, quality_pool
        scripts = Path(SOURCE_ROOT) / 'scripts'
        g6190 = (scripts / 'continue-rust-g6190.py').read_text()
        self.assertEqual(g6190.count("'--readmit-top3-entropy-00064'"), 2)
        self.assertEqual(g6190.count("'--gpu-memory-cap-gib'"), 2)
        self.assertIn("'--readmit-top3-entropy-00064'", (scripts / 'continue-rust-g1491.py').read_text())
        shadow = (scripts / 'continue-rust-shadow.py').read_text()
        self.assertIn("kwargs['readmit_top3_entropy_00064']=True", shadow)
        self.assertIn("['--gpu-memory-cap-gib',f'{cap:g}']", shadow)
        self.assertIn('readmit_evicted=readmit_evicted(config)', inspect.getsource(league))
        self.assertIn('readmit_evicted=readmit_evicted', inspect.getsource(quality_pool.finish))
        from brass_ai.step5.cli import parser
        args = parser().parse_args(['train', '--gpu-memory-cap-gib', '20'])
        self.assertEqual(args.gpu_memory_cap_gib, 20.)
        self.assertIsNone(parser().parse_args(['train']).gpu_memory_cap_gib)


class PoolReadmission(unittest.TestCase):
    setUp = pool_tests.Admission.setUp
    load = pool_tests.Admission.load
    finish = pool_tests.Admission.finish

    def ratings(self):
        import json
        report = self.run / 'ratings/report.json'; report.parent.mkdir(parents=True)
        path = 'artifacts/step5/run/population/top.pt'
        (self.root / path).write_bytes(b'w')
        agents = {'generation-000070': dict(kind='model', checkpoint=dict(generation=70, model_id=pool_tests.STRONG, path=path,
                                                                          sha256='s' * 64)),
                  'generation-000030': dict(kind='model', checkpoint=dict(generation=30, model_id='model-3', path='x.pt'))}
        report.write_text(json.dumps(dict(generation=90, ratings={'generation-000070': dict(points=250.),
                                                                  'generation-000030': dict(points=240.)})))
        self.shift[path] = 1.6; self.extra_ids = {path: pool_tests.STRONG}
        return dict(agents=agents, latest_report=dict(path=report.relative_to(self.root).as_posix()))

    def test_an_evicted_top_rated_checkpoint_enters_again_with_the_revision(self):
        ratings = self.ratings()
        evicted = copy.deepcopy(self.pool); evicted['events'].append(dict(evicted=dict(model_id=pool_tests.STRONG)))
        _, event = self.finish(evicted, 1., 100, ratings=ratings)  # unchanged without the revision
        self.assertFalse(event['admitted'])
        self.assertEqual([r['status'] for r in event['strength']['candidates']], ['evicted_before'])
        self.assertNotIn('readmit_evicted', event['strength'])
        from brass_ai.recovery import quality_pool as q
        D._DRAWS.clear(); D._PROBES.clear()
        with mock.patch.object(D, 'strength_candidates', wraps=D.strength_candidates) as spy, \
                mock.patch.object(D, 'finish', wraps=D.finish) as finish:
            pool = copy.deepcopy(evicted); pool['generation'] = 100
            self.shift['generation-100.pt'] = 1.; self.ids = {m['path']: m['model_id'] for m in pool['members'] if 'path' in m}
            self.ids.update(self.extra_ids)
            from test_g6370_pool_revision import UPDATE, decisions, policy  # noqa: the helpers only
            positions = D.sample_positions(decisions(100), D.SETTINGS, 100, D.draw_size(pool))
            with mock.patch('brass_ai.learning.checkpoint.load_checkpoint', side_effect=self.load):
                result, event = q.finish(self.root, self.run, pool, policy(1.), dict(model_id='new', generation=100,
                    path='generation-100.pt'), None, UPDATE, dict(health=dict(ok=True)), positions=positions,
                    ratings=ratings, readmit_evicted=True)
        self.assertEqual(finish.call_args.kwargs['readmit_evicted'], True)
        self.assertEqual(spy.call_args.args[-1], True)
        self.assertEqual((event['admitted'], event['route']), (True, 'strength'))
        row, = event['strength']['candidates']
        self.assertEqual((row['status'], row['evicted_before']), ('admitted', True))
        self.assertTrue(event['strength']['readmit_evicted'])
        self.assertEqual(result['members'][-1]['model_id'], pool_tests.STRONG)
        q.validate_state(result, result['config'], 100)


class GpuCap(unittest.TestCase):
    """The cap on a mocked 96 GiB CUDA device (the tests run on the CPU build of torch)."""
    GIB = 2 ** 30

    def setUp(self):
        self.addCleanup(setattr, M, '_CAP', None)
        self.allocated, self.reserved, self.free = 2 * self.GIB, 4 * self.GIB, 50 * self.GIB
        properties = mock.Mock(total_memory=96 * self.GIB)
        for name, value in dict(is_available=lambda: True, current_device=lambda: 0,
                                get_device_properties=lambda d: properties,
                                memory_allocated=lambda d=None: self.allocated, memory_reserved=lambda d=None: self.reserved,
                                mem_get_info=lambda d=None: (self.free, 96 * self.GIB)).items():
            patcher = mock.patch.object(torch.cuda, name, value); patcher.start(); self.addCleanup(patcher.stop)
        self.fraction = mock.patch.object(torch.cuda, 'set_per_process_memory_fraction').start()
        self.addCleanup(mock.patch.stopall)

    def test_no_cap_changes_nothing(self):
        self.assertIsNone(M.set_cap('cuda', None)); self.assertIsNone(M.cap())
        self.assertIsNone(M.room('cuda')); self.assertEqual(M.free_bytes('cuda'), self.free)
        self.fraction.assert_not_called()

    def test_the_cap_sets_the_allocator_fraction_and_bounds_the_stores(self):
        receipt = M.set_cap('cuda', 20)
        self.fraction.assert_called_once_with(20 / 96, torch.device('cuda', 0))
        self.assertEqual((receipt['cap_bytes'], receipt['raised_to_floor']), (20 * self.GIB, False))
        self.assertEqual(M.room('cuda'), 20 * self.GIB - self.allocated - M.HEADROOM_BYTES)
        self.assertIsNone(M.room('cpu'))
        self.assertEqual(M.free_bytes('cuda'), 18 * self.GIB)  # the cap less what is allocated
        self.free = self.GIB
        self.assertEqual(M.free_bytes('cuda'), 3 * self.GIB)  # the device's free plus this process's cached blocks
        self.allocated = 19 * self.GIB
        self.assertEqual(M.room('cuda'), 0)

    def test_a_request_below_the_floor_is_raised_to_it(self):
        receipt = M.set_cap('cuda', 4)
        self.assertEqual((receipt['cap_bytes'], receipt['requested_gib'], receipt['raised_to_floor']),
                         (int(M.FLOOR_GIB * self.GIB), 4., True))
        with self.assertRaisesRegex(ValueError, 'above the device'): M.set_cap('cuda', 200)
        with self.assertRaisesRegex(ValueError, 'positive'): M.set_cap('cuda', 0)
        with self.assertRaisesRegex(ValueError, 'CUDA'): M.set_cap('cpu', 20)

    def test_the_optional_stores_stay_on_the_host_without_room(self):
        from brass_ai.recovery import teacher_term, updates
        M.set_cap('cuda', 9)  # room: 9 - 2 - 6.5 = .5 GiB
        rows = updates.DeviceRows.__new__(updates.DeviceRows)
        rows.device = torch.device('cuda'); rows.failed = None; rows.actions = rows.first = rows.states = None
        rows.metrics = dict(bytes=0); rows.widths = [1]
        with mock.patch.object(updates.DeviceRows, '_estimate', return_value=self.GIB):
            self.assertFalse(rows.ready(mock.Mock(encoded=[object()]), False))
        self.assertEqual(rows.failed, 'memory_cap')
        self.assertIn('room(device)', inspect.getsource(teacher_term.StagedRows.build))


if __name__ == '__main__':
    unittest.main()
