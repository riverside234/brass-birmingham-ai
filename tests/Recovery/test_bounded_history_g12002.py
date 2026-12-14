"""g12002: committed buffers and reports stop growing with the run."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

from brass_ai.learning.contracts import SOURCE_ROOT


class TeacherRetired(unittest.TestCase):
    def receipt(self, generation, split='train'):
        from brass_ai.recovery import teacher_buffer as T
        return dict(contract=T.CONTRACT, path=f'teacher-labels/generation-{generation:06d}-{split}.jsonl.gz',
                    generation=generation, split=split, rows=1, model_id='m', reward_id='r', profile_digest='id',
                    sha256=f'{generation:063x}{int(split == "heldout")}')

    def test_only_recent_retirements_stay_listed_and_this_iterations_rows_are_released(self):
        from brass_ai.recovery import teacher_buffer as T
        buffer = T.TeacherBuffer.__new__(T.TeacherBuffer)
        buffer.identity, buffer.iterations, buffer.heldout_lag, buffer.c_scale, buffer.mixed_scales = 'id', 8, 1, .1, None
        buffer.retired = [self.receipt(g) for g in range(8136, 11980)]  # every receipt since the restart, as before
        buffer.pending = ([self.receipt(g) for g in range(11993, 12002)] +
                          [self.receipt(g, 'heldout') for g in range(11992, 12002)])
        buffer._rows = {r['sha256']: ('row',) for r in buffer.pending}
        kept = buffer.window(12002)
        self.assertEqual([(r['generation'], r['split']) for r in buffer.retired],
                         [(11978, 'train'), (11979, 'train'), (11993, 'train'), (11994, 'train'),
                          (11992, 'heldout'), (11993, 'heldout')])
        self.assertEqual(len(kept), 15)
        with tempfile.TemporaryDirectory() as temp:
            shard = Path(temp) / 'shard'; shard.write_bytes(b'x')
            buffer.paths = lambda receipt: (shard, Path(temp) / 'no-sidecar')
            buffer.owner = lambda: None
            buffer.committed(12002, state=dict(iteration=12002, teacher_phase=dict(buffer=buffer.payload())))
        self.assertEqual(set(buffer._rows), {r['sha256'] for r in kept})  # the four retiring now are released
        buffer.window(12003)
        self.assertEqual(min(r['generation'] for r in buffer.retired), 11979)


class ValueRetired(unittest.TestCase):
    def test_recent_retirements_stay_listed_and_older_shards_pass_the_directory_check(self):
        from brass_ai.recovery.search_value_rows import RETIRED_GENERATIONS, ValueBuffer
        from brass_ai.recovery.search_value_schedule import HELDOUT_ITERATIONS
        self.assertGreater(RETIRED_GENERATIONS, max(16, HELDOUT_ITERATIONS))  # windows and search_head_refresh's reads
        with tempfile.TemporaryDirectory(dir=SOURCE_ROOT / 'artifacts') as temp:
            values = Path(temp) / 'search-values'; values.mkdir()
            buffer = ValueBuffer(values, 'reward')
            published = []
            for g in range(1, 61):
                for split in ('train', 'heldout'):
                    game = f'teacher/{g}-{split}'
                    row = dict(generation=g, split=split, reward_id='reward', game_id=game, index=0, state=[0.])
                    published.append(buffer.publish(g, split, [row], game_id=game))
                buffer.retire(g)
            payload = buffer.payload()
            self.assertEqual(sorted({r['generation'] for r in payload['receipts']}), list(range(53, 61)))
            self.assertEqual(sorted({r['generation'] for r in payload['retired']}),
                             list(range(60 - RETIRED_GENERATIONS, 53)))
            self.assertEqual(len(list(values.iterdir())), 120)  # every shard stays on disk
            # A resumed buffer takes the older shards on disk as retired before the list's horizon...
            ValueBuffer(values, 'reward', receipts=payload['receipts'], retired=payload['retired'])
            # ...and a buffer saved before g12002, with every retired receipt, still resumes and trims at its next retire.
            old = ValueBuffer(values, 'reward', receipts=payload['receipts'],
                              retired=[r for r in published if r['generation'] < 53])
            old.retire(61)
            self.assertEqual(min(r['generation'] for r in old.retired), 61 - RETIRED_GENERATIONS)
            # Still refused: an unknown shard of a listed generation, an unfinished newer one, a foreign old name.
            for name in ('000040-train-' + 'f' * 64 + '.json.gz', '000061-train.json.gz', '000001-notes.json.gz'):
                stray = values / name; stray.write_bytes(b'x')
                with self.assertRaisesRegex(Exception, 'Unknown/uncommitted value files'):
                    ValueBuffer(values, 'reward', receipts=payload['receipts'], retired=payload['retired'])
                stray.unlink()


class HistorySummary(unittest.TestCase):
    def test_summaries_keep_the_retired_count_and_the_next_cleanup_trims_older_ones(self):
        import json
        from brass_ai.recovery.history import compact, compact_history
        buffer = dict(contract='teacher-label-buffer/1.0.0', identity='id', receipts=[dict(generation=9)],
                      retired=[dict(generation=g) for g in range(8)])
        teacher = dict(buffer=buffer, collection=dict(vp=dict(all={}), collection_metrics=[{}]))
        summary = compact(dict(format='step5-recovery-report/1.0.0', iteration=9, value_phase={}, teacher_phase=teacher))
        self.assertEqual(summary['teacher_phase']['buffer'],
                         dict(contract='teacher-label-buffer/1.0.0', identity='id', receipts=[dict(generation=9)],
                              retired_count=8))
        self.assertIs(compact(summary), summary)
        old = dict(summary, teacher_phase=dict(summary['teacher_phase'], buffer=buffer))  # a summary written before
        with tempfile.TemporaryDirectory(dir=SOURCE_ROOT / 'artifacts') as temp:
            path = Path(temp) / 'retention-history.json'
            path.write_text(json.dumps({'iteration-0009/report.json': dict(sha256='x', summary=old)}))
            compact_history(temp)  # a cleanup that archives nothing new
            self.assertEqual(json.loads(path.read_text())['iteration-0009/report.json']['summary'], summary)


class VpPayments(unittest.TestCase):
    def test_each_report_carries_only_its_own_tables(self):
        from brass_ai.recovery import search_value_phase as S
        phase = S.SearchValuePhase.__new__(S.SearchValuePhase)
        phase.report, phase.label_ages, phase.reward_id, phase.scoring_maps = {}, [], 'r', False
        phase.machine = SimpleNamespace(state=dict(lam=1.))
        phase.buffer = SimpleNamespace(publish=lambda *args, **kwargs: None)
        phase.options = dict(schedule={})
        payment = dict(contract='canal-and-final-delta/1.0.0', total=[1., 2., 3., 4.])
        tables = lambda ids: ([dict(job_id=f'j{i}', value_rows=[], result={}, final_spent=0.) for i in ids],
                              [dict(expected=dict(job_id=f'j{i}', game_id=f'teacher/{i}'), split='train',
                                    search=dict(reward={})) for i in ids])
        with mock.patch.object(S, 'complete_game', lambda *args, **kwargs: [dict(vp_payments=payment)]), \
                mock.patch('brass_ai.learning.reward.terminal_utility', lambda *args: np.zeros(4)):
            phase.admit(*tables([0, 1]), 1)
            phase.admit(*tables([2, 3]), 2)
        self.assertEqual(sorted(phase.report['vp_payments_per_table']), ['teacher/2', 'teacher/3'])


if __name__ == '__main__':
    unittest.main()
