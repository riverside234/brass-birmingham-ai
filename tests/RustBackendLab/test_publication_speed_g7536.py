"""g7536: the publisher's decode, preparation and feature cache, with the same results.

- SharedRows encodes each view from its changed fields only (history from its events' kept bytes, players per
  player, any other field in one call): the attached bytes and digests equal the plain formula on every row.
- A preparation whose result crosses a pickle (publisher and reader processes) skips compact_metadata: after the
  pickle the rows, targets and headers are the same plain containers, with shared values still shared.
- The feature cache is the numpy archive at zlib level 1: the same members, arrays and reader.
"""
import copy
import io
import pickle
import unittest
import zipfile
from unittest.mock import patch

import numpy as np

from brass_ai.learning.contracts import digest
from brass_ai.recovery.admitted_inputs import FrozenDict, FrozenList, _freeze
from brass_ai.recovery.canonical_inputs import _plain_dumps
from brass_ai.rust_backend import lab_features
from brass_ai.rust_backend.lab_delta import Decoder, SharedRows
from test_publisher_decode import delta_pages, synthetic_rows


def long_rows(count=60):
    """A game-like sequence: a long growing history, four players of which one changes per row, static fields."""
    rows = []; history = []
    players = [dict(seat=s, cash=10, cards=['a', 'b'], mat=[dict(level=1, built=False)] * 4) for s in range(4)]
    for step in range(count):
        history.append(dict(seat=step % 4, era='CanalEra', choice=dict(kind='build', n=step, at=[step, 2])))
        players = copy.deepcopy(players); players[step % 4]['cash'] += step
        view = dict(protocol='p', seat=step % 4, context=dict(revision=step, phase='action', round=1 + step // 8),
                    players=players, slots=[dict(id=f's{i}', owner=None) for i in range(12)],
                    links=[dict(id='l', owner=step % 3)], merchants=[], pending=None, history=copy.deepcopy(history),
                    deck_count=40 - step // 4)
        choices = [dict(id=f'c{i}', kind='build', target=[i, step % 2]) for i in range(1 + step % 5)]
        rows.append(dict(step=step, seat=step % 4, view=view, choices=choices, chosen=0,
                         behavior=dict(kind='model', probability=.5), style=[0.] * 4, intent=[0.] * 8, teacher=None))
    return rows


class SharedViewBytes(unittest.TestCase):
    def check(self, rows):
        evidence = [dict(step=i) for i in range(len(rows))]
        decoder = Decoder(); shared = SharedRows(); decoded = []
        for meta, raw in delta_pages(rows, evidence):
            for prefix, history, suffix, base, _ in decoder.split_records(meta, memoryview(raw)):
                decoded.append(shared.row(prefix, history, suffix, base))
        self.assertEqual([json_value(r) for r in decoded], [json_value(r) for r in rows])
        for row in decoded:
            if not isinstance(row['view'], FrozenDict): continue  # a fallback row: plain json.loads, no receipt
            saved = row['view']._admission
            self.assertEqual(saved.view, _plain_dumps(row['view']))
            self.assertEqual(saved.view, SharedRows()._encode(row['view'], 2))  # the g6547 formula
            self.assertEqual(saved.choices, _plain_dumps(row['choices']))
            self.assertEqual(saved.digest, digest(dict(view=row['view'], choices=row['choices'])))
        return shared

    def test_a_long_game_encodes_each_view_as_the_plain_formula(self):
        shared = self.check(long_rows())
        self.assertEqual(shared.fallbacks, 0); self.assertGreater(shared.reused, 0)

    def test_rewritten_histories_type_flips_and_fallbacks_still_match(self):
        self.check(synthetic_rows())


def json_value(value):
    import json
    return json.dumps(value, sort_keys=True)


class PickledPreparation(unittest.TestCase):
    def task(self):
        shared_choices = _freeze([dict(id='a', kind='build', target=[1, 2]), dict(id='b', kind='pass')])
        rows = []
        for i in range(12):
            view = _freeze(dict(context=dict(era='CanalEra', phase='action', round=1 + i, revision=i, extra='x'),
                                players=[dict(cash=i)]))
            choices = shared_choices if i % 3 else _freeze([dict(id=f'only{i}', kind='pass')])
            rows.append(dict(seat=i % 4, chosen=0, behavior=dict(kind='model', policy_id='learner', probability=.5),
                             view=view, choices=choices, style=[0.] * 4, intent=[0.] * 8, teacher=None,
                             _reward_return=.25 * i, _reward_id='r'))
        target = dict(win_share=[.25] * 4, placement=[1, 2, 3, 4], vp=[50, 40, 30, 20])
        data = [(row, target, ('game', row['seat']), ('encoded', i)) for i, row in enumerate(rows)]
        games = [dict(split='train', game_id='game', records=[r for r, *_ in data], setup_group='g')]
        receipt = dict(path='fixture.jsonl.gz', sha256='checked', game_id='game')
        return ([receipt], 'learner', {}, None, None), games, data

    def run_prepare(self, detach):
        from brass_ai.recovery.ingress import _prepare_inner
        task, games, data = self.task()
        with patch('brass_ai.recovery.ingress.read_shards', return_value=games), \
                patch('brass_ai.recovery.ingress.summarize', return_value={}), \
                patch('brass_ai.recovery.ingress.prepared', return_value=data):
            return _prepare_inner(task, detach=detach)

    def test_the_pickle_detaches_what_compact_metadata_did(self):
        detached = self.run_prepare(True)
        pickled = pickle.loads(pickle.dumps(self.run_prepare(False), protocol=pickle.HIGHEST_PROTOCOL))
        self.assertEqual(pickled[0], detached[0]); self.assertEqual(pickled[2], detached[2])
        self.assertEqual(len(pickled[1]), len(detached[1]))
        for (row, target, identity, encoded), (a, b, c, d) in zip(pickled[1], detached[1], strict=True):
            self.assertEqual((row, target, identity, encoded), (a, b, c, d))
            for value in (row, row['view'], row['behavior'], target, *row['choices']):
                self.assertIs(type(value), dict)
            self.assertIs(type(row['choices']), list)
        # Values shared between rows stay shared, as with compact_metadata's memo.
        rows = [r for r, *_ in pickled[1]]
        self.assertIs(rows[1]['choices'], rows[2]['choices']); self.assertIs(pickled[1][0][1], pickled[1][1][1])
        frozen = self.run_prepare(False)[1][1][0]['choices']
        self.assertIs(type(frozen), FrozenList)  # unpickled, the frozen choices are not detached here


class FeatureArchive(unittest.TestCase):
    def test_level_one_archive_has_the_same_members_and_arrays(self):
        rng = np.random.default_rng(3)
        arrays = dict(states=rng.random((5, 7), dtype=np.float32), actions=np.zeros((9, 3), np.float32),
                      offsets=np.cumsum([0, 2, 3, 1, 2, 1]), seats=np.arange(20).reshape(5, 4))
        ours = io.BytesIO(); lab_features._savez(ours, True, **arrays)
        numpy = io.BytesIO(); np.savez_compressed(numpy, **arrays)
        with zipfile.ZipFile(io.BytesIO(ours.getvalue())) as a, zipfile.ZipFile(io.BytesIO(numpy.getvalue())) as b:
            self.assertEqual([i.filename for i in a.infolist()], [i.filename for i in b.infolist()])
            self.assertTrue(all(i.compress_type == zipfile.ZIP_DEFLATED for i in a.infolist()))
            for name in a.namelist(): self.assertEqual(a.read(name), b.read(name))  # identical .npy bytes
        loaded = np.load(io.BytesIO(ours.getvalue()))
        for name, value in arrays.items(): np.testing.assert_array_equal(loaded[name], value)
        stored = io.BytesIO(); lab_features._savez(stored, False, **arrays)
        with zipfile.ZipFile(io.BytesIO(stored.getvalue())) as archive:
            self.assertTrue(all(i.compress_type == zipfile.ZIP_STORED for i in archive.infolist()))


if __name__ == '__main__':
    unittest.main()
