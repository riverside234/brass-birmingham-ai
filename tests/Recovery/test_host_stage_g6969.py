"""g6969: pinned host staging (host_stage) and the rollback of g6547's device-row scoping.

- `host_stage.fill` writes the bytes of the original pageable path (zeros in the lead rows, then the concatenated
  pieces, cast as `np.concatenate` casts) however the rows split across its two buffers, including a piece wider
  than a buffer. On the CPU the buffered path runs with ordinary buffers (`on_cpu`), with tiny buffers here.
- DeviceRows batches and the teacher term's StagedRows built through the buffers equal the collated ones.
- Rolled back: any plain Dataset stages device rows again (no PPO-only opt-in), each store has its own limit, and
  PPO leaves its stores in place; `gpu_memory.Phases` only measures (no `empty_cache`).
"""
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

from brass_ai.learning.contracts import SOURCE_ROOT
from brass_ai.recovery import host_stage as H, updates as U
from brass_ai.recovery.actor_value import TrainingPhases
from test_ppo_speed_g6120 import TeacherStaging, same_tensors


def buffered(chunk_bytes):
    """The buffered path on the CPU with buffers of `chunk_bytes`."""
    H._BUFFERS.pop('cpu', None)
    stack = [mock.patch.object(H, 'on_cpu', True), mock.patch.object(H, 'CHUNK_BYTES', chunk_bytes)]
    class Both:
        def __enter__(self):
            for p in stack: p.start()
        def __exit__(self, *exc):
            for p in reversed(stack): p.stop()
            H._BUFFERS.pop('cpu', None)
    return Both()


def original(pieces, rows, tail, dtype, lead=0):
    out = torch.zeros((lead + rows, *tail), dtype=dtype)
    if pieces: out[lead:].copy_(torch.from_numpy(np.ascontiguousarray(np.concatenate(pieces))))
    return out


class Fill(unittest.TestCase):
    def test_buffered_fill_equals_the_pageable_concatenation(self):
        rng = np.random.default_rng(7)
        cases = [
            ([rng.standard_normal((int(k), 5)) for k in rng.integers(1, 9, 40)], (5,), torch.float32, 1),  # f8 -> f4
            ([rng.standard_normal((int(k), 3)).astype(np.float16) for k in rng.integers(1, 4, 30)], (3,), torch.float32, 0),
            ([rng.integers(-9, 9, (int(k), 2, 2)) for k in rng.integers(1, 5, 25)], (2, 2), torch.int64, 2),
            ([rng.standard_normal(int(k)).astype(np.float32) for k in rng.integers(1, 30, 20)], (), torch.float32, 1),
            ([rng.standard_normal((300, 4)).astype(np.float32), rng.standard_normal((2, 4)).astype(np.float32)],
             (4,), torch.float32, 1),  # the first piece is wider than a buffer
            ([], (4,), torch.float32, 1),
        ]
        for chunk in (64, 200, 4096):
            for pieces, tail, dtype, lead in cases:
                rows = sum(len(p) for p in pieces)
                with self.subTest(chunk=chunk, tail=tail, dtype=dtype), buffered(chunk):
                    got = H.fill(iter(pieces), rows, tail, dtype, 'cpu', lead)
                    want = original(pieces, rows, tail, dtype, lead)
                    self.assertEqual(got.dtype, want.dtype); self.assertTrue(torch.equal(got, want))
        with buffered(64), self.assertRaisesRegex(ValueError, 'count differs'):
            H.fill(iter(cases[0][0]), 3, (5,), torch.float32, 'cpu')


class Staging(unittest.TestCase):
    @classmethod
    def setUpClass(cls): torch.set_num_threads(2)

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(dir=SOURCE_ROOT / 'artifacts'); self.addCleanup(self.tmp.cleanup)

    def data(self, name, configure=None):
        from test_ppg_eight import setup, collect
        torch.manual_seed(3); m, opt, cfg = setup()
        if configure is not None: cfg = configure(cfg)
        phases = TrainingPhases(m, cfg, root=SOURCE_ROOT, run=Path(self.tmp.name) / name)
        behavior, data = collect(m, phases, 1)
        return m, opt, cfg, phases, behavior, data

    def test_device_rows_through_small_buffers_equal_collated_batches(self):
        _, _, _, _, _, data = self.data('rows')
        rng = np.random.default_rng(5); n = len(data)
        parts = list(U.Dataset(data, 'cpu').microbatches(range(n), 8, 131072)) + [rng.choice(n, 9).tolist(), [0, 0, n - 1]]
        for value_only in (False, True):
            collated = list(U.Dataset(data, 'cpu').policy_batches(parts, .25, None, value_only=value_only))
            with self.subTest(value_only=value_only), buffered(20000), mock.patch.object(U.Dataset, 'device_rows_on_cpu', True):
                ds = U.Dataset(data, 'cpu')  # any plain Dataset stages again (no g6547 opt-in)
                gathered = list(ds.policy_batches(parts, .25, None, value_only=value_only))
                self.assertIsNone(ds._device_rows.failed)
                for (p, ix, inputs, q), (p2, ix2, inputs2, q2) in zip(collated, gathered, strict=True):
                    self.assertEqual(p, p2); same_tensors(self, (ix, *inputs, q), (ix2, *inputs2, q2))

    def test_staged_teacher_rows_equal_the_concatenated_arrays(self):
        from brass_ai.recovery.batch_cache import InputAudit
        from brass_ai.recovery.teacher_term import StagedRows
        rows = TeacherStaging.rows(self, 40)
        bonus = [np.linspace(0, 1, len(r.label['target'])).astype(np.float32) for r in rows]
        extras = dict(visited=[(np.arange(len(r.label['target'])) % 2).astype(np.float64) for r in rows])
        width = rows[0].encoded.actions.shape[-1]
        want = (torch.as_tensor(np.stack([r.encoded.state for r in rows])),
                torch.as_tensor(np.concatenate([np.zeros((1, width), np.float32)] + [r.encoded.actions for r in rows])),
                torch.as_tensor(np.concatenate([np.zeros(1, np.float32)] + bonus)),
                torch.as_tensor(np.concatenate([np.zeros(1, np.float32)] + [v.astype(np.float32) for v in extras['visited']])))
        for chunk in (3000, 1 << 20):
            with self.subTest(chunk=chunk), buffered(chunk):
                staged = StagedRows(rows, 'cpu', InputAudit(), values=bonus, extras=extras)
                same_tensors(self, (staged.states, staged.actions, staged.targets, staged.extras['visited']), want)

    def test_each_store_has_its_own_limit_and_ppo_keeps_its_stores(self):
        from brass_ai.recovery import dcpg_config
        from brass_ai.recovery.utility import reward_spec
        m, opt, cfg, phases, behavior, data = self.data('ppo', dcpg_config.configure)
        parts = [list(range(8))]
        with mock.patch.object(U.Dataset, 'device_rows_on_cpu', True):
            first = U.Dataset(data, 'cpu'); list(first.policy_batches(parts))
            held = first._device_rows._bytes(); self.assertGreater(held, 0)
            with mock.patch.object(U.DeviceRows, 'LIMIT_BYTES', held + 1):
                second = U.Dataset(data, 'cpu'); list(second.policy_batches(parts))
                self.assertIsNone(second._device_rows.failed)  # the first store does not count against it
            cfg['update'].update(epochs=1, effective_batch_size=128, critic_batch_size=128)
            reward = reward_spec(cfg)
            report = U.ppo_update(m, opt, [dict(split='train')], behavior, cfg['update'], phases=phases, learner_data=data,
                                  insolvency=reward['insolvency'], reward=reward)
        self.assertGreater(report['device_rows']['actor']['batches'], 0)
        self.assertIsNone(report['device_rows']['actor']['failed'])  # not 'released'
        self.assertGreater(first._device_rows._bytes(), 0)  # PPO's return frees nothing else's store

    def test_phase_memory_only_measures(self):
        from brass_ai.recovery.gpu_memory import Phases
        phases = Phases('cpu'); phases.mark('ppo')
        self.assertIsNone(phases.take())
        phases.cuda = True
        with mock.patch.multiple(torch.cuda, max_memory_allocated=mock.DEFAULT, max_memory_reserved=mock.DEFAULT,
                                 memory_allocated=mock.DEFAULT, memory_reserved=mock.DEFAULT,
                                 reset_peak_memory_stats=mock.DEFAULT, empty_cache=mock.DEFAULT) as cuda:
            for name in ('max_memory_allocated', 'max_memory_reserved', 'memory_allocated', 'memory_reserved'):
                cuda[name].return_value = 5
            phases.mark('ppo')
            self.assertFalse(cuda['empty_cache'].called)
            self.assertTrue(cuda['reset_peak_memory_stats'].called)
        self.assertEqual(phases.take()['phases']['ppo'], dict(peak_allocated_bytes=5, peak_reserved_bytes=5,
                                                              allocated_bytes=5, reserved_bytes=5))


if __name__ == '__main__':
    unittest.main()
