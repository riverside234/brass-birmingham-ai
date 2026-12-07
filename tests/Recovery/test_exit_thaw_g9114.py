"""g9114: a returned command leaves no frozen heap to the interpreter's shutdown.

The iteration GC policy keeps the heap frozen between full passes, and the g8994 call (120 iterations) ended 15
iterations after its last one. CPython's shutdown never collects frozen objects, so onnxsim's nanobind extension found
its types and an instance still alive and printed "nanobind: leaked ..." after the trainer's summary.
collection_gc.thaw() settles the policy, unfreezes the heap and runs one timed full pass; scripts/step5.py calls it
once the command has returned.
"""
import gc
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import unittest
from unittest import mock

from brass_ai.recovery import collection_gc

SRC = Path(__file__).resolve().parents[2]/'src'


class Thaw(unittest.TestCase):
    def setUp(self):
        # CPython 3.12 keeps a few hundred interpreter objects in the permanent generation after a full pass.
        self.thresholds = gc.get_threshold(); gc.unfreeze(); gc.collect(); self.settled = gc.get_freeze_count()
        patcher = mock.patch.dict(os.environ); patcher.start(); self.addCleanup(patcher.stop)
        for name in (collection_gc.FULL_EVERY_SWITCH, collection_gc.QUIET_EVERY_SWITCH, collection_gc.SWITCH,
                     collection_gc.POLICY):
            os.environ.pop(name, None)

    def tearDown(self):
        collection_gc.settle(); gc.unfreeze(); gc.enable(); gc.set_threshold(*self.thresholds)

    def iteration(self, window):
        window.start(); cycle = []; cycle.append(cycle); del cycle
        window.stop()
        return window.finish()['full_collection']

    def test_an_iteration_without_a_pass_is_thawed_with_one_timed_pass(self):
        window = collection_gc.Window()
        self.assertFalse(self.iteration(window)['ran'])
        self.assertGreater(gc.get_freeze_count(), self.settled); self.assertIsNotNone(collection_gc._outstanding)
        out = collection_gc.thaw()
        self.assertEqual(set(out), {'frozen_objects', 'unreachable', 'seconds'})
        self.assertGreater(out['frozen_objects'], self.settled); self.assertGreaterEqual(out['unreachable'], 1)
        self.assertGreaterEqual(out['seconds'], 0)
        self.assertLessEqual(gc.get_freeze_count(), self.settled); self.assertTrue(gc.isenabled())
        self.assertEqual(gc.get_threshold(), self.thresholds); self.assertIsNone(collection_gc._outstanding)
        self.assertIsNone(collection_gc.thaw())  # once only

    def test_nothing_to_thaw_after_a_pass_or_without_the_policy(self):
        self.assertIsNone(collection_gc.thaw())
        os.environ[collection_gc.FULL_EVERY_SWITCH] = '1'
        window = collection_gc.Window()
        self.assertTrue(self.iteration(window)['ran'])
        self.assertIsNone(collection_gc.thaw()); self.assertEqual(gc.get_threshold(), self.thresholds)

    @unittest.skipIf(importlib.util.find_spec('onnxsim') is None, 'onnxsim is not installed')
    def test_onnxsim_reports_no_leak_at_exit_after_the_thaw(self):
        # As in a CPU-bundle export: one simplify (it folds a constant Add), then an iteration that ends without a pass.
        script = ('import sys, onnx, onnx.helper as h, onnxsim\n'
                  'from brass_ai.recovery import collection_gc\n'
                  'v = [h.make_tensor_value_info(n, onnx.TensorProto.FLOAT, ["n", 4]) for n in "xy"]\n'
                  'k = [h.make_tensor(n, onnx.TensorProto.FLOAT, [4], [1, 2, 3, 4]) for n in "cd"]\n'
                  'g = h.make_graph([h.make_node("Add", ["c", "d"], ["e"]), h.make_node("Add", ["x", "e"], ["y"])],\n'
                  '                 "g", v[:1], v[1:], k)\n'
                  'm = h.make_model(g, opset_imports=[h.make_opsetid("", 17)]); m.ir_version = 8\n'
                  's, ok = onnxsim.simplify(m, check_n=0, certify=False); assert ok and len(s.graph.node) == 1\n'
                  'w = collection_gc.Window(); w.start(); w.stop()\n'
                  'assert not w.finish()["full_collection"]["ran"]\n'
                  'if sys.argv[1] == "thaw": assert collection_gc.thaw() is not None\n')
        env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(SRC), os.environ.get('PYTHONPATH', '')]))
        def run(mode):
            done = subprocess.run([sys.executable, '-c', script, mode], capture_output=True, text=True, env=env,
                                  timeout=300)
            self.assertEqual(done.returncode, 0, done.stderr)
            return done.stdout + done.stderr
        self.assertIn('nanobind: leaked', run('frozen'))  # the lab's message, reproduced
        self.assertNotIn('nanobind: leaked', run('thaw'))


if __name__ == '__main__':
    unittest.main()
