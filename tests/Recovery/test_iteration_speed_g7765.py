"""g7765: the PPO dataset / opening-reference cycle, the census's project types and its run-level file.

- Every PPO Dataset was a reference cycle through its opening-objective Reference, so the iteration's learner rows
  (3.9M objects on the lab) outlived PPO until the next full collector pass, which therefore ran every iteration.
  The Reference holds its dataset weakly: dropping the dataset frees both by reference counting.
- The garbage census also lists the project's own types, rarest first, where a cycle's anchor shows.
- The census is written to <run>/profile-gc/, a run-level folder the report export carries.
"""
import copy
import gc
import importlib.util
import json
import tempfile
import unittest
import weakref
from pathlib import Path
from types import SimpleNamespace

import torch

from brass_ai.learning.contracts import SOURCE_ROOT
from brass_ai.recovery import collection_gc
from brass_ai.recovery import opening_objective as O


class Data:
    """What Reference reads from an updates.Dataset."""
    def __init__(self, rows):
        self.rows = [{O.ROW_KEY: O.DEFAULT, 'behavior': dict(temperature=1.), 'choices': [0, 1]} for _ in range(rows)]
        self.device = 'cpu'
        self.old = torch.full((rows,), .5)
        self.chosen = torch.zeros(rows, dtype=torch.long)


BEHAVIOR = SimpleNamespace(exploration_version=3, temperature=1., opening=None)


class OpeningReference(unittest.TestCase):
    def test_a_dataset_and_its_reference_are_freed_by_reference_counting(self):
        gc.collect()
        gc.set_debug(gc.DEBUG_SAVEALL)
        try:
            dataset = Data(4)
            dataset.opening_reference = O.Reference(dataset, BEHAVIOR, copy.deepcopy(O.DEFAULT))
            alive = weakref.ref(dataset)
            del dataset
            freed_at_once = alive() is None
            gc.collect()
            left = [type(o).__name__ for o in gc.garbage if type(o) in (Data, O.Reference)]
        finally:
            gc.set_debug(0); gc.garbage.clear(); gc.collect()
        self.assertTrue(freed_at_once)  # before any collector pass
        self.assertEqual(left, [])

    def test_the_reference_reads_its_live_dataset_and_refuses_after_it(self):
        dataset = Data(3)
        reference = O.Reference(dataset, BEHAVIOR, copy.deepcopy(O.DEFAULT))
        self.assertIs(reference.dataset, dataset)
        reference.capture(torch.arange(3), torch.zeros(3, 2))
        reference.freeze()
        self.assertEqual(reference.report()['opening_rows'], 0)
        del dataset
        with self.assertRaisesRegex(ValueError, 'outlived its PPO dataset'):
            reference.report()


class Anchor:
    pass


Anchor.__module__ = 'brass_ai.recovery.updates'  # a project type, as the Dataset of g7635-g7764


class Census(unittest.TestCase):
    def test_rare_project_types_are_named_beside_the_common_ones(self):
        found = [Anchor(), *[{} for _ in range(30)], *[[] for _ in range(20)]]
        census = collection_gc._census(found)
        self.assertEqual(census['objects'], 51)
        self.assertEqual(census['types'][:2], [['builtins.dict', 30], ['builtins.list', 20]])
        self.assertEqual(census['project_types'], [['brass_ai.recovery.updates.Anchor', 1]])

    def test_a_census_is_written_where_the_export_finds_it(self):
        spec = importlib.util.spec_from_file_location('export_reports_g7765',
                                                      SOURCE_ROOT/'scripts/reports/export-training-reports.py')
        export = importlib.util.module_from_spec(spec); spec.loader.exec_module(export)
        census = dict(objects=3, types=[['builtins.dict', 3]], project_types=[])
        with tempfile.TemporaryDirectory() as run:
            self.assertIsNone(collection_gc.persist_census(dict(full_collection=dict(ran=True)), run, 7))
            self.assertFalse((Path(run)/collection_gc.CENSUS_FOLDER).exists())
            path = collection_gc.persist_census(dict(full_collection=dict(unreachable=9, census=census)), run, 7)
            self.assertEqual(path, Path(run)/'profile-gc'/'gc-census-g0007-profile.json')
            value = json.loads(path.read_text(encoding='utf-8'))
            self.assertEqual((value['iteration'], value['unreachable'], value['census']), (7, 9, census))
            self.assertEqual(export.performance_kind(path.name), 'json')
            self.assertTrue(path.parent.name.startswith('profile'))  # a run-level folder the export enters


if __name__ == '__main__':
    unittest.main()
