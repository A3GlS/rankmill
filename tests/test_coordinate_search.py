"""Verify reproducible proposals and the training-only budget harness."""

from dataclasses import asdict
from pathlib import Path
import shutil
import tempfile
import unittest

from experiments.coordinate_search import compare_training, coordinate_recipe
from rankmill.ranking import Recipe


ROOT = Path(__file__).resolve().parents[1]


class CoordinateSearchTests(unittest.TestCase):
    def test_proposals_change_one_parameter_and_never_repeat(self):
        history = {}
        for trial in range(32):
            recipe = coordinate_recipe(history, 7)
            self.assertEqual(coordinate_recipe(history, 7), recipe)
            self.assertNotIn(recipe, history)
            if trial == 0:
                self.assertEqual(recipe, Recipe())
            else:
                values = asdict(recipe)
                self.assertTrue(any(
                    sum(values[key] != previous[key] for key in values) == 1
                    for previous in map(asdict, history)
                ))
            history[recipe] = 1.0

    def test_both_policies_use_the_budget_without_holdout_labels(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory) / "dataset"
            shutil.copytree(ROOT / "examples/tiny-offline", folder)
            (folder / "qrels/test.tsv").unlink()
            records = compare_training(folder, 3, [7])
        self.assertEqual([record["policy"] for record in records], ["default", "coordinate"])
        for record in records:
            self.assertEqual(record["trials"], 3)
            self.assertGreaterEqual(record["training_ndcg_at_10"], 0)
            self.assertGreaterEqual(record["training_recall_at_10"], 0)
