"""Tests for the held-out comparison summary built by compare_run.

Everything runs on invented data in a temp folder: no downloads and no
network. Each query has one relevant document, so moving it between rank 1
and rank 2 changes nDCG@10 from 1.0 to 1 / log2(3). Raising the title weight
promotes documents that carry the query term in their title, which lets one
selected Recipe win a query, lose another and tie a third.
"""

import contextlib
import io
import json
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from rankmill import Recipe
from rankmill.data import fingerprint
from rankmill.experiment import compare_run, engine_id


# Corpus order matters for equal scores: ties resolve by insertion order.
CORPUS = [
    {"_id": "d_wrong1", "text": "winword"},
    {"_id": "d_rel1", "title": "winword", "text": ""},
    {"_id": "d_rel2", "text": "loseword"},
    {"_id": "d_wrong2", "title": "loseword", "text": ""},
    {"_id": "d_rel3", "text": "tieword"},
    {"_id": "d_wrong3", "text": "tieword"},
    {"_id": "d_train", "text": "trainword"},
]
QUERIES = [
    {"_id": "q1", "text": "winword"},
    {"_id": "q2", "text": "loseword"},
    {"_id": "q3", "text": "tieword"},
    {"_id": "q_train", "text": "trainword"},
]
TRAIN_QRELS = "query-id\tcorpus-id\tscore\nq_train\td_train\t1\n"
TEST_QRELS = (
    "query-id\tcorpus-id\tscore\n"
    "q1\td_rel1\t1\n"
    "q2\td_rel2\t1\n"
    "q3\td_rel3\t1\n"
)


def _write_dataset(root: Path) -> Path:
    (root / "qrels").mkdir(parents=True, exist_ok=True)
    (root / "corpus.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in CORPUS), encoding="utf-8"
    )
    (root / "queries.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in QUERIES), encoding="utf-8"
    )
    (root / "qrels/train.tsv").write_text(TRAIN_QRELS, encoding="utf-8")
    (root / "qrels/test.tsv").write_text(TEST_QRELS, encoding="utf-8")
    return root


def _write_run(folder: Path, out: Path, selected: Recipe, seed: int = 42) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    run = dict(
        dataset=fingerprint(folder),
        engine=engine_id(),
        seed=seed,
        best=asdict(selected),
        trials=[
            dict(
                trial=1,
                recipe=asdict(Recipe()),
                ndcg=0.0,
                recall=0.0,
                seconds=0.0,
                kept=False,
            )
        ],
    )
    (out / "run.json").write_text(json.dumps(run), encoding="utf-8")
    return run


def _compare(folder: Path, out: Path, run: dict, selected: Recipe) -> dict:
    with contextlib.redirect_stdout(io.StringIO()):
        compare_run(folder, out, run, selected)
    return json.loads((out / "test.json").read_text(encoding="utf-8"))


class CompareSummaryTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.folder = _write_dataset(self.root / "data")
        self.selected = Recipe(title=5.0)
        self.run = _write_run(self.folder, self.root / "out", self.selected)
        self.held_out = _compare(self.folder, self.root / "out", self.run, self.selected)
        self.summary = self.held_out["summary"]

    def test_wins_losses_and_ties(self):
        self.assertEqual(self.summary["queries"], 3)
        self.assertEqual(self.summary["wins"], 1)
        self.assertEqual(self.summary["losses"], 1)
        ties = self.summary["queries"] - self.summary["wins"] - self.summary["losses"]
        self.assertEqual(ties, 1)
        # The result rows agree with the summary counts.
        differences = [r["selected"] - r["baseline"] for r in self.held_out["results"]]
        self.assertEqual(sum(d > 0 for d in differences), self.summary["wins"])
        self.assertEqual(sum(d < 0 for d in differences), self.summary["losses"])
        self.assertEqual(sum(d == 0 for d in differences), ties)

    def test_delta_is_mean_of_per_query_differences(self):
        differences = [r["selected"] - r["baseline"] for r in self.held_out["results"]]
        expected = sum(differences) / len(differences)
        self.assertAlmostEqual(self.summary["delta"], expected, places=12)

    def test_interval_is_ordered_and_reproducible_for_same_seed(self):
        low, high = self.summary["interval"]
        self.assertLessEqual(low, high)
        out = self.root / "out-repeat"
        run = _write_run(self.folder, out, self.selected, seed=self.run["seed"])
        repeated = _compare(self.folder, out, run, self.selected)
        self.assertEqual(self.summary["interval"], repeated["summary"]["interval"])

    def test_metrics_stay_in_unit_interval(self):
        for name in ("baseline", "selected"):
            for metric in ("ndcg", "recall"):
                with self.subTest(name=name, metric=metric):
                    value = self.summary[name][metric]
                    self.assertGreaterEqual(value, 0.0)
                    self.assertLessEqual(value, 1.0)


if __name__ == "__main__":
    unittest.main()
