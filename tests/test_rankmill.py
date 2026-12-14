import json
import tempfile
import unittest
from pathlib import Path

from rankmill import Index, Recipe
from rankmill.experiment import compare, metrics, tune


class RankingTests(unittest.TestCase):
    def test_order_and_weight(self):
        index = Index({"a": {"text": "red"}, "b": {"title": "red", "text": ""}})
        self.assertEqual(index.search("Red"), ["a", "b"])
        self.assertEqual(index.search("red", Recipe(title=3), k=1), ["b"])
        self.assertEqual(index.search("blue"), [])
        self.assertEqual(index.search("red", k=0), [])

    def test_metrics(self):
        score, recall = metrics(["wrong", "a"], {"a": 1})
        self.assertAlmostEqual(score, 0.6309297536)
        self.assertEqual(recall, 1)
        self.assertEqual(metrics([], {"a": 1}), (0, 0))
        self.assertEqual(metrics(["a", "b"], {"a": 2, "b": 1}), (1, 1))


class ExperimentTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.run = self.root / "run"
        for filename, data in [
            ("corpus", ["red", "blue"]),
            ("queries", ["red", "<script>blue</script>"]),
        ]:
            rows = [
                json.dumps({"_id": str(i), "text": value})
                for i, value in enumerate(data)
            ]
            (self.root / f"{filename}.jsonl").write_text("\n".join(rows))
        (self.root / "qrels").mkdir()
        self.header = "query-id\tcorpus-id\tscore\n"
        (self.root / "qrels/train.tsv").write_text(self.header + "0\t0\t1\n")

    def test_resume_without_test_labels(self):
        tune(self.root, self.run, 2, 42)
        tune(self.root, self.run, 6, 42)
        tune(self.root, self.root / "reference", 6, 42)

        def results(folder):
            run = json.loads((folder / "run.json").read_text())
            return [(row["recipe"], row["ndcg"]) for row in run["trials"]]

        self.assertEqual(results(self.run), results(self.root / "reference"))
        with self.assertRaises(ValueError):
            tune(self.root, self.run, 8, 9)

    def test_holdout_and_escaping(self):
        tune(self.root, self.run, 1, 42)
        test = self.root / "qrels/test.tsv"
        test.write_text(self.header + "0\t1\t1\n")
        with self.assertRaisesRegex(ValueError, "overlapping"):
            compare(self.root, self.run)
        test.write_text(self.header + "1\t1\t1\n")
        compare(self.root, self.run)
        self.assertIn("&lt;script&gt;blue", (self.run / "report.html").read_text())
