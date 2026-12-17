import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from rankmill.__main__ import main
from rankmill.experiment import tune


class SearchJsonlTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.data = self.root / "dataset"
        self.data.mkdir()
        self.out = self.root / "run"

        corpus = [
            {
                "_id": "doc-uni",
                "title": "Café\tguide — 日本語",
                "text": "brewing espresso with fresh beans",
            },
            {
                "_id": "doc-tab",
                "title": "Column1\tColumn2\tNotes",
                "text": "espresso maintenance notes",
            },
            {
                "_id": "doc-notitle",
                "text": "espresso\tfallback\tbody",
            },
        ]
        (self.data / "corpus.jsonl").write_text(
            "\n".join(json.dumps(row, ensure_ascii=False) for row in corpus) + "\n",
            encoding="utf-8",
        )
        (self.data / "queries.jsonl").write_text(
            json.dumps({"_id": "q1", "text": "espresso"}) + "\n",
            encoding="utf-8",
        )
        (self.data / "qrels").mkdir()
        (self.data / "qrels/train.tsv").write_text(
            "query-id\tcorpus-id\tscore\nq1\tdoc-uni\t2\nq1\tdoc-tab\t1\n",
            encoding="utf-8",
        )
        tune(self.data, self.out, 1, 42)

    def _run_cli(self, *args: str) -> str:
        buf = io.StringIO()
        with patch.object(sys, "argv", ["rankmill", *args]), contextlib.redirect_stdout(buf):
            main()
        return buf.getvalue()

    def test_jsonl_emits_rank_id_and_title_preserving_unicode_and_tabs(self):
        output = self._run_cli("search", str(self.data), "espresso", "--out", str(self.out), "--jsonl")
        lines = output.splitlines()
        self.assertEqual(len(lines), 3)

        records = [json.loads(line) for line in lines]
        self.assertEqual([r["rank"] for r in records], [1, 2, 3])
        by_id = {r["id"]: r for r in records}
        self.assertEqual(set(by_id), {"doc-uni", "doc-tab", "doc-notitle"})
        self.assertEqual(by_id["doc-uni"]["title"], "Café\tguide — 日本語")
        self.assertEqual(by_id["doc-tab"]["title"], "Column1\tColumn2\tNotes")
        self.assertEqual(by_id["doc-notitle"]["title"], "espresso\tfallback\tbody")

    def test_jsonl_with_no_results_emits_no_lines(self):
        output = self._run_cli(
            "search", str(self.data), "nonexistenttermxyz", "--out", str(self.out), "--jsonl"
        )
        self.assertEqual(output, "")

    def test_default_terminal_output_preserved(self):
        output = self._run_cli("search", str(self.data), "espresso", "--out", str(self.out))
        lines = output.splitlines()
        self.assertEqual(len(lines), 3)
        self.assertTrue(any(line.startswith("doc-uni\tCafé\tguide — 日本語") for line in lines))

    def test_jsonl_works_with_overnight_tiny_offline_example(self):
        repo_root = Path(__file__).resolve().parents[1]
        tiny = repo_root / "examples" / "tiny-offline"
        tiny_out = self.root / "tiny-run"
        self._run_cli("overnight", str(tiny), "--trials", "2", "--seed", "42", "--out", str(tiny_out))
        output = self._run_cli("search", str(tiny), "bicycle", "--out", str(tiny_out), "--jsonl")
        records = [json.loads(line) for line in output.splitlines()]
        self.assertEqual([r["rank"] for r in records], [1, 2])
        self.assertEqual({r["id"] for r in records}, {"d3", "d4"})
        for rec in records:
            self.assertEqual(set(rec), {"rank", "id", "title"})


if __name__ == "__main__":
    unittest.main()
