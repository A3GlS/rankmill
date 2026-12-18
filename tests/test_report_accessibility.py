from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from rankmill.report import render


class ReportTableAccessibilityTests(unittest.TestCase):
    def _render(self, redact_queries):
        run = {
            "seed": 42,
            "best": {"k1": 1.2},
            "trials": [
                {"trial": 1, "kept": True, "ndcg": 0.6, "recall": 0.9, "seconds": 0.12}
            ],
        }
        summary = {
            "queries": 1,
            "wins": 1,
            "losses": 0,
            "delta": 0.1,
            "interval": [0.0, 0.2],
            "baseline": {"ndcg": 0.5, "recall": 0.8},
            "selected": {"ndcg": 0.6, "recall": 0.9},
        }
        rows = [{"id": "q1", "baseline": 0.5, "selected": 0.6}]
        queries = {"q1": {"text": "normal query"}}
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            render(out, run, summary, rows, queries, redact_queries=redact_queries)
            return (out / "report.html").read_text(encoding="utf-8")

    def test_tables_have_captions_and_column_scope(self):
        for redact_queries in (False, True):
            with self.subTest(redact_queries=redact_queries):
                html = self._render(redact_queries)
                self.assertIn(
                    '<table><caption class="visually-hidden">Training history</caption>',
                    html,
                )
                self.assertIn(
                    '<table><caption class="visually-hidden">Query changes</caption>',
                    html,
                )
                self.assertEqual(html.count('<th scope="col">'), 8)
                self.assertNotIn("<th>", html)


if __name__ == "__main__":
    unittest.main()