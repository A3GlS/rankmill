from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from rankmill.report import render


class ReportEscapingTests(unittest.TestCase):
    def _summary(self):
        return {
            "queries": 1,
            "wins": 1,
            "losses": 0,
            "delta": 0.1,
            "interval": [0.0, 0.2],
            "baseline": {"ndcg": 0.5, "recall": 0.8},
            "selected": {"ndcg": 0.6, "recall": 0.9},
        }

    def test_seed_and_trial_values_are_html_escaped(self):
        seed_payload = "<script>alert(1)</script>"
        trial_payload = "<img src=x onerror=alert(2)>"
        run = {
            "seed": seed_payload,
            "best": {"k1": 1.2},
            "trials": [
                {
                    "trial": trial_payload,
                    "kept": True,
                    "ndcg": 0.6,
                    "recall": 0.9,
                    "seconds": 0.12,
                }
            ],
        }
        rows = [{"id": "q1", "baseline": 0.5, "selected": 0.6}]
        queries = {"q1": {"text": "normal query"}}
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            render(out, run, self._summary(), rows, queries)
            html = (out / "report.html").read_text(encoding="utf-8")
            self.assertNotIn(seed_payload, html)
            self.assertNotIn(trial_payload, html)
            self.assertIn("Seed &lt;script&gt;alert(1)&lt;/script&gt;", html)
            self.assertIn("&lt;img src=x onerror=alert(2)&gt;", html)

    def test_numeric_seed_and_trial_render_unchanged(self):
        run = {
            "seed": 42,
            "best": {"k1": 1.2},
            "trials": [
                {
                    "trial": 1,
                    "kept": True,
                    "ndcg": 0.6,
                    "recall": 0.9,
                    "seconds": 0.12,
                }
            ],
        }
        rows = [{"id": "q1", "baseline": 0.5, "selected": 0.6}]
        queries = {"q1": {"text": "normal query"}}
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            render(out, run, self._summary(), rows, queries)
            html = (out / "report.html").read_text(encoding="utf-8")
            self.assertIn("1 trials · Seed 42", html)
            self.assertIn("<tr><td>1 &nbsp; kept</td>", html)


if __name__ == "__main__":
    unittest.main()
