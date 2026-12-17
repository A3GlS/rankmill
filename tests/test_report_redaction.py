import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from rankmill.report import render


class ReportRedactionTests(unittest.TestCase):
    def test_render_redact_queries_omits_query_text_and_ids(self):
        secret_text = "SECRET_CUSTOMER_QUERY_TOKEN_98765"
        secret_id = "SECRET_QUERY_ID_43210"
        secret_setting = "SYNTHETIC_SCORER_SETTING"
        secret_source = "SYNTHETIC_SCORER_SOURCE"
        run = {
            "seed": 42,
            "best": {"k1": 1.2, "label": secret_setting},
            "source": "# " + secret_source,
            "trials": [{"trial": 1, "kept": True, "ndcg": 0.8, "recall": 1.0, "seconds": 0.1}],
        }
        summary = {
            "queries": 2,
            "wins": 1,
            "losses": 1,
            "delta": 0.05,
            "interval": [-0.1, 0.2],
            "baseline": {"ndcg": 0.5, "recall": 0.8},
            "selected": {"ndcg": 0.55, "recall": 0.85},
        }
        rows = [
            {"id": secret_id, "baseline": 0.6, "selected": 0.4},
            {"id": "q-second-id", "baseline": 0.4, "selected": 0.7},
        ]
        queries = {
            secret_id: {"text": secret_text},
            "q-second-id": {"text": "another confidential prompt"},
        }
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            render(out, run, summary, rows, queries, redact_queries=True)
            html = (out / "report.html").read_text(encoding="utf-8")
            self.assertNotIn(secret_text, html)
            self.assertNotIn(secret_id, html)
            self.assertNotIn(secret_setting, html)
            self.assertNotIn(secret_source, html)
            self.assertNotIn("q-second-id", html)
            self.assertNotIn("another confidential prompt", html)
            self.assertIn("Query #1", html)
            self.assertIn("Query #2", html)
            # Filters, row classes, and scores remain usable.
            self.assertIn('id="result-filter"', html)
            self.assertIn('id="query-search"', html)
            self.assertIn('id="reset-filters"', html)
            self.assertIn('class="loss"', html)
            self.assertIn('class="win"', html)
            self.assertIn("0.600", html)
            self.assertIn("0.700", html)

            render(out, run, summary, rows, queries)
            html = (out / "report.html").read_text(encoding="utf-8")
            self.assertIn(secret_setting, html)
            self.assertIn(secret_source, html)

    def test_cli_test_and_overnight_redact_queries_flag(self):
        secret_text = "SYNTHETIC_SECRET_QUERY_XYZ789"
        secret_id = "SECRET_QID_XYZ789"
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / "data"
            (data / "qrels").mkdir(parents=True)
            (data / "corpus.jsonl").write_text(
                json.dumps({"_id": "d1", "title": "Alpha", "text": "alpha beta"})
                + "\n"
                + json.dumps({"_id": "d2", "title": "Gamma", "text": "gamma delta"})
                + "\n",
                encoding="utf-8",
            )
            (data / "queries.jsonl").write_text(
                json.dumps({"_id": "q_train", "text": "alpha"})
                + "\n"
                + json.dumps({"_id": secret_id, "text": f"alpha {secret_text}"})
                + "\n",
                encoding="utf-8",
            )
            (data / "qrels/train.tsv").write_text("query-id\tcorpus-id\tscore\nq_train\td1\t1\n", encoding="utf-8")
            (data / "qrels/test.tsv").write_text(f"query-id\tcorpus-id\tscore\n{secret_id}\td1\t1\n", encoding="utf-8")

            # Verify rankmill tune + test --redact-queries
            tune_out = root / "tune-run"
            subprocess.run(
                [sys.executable, "-m", "rankmill", "tune", str(data), "--trials", "1", "--seed", "42", "--out", str(tune_out)],
                check=True,
                capture_output=True,
                text=True,
            )
            subprocess.run(
                [sys.executable, "-m", "rankmill", "test", str(data), "--out", str(tune_out), "--redact-queries"],
                check=True,
                capture_output=True,
                text=True,
            )
            tune_html = (tune_out / "report.html").read_text(encoding="utf-8")
            self.assertNotIn(secret_text, tune_html)
            self.assertNotIn(secret_id, tune_html)
            self.assertIn("Query #1", tune_html)

            # Verify rankmill overnight --redact-queries
            night_out = root / "night-run"
            subprocess.run(
                [sys.executable, "-m", "rankmill", "overnight", str(data), "--trials", "1", "--seed", "42", "--out", str(night_out), "--redact-queries"],
                check=True,
                capture_output=True,
                text=True,
            )
            night_html = (night_out / "report.html").read_text(encoding="utf-8")
            self.assertNotIn(secret_text, night_html)
            self.assertNotIn(secret_id, night_html)
            self.assertIn("Query #1", night_html)
