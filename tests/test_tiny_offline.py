import json
from pathlib import Path
from runpy import run_path
import subprocess
import sys
import tempfile
import unittest

from rankmill import Index
from rankmill.data import read_rows


class TinyOfflineTests(unittest.TestCase):
    def test_documented_example_runs_from_checkout(self):
        root = Path(__file__).resolve().parents[1]
        dataset = Path("examples/tiny-offline")
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp) / "run"
            result = subprocess.run(
                [
                    sys.executable, "-m", "rankmill", "overnight", str(dataset),
                    "--trials", "4", "--seed", "42", "--out", str(out),
                ],
                cwd=root,
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

            history = json.loads((out / "history.json").read_text(encoding="utf-8"))
            self.assertEqual([row["trial"] for row in history["trials"]], [1, 2, 3, 4])

            held_out = json.loads((out / "test.json").read_text(encoding="utf-8"))
            self.assertEqual(held_out["summary"]["queries"], 2)
            self.assertCountEqual(
                [row["id"] for row in held_out["results"]],
                ["test-brakes", "test-photos"],
            )

            score = run_path(str(out / "best.py"))["score"]
            index = Index(read_rows(root / dataset / "corpus.jsonl"))
            self.assertEqual(index.search("restore photos from a backup drive", score, k=1), ["d6"])
