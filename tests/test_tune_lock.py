import json
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from contextlib import closing
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class TuneLockTests(unittest.TestCase):
    def tune(self, out, trials, *flags):
        return subprocess.run(
            [sys.executable, "-m", "rankmill", "tune", "examples/tiny-offline",
             "--out", str(out), "--trials", str(trials), *flags],
            cwd=ROOT, text=True, capture_output=True, timeout=30,
        )

    def test_both_tune_modes_reject_an_active_writer(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            with closing(sqlite3.connect(out / ".tune-lock.sqlite")) as writer:
                writer.execute("BEGIN IMMEDIATE")
                for args in ((), ("--min-baseline-recall",)):
                    with self.subTest(flags=args):
                        result = self.tune(out, 1, *args)
                        self.assertEqual(result.returncode, 2, result.stderr)
                        self.assertIn("already using", result.stderr)
                        self.assertIn(str(out), result.stderr)
                        self.assertFalse((out / "run.json").exists())

    def test_tune_can_resume_with_lock_file_left_in_place(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            for trials in (1, 2):
                result = self.tune(out, trials)
                self.assertEqual(result.returncode, 0, result.stderr)
            self.assertTrue((out / ".tune-lock.sqlite").is_file())
            run = json.loads((out / "run.json").read_text(encoding="utf-8"))
            self.assertEqual([trial["trial"] for trial in run["trials"]], [1, 2])
