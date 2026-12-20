"""Resume must report a corrupted overnight checkpoint instead of crashing."""

import contextlib
import io
import json
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

from rankmill.night import overnight


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "examples/tiny-offline"


class CheckpointValidationTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.out = Path(temp.name) / "night"
        with contextlib.redirect_stdout(io.StringIO()):
            overnight(DATA, self.out, 1, 3, 42)
        self.db_path = self.out / "night.sqlite"

    def corrupt(self, sql, params=()):
        with closing(sqlite3.connect(self.db_path)) as db, db:
            db.execute(sql, params)

    def edit_trial(self, trial, change):
        with closing(sqlite3.connect(self.db_path)) as db:
            row = json.loads(
                db.execute(
                    "SELECT result FROM trials WHERE trial = ?", (trial,)
                ).fetchone()[0]
            )
        change(row)
        self.corrupt(
            "UPDATE trials SET result = ? WHERE trial = ?", (json.dumps(row), trial)
        )

    def resume(self):
        with contextlib.redirect_stdout(io.StringIO()):
            overnight(DATA, self.out, 1, 4, 42)

    def assert_resume_refused(self, pattern):
        before = self.db_path.read_bytes()
        with self.assertRaisesRegex(ValueError, pattern):
            self.resume()
        self.assertEqual(self.db_path.read_bytes(), before)

    def test_intact_checkpoint_still_resumes(self):
        self.resume()
        history = json.loads((self.out / "history.json").read_text())
        self.assertEqual(len(history["trials"]), 4)

    def test_corrupted_trial_json_names_database_and_trial(self):
        self.corrupt("UPDATE trials SET result = '{bad json' WHERE trial = 2")
        self.assert_resume_refused(r"night\.sqlite.*trial 2.*invalid JSON")

    def test_trial_row_that_is_not_an_object_is_refused(self):
        self.corrupt("UPDATE trials SET result = '[]' WHERE trial = 2")
        self.assert_resume_refused(r"night\.sqlite.*trial 2.*JSON object")

    def test_corrupted_metadata_json_names_database(self):
        self.corrupt("UPDATE settings SET metadata = '{oops'")
        self.assert_resume_refused(r"night\.sqlite.*metadata.*invalid JSON")

    def test_metadata_that_is_not_an_object_is_refused(self):
        self.corrupt("UPDATE settings SET metadata = '[1, 2]'")
        self.assert_resume_refused(r"night\.sqlite.*metadata.*JSON object")

    def test_genome_missing_a_field_names_trial_and_field(self):
        self.edit_trial(2, lambda row: row["recipe"].pop("k1"))
        self.assert_resume_refused(r"night\.sqlite.*trial 2.*missing.*k1")

    def test_recipe_that_is_not_an_object_is_refused(self):
        self.edit_trial(2, lambda row: row.__setitem__("recipe", 3))
        self.assert_resume_refused(r"night\.sqlite.*trial 2.*recipe")

    def test_trial_row_without_ndcg_names_trial_and_field(self):
        self.edit_trial(2, lambda row: row.pop("ndcg"))
        self.assert_resume_refused(r"night\.sqlite.*trial 2.*ndcg")
