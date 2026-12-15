import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from rankmill.night import BoundedQueryFeatures, LEGACY_DEFAULT_ENGINE, checkpoint
from rankmill.ranking import Index


class BoundedQueryFeatureTests(unittest.TestCase):
    def setUp(self):
        self.index = Index({"a": {"text": "alpha beta"}, "b": {"text": "alpha"}})
        self.queries = {q: {"text": text} for q, text in
                        [("q1", "alpha"), ("q2", "alpha beta"), ("q3", "never")]}

    def test_bounds_do_not_change_order_or_scores(self):
        entry = self.index.prepare("alpha")
        size = sum(array.nbytes for array in entry[:-1])
        cache = BoundedQueryFeatures(self.index, self.queries, max_bytes=size, max_entries=2)
        self.assertIs(cache["q1"], cache["q1"])
        for q in ("q2", "q3", "q1", "q2"):
            text = self.queries[q]["text"]
            self.assertEqual(self.index.top(cache[q], lambda f, n: score(f, n)),
                             self.index.top(self.index.prepare(text), lambda f, n: score(f, n)))
        self.assertEqual(set(cache.values), {"q1", "q3"})
        self.assertEqual(cache.bytes, size)

    def test_zero_entry_cap_retains_nothing(self):
        cache = BoundedQueryFeatures(self.index, self.queries, max_entries=0)
        self.assertIsNone(cache["q3"])
        self.assertIsNotNone(cache["q1"])
        self.assertFalse(cache.values)
        self.assertEqual(cache.bytes, 0)


    def test_legacy_default_metadata_is_preserved_without_cross_mode_resume(self):
        with TemporaryDirectory() as directory, patch(
            "rankmill.night.fingerprint", return_value="fixture-dataset"
        ):
            db = sqlite3.connect(Path(directory) / "night.sqlite")
            self.addCleanup(db.close)
            db.execute("CREATE TABLE settings (metadata TEXT)")
            saved = dict(dataset="fixture-dataset", seed=42, engine=LEGACY_DEFAULT_ENGINE)
            raw = json.dumps(saved)
            db.execute("INSERT INTO settings VALUES (?)", (raw,))
            db.commit()
            self.assertEqual(checkpoint(db, Path(directory), 42), {**saved, "trials": []})
            for seed, low in ((43, False), (42, True)):
                with self.assertRaisesRegex(ValueError, "fresh output directory"):
                    checkpoint(db, Path(directory), seed, low_memory=low)
                db.rollback()
            self.assertEqual(db.execute("SELECT metadata FROM settings").fetchone(), (raw,))


def score(features, n):
    from rankmill.formulas import CHOICES, compile_score
    from rankmill.formulas import propose
    return compile_score(propose(None, set(), 42))(features, n)
