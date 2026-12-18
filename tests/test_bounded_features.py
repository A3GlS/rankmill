import json
from contextlib import closing, contextmanager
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
        self.assertEqual(set(cache.values), {"q1"})
        self.assertEqual(cache.bytes, size)

    def test_hits_refresh_recency_and_later_queries_are_cached(self):
        cache = BoundedQueryFeatures(self.index, self.queries, max_entries=2)
        self.queries["q3"] = {"text": "beta"}
        first = cache["q1"]
        cache["q3"]
        self.assertIs(cache["q1"], first)
        later = cache["q2"]
        self.assertEqual(set(cache.values), {"q1", "q2"})
        self.assertIs(cache["q2"], later)

    def test_no_match_queries_do_not_evict_prepared_features(self):
        self.queries["q4"] = {"text": "giraffe"}
        cache = BoundedQueryFeatures(self.index, self.queries, max_entries=2)
        first = cache["q1"]
        size = cache.bytes
        self.assertIsNone(cache["q3"])
        self.assertIsNone(cache["q4"])
        self.assertIs(cache["q1"], first)
        self.assertEqual(list(cache.values), ["q1"])
        self.assertEqual(cache.bytes, size)

    def test_byte_budget_can_require_multiple_evictions(self):
        size = sum(a.nbytes for a in self.index.prepare("alpha beta")[:-1])
        self.queries["q4"] = {"text": "beta"}
        cache = BoundedQueryFeatures(self.index, self.queries, max_bytes=size)
        cache["q1"]
        cache["q4"]
        self.assertEqual(cache.bytes, size)
        cache["q2"]
        self.assertEqual(set(cache.values), {"q2"})
        self.assertEqual(cache.bytes, size)

    def test_zero_entry_cap_retains_nothing(self):
        cache = BoundedQueryFeatures(self.index, self.queries, max_entries=0)
        self.assertIsNone(cache["q3"])
        self.assertIsNotNone(cache["q1"])
        self.assertFalse(cache.values)
        self.assertEqual(cache.bytes, 0)

    @contextmanager
    def _compatible_legacy_release(self):
        # These tests exercise the historical bridge even after engine edits.
        # Let the real checkpoint code compute the ID; only substitute the
        # allow-list's audited release ID, not the checkpoint's hash calculation.
        with patch("rankmill.night.fingerprint", return_value="fixture-dataset"):
            with closing(sqlite3.connect(":memory:")) as fresh:
                current_engine = checkpoint(fresh, Path("."), 42)["engine"]
            with patch("rankmill.night.TUNE_FALLBACK_ENGINE", current_engine):
                yield

    def test_legacy_default_metadata_is_preserved_without_cross_mode_resume(self):
        with (
            TemporaryDirectory() as directory,
            self._compatible_legacy_release(),
            closing(sqlite3.connect(Path(directory) / "night.sqlite")) as db,
        ):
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
            with patch("rankmill.night.fingerprint", return_value="changed-dataset"):
                with self.assertRaisesRegex(ValueError, "fresh output directory"):
                    checkpoint(db, Path(directory), 42)
            db.rollback()
            self.assertEqual(db.execute("SELECT metadata FROM settings").fetchone(), (raw,))

    def test_pre_fallback_checkpoints_require_matching_engine_and_mode(self):
        # Actual overnight ID at fc67919, before the tune fallback.
        engine = "95bac0fe9bd7124f60d43f05820fbd3e7771300ff6941d53dfe6ce16bf8baf68"
        for low in (False, True):
            with self.subTest(low_memory=low), self._compatible_legacy_release():
                db = sqlite3.connect(":memory:")
                self.addCleanup(db.close)
                saved = dict(dataset="fixture-dataset", seed=42, engine=engine)
                if low:
                    saved["feature_cache"] = "bounded-v1"
                raw = json.dumps(saved)
                db.execute("CREATE TABLE settings (metadata TEXT)")
                db.execute("INSERT INTO settings VALUES (?)", (raw,))
                db.commit()
                run = checkpoint(db, Path("."), 42, low_memory=low)
                self.assertEqual(run, {**saved, "trials": []})
                with self.assertRaisesRegex(ValueError, "fresh output directory"):
                    checkpoint(db, Path("."), 42, low_memory=not low)
                db.rollback()
                with patch("rankmill.night.engine_id", return_value="changed"):
                    with self.assertRaisesRegex(ValueError, "fresh output directory"):
                        checkpoint(db, Path("."), 42, low_memory=low)
                db.rollback()
                self.assertEqual(db.execute("SELECT metadata FROM settings").fetchone(), (raw,))


def score(features, n):
    from rankmill.formulas import CHOICES, compile_score
    from rankmill.formulas import propose
    return compile_score(propose(None, set(), 42))(features, n)
