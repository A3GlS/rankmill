import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from rankmill.data import FILES, fingerprint, holdout_fingerprint
from rankmill.experiment import compare, tune


def _write_dataset(root: Path, *, test_qrels: str = "q2\td1\t1\n") -> Path:
    (root / "qrels").mkdir(parents=True, exist_ok=True)
    (root / "corpus.jsonl").write_text('{"_id": "d1", "text": "alpha"}\n', encoding="utf-8")
    (root / "queries.jsonl").write_text(
        '{"_id": "q1", "text": "alpha"}\n{"_id": "q2", "text": "alpha"}\n',
        encoding="utf-8",
    )
    (root / "qrels/train.tsv").write_text("query-id\tcorpus-id\tscore\nq1\td1\t1\n", encoding="utf-8")
    (root / "qrels/test.tsv").write_text(
        f"query-id\tcorpus-id\tscore\n{test_qrels}", encoding="utf-8"
    )
    return root


class DatasetFingerprintTests(unittest.TestCase):
    def test_streaming_preserves_checkpoint_digests(self):
        with TemporaryDirectory() as tmp:
            root = _write_dataset(Path(tmp))
            # Cover multiple chunks, including a short final chunk and binary bytes.
            (root / "corpus.jsonl").write_bytes(bytes(range(256)) * 4097 + b"\r\n")
            hashes = [hashlib.sha256((root / name).read_bytes()).digest() for name in FILES]
            expected_train = hashlib.sha256(b"".join(hashes[:3])).hexdigest()
            expected_holdout = hashlib.sha256(b"".join(hashes)).hexdigest()

            with patch.object(Path, "read_bytes", side_effect=AssertionError("whole-file read")):
                self.assertEqual(fingerprint(root), expected_train)
                self.assertEqual(holdout_fingerprint(root), expected_holdout)

    def test_test_fingerprint_changes_when_only_test_qrels_change(self):
        with TemporaryDirectory() as tmp:
            base = _write_dataset(Path(tmp) / "a", test_qrels="q2\td1\t1\n")
            changed = _write_dataset(Path(tmp) / "b", test_qrels="q2\td1\t2\n")
            self.assertEqual(fingerprint(base), fingerprint(changed))
            self.assertNotEqual(holdout_fingerprint(base), holdout_fingerprint(changed))

    def test_compare_records_distinct_test_dataset_fingerprint(self):
        with TemporaryDirectory() as tmp:
            ds_a = _write_dataset(Path(tmp) / "ds_a", test_qrels="q2\td1\t1\n")
            ds_b = _write_dataset(Path(tmp) / "ds_b", test_qrels="q2\td1\t2\n")
            out_a = Path(tmp) / "out_a"
            out_b = Path(tmp) / "out_b"

            tune(ds_a, out_a, 1, 42)
            compare(ds_a, out_a)
            tune(ds_b, out_b, 1, 42)
            compare(ds_b, out_b)

            test_a = json.loads((out_a / "test.json").read_text(encoding="utf-8"))
            test_b = json.loads((out_b / "test.json").read_text(encoding="utf-8"))
            self.assertEqual(test_a["dataset"], test_b["dataset"])
            self.assertNotEqual(test_a["test_dataset"], test_b["test_dataset"])

    def test_fingerprint_changes_when_corpus_queries_or_train_qrels_change(self):
        with TemporaryDirectory() as tmp:
            base = _write_dataset(Path(tmp) / "base")
            base_fp = fingerprint(base)
            base_test_fp = holdout_fingerprint(base)

            for rel_path, new_content in [
                ("corpus.jsonl", '{"_id": "d1", "text": "beta"}\n'),
                ("queries.jsonl", '{"_id": "q1", "text": "beta"}\n{"_id": "q2", "text": "beta"}\n'),
                ("qrels/train.tsv", "query-id\tcorpus-id\tscore\nq1\td1\t2\n"),
            ]:
                copy = _write_dataset(Path(tmp) / rel_path.replace("/", "_"))
                (copy / rel_path).write_text(new_content, encoding="utf-8")
                self.assertNotEqual(base_fp, fingerprint(copy))
                self.assertNotEqual(base_test_fp, holdout_fingerprint(copy))


if __name__ == "__main__":
    unittest.main()
