import json
import tempfile
import unittest
from pathlib import Path

from rankmill.data import read_rows


class ReadRowsTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.valid_first = json.dumps({"_id": "1", "title": "first", "text": "valid body"})

    def _write_jsonl(self, name: str, lines: list[str]) -> Path:
        path = self.root / name
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return path

    def test_valid_rows_preserved(self):
        path = self._write_jsonl(
            "corpus.jsonl",
            [
                self.valid_first,
                json.dumps({"_id": 2, "text": "second body"}),
            ],
        )
        rows = read_rows(path)
        self.assertEqual(set(rows), {"1", "2"})
        self.assertEqual(rows["1"]["title"], "first")
        self.assertEqual(rows["2"]["text"], "second body")

    def test_invalid_json_on_line_2_reports_file_and_line_without_doc_text(self):
        secret = "PRIVATE_DOC_PAYLOAD_INVALID_JSON"
        path = self._write_jsonl(
            "bad_json.jsonl",
            [
                self.valid_first,
                f'{{"_id": "2", "text": "{secret}"',
            ],
        )
        with self.assertRaises(ValueError) as ctx:
            read_rows(path)
        message = str(ctx.exception)
        self.assertIn(f"{path}:2", message)
        self.assertIn("invalid JSON", message)
        self.assertNotIn(secret, message)

    def test_non_object_rows_on_line_2_report_file_and_line_without_doc_text(self):
        secret = "PRIVATE_DOC_PAYLOAD_NON_OBJECT"
        for label, bad_line in [
            ("list", json.dumps([secret])),
            ("string", json.dumps(secret)),
            ("number", "42"),
            ("null", "null"),
        ]:
            with self.subTest(kind=label):
                path = self._write_jsonl(f"non_obj_{label}.jsonl", [self.valid_first, bad_line])
                with self.assertRaises(ValueError) as ctx:
                    read_rows(path)
                message = str(ctx.exception)
                self.assertIn(f"{path}:2", message)
                self.assertNotIn(secret, message)

    def test_non_string_or_int_ids_rejected(self):
        for bad in ("null", "[1, 2]", "1.5", "true", "{\"a\": 1}"):
            with self.subTest(bad=bad):
                path = self._write_jsonl(
                    "bad_id.jsonl", [f'{{"_id": {bad}, "text": "cat"}}']
                )
                with self.assertRaises(ValueError) as ctx:
                    read_rows(path)
                message = str(ctx.exception)
                self.assertIn(f"{path}:1", message)
                self.assertIn("_id", message)

    def test_integer_id_kept_and_counts_as_duplicate_of_string(self):
        path = self._write_jsonl(
            "int_id.jsonl", ['{"_id": 7, "text": "cat"}']
        )
        self.assertEqual(set(read_rows(path)), {"7"})
        # 1 and "1" are the same ID, so the second row is a duplicate.
        path = self._write_jsonl(
            "dup.jsonl", ['{"_id": 1, "text": "a"}', '{"_id": "1", "text": "b"}']
        )
        with self.assertRaises(ValueError) as ctx:
            read_rows(path)
        message = str(ctx.exception)
        self.assertIn(f"{path}:2", message)
        self.assertIn("duplicate", message)

    def test_missing_required_fields_on_line_2_report_file_and_line_without_doc_text(self):
        secret = "PRIVATE_DOC_PAYLOAD_MISSING_FIELD"
        cases = [
            ("missing_id", {"text": secret}, "_id"),
            ("missing_text", {"_id": "2", "title": secret}, "text"),
            ("missing_both", {"title": secret}, "_id"),
        ]
        for label, payload, expected_field in cases:
            with self.subTest(case=label):
                path = self._write_jsonl(
                    f"{label}.jsonl",
                    [self.valid_first, json.dumps(payload)],
                )
                with self.assertRaises(ValueError) as ctx:
                    read_rows(path)
                message = str(ctx.exception)
                self.assertIn(f"{path}:2", message)
                self.assertIn(expected_field, message)
                self.assertNotIn(secret, message)


if __name__ == "__main__":
    unittest.main()
