import json
import tempfile
import unittest
from pathlib import Path

from rankmill.experiment import save


class SaveTests(unittest.TestCase):
    def test_rejects_symlink_without_modifying_target(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "target.json"
            target.write_text('{"old": true}\n', encoding="utf-8")
            link = root / "run.json"
            link.symlink_to(target)

            with self.assertRaisesRegex(ValueError, r"run\.json.*symlink"):
                save(link, {"new": True})

            self.assertTrue(link.is_symlink())
            self.assertEqual(
                json.loads(target.read_text(encoding="utf-8")), {"old": True}
            )

    def test_same_stem_outputs_do_not_share_temp_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sentinel = root / "a.tmp"
            sentinel.write_text("keep", encoding="utf-8")

            save(root / "a.json", {"a": 1})
            save(root / "a.txt", {"b": 2})

            self.assertEqual(sentinel.read_text(encoding="utf-8"), "keep")
            self.assertEqual(
                json.loads((root / "a.json").read_text(encoding="utf-8")),
                {"a": 1},
            )
            self.assertEqual(
                json.loads((root / "a.txt").read_text(encoding="utf-8")),
                {"b": 2},
            )
            leftovers = sorted(
                path.name for path in root.iterdir() if path.name.endswith(".tmp")
            )
            self.assertEqual(leftovers, ["a.tmp"])


if __name__ == "__main__":
    unittest.main()
