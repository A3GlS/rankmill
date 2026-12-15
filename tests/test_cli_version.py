import contextlib
import io
import unittest
from importlib import metadata
from unittest.mock import patch

from rankmill.__main__ import main


class VersionTests(unittest.TestCase):
    def test_prints_metadata_version(self):
        self.assert_version("rankmill 1.2.3\n", return_value="1.2.3")

    def test_version_from_uninstalled_source_checkout(self):
        self.assert_version(
            "rankmill unknown\n", side_effect=metadata.PackageNotFoundError("rankmill")
        )

    def assert_version(self, expected, **version_mock):
        stdout, stderr = io.StringIO(), io.StringIO()
        with (
            patch("sys.argv", ["rankmill", "--version"]),
            patch("importlib.metadata.version", **version_mock) as version,
            contextlib.redirect_stdout(stdout),
            contextlib.redirect_stderr(stderr),
            self.assertRaises(SystemExit) as result,
        ):
            main()
        self.assertEqual(result.exception.code, 0)
        self.assertEqual(stdout.getvalue(), expected)
        self.assertEqual(stderr.getvalue(), "")
        version.assert_called_once_with("rankmill")
