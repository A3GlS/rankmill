import unittest

from rankmill.__main__ import _format_query


class FormatQueryTests(unittest.TestCase):
    def test_truncating_newlines_never_splits_escape_sequence(self):
        formatted = _format_query("\n" * 200)
        self.assertTrue(formatted.startswith('"') and formatted.endswith('"'))
        inner = formatted[1:-1]
        self.assertLessEqual(len(inner), 120)
        self.assertTrue(inner.endswith("\\n..."))
        body = inner[:-3]
        self.assertEqual(body, "\\n" * (len(body) // 2))

    def test_truncating_hex_and_unicode_escapes_keeps_whole_escapes(self):
        # \x01 is 4 chars: 29 * 4 = 116 <= 117, 30 * 4 = 120 > 117
        formatted_hex = _format_query("\x01" * 50)
        inner_hex = formatted_hex[1:-1]
        self.assertLessEqual(len(inner_hex), 120)
        self.assertTrue(inner_hex.endswith("\\x01..."))
        body_hex = inner_hex[:-3]
        self.assertEqual(body_hex, "\\x01" * (len(body_hex) // 4))

        # \u202e is 6 chars: 115 + 6 = 121 > 117 -> drops whole escape before ellipsis
        formatted_unicode = _format_query("a" * 115 + "\u202e" + "tail")
        inner_unicode = formatted_unicode[1:-1]
        self.assertLessEqual(len(inner_unicode), 120)
        self.assertEqual(inner_unicode, "a" * 115 + "...")

        # Pure \u202e stream: 19 * 6 = 114 <= 117, 20 * 6 = 120 > 117
        formatted_unicode_stream = _format_query("\u202e" * 30)
        inner_stream = formatted_unicode_stream[1:-1]
        self.assertLessEqual(len(inner_stream), 120)
        self.assertTrue(inner_stream.endswith("\\u202e..."))
        body_stream = inner_stream[:-3]
        self.assertEqual(body_stream, "\\u202e" * (len(body_stream) // 6))

    def test_plain_text_truncation_and_short_queries_unchanged(self):
        self.assertEqual(_format_query("hello\\n"), '"hello\\\\n"')
        plain = _format_query("x" * 150)
        self.assertEqual(plain, '"' + "x" * 117 + '..."')


if __name__ == "__main__":
    unittest.main()
