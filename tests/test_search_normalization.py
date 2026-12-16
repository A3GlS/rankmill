import unittest

from rankmill import Index
from rankmill.formulas import BASE, compile_score


class SearchNormalizationTests(unittest.TestCase):
    def setUp(self):
        self.index = Index({
            "doc-1": {"text": "amber comet crosses the quiet sky"},
            "doc-2": {"text": "amber comet appears above the silver lake"},
            "doc-3": {"text": "amber lantern glows beside the quiet lake"},
        })

        self.scorers = [
            ("default", None),
            ("compiled", compile_score(BASE)),
        ]

    def test_case_changes_preserve_result_order(self):
        for name, scorer in self.scorers:
            with self.subTest(scorer=name):
                expected = self.index.search("amber comet", scorer) if scorer else (
                    self.index.search("amber comet")
                )

                actual = self.index.search("AMBER COMET", scorer) if scorer else (
                    self.index.search("AMBER COMET")
                )

                self.assertEqual(actual, expected)

    def test_punctuation_preserves_result_order(self):
        for name, scorer in self.scorers:
            with self.subTest(scorer=name):
                expected = self.index.search("amber comet", scorer) if scorer else (
                    self.index.search("amber comet")
                )

                actual = self.index.search("amber, comet!", scorer) if scorer else (
                    self.index.search("amber, comet!")
                )

                self.assertEqual(actual, expected)

    def test_repeated_query_terms_preserve_result_order(self):
        for name, scorer in self.scorers:
            with self.subTest(scorer=name):
                expected = self.index.search("amber comet", scorer) if scorer else (
                    self.index.search("amber comet")
                )

                actual = self.index.search("amber amber comet", scorer) if scorer else (
                    self.index.search("amber amber comet")
                )

                self.assertEqual(actual, expected)

    def test_punctuation_only_query_returns_no_results(self):
        for name, scorer in self.scorers:
            with self.subTest(scorer=name):
                results = (
                    self.index.search("!!! ??? ...", scorer)
                    if scorer
                    else self.index.search("!!! ??? ...")
                )

                self.assertEqual(results, [])


if __name__ == "__main__":
    unittest.main()
