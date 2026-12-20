import unittest

from rankmill import Index
from rankmill.formulas import BASE, compile_score


class PresenceFormulaTests(unittest.TestCase):
    def test_title_only_posting_counts_once_regardless_of_title_weight(self):
        index = Index({
            "heading": {"title": "amber", "text": ""},
            "body": {"text": "amber amber"},
            "absent": {"text": "blue"},
        })
        features = index.prepare("amber")
        for weight in (1, 16):
            with self.subTest(weight=weight):
                genome = (*BASE[:2], weight, *BASE[3:5], "presence", *BASE[6:])
                title, body, absent = compile_score(genome)(features, 3)
                self.assertGreater(title, 0)
                self.assertEqual(title, body)
                self.assertEqual(absent, 0)
                self.assertEqual(title, features[3][0])
