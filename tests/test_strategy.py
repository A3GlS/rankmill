from itertools import product
import unittest

from rankmill.ranking import Recipe
from rankmill.strategy import SPACE, propose


class StrategyTests(unittest.TestCase):
    def test_propose_finds_last_unseen_recipe_after_random_collisions(self):
        grid = [Recipe(**dict(zip(SPACE, values))) for values in product(*SPACE.values())]
        history = dict.fromkeys(grid[:-1], 0.5)

        self.assertEqual(propose(history, seed=42), grid[-1])

    def test_propose_reports_exhaustion_when_every_recipe_was_seen(self):
        history = {
            Recipe(**dict(zip(SPACE, values))): 0.5
            for values in product(*SPACE.values())
        }

        with self.assertRaisesRegex(ValueError, "no unseen recipe found"):
            propose(history, seed=42)
