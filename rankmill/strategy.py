"""Edit this file to try a new search policy. No test labels are available here."""

from dataclasses import asdict
from itertools import product
from random import Random

from .ranking import Recipe

SPACE = {
    "k1": (0.3, 0.6, 0.9, 1.2, 1.6, 2.0, 2.5),
    "b": (0, 0.25, 0.5, 0.75, 1),
    "title": (1, 2, 4, 8, 16),
    "rarity": (0.5, 0.75, 1, 1.25, 1.5, 2),
    "coverage": (0, 0.25, 0.5, 1, 2),
}


def propose(history, seed):
    """Mutate the leader, with periodic restarts to explore distant recipes."""
    if not history:
        return Recipe()
    rng = Random(seed + len(history))
    leader = max(history, key=history.get)
    for attempt in range(100):
        params = asdict(leader)
        width = (
            len(SPACE) if len(history) % 5 == 0 or attempt >= 30 else rng.randint(1, 2)
        )
        for field in rng.sample(list(SPACE), width):
            params[field] = rng.choice(SPACE[field])
        candidate = Recipe(**params)
        if candidate not in history:
            return candidate
    # Collisions do not mean the grid is exhausted.
    for values in product(*SPACE.values()):
        candidate = Recipe(**dict(zip(SPACE, values)))
        if candidate not in history:
            return candidate
    raise ValueError("no unseen recipe found")
