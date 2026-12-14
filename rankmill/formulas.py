"""Generate executable scorers from a closed grammar of numerical operations."""

from itertools import product
from random import Random

from .strategy import SPACE

FREQUENCY = {
    "saturate": "(k1 + 1) * tf / (tf + k1 * norm)",
    "log": "np.log1p(tf / norm)",
    "root": "np.sqrt(tf / norm)",
    "presence": "np.ones_like(tf)",
}
WEIGHT = {"idf": "idf", "soft": "np.log1p(idf)", "boost": "idf + 1"}
POOL = {
    "sum": "np.bincount(ids, value, minlength=size)",
    "l2": "np.sqrt(np.bincount(ids, value ** 2, minlength=size))",
    "hybrid": "np.bincount(ids, value, minlength=size) + np.sqrt(np.bincount(ids, value ** 2, minlength=size))",
}
CHOICES = {
    **SPACE,
    "frequency": tuple(FREQUENCY),
    "weight": tuple(WEIGHT),
    "pool": tuple(POOL),
}
BASE = (1.2, 0.75, 1, 1, 0, "saturate", "idf", "sum")


def propose(leader, seen, seed):
    if not seen:
        return BASE
    rng = Random(seed + len(seen))
    fields = list(CHOICES.values())
    for attempt in range(200):
        candidate = list(leader)
        width = (
            len(fields) if len(seen) % 5 == 0 or attempt >= 30 else rng.randint(1, 3)
        )
        for i in rng.sample(range(len(fields)), width):
            candidate[i] = rng.choice(fields[i])
        if candidate[5] == "presence":
            candidate[:3] = BASE[:3]
        elif candidate[5] != "saturate":
            candidate[0] = BASE[0]
        if tuple(candidate) not in seen:
            return tuple(candidate)
    return None


def remaining(seen):
    """Complete the finite space when random proposals start colliding."""
    for candidate in product(*CHOICES.values()):
        if candidate[5] == "presence" and candidate[:3] != BASE[:3]:
            continue
        if candidate[5] != "saturate" and candidate[0] != BASE[0]:
            continue
        if candidate not in seen:
            yield candidate


def source(genome):
    # Rebuild from trusted constants. Never insert dataset or checkpoint text.
    if len(genome) != len(CHOICES):
        raise ValueError("invalid formula length")
    params = [
        options[options.index(value)]
        for value, options in zip(genome, CHOICES.values())
    ]
    k1, b, title, rarity, coverage, frequency, weight, pool = params
    lines = [
        '"""Rankmill scorer. Pass score as the second argument to Index.search."""',
        "import numpy as np",
        "",
        "",
        "def score(features, size):",
        "    ids, body, title, idf, length, count = features",
    ]
    if frequency != "presence":
        lines.extend(
            [f"    tf = body + {title} * title", f"    norm = (1 - {b}) + {b} * length"]
        )
    else:
        lines.append("    tf = body")
    if frequency == "saturate":
        lines.append(f"    k1 = {k1}")
    lines.extend(
        [
            f"    frequency = {FREQUENCY[frequency]}",
            f"    value = ({WEIGHT[weight]}) ** {rarity} * frequency",
            f"    scores = {POOL[pool]}",
        ]
    )
    if coverage:
        lines.extend(
            [
                "    hits = np.bincount(ids, minlength=size)",
                f"    scores *= (hits / count) ** {coverage}",
            ]
        )
    lines.append("    return scores")
    return "\n".join(lines) + "\n"


def compile_score(genome):
    namespace = {}
    exec(compile(source(genome), "<rankmill scorer>", "exec"), namespace)
    return namespace["score"]
