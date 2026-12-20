"""Compare fixed-budget search policies using only training judgments."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
from random import Random
from statistics import fmean
from time import perf_counter

from rankmill.data import judgments, read_rows
from rankmill.experiment import evaluate
from rankmill.ranking import Index, Recipe
from rankmill.strategy import SPACE, propose


def coordinate_recipe(history, seed):
    """Cycle parameters in a seeded order and move away from the best tried recipe."""
    if not history:
        return Recipe()
    order = list(SPACE)
    rng = Random(seed)
    rng.shuffle(order)
    offsets = (len(history) - 1) % len(order)
    order = order[offsets:] + order[:offsets]
    for anchor in sorted(history, key=history.get, reverse=True):
        for field in order:
            for value in SPACE[field]:
                candidate = replace(anchor, **{field: value})
                if candidate not in history:
                    return candidate
    raise ValueError("no unseen one-parameter recipe found")


def compare_training(folder, trials, seeds):
    """Build one training index and give each policy the same budget and features."""
    docs = read_rows(folder / "corpus.jsonl")
    queries = read_rows(folder / "queries.jsonl")
    labels = judgments(folder / "qrels/train.tsv", docs, queries)
    index = Index(docs)
    features = {q: index.prepare(queries[q]["text"]) for q in labels}
    reports = []
    for seed in seeds:
        for name, policy in (("default", propose), ("coordinate", coordinate_recipe)):
            started = perf_counter()
            history = {}
            recall_at = {}
            for _ in range(trials):
                recipe = policy(history, seed)
                scores = evaluate(index, features, labels, recipe).values()
                ndcg, recall = map(fmean, zip(*scores))
                history[recipe] = ndcg
                recall_at[recipe] = recall
            best = max(history, key=history.get)
            reports.append({
                "policy": name,
                "seed": seed,
                "trials": len(history),
                "training_ndcg_at_10": history[best],
                "training_recall_at_10": recall_at[best],
                "seconds": round(perf_counter() - started, 4),
            })
    return reports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--trials", type=int, default=32)
    parser.add_argument("--seeds", type=int, nargs="+", default=[7, 19, 42])
    args = parser.parse_args()
    if args.trials < 1 or any(seed < 0 for seed in args.seeds):
        parser.error("trials must be positive and seeds nonnegative")
    try:
        report = compare_training(args.dataset, args.trials, args.seeds)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
