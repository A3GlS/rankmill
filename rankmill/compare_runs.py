"""Offline paired comparison of two saved test.json evaluation runs."""

import json
import math
from pathlib import Path
from statistics import fmean


def _load_selected_scores(path: Path) -> dict[str, float]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("results"), list):
        raise ValueError(f"{path}: expected a test.json object with a results list")
    results = data["results"]
    if not results:
        raise ValueError(f"{path}: results list is empty")
    scores: dict[str, float] = {}
    for index, row in enumerate(results, 1):
        if not isinstance(row, dict):
            raise ValueError(f"{path}: result row {index} must be an object")
        query_id = row.get("id")
        if not isinstance(query_id, str) or not query_id:
            raise ValueError(f"{path}: result row {index} is missing a query id")
        if query_id in scores:
            raise ValueError(f"{path}: duplicate query id {query_id!r}")
        score = row.get("selected")
        if isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(score):
            raise ValueError(f"{path}: result row {index} has an invalid selected score")
        if not 0.0 <= float(score) <= 1.0:
            raise ValueError(
                f"{path}: result row {index} selected nDCG score {score!r} is outside [0, 1]"
            )
        scores[query_id] = float(score)
    return scores


def compare_test_runs(first: Path, second: Path) -> dict:
    """Compare two saved test.json files evaluated on the same dataset and judgments."""
    first_scores = _load_selected_scores(first)
    second_scores = _load_selected_scores(second)
    first_ids = set(first_scores)
    second_ids = set(second_scores)
    if first_ids != second_ids:
        only_first = len(first_ids - second_ids)
        only_second = len(second_ids - first_ids)
        raise ValueError(
            f"mismatched query sets ({only_first} only in {first}, {only_second} only in {second}); "
            "compare runs evaluated on the same dataset and judgments"
        )
    deltas = [second_scores[qid] - first_scores[qid] for qid in first_scores]
    wins = sum(delta > 0 for delta in deltas)
    losses = sum(delta < 0 for delta in deltas)
    ties = len(deltas) - wins - losses
    return {
        "queries": len(deltas),
        "first_ndcg": fmean(first_scores.values()),
        "second_ndcg": fmean(second_scores.values()),
        "delta": fmean(deltas),
        "wins": wins,
        "losses": losses,
        "ties": ties,
    }
