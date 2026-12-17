import hashlib
import json
import math
from dataclasses import asdict
from pathlib import Path
from statistics import fmean
from time import monotonic

import numpy as np

from .data import fingerprint, holdout_fingerprint, judgments, read_rows
from .ranking import Index, Recipe
from .strategy import propose


def metrics(ranked, labels):
    gains = [labels.get(d, 0) for d in ranked[:10]]
    ideal = sorted(labels.values(), reverse=True)[:10]

    def dcg(values):
        return sum(v / math.log2(i + 2) for i, v in enumerate(values))

    return dcg(gains) / dcg(ideal), sum(g > 0 for g in gains) / len(labels)


def evaluate(index, features, labels, recipe):
    return {
        q: metrics(index.top(features[q], recipe), truth) for q, truth in labels.items()
    }


def save(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def engine_id():
    files = ("ranking.py", "strategy.py", "experiment.py")
    digest = hashlib.sha256()
    for name in files:
        digest.update(Path(__file__).with_name(name).read_bytes())
    return digest.hexdigest()


def tune(folder, out, trials, seed):
    if seed < 0:
        raise ValueError("seed must be nonnegative")

    if trials < 1:
        raise ValueError("trials must be positive")
    out.mkdir(exist_ok=True, parents=True)
    if (out / "night.sqlite").exists():
        raise ValueError("use a separate output directory for tune")
    state = out / "run.json"
    meta = {"dataset": fingerprint(folder), "seed": seed, "engine": engine_id()}
    run = json.loads(state.read_text()) if state.exists() else {**meta, "trials": []}
    if any(run[k] != v for k, v in meta.items()):
        raise ValueError(
            "dataset, seed or engine changed, use another output directory"
        )
    history = {Recipe(**row["recipe"]): row["ndcg"] for row in run["trials"]}
    docs = read_rows(folder / "corpus.jsonl")
    queries = read_rows(folder / "queries.jsonl")
    labels = judgments(folder / "qrels/train.tsv", docs, queries)
    print(f"{len(docs)} documents | {len(labels)} training queries", flush=True)
    index = Index(docs)
    features = {q: index.prepare(queries[q]["text"]) for q in labels}
    for number in range(len(history) + 1, trials + 1):
        recipe = propose(history.copy(), seed)
        start = monotonic()
        scores = evaluate(index, features, labels, recipe)
        ndcg, recall = map(fmean, zip(*scores.values()))
        improved = ndcg > max(history.values(), default=-1)
        history[recipe] = ndcg
        row = dict(
            trial=number,
            recipe=asdict(recipe),
            ndcg=ndcg,
            recall=recall,
            seconds=round(monotonic() - start, 3),
            kept=improved,
        )
        run["trials"].append(row)
        run["best"] = asdict(max(history, key=history.get))
        save(state, run)
        print(
            f"{number:3d}  nDCG@10 {ndcg:.5f}  recall@10 {recall:.5f}  {'keep' if improved else 'skip'}  {recipe}",
            flush=True,
        )
    save(out / "recipe.json", run["best"])
    print("Best:", run["best"])


def load_run(folder, out):
    run = json.loads((out / "run.json").read_text())
    if run["dataset"] != fingerprint(folder) or run["engine"] != engine_id():
        raise ValueError("dataset or engine changed since tuning")
    return run


def compare(folder, out):
    run = load_run(folder, out)
    compare_run(folder, out, run, Recipe(**run["best"]))


def compare_run(folder, out, run, selected):
    docs = read_rows(folder / "corpus.jsonl")
    queries = read_rows(folder / "queries.jsonl")
    train = judgments(folder / "qrels/train.tsv", docs, queries)
    test = judgments(folder / "qrels/test.tsv", docs, queries)
    if set(train).intersection(test):
        raise ValueError("overlapping train and test query IDs")
    index = Index(docs)
    features = {q: index.prepare(queries[q]["text"]) for q in test}
    base = evaluate(index, features, test, Recipe())
    best = evaluate(index, features, test, selected)
    delta = np.array([best[q][0] - base[q][0] for q in test])
    rng = np.random.default_rng(run["seed"])
    bootstrap = [rng.choice(delta, size=len(delta)).mean() for _ in range(2000)]
    summary = dict(
        queries=len(test),
        wins=int((delta > 0).sum()),
        losses=int((delta < 0).sum()),
        delta=float(delta.mean()),
        interval=np.quantile(bootstrap, [0.025, 0.975]).tolist(),
    )
    for name, scores in [("baseline", base), ("selected", best)]:
        ndcg, recall = map(fmean, zip(*scores.values()))
        summary[name] = dict(ndcg=ndcg, recall=recall)
    print(json.dumps(summary, indent=2))
    rows = [dict(id=q, baseline=base[q][0], selected=best[q][0]) for q in test]
    save(
        out / "test.json",
        dict(
            dataset=run["dataset"],
            test_dataset=holdout_fingerprint(folder),
            summary=summary,
            recipe=run["best"],
            results=rows,
        ),
    )
    from .report import render

    render(out, run, summary, rows, queries)


def search(folder, out, query):
    if (out / "history.json").exists():
        from .formulas import CHOICES, compile_score

        best = json.loads((out / "history.json").read_text())["best"]
        recipe = compile_score(tuple(best[field] for field in CHOICES))
    else:
        recipe = Recipe(**json.loads((out / "recipe.json").read_text()))
    docs = read_rows(folder / "corpus.jsonl")
    index = Index(docs)
    results = index.top(index.prepare(query), recipe)
    if not results:
        if not query.strip():
            print("No results for an empty query.")
        else:
            print(f"No documents matched {json.dumps(query, ensure_ascii=False)}.")
        return
    for key in results:
        doc = docs[key]
        print(key, doc.get("title") or doc["text"][:120], sep="\t")
