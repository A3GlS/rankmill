import argparse
from importlib import metadata
import json
from pathlib import Path

from .data import download, read_rows
from .experiment import compare, search, tune
from .ranking import Index, Recipe


def _search_jsonl(folder: Path, out: Path, query: str) -> None:
    if (out / "history.json").exists():
        from .formulas import CHOICES, compile_score

        best = json.loads((out / "history.json").read_text(encoding="utf-8"))["best"]
        recipe = compile_score(tuple(best[field] for field in CHOICES))
    else:
        recipe = Recipe(**json.loads((out / "recipe.json").read_text(encoding="utf-8")))
    docs = read_rows(folder / "corpus.jsonl")
    index = Index(docs)
    for rank, key in enumerate(index.top(index.prepare(query), recipe), 1):
        doc = docs[key]
        record = {
            "rank": rank,
            "id": key,
            "title": doc.get("title") or doc["text"][:120],
        }
        print(json.dumps(record, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(
        description="Tune a lexical ranker on local relevance judgments."
    )
    try:
        version = metadata.version("rankmill")
    except metadata.PackageNotFoundError:
        version = "unknown"
    parser.add_argument(
        "--version", action="version", version=f"rankmill {version}",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    fetch = commands.add_parser("fetch", help="download SciFact from BEIR")
    fetch.add_argument("data", type=Path, nargs="?", default=Path("scifact"))
    night = commands.add_parser(
        "overnight", help="evolve scoring functions, export the winner and test it"
    )
    night.add_argument("data", type=Path)
    night.add_argument("--out", type=Path, default=Path("runs/night"))
    night.add_argument(
        "--hours", type=float, default=8, help="search time per invocation"
    )
    night.add_argument(
        "--trials", type=int, help="cap total trials, including previous runs"
    )
    night.add_argument("--seed", type=int, default=42)
    night.add_argument(
        "--low-memory", action="store_true",
        help="bound the training-query feature cache; can slow down each trial",
    )
    for command, help_text in [
        ("tune", "optimize training nDCG@10"),
        ("test", "compare on held-out queries"),
        ("search", "run the selected recipe"),
    ]:
        p = commands.add_parser(command, help=help_text)
        p.add_argument("data", type=Path)
        p.add_argument("--out", type=Path, default=Path("runs/default"))
        if command == "tune":
            p.add_argument("--trials", type=int, default=32)
            p.add_argument("--seed", type=int, default=42)
            p.add_argument(
                "--min-baseline-recall", action="store_true",
                help="only select recipes with training recall at least BM25's",
            )
        if command == "search":
            p.add_argument("query")
            p.add_argument(
                "--jsonl",
                action="store_true",
                help="emit one JSON object per result with rank, id, and title",
            )
    args = parser.parse_args()
    try:
        if args.command == "fetch":
            download(args.data)
        elif args.command == "overnight":
            from .night import overnight

            overnight(
                args.data, args.out, args.hours, args.trials, args.seed,
                low_memory=args.low_memory,
            )
        elif args.command == "tune":
            if args.min_baseline_recall:
                from .recall_tune import tune_recall

                tune_recall(args.data, args.out, args.trials, args.seed)
            else:
                tune(args.data, args.out, args.trials, args.seed)
        elif args.command == "test":
            from .recall_tune import compare_recall_if_used

            if not compare_recall_if_used(args.data, args.out):
                compare(args.data, args.out)
        else:
            if args.jsonl:
                _search_jsonl(args.data, args.out, args.query)
            else:
                search(args.data, args.out, args.query)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
