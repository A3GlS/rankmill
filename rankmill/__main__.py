import argparse
from pathlib import Path

from .data import download
from .experiment import compare, search, tune


def main():
    parser = argparse.ArgumentParser(
        description="Tune a lexical ranker on local relevance judgments."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    fetch = commands.add_parser("fetch", help="download SciFact from BEIR")
    fetch.add_argument("data", type=Path, nargs="?", default=Path("scifact"))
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
        if command == "search":
            p.add_argument("query")
    args = parser.parse_args()
    try:
        if args.command == "fetch":
            download(args.data)
        elif args.command == "tune":
            tune(args.data, args.out, args.trials, args.seed)
        elif args.command == "test":
            compare(args.data, args.out)
        else:
            search(args.data, args.out, args.query)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
