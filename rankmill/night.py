"""Resumable, time-bounded program search."""

import hashlib
import json
import math
import sqlite3
from contextlib import closing
from pathlib import Path
from statistics import fmean
from time import monotonic

from .data import fingerprint, judgments, read_rows
from .experiment import compare_run, engine_id, evaluate, save
from .formulas import CHOICES, compile_score, propose, remaining, source
from .ranking import Index


def checkpoint(db, folder, seed):
    digest = hashlib.sha256(engine_id().encode())
    for name in ("night.py", "formulas.py", "data.py"):
        digest.update(Path(__file__).with_name(name).read_bytes())
    meta = dict(dataset=fingerprint(folder), seed=seed, engine=digest.hexdigest())
    db.execute("PRAGMA locking_mode=EXCLUSIVE")
    db.execute("BEGIN EXCLUSIVE")
    db.execute("CREATE TABLE IF NOT EXISTS settings (metadata TEXT)")
    db.execute(
        "CREATE TABLE IF NOT EXISTS trials (trial INTEGER PRIMARY KEY, result TEXT)"
    )
    existing = db.execute("SELECT metadata FROM settings").fetchone()
    if existing and json.loads(existing[0]) != meta:
        raise ValueError(
            "dataset, engine or seed changed, use a fresh output directory"
        )
    if not existing:
        db.execute("INSERT INTO settings VALUES (?)", (json.dumps(meta),))
    db.commit()
    rows = [
        json.loads(row[0])
        for row in db.execute("SELECT result FROM trials ORDER BY trial")
    ]
    return {**meta, "trials": rows}


def genome(row):
    return tuple(row["recipe"][key] for key in CHOICES)


def evolve(folder, db, run, hours, limit):
    docs = read_rows(folder / "corpus.jsonl")
    queries = read_rows(folder / "queries.jsonl")
    labels = judgments(folder / "qrels/train.tsv", docs, queries)
    index = Index(docs)
    features = {q: index.prepare(queries[q]["text"]) for q in labels}
    rows = run["trials"]
    seen = {genome(row) for row in rows}
    leader = max(rows, key=lambda row: row["ndcg"], default=None)
    fallback = remaining(seen)
    end = monotonic() + hours * 3600
    while (limit is None or len(rows) < limit) and (not rows or monotonic() < end):
        candidate = propose(genome(leader) if leader else None, seen, run["seed"])
        if candidate is None:
            candidate = next(fallback, None)
            if candidate is None:
                print("All formulas evaluated.")
                break
        start = monotonic()
        results = evaluate(index, features, labels, compile_score(candidate))
        ndcg, recall = map(fmean, zip(*results.values()))
        keep = leader is None or ndcg > leader["ndcg"]
        row = dict(
            trial=len(rows) + 1,
            recipe=dict(zip(CHOICES, candidate)),
            ndcg=ndcg,
            recall=recall,
            seconds=round(monotonic() - start, 4),
            kept=keep,
        )
        with db:
            db.execute(
                "INSERT INTO trials VALUES (?,?)", (row["trial"], json.dumps(row))
            )
        rows.append(row)
        seen.add(candidate)
        if keep:
            leader = row
        print(
            f"{len(rows):5} {'keep' if keep else 'skip'}  nDCG {ndcg:.5f}  recall {recall:.5f}  {candidate}",
            flush=True,
        )
    return leader


def overnight(folder, out, hours, limit, seed):
    if (
        not math.isfinite(hours)
        or hours <= 0
        or seed < 0
        or (limit is not None and limit < 1)
    ):
        raise ValueError("hours and trials must be positive, seed must be nonnegative")
    if not (folder / "qrels/test.tsv").is_file():
        raise ValueError("missing qrels/test.tsv for final evaluation")
    out.mkdir(exist_ok=True, parents=True)
    if (out / "run.json").exists():
        raise ValueError("use a separate output directory for overnight")
    try:
        with closing(sqlite3.connect(out / "night.sqlite", timeout=0)) as db:
            run = checkpoint(db, folder, seed)
            leader = evolve(folder, db, run, hours, limit)
            run["best"] = leader["recipe"]
            run["source"] = source(genome(leader))
            save(out / "history.json", run)
            temp = out / "best.py.tmp"
            temp.write_text(run["source"], encoding="utf-8")
            temp.replace(out / "best.py")
            print(
                f"Selected trial {leader['trial']} of {len(run['trials'])}: {out / 'best.py'}"
            )
            compare_run(folder, out, run, compile_score(genome(leader)))
    except sqlite3.Error as error:
        raise ValueError(f"cannot access checkpoint in {out}: {error}") from error
