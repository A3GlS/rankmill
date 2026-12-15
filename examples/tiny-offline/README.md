# Tiny offline ranking experiment

The documents and judgments are fictional and checked in. Training and test
queries have disjoint IDs. Run from the project root with Python 3.10+ and
Rankmill's dependencies already installed. Do not run `rankmill fetch` for
this example; it does not use SciFact or any downloaded dataset.

```sh
python -m rankmill overnight examples/tiny-offline --trials 4 --seed 42 --out runs/tiny-offline
python -c "from pathlib import Path; print(Path('runs/tiny-offline/best.py').read_text(encoding='utf-8'))"
```

Use a fresh output directory for a new experiment; the four trials are a
cumulative cap. The winning Python scorer is in `best.py`; see `history.json`
for the evaluated trials and `test.json` for the held-out queries. Use
`report.html` to inspect individual differences from BM25. This tiny example
checks the workflow, not whether a new ranking formula is better.
