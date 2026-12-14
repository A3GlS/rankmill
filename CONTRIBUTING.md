# Run a fair experiment

Start with [strategy.py](rankmill/strategy.py). The proposal function gets the previous recipes and their training scores. Return a new Recipe. Keep the default BM25 first. For example, try cycling through one parameter at a time instead of choosing two at random.

1. Install with `python -m pip install -e .` and run `rankmill fetch` once.
2. Before editing, run `rankmill tune scifact --out runs/control --trials 32 --seed 42`.
3. Change one idea. Keep the evaluation metric, baseline, query set and trial budget fixed.
4. Run `rankmill tune scifact --out runs/candidate --trials 32 --seed 42`. Repeat both runs with seeds 7 and 19 in fresh directories for a stronger comparison.
5. Report training nDCG@10, recall, trial count and runtime for both policies. Include negative results and the hardware used. Keep test labels out of strategy development.
6. Run `python -m unittest discover -s tests -v`. Open a PR with the hypothesis, patch and results. Use invented data for regression tests.

## Other ways to contribute

- Add a regression test for Unicode normalization or tied scores at the tenth result.
- Build a reader for a public dataset with redistribution terms and a checksum.
- Improve keyboard navigation in the report and include steps to verify the change.

Small fixes need only a focused test or reproduction. Leave downloaded datasets and personal reports out of commits.
