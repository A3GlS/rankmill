# Coordinate-search comparison

Run this experiment from a source checkout:

```bash
python -m rankmill fetch scifact
python -m experiments.coordinate_search scifact --trials 32 --seeds 7 19 42
```

Each policy starts with BM25, evaluates 32 distinct recipes on SciFact's training
judgments, and uses the same index and prepared queries. The coordinate policy
visits one parameter at a time in a seeded order, starting at the best recipe
and then checking other tried recipes if the leader has no unseen neighbors.
Runtime excludes index construction and data preparation. Holdout judgments are
outside this experiment.

Results from Python 3.12 on a Linux cloud workspace (AMD EPYC 9V74 80-Core Processor):

| Seed | Policy | Trials | Training nDCG@10 | Training recall@10 | Seconds |
| ---: | --- | ---: | ---: | ---: | ---: |
| 7 | default | 32 | 0.67812 | 0.79242 | 12.32 |
| 7 | coordinate | 32 | 0.68076 | 0.79705 | 12.62 |
| 19 | default | 32 | 0.67611 | 0.79077 | 10.93 |
| 19 | coordinate | 32 | 0.68076 | 0.79705 | 13.30 |
| 42 | default | 32 | 0.67611 | 0.79077 | 12.75 |
| 42 | coordinate | 32 | 0.68076 | 0.79705 | 10.83 |

Coordinate search scored higher on these training queries for all three seeds.
It was slower for seeds 7 and 19 and faster for seed 42 in this single run.
The comparison does not measure holdout quality or broad runtime performance.
