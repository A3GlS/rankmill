# Ranking metrics

## Worked example: nDCG@10 and Recall@10

Suppose a query has exactly one relevant document, `a`, with relevance grade 1.
Unjudged results `b` and `c` contribute zero gain. Compare the rankings
`a, b, c` and `b, c, a`.

At rank `r`, Rankmill discounts a document's gain by dividing its relevance
grade by `log2(r + 1)`. The ideal discounted cumulative gain (DCG) puts `a`
first, so ideal DCG is `1 / log2(2) = 1`. nDCG@10 divides the actual DCG by
that ideal value.

| Ranking | nDCG@10 | Recall@10 |
| --- | --- | --- |
| `a, b, c` | `(1 / log2(2)) / 1 = 1.0` | `1 / 1 = 1.0` |
| `b, c, a` | `(1 / log2(4)) / 1 = 0.5` | `1 / 1 = 1.0` |

Moving the relevant document down lowers nDCG because the discount grows with
rank. Recall only counts how many relevant documents occur in the first ten;
it stays at 1 because both rankings include `a` before the cutoff.

You can reproduce the values with the same helper Rankmill uses to score an
experiment:

```python
from rankmill.experiment import metrics

labels = {"a": 1}
print(metrics(["a", "b", "c"], labels))  # (1.0, 1.0)
print(metrics(["b", "c", "a"], labels))  # (0.5, 1.0)
```
