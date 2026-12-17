# Stopping within a batch of four

The four-sample arm of the [independent AMC study](../amc-width/README.md) provides 216 batches across 108 questions. The four rules below returned identical answers on all 216 recorded batches and each scored 96/216.

| Rule | Mean draws consulted | Mean consulted tokens | Uses all four |
|---|---:|---:|---:|
| Two-first | 3.18 | 2,180 | 127 |
| First-to-Repeat | 3.04 | 2,090 | 97 |
| Bayesian stopping | 3.65 | 2,423 | 140 |
| Exact certificate | 2.95 | 2,014 | 79 |

The certificate stops when no possible remaining votes can change the selected answer under earliest-leader tie-breaking. All four slots had already been issued, costing 2,596.61 tokens on average. Shorter consulted prefixes therefore produced no physical generation savings in this replay.

Run `python reproduce_results.py --study four` to recompute the recorded-order comparison and enumerate all 24 candidate orders for each batch. Uncertainty intervals resample questions with their repeated seeds. The 5,184 orderings are a sensitivity analysis of these same requests.

[Method estimates](methods.csv) · [Initial-pair breakdown](opening.csv) · [Implementation](../../reproduction/four_sample.py)
