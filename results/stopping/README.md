# Stopping and voting on matched streams

The comparison uses 300 GSM8K questions and 36 AMC 12 questions at two seeds each. Within each request, every method sees the same ordered candidates. The reference, **two-first**, stops on two identical valid answers. Otherwise it continues, when affordable, to the next voting batch and applies the margin and certificate checks.

| Panel and rule | Correct | Mean draws | Prefix tokens | Issued tokens | Extra scoring positions |
|---|---:|---:|---:|---:|---:|
| GSM8K · Two-first | 284/300 | 2.23 | 566 | 1,022 | 0 |
| First-to-Repeat | 281/300 | 2.12 | 538 | 1,008 | 0 |
| Bayesian stopping | 283/300 | 1.07 | 272 | 1,006 | 0 |
| ReASC | 284/300 | 2.64 | 717 | 1,048 | 715 |
| CISC-RP, up to five | 282/300 | 4.96 | 1,240 | 1,451 | 1,235 |
| Full vote | 284/300 | 7.41 | 1,744 | 1,744 | 0 |
| AMC 12 · Two-first | 34/72 | 3.35 | 2,531 | 2,980 | 0 |
| First-to-Repeat | 34/72 | 3.18 | 2,393 | 2,939 | 0 |
| Bayesian stopping | 34/72 | 3.92 | 2,876 | 3,050 | 0 |
| ReASC | 35/72 | 3.58 | 2,710 | 3,064 | 2,708 |
| CISC-RP, up to five | 37/72 | 4.56 | 3,239 | 3,363 | 3,236 |
| Full vote | 34/72 | 5.35 | 3,551 | 3,551 | 0 |

The prefix counts each consulted candidate. Issued cost includes all slots in the last batch needed to obtain that prefix. Both charge the prompt for each draw. The common cap was 2,048 tokens for GSM8K and 4,096 for AMC, with physical batches of at most four. All policies charged invalid candidates. The scoring column counts a separate teacher-forced pass over prompts and visible responses for methods using confidence.

Two-first matched every full vote. On GSM8K, Bayesian stopping saved 294 consulted tokens per request versus two-first, but saved only 16 issued tokens. On AMC, First-to-Repeat preserved every two-first answer with 139 fewer consulted tokens and 40 fewer issued tokens. The three AMC CISC-RP gains came from ties. The [matched confidence experiment](../confidence/README.md) tests those choices against a uniform baseline.

## Implementations

- [First-to-Repeat](https://arxiv.org/abs/2612.08857) returns the first valid value to appear twice, using plurality at exhaustion.
- [Uncertain-prior Bayesian stopping](https://proceedings.mlr.press/v306/huang26ak.html) uses the L=3 approximation and a 0.95 posterior threshold. Each nonempty calibration stream supplies one empirical rank distribution.
- [CISC-RP](https://aclanthology.org/2025.findings-acl.1030/) weights answers using the geometric mean of conditional response-token probabilities. The calibration grid selected temperature 1.0 on both domains.
- [ReASC](https://aclanthology.org/2026.findings-acl.1085/) uses offline calibration and weighted accumulation. The AMC calibration data did not support its early first-answer gate.
- [ESC and Adaptive-Consistency](../sampling-comparison/README.md) use the same abstention, partial-window and budget rules as the earlier comparison.

Calibration used one stream per question on disjoint sets of 232 GSM8K and 24 AMC questions. The model rescored visible text before sampling transforms. The replay reads those archived scores and recomputes calibration, decisions, costs and intervals. No live timing comparison of these 15 methods was performed.

Run `python reproduce_results.py --study stopping`. [Figure](comparison.pdf) · [Table with paired intervals](table.pdf) · [Settings](settings.json) · [All methods](methods.csv) · [Paired contrasts](paired.csv) · [Opening strata](opening.csv)
