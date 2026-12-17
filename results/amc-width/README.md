# How much do two extra samples buy?

Two-sample and four-sample batches ran independently on 108 AMC 12 questions, twice per question, with a 4,096-token limit. The primary comparison uses both original executions. A separate analysis examines the first two members of the four-sample batch.

| Samples | Correct | Missing | Mean tokens | Mean warm time |
|---|---:|---:|---:|---:|
| Two | 93/216 | 42 | 1,306.12 | 13.89 s |
| Four | 96/216 | 29 | 2,596.61 | 14.85 s |

Four gained 11 correct answers and lost eight. Accuracy changed by **+1.39 percentage points** [−2.78, +5.56]. Four used 1,290.49 more tokens and took **0.96 s longer** [+0.71, +1.22] on average. The paired intervals resample whole questions within exam-position bands.

Changing batch size also changed the candidates. At least one of the first two texts changed on 89.8% of visits despite matched slot seeds. Their vote changed on 31.9%. Replaying prefixes of a single batch answers a different question from comparing independently executed policies.

Run `python reproduce_results.py --study width` to reconstruct votes, costs, timings, paired estimates and order sensitivity from the [recorded streams](streams.json.gz).

[Figure](native-pair.pdf) · [Settings](settings.json) · [Requests](cases.csv) · [Paired observations](visits.csv) · [Summary](summary.json) · [Four-sample controls](../four-sample/README.md) · [Confidence selection](../confidence/README.md)
