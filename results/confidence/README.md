# Does confidence improve tied votes?

On the larger AMC archive, confidence selected **101 correct answers out of 216** (46.76%). Uniform choice among tied leaders would yield **97.50** correct in expectation (45.14%). The paired gain was +1.62 percentage points [95% interval +0.23, +3.24]. The advantage over the shortest response remains uncertain.

[Comparison figure](comparison.pdf) · [Settings](settings.json) · [Implementation](../../reproduction/confidence_policy.py)

## Matched controls

All controls see the same candidates in the same order. Entries are counts of correct requests. Fractional counts are exact expectations.

| Panel | Ties | Confidence | Earliest | Shortest | Uniform or shuffled | Difference vs uniform in percentage points [95% interval] |
|---|---:|---:|---:|---:|---:|---:|
| AMC 12, 36 questions × two seeds, up to five draws | 12/72 | 37 | 34 | 35 | 35.70 | +1.81 [−0.69, +4.93] |
| GSM8K, up to five draws | 5/300 | 282 | 282 | 281 | 281.75 | +0.08 [−0.50, +0.67] |
| AMC 12, 108 other questions × two seeds, four draws | 40/216 | 101 | 96 | 97 | 97.50 | +1.62 [+0.23, +3.24] |

A unique plurality wins. If votes tie, sum `exp(p / T)` across the responses supporting each tied leader. Here `p` is the geometric mean of visible token probabilities, and the prior calibration fixed `T = 1`. Exact remaining ties go to the earliest leader. Shortest uses minimum output length per leader. A second length control uses the median. Invalid responses abstain and consume their slot. All-invalid requests count as errors.

Uniform selection gives equal probability to each distinct tied leader. The shuffled control permutes scores across all valid slots. On these requests both controls gave identical distributions, as did averaging the earliest rule over every candidate ordering. Confidence stayed invariant to order and matched full CISC-RP on all 588 requests.

## Interpretation

The original 36-question panel motivated the study. Its three gains over earliest shrank to 1.30 expected additional correct answers against uniform choice. The independent four-draw archive had 40 tied requests across 30 questions. Ten ties across nine questions contained a correct leader. Confidence selected eight of those ten, compared with 4.50 expected under uniform choice.

Against earliest, confidence gained five and lost zero on the larger panel. Four gains occurred on seed 1729 and one on seed 2718. No question gained on both seeds. Against shortest, it gained six and lost two, a difference of +1.85 points [−0.93, +4.63]. All gains resolved disagreements between valid numbers. The 29 requests with no parseable answer remained incorrect.

The paired percentile intervals use 10,000 question resamples within exam bands, retaining both seeds. Reordering candidates creates no additional questions. The chance of matching or exceeding the confidence score with independent uniform choices on these fixed ties was 2.44% on the larger AMC archive. This diagnostic concerns the observed candidate sets. Both archives had previously been studied, so the transfer result is retrospective.

## Work and sensitivity

Scoring only tied requests would process 107,637 of the 560,237 unpadded positions on the four-draw panel, a projected 80.8% reduction in rescoring work. The full pass processed 4,118 padding positions in addition to the unpadded positions. Generation costs were identical across selectors. Live tie-only latency remains unmeasured.

Perturbing the winner and its rivals in opposite directions by the maximum discrepancy in a three-response batch check changed one wrong answer into another. Accuracy stayed unchanged. [Numerical audit](sensitivity.json)

Run `python reproduce_results.py --study confidence` from the repository root.

| Experiment | Paired estimates | Seed breakdown | Coverage and costs |
|---|---|---|---|
| Matched controls | [CSV](controls-comparisons.csv) | [CSV](controls-seeds.csv) | [JSON](controls-diagnostics.json) |
| Four-sample transfer | [CSV](replication-comparisons.csv) | [CSV](replication-seeds.csv) | [JSON](replication-diagnostics.json) |
