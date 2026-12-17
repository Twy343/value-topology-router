# Supplementary observations

These files accompany the frozen tables and code in `../../`. Relative paths and hashes inside the study configurations describe the original experiments. The replay operates on the measurements delivered here. It does not follow historical paths to the original training environment.

- `pilot.json` and `repeat.json` give the first two strategy designs, including answer caps, thresholds and seeds. Machine-specific cache and output locations have been omitted. The solution, critique, rewrite, partial-step, rating and completion templates are in `../../reproduction/vtr/prompts.py`. The adjacent strategy and evaluation modules define admission and exact numerical parsing.
- `pilot_references.json` contains the canonical grading keys for the 32 pilot questions. The repeat table already contains its own keys. The replay checks every recorded correctness field before aggregating.
- `features.json` holds 32 extraction and CPU decision timing records. The measurement used a forward hook on the output of block eight at the last token of the templated solve prompt. The separate call had no cache reuse. On each vector the untrained CPU network and argmax were warmed up ten times and timed over 100 iterations. Feature filenames identify historical vectors. No result depends on reading their coordinates.
- `repeat_metrics.py` implements the prespecified four-seed bootstrap and transfer checks. The repeat subset belongs to the 128-question panel. There are 1,024 primary and 288 additional strategy records.
- `test_streams.json.gz` stores ordered candidate votes, token counts, seeds and historical policy returns for 356 completed questions. Shared streams stop when all five policies are resolved. These records recover the prefixes each policy consumed. They cannot evaluate a policy requiring later, unobserved draws. `heldout-stopping.json` gives the registered sampling plan and `completion.json` documents the budget stop.
- Eligibility and timing calculations are implemented in `../analysis.py`. The per-request confidence inputs, keys and fixed controls are with the portable release.

# Statistical details

The four-seed comparison resamples 128 question-level paired means with seed 271828. The first two and last two seeds form the transfer halves. The matched GSM8K policy comparison uses seed 6172911, the held-out bootstrap 6172913, the timing analysis 6172905 and the native AMC comparison 61213. The recent stopping and confidence comparisons use 661217. The scripts implement the full resampling order, including any study-specific substreams. Each comparison keeps repeated observations on one question together.

Latency is measured on the same warmed model instance for each pair. The difference in Figure 2 is two-first minus four-first. The group means by continuation use the observed stopping choice and are descriptive. The uniform baseline in Figure 3 is an analytic expectation over distinct tied leaders. Fractional correct counts therefore need no simulated tie-breaking seed. The tie bound uses the evaluation reference only after selection to classify which candidate sets admit improvement.
