# Stopping on the GSM8K test split

Two-first and ESC-2 answered **318 of 356** questions correctly. Their selected answers agreed on all 356 common streams. The two-sided exact 95% interval for disagreement was 0–1.03%, so the upper limit missed the prespecified requirement of less than 1%. Only 356 of 384 scheduled questions completed. All scores here use the completed panel.

| Policy | Correct | Mean tokens | Mean draws |
|---|---:|---:|---:|
| Single response | 310 | 261.8 | 1.000 |
| Fixed two | 312 | 521.8 | 2.000 |
| Continue only if both initial answers are missing | 314 | 532.0 | 2.022 |
| Two-first | 318 | 620.5 | 2.312 |
| ESC-2 | 318 | 618.6 | 2.306 |

On 30 openings with distinct valid answers, two-first gained six and lost two versus fixed two. It recovered two more correct answers among four openings with no valid number. Its cost difference versus ESC-2 was +1.90 tokens per request [−3.49, +8.36].

A separately timed subset of 59 prespecified questions used independent physical requests. The order-balanced time difference for two-first minus ESC-2 was +0.104 seconds [−0.121, +0.421]. The [480-pair live study](../live-timing/README.md) used a different comparator and development questions.

This folder provides the measurements and estimates from the completed test panel. [Comparison figure](comparison.pdf) · [Per-request data](cases.csv.gz) · [Policy estimates](policies.csv) · [Paired differences](paired.csv) · [Initial-pair strata](strata.csv)
