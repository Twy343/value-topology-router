# Warm request latency on 480 fresh GSM8K questions

Both policies scored **463/480** on 480 independently executed pairs. Two-first used **46.8% fewer tokens**. The mean warm time difference, two-first minus four-first, was **−0.071 seconds**, with a 95% order-stratified interval of **−0.205 to +0.067 seconds**. The experiment reached its ±0.200-second precision target. The interval includes both faster and slower average latency. [All 480 measured pairs](questions.csv) · [Accuracy and cost](summary.json) · [Latency estimates](timing.json)

![Mean token costs for both policies and two intervals for the paired warm time difference](live-timing.png)

The left panel breaks out repeated input and output tokens. The right panel shows the primary and adjacent-block estimates in seconds. [Vector figure](live-timing.pdf)

| Measured outcome | Two-first | Four-first |
|---|---:|---:|
| Correct | 463/480 | 463/480 |
| Mean input + output tokens | 522.1 | 981.6 |
| Mean warm time (s) | 3.852 | 3.922 |
| Median warm time (s) | 3.390 | 3.662 |
| 95th percentile time (s) | 7.256 | 7.466 |

The 480 questions were sampled uniformly from a reserved pool. Both arms used the same prompt, candidate seed schedule and budget, with independently executed generations in the same RTX A6000 allocation. Exactly 240 questions ran two-first first. The other 240 ran four-first first. The primary bootstrap resampled complete question pairs within order. A second bootstrap used the 240 adjacent blocks and gave an interval of −0.211 to +0.081 seconds. [Randomized schedule](manifest.json) · [Registered design](registered-protocol.txt) · [Physical predictions](predictions.json.gz)

Final answers agreed on 476/480 questions. Each policy was uniquely correct on two. The shared candidate prefixes were byte-identical on 266 pairs and their parsed votes matched on 464. Two-first continued beyond the initial batch on 23 questions and took longer than four-first on 10.4% of visits. This is a warm, sequential single-GPU measurement on one model and development distribution. [Shared-prefix comparisons](common.json.gz) · [Original report](original-report.txt)

Run `python reproduce_results.py --study timing` from the checkout root. It reconstructs the randomized panel, replays the policies against the physical batch records, reproduces the paired timing intervals from the recorded clocks and scores all 960 arms. The original three GPU jobs `14279098`, `14279712` and `14279777` charged 3,918 A6000-seconds including startup and warmup. All 960 starts had a paired return. [Recorded generations and clocks](raw.json.gz) · [Hardware and warmups](hardware.json) · [Prediction lock](prediction-lock.json) · [Verification](verification.json)
