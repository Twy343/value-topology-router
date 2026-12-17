# Additional analyses for When Should a Math Solver Sample Again?

This directory extends the repository's CPU replay with strategy selection, calibration, held-out stopping decisions, timing and the bound on tie-breaking accuracy. The scripts use the same recorded measurements as the seven core studies.

## Setup

From the repository root, in a Python 3.12 environment, run

```sh
python -m pip install -r requirements.txt
python report_replay/recover.py
```

This checks the report inputs, runs the repository's tests and seven studies, then checks the additional estimates and five numerical table bodies. It rebuilds three vector figures and writes results to `rendered/report-replay/`. Repeated runs refresh this generated directory. No GPU, weights or network access are needed after installation. Run Python with assertions enabled. Use `--report-only` to skip the repository tests and seven core studies.

## Replay an individual example

```sh
python report_replay/recover.py --example 1183
python report_replay/recover.py --example 611
python report_replay/recover.py --example 689
```

The command applies the decision rules to recorded candidates and displays each consumed prefix, selected answer and charged token count before printing the key. It does not run live model inference. Only the 356 completed test IDs are available.

| GSM8K test ID | What to look for |
|---|---|
| 1183 | Fixed two returns 13. ESC-2 returns 11 after four draws and two-first returns 11 after six. |
| 611 | Both opening votes are 2,078,125. The reference is 1,450,000. |
| 689 | The first answer, 7, is correct. Continuing changes the winning vote to 12. |

## Evidence map

| Result | Inputs and calculation |
|---|---|
| Strategy stability and extraction costs | `analysis.topology`, the two CSVs in `results/additional/` for the pilot and repeat studies, and the pilot keys, settings and timing records under `evidence/` |
| Margin choice | `analysis.calibration` replays four-first on 800 archived streams, weighting the 232 questions equally |
| Held-out decisions | `analysis.held_out` reconstructs prefixes from `evidence/test_streams.json.gz`. The per-question records and paired estimates are in `results/held-out/` |
| Warm time | `analysis.live` splits 480 paired timings into 457 early returns and 23 continuations |
| Confidence | `analysis.tie_bound` checks the ten eligible ties and counts unpadded scoring positions |
| Exhibits | `exhibits.py` rebuilds three plots and five numerical tables. The panel inventory is typeset in the report source. |

The plots use the report's original observations. The confidence plot displays all interval endpoints, including −2.78 and +8.33 percentage points. Generated PDF metadata and font subsets can vary by installation. The checks compare numerical results and LaTeX table contents. The measurements do not support generating unobserved continuations or benchmarking new hardware.
