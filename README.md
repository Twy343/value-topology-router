# Adaptive sampling for mathematical reasoning

How much does a second batch of solutions buy after the first two answers agree or disagree? These studies use Qwen2.5-7B-Instruct on GSM8K development questions with a common 2,048-token budget. **Two-first** returns an agreeing, parseable pair immediately. Otherwise it samples further and applies the frozen voting rule. **Four-first** starts with up to four solutions. Both rules charge repeated inputs and every generated output.

| Evidence | Main result | Report data |
|---|---|---|
| **480 fresh questions, live A6000 timing** | Two-first and four-first each scored **463/480**. Two-first used **46.8% fewer tokens**. Its mean warm latency difference was **−0.071 s** (95% interval **−0.205 to +0.067 s**). Both faster and slower average execution are compatible with this measurement. | [Live study](results/live-timing/README.md) · [Figure](results/live-timing/live-timing.pdf) · [480 paired measurements](results/live-timing/questions.csv) |
| **300 questions, prior-art comparison** | Two-first, ESC-2, ESC-5, Beta Adaptive-Consistency and full voting returned the same 300 answers and scored **284/300**. Two-first and ESC-2 averaged **566.4 and 567.3 tokens**. Two-first used **55.2% fewer tokens** than ESC-5 and **45.9% fewer** than Adaptive-Consistency. | [Study and mechanism audit](results/sampling-comparison/README.md) · [Figure](results/sampling-comparison/figure.pdf) · [Table](results/sampling-comparison/table.pdf) |
| **Separate 300 questions, independent archive validation** | Two-first and four-first scored **290/300** and agreed on every answer within the primary stream. Two-first used **46.85% fewer tokens** (95% interval **44.99–48.49%**). It corrected three errors relative to fixed two. | [Validation study](results/independent-validation/README.md) · [Question-level replay](results/independent-validation/replay.csv) · [Allocation controls](results/independent-validation/controls.csv) |

The live experiment timed two independently executed policies on each question. The archive comparisons replay policies on matched candidates to isolate the stopping decision. The 480 live pairs measure two-first versus four-first. ESC and Adaptive-Consistency have token-cost estimates from the separate replay. All three panels contain distinct development questions.

## Reproduce from a checkout

The numerical replay runs offline on CPU using the candidate texts, references, timings and locks in ordinary Git files. Python 3.12.16 and NumPy 2.2.6 reproduce the numerical tables. The environment lock also includes the plotting stack. [Dependency pins](requirements-data.lock) · [Source provenance](reproduction/source-map.json) · [Data and revisions](results/DATA.md)

```bash
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-data.lock
python reproduce_results.py
```

Use `python reproduce_results.py --study timing` for the 480 physical pairs, `--study sampling` for the prior-art comparison or `--study validation` for the independent archive. Add `--figures rendered` to regenerate the two study figures and sampling table in a new directory. The full replay verifies the release checksums, replays the actual stopping decisions, and recomputes registered scores, costs and uncertainty intervals. It reads the recorded nanosecond timings to reproduce the latency analysis.

The original project asked whether prompt representations could select among refinement, sampling and tree search. The evidence here addresses stopping within sampling. The earlier feasibility studies, figures and historical Git LFS archive remain indexed in the [earlier results](EARLIER_RESULTS.md). [Original proposal](docs/proposal.pdf)
