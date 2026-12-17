# Value-Based Topology Router

When should a language model spend more computation on a math problem? This repository studies three decisions with Qwen2.5-7B-Instruct. We compare reasoning strategies, test when to stop drawing solutions, and ask how to select a final answer when votes tie.

**The strongest results concern stopping and answer selection.** In the initial topology experiments, the strategy that worked best for a question rarely won again on another seed. The evidence did not justify training a prompt-only selector. [Original proposal](docs/proposal.pdf) · [Strategy experiments](results/additional/README.md)

[Run the CPU demo](#demo) · [Reproduce the results](#reproduce-on-cpu) · [Troubleshooting](#troubleshooting)

## Results

| Study | Main finding | Evidence |
|---|---|---|
| Live GSM8K timing, 480 questions | Starting with two samples saved **46.8% of tokens** versus starting with four. Both scored 463/480. The mean warm latency difference was −0.071 s [−0.205, +0.067]. | [Study](results/live-timing/README.md) · [Figure](results/live-timing/live-timing.pdf) |
| Matched GSM8K streams, 300 questions | Two-first, ESC-2, ESC-5, Adaptive-Consistency and full voting returned the same 300 answers. Two-first and ESC-2 used almost identical prefix budgets. | [11 policies](results/sampling-comparison/README.md) · [Table](results/sampling-comparison/table.pdf) |
| Independent GSM8K validation, 300 questions | Two-first and four-first both scored 290/300. Two-first used 46.85% fewer tokens on the primary stream. | [Validation and controls](results/independent-validation/README.md) |
| GSM8K test split, 356 completed questions | Two-first and ESC-2 agreed on all 356 answers. The disagreement interval extended to 1.03%, missing the prespecified 1% limit. | [Held-out comparison](results/held-out/README.md) |
| Recent stopping methods, GSM8K and AMC 12 | Two-first matched every full vote. The ranking of methods by token use depended on whether we charged all candidates in issued batches. | [15 policies](results/stopping/README.md) · [Figure](results/stopping/comparison.pdf) |
| Independent AMC 12 sampling, 108 questions × two seeds | Four draws scored 96/216 versus 93/216 for two. Four took 0.96 s longer on average. The accuracy interval crossed zero. | [Batch size](results/amc-width/README.md) · [Four-sample controls](results/four-sample/README.md) |
| Confidence tie-breaking on the same 216 four-draw batches | Confidence scored **101/216** versus 97.50 expected under a uniform choice among tied leaders. The paired gain was **+1.62 percentage points** [+0.23, +3.24]. Ten ties across nine questions included the correct answer. | [Controls and replication](results/confidence/README.md) · [Figure](results/confidence/comparison.pdf) |

Brackets show 95% intervals. Replays reuse candidate streams across studies. The datasets and denominators should stay separate. Token savings do not guarantee shorter request times.

## Demo

Run the stopping rules on a GSM8K question from the paper. The program reads votes and token counts from archived Qwen2.5-7B-Instruct responses. It computes each policy's stopping point, answer and token cost, then prints the answer key. It does not generate new responses or measure model latency.

### Setup

From the repository root, use Python 3.12. These commands are for a Bash shell. After installation, the demo runs offline on a CPU without a model download, GPU or API key.

```bash
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
```

### Run the opening example

```bash
python report_replay/recover.py --example 1183
```

The first two answers disagree. Fixed two takes the first answer. ESC-2 stops when the second pair agrees. Two-first keeps sampling because the leading answer has only a one-vote lead after four draws.

| Policy | Votes used | Answer | Tokens |
|---|---|---:|---:|
| Fixed two | 13, 5 | 13 | 599 |
| Two-first | 13, 5, 11, 11, 7, 7 | 11 | 1,854 |
| ESC-2 | 13, 5, 11, 11 | 11 | 1,241 |

The reference answer is **11**. To see where more samples hurt, replace `1183` with `689`. For a case where two solutions agree on a wrong answer, try `611`.

### Troubleshooting

- **Unknown question ID.** The archive covers 356 completed test questions. Use `1183`, `689` or `611` to try a known example.
- **Missing Python package.** Activate the environment from the setup step and rerun `python -m pip install -r requirements.txt` with the same interpreter.
- **Missing file or checksum mismatch.** Run from the repository root with the full checkout. If a data file changed, use a clean copy of the same revision. Keep local edits separate.
- **Assertions disabled.** Omit `-O` and unset `PYTHONOPTIMIZE` so the replay can check its calculations.

## Reproduce on CPU

After setup, run the [full report replay](report_replay/README.md) to execute the tests, reproduce the seven studies, check the report estimates and numerical tables, and regenerate the three report figures in `rendered/report-replay/`.

```bash
python report_replay/recover.py
```

To run the tests or the seven core analyses separately, use

```bash
python -m unittest discover -s tests
python reproduce_results.py
```

To run one analysis, use `--study` with `sampling`, `validation`, `timing`, `stopping`, `width`, `four` or `confidence`. For example, `python reproduce_results.py --study confidence` checks the two tie-breaking experiments. Run `python reproduce_results.py --figures rendered/core` to regenerate ten figure and table files in a new directory. Graphics can differ across fonts and library builds.

The tests cover voting, abstentions, budget accounting and stopping rules. The full replay checks data hashes and recomputes the seven analyses from archived measurements. The held-out and additional strategy studies provide supporting measurements and figures. [Data sources and scope](results/DATA.md) · [Replay script](reproduce_results.py) · [Data checksums](RESEARCH-SHA256SUMS)
