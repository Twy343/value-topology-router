# Strategy and sampling studies

The [proposal](../../docs/proposal.pdf) asked whether a prompt representation could predict which reasoning strategy would help. These supporting experiments explain the move toward stopping and answer selection. The tables and figures below are archived estimates and observations. Some panels recur across analyses.

## Topology selection

The pilot paired four strategies on 32 GSM8K development problems and two seeds. Single response was the reference. Each enhanced strategy could spend up to 4,096 input and output tokens, including repeated prompts, critiques and ratings.

| Strategy | Correct / 64 | Mean tokens | Mean warm seconds |
|---|---:|---:|---:|
| Single response | 60 | 252.6 | 3.32 |
| Refinement | 59 | 3,544.2 | 21.68 |
| Parallel sampling | 61 | 3,763.1 | 18.01 |
| Bounded tree search | 59 | 3,710.8 | 14.93 |

Refinement allowed eight critique and rewrite rounds. Tree search used depth two, branch width two and beam width two. The model scored partial paths on a 0–3 scale. A separate plurality over complete numeric answers selected each final response. Critique, scoring and batching varied by strategy.

The contextual feature was the decoder block 8 output at the last token of the solve prompt, including the assistant prefix. A separate forward pass used 112.91 input tokens and 33.14 ms on average. An untrained 3,584 → 64 → 3 CPU network plus argmax took 44.11 μs. This was a timing measurement. [Pilot data](pilot.csv) · [Figure](pilot.pdf) · [Strategies](../../reproduction/vtr/strategies.py)

On a four-seed repeat study, sampling answered 473/512 correctly versus 464/512 for single response. The paired gain was +1.76 percentage points [0.00, +3.91]. In a three-way comparison, none of 24 questions had the same unique winner in both seed halves. [Repeat data](repeats.csv) · [Figure](repeats.pdf)

On a separate 24-question AMC 12 panel, selecting a strategy using one half of the seeds and testing it on the other half gave 42.7% accuracy versus 43.8% for the fixed strategy. A random strategy scored 43.0% in expectation. These comparisons gave little evidence of repeatable per-question preference. [AMC outcomes](amc.csv) · [Estimates](amc-summary.json) · [Figure](amc.pdf)

## Stopping and cost

- A vote margin of two was selected on 232 calibration questions. On 300 other GSM8K questions it preserved all full-sampling answers, saving 41.4% of tokens against full sampling and 1.0% against unanimity. [Margin comparison](margin.pdf)
- On 24 AMC questions at two seeds, the same margin saved 6.29 warm seconds per request [2.69, 9.99] versus full sampling. Independent executions agreed on 43/48 answers. [Timing data](amc-timing.csv) · [Figure](amc-timing.pdf)
- In a separate 48-question AMC study, margin stopping was 8.45 seconds faster than ESC-2 on average despite using 402 more tokens. It scored 39/94 versus 42/94. All 96 pairs contributed to time and cost. The paired accuracy difference was −3.19 points [−7.78, +1.06]. [Three-policy comparison](native-stopping.csv) · [Figure](native-stopping.pdf)
- Averaging over candidate order in four earlier AMC panels, voting on all four answers improved on voting on the first two by 1.63–7.34 percentage points. Three intervals excluded zero. The [independent batch-size comparison](../amc-width/README.md) measured the effect of generating different batch sizes separately. [Order sensitivity](vote-width.json) · [Figure](vote-width.pdf)
- Increasing the AIME output cap from 768 to 1,536 tokens raised parseable responses from 10 to 18 out of 24. Correct answers increased from three to four. [Paired AIME outcomes](aime-cap.csv)
