# Early-stopping strategies on matched candidates

Two-first and ESC-2 returned the same answers on 300/300 GSM8K questions. Both scored 284/300 (94.7%, exact 95% interval 91.5–96.9%). Their mean costs were 566.4 and 567.3 tokens. The estimated saving for two-first was 0.87 tokens per question (paired 95% interval −5.01 to +6.34). ESC-5 and Beta Adaptive-Consistency also gave the same answers, at 1,264.4 and 1,047.4 mean tokens respectively. Missing-only fallback scored 283/300 at 514.1 mean tokens. [Vector figure](figure.pdf) · [Printable table](table.pdf) · [LaTeX table](table.tex) · [11 policies with intervals](policies.csv) · [All paired contrasts](paired.csv)

The stopping implementations were frozen before applying them to the evaluation streams. Calibration used 800 requests across 232 separate questions. Each evaluation policy consumed a prefix of the same ordered generations and paid for every input and output token. The independent Beta posterior check reproduced all calibration and evaluation decisions. Li et al.’s ESC rule uses disjoint voting windows. Here ESC-5 and ESC-2 use the common strict parser, 2,048-token admission budget and bounded width. The paper’s GSM8K implementation uses a 40-sample ceiling and a different extractor. [Li et al., ICLR 2024](https://proceedings.iclr.cc/paper_files/paper/2024/file/3fe2a777282299ecb4f9e7ebb531f0ab-Paper-Conference.pdf) · [Aggarwal et al., EMNLP 2023](https://aclanthology.org/2023.emnlp-main.761/) · [Registered protocol](registered-protocol.txt)

| Initial pair | Questions | Two-first gains / losses versus fixed two |
|---|---:|---:|
| Both valid and equal | 278 | 0 / 0 |
| Both valid and different | 13 | 2 / 1 |
| Exactly one valid | 5 | 0 / 0 |
| Neither valid | 4 | 2 / 0 |

Missing-only invoked the existing continuation on all four double-missing pairs and recovered two correct answers. Including the 27 incomplete ESC-5 tails recovered nine correct answers relative to discarding those votes. All four incomplete ESC-2 tails left the selected answer unchanged. The common parser rejected 36/2,224 candidates across 14 questions. [Strata and intervals](strata.csv) · [Audit](audit.json) · [Every reached window](windows.csv.gz) · [Invalid candidates](invalid-candidates.csv.gz)

Run `python reproduce_results.py --study sampling` from the checkout root. The replay checks the candidate identities, per-slot charges, calibration and evaluation locks, numerical tables and the historical Adaptive-Consistency scores. A reporting amendment recorded request and candidate seeds in separate columns after the predictions had been locked. The original report includes the Slurm collection history. [Calibration lock](calibration-lock.json) · [Evaluation lock](evaluation-lock.json) · [Verification](verification.json) · [Scoring amendment](scoring-amendment.txt) · [Original report](original-report.txt)
