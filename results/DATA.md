# Data and measurement

All studies used [Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct/tree/a09a35458c702b33eeacc393d103063234e8bc28) in BF16. The original runs used eager execution and disabled prefix caching. Study settings record model revision, budgets, seeds and sampling conditions. The release distributes the observations needed for analysis and excludes model weights.

## Panels

| Source | Content and use |
|---|---|
| [GSM8K](https://huggingface.co/datasets/openai/gsm8k/tree/740312add88f781978c0658806c59bc2815b9866) | English main subset. Development studies use the training split. The 356 completed questions in the held-out study use the test split. Question text and numerical references are covered by the [GSM8K license](GSM8K-LICENSE.txt). |
| [Numina AMC](https://huggingface.co/datasets/project-numina/aimo-validation-amc/tree/69d78a4a2c840e82d69af6bc742bda09005f6316) | Earlier 24-question calibration panel and 36-question comparison. |
| [AMC 12](https://huggingface.co/datasets/edev2000/amc12-full) | Larger independent batch-size panel and additional timing experiments. The [settings](amc-width/settings.json) identify the exact Parquet revision and digest. |
| [Numina AIME](https://huggingface.co/datasets/project-numina/aimo-validation-aime/tree/13f9e12f613e720c2a2b2f345dd04b998a29494d) | Supplementary paired output-cap study. |

The GSM8K evaluation groups of 300, 300 and 480 questions are disjoint. The 15-policy and confidence studies reuse the first 300. The 108-question AMC 12 panel is disjoint from the earlier Numina questions by ID, normalized text hash and source URL. Its four-sample batches support several replays. Shared questions and order permutations are dependent observations.

## Evidence and reproduction

The GSM8K replay uses recorded candidate text, question IDs, seeds, reference values and physical timing records. The later comparisons use parsed candidate streams, original token lengths and recorded confidence scores. In compressed JSON, each stopping slot gives the parsed value, finish reason, charged output length and visible token length. Offsets associate the slots with the corresponding scores. A null vote abstains and still costs tokens. Reference keys are separate from decision inputs.

The primary cost is repeated input plus generated output tokens. A batch may issue more candidates than a rule consults. Scoring the visible text with the model adds another forward pass. The published scripts recompute the decisions and estimates from these measurements. They do not regenerate the text, measure new latency or repeat the model forward passes.

The [checksum manifest](../RESEARCH-SHA256SUMS) covers the distributed data, settings and exhibits. Original prediction locks preserve the historical digests of the inputs used during collection. The [portable timing settings](live-timing/engine-settings.json) omit local paths and collection metadata and have a separate digest. The [analysis entry point](../reproduce_results.py) validates that file and the original timing prediction and measurement records.

The [strategy implementation](../reproduction/vtr/strategies.py), [vote and answer parser](../reproduction/vtr/evaluation.py), [stopping rules](../reproduction/stopping_policy.py) and [confidence policies](../reproduction/confidence_policy.py) define the decisions. Each study page distinguishes observations from estimates and identifies its replay command where available.
