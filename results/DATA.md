# Data and provenance

All three studies use the English `main` subset of the GSM8K **training split** at revision `740312add88f781978c0658806c59bc2815b9866`. The included question text and numerical references come from GSM8K. OpenAI distributes the dataset under the MIT license. [Dataset](https://huggingface.co/datasets/openai/gsm8k/tree/740312add88f781978c0658806c59bc2815b9866) · [Upstream repository](https://github.com/openai/grade-school-math) · [Dataset license](GSM8K-LICENSE.txt)

The recorded solutions are outputs of Qwen/Qwen2.5-7B-Instruct at revision `a09a35458c702b33eeacc393d103063234e8bc28`. Each study’s settings and locks record the model and dataset revisions, cap, panel IDs and seeds. Model weights are unnecessary for CPU replay. [Model](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct/tree/a09a35458c702b33eeacc393d103063234e8bc28)

The original scientific checkout was `2feba35b7466153c5d854f57e19be9be33bc442b`. The portable replay reads distributed files in place of Insomnia paths. Its module tree contains complete original files and named definitions copied with their function bodies intact. The source map identifies every scientific module and result by original path and digest. Historical protocols and reports retain the original study identifiers. [Source map](../reproduction/source-map.json) · [Release checksums](../RESEARCH-SHA256SUMS)
