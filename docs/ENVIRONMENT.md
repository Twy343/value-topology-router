# Study environment

The physical sampling runs used Qwen2.5-7B-Instruct in BF16 on an NVIDIA RTX A6000 on Insomnia. The two-sample timing comparison used PyTorch 2.8.0+cu128, driver 575.57.08, disabled prefix caching, and independent executions of the two policies. Each request had a 2,048-token input-plus-output cap. The matched timing group means cover warmed requests. [Live pilot measurements](../reports/pair-start-live-v1/summary.json) · [Matched measurements](../reports/fallback-timing-v1/summary.json)

The poster-table replay used Python 3.12.16, NumPy 2.2.6 and Matplotlib 3.11.2 on CPU. The [dependency lock](../requirements-data.lock) records the pins. The [poster ZIP](../exports/poster-results-v1.zip) includes the full environment record, Slurm scripts and original study protocols.
