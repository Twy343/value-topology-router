# How many samples does a math answer need?

On 300 archived GSM8K development questions, starting Qwen2.5-7B-Instruct with two solutions and sampling further on disagreement returned the full sampler's answer on every question. Both scored 284/300. The adaptive rule used 566 mean tokens per question versus 1,744 for full sampling, a 67.5% saving on these recorded candidates. The first candidate alone scored 279/300 at 251 tokens. [Printable figure](reports/figures/poster-sampling-v1.pdf) · [Slide image](reports/figures/poster-sampling-v1.png) · [Seven-policy table](reports/poster-sampling-v1.csv)

The **[complete poster package](exports/poster-results-v1.zip)** contains the source, per-question outcomes, sampling protocols, figures and CPU replay. Open `START_HERE.md` after extraction. The archive is 82,291,523 bytes and is tracked by Git LFS. [Release checksum](exports/poster-results-v1.zip.sha256) · [Verification receipt](reports/poster-results-v1-release.json)

| Study | Result | Browse the evidence |
|---|---|---|
| Archived sampling on 300 questions | Of the 22 questions where the first pair did not agree, continuing fixed four errors and introduced one relative to always taking two. | [Per-question outcomes](reports/pair-start-replay-v1/transfer-questions.csv) · [Single-answer comparison and uncertainty](reports/poster-sampling-v1.json) |
| Independent live executions on 24 fresh questions | Starting with two used 48.4% fewer tokens than starting with four. Both scored 23/24. The mean warm time saving was 0.114 s with a paired 95% interval from −0.033 to +0.230 s. | [Timing figure](reports/figures/pair-start-live-v1.pdf) · [Paired measurements](reports/pair-start-live-v1/questions.csv) |
| Live timing on 22 extra-round questions and 22 matched controls | Starting with two saved 0.35 s on agreement controls and took 4.05 s longer on the extra-round group. The matched contrast was 4.40 s (95% interval 2.90 to 5.94). The two groups received equal weight by design. | [Matched timing figure](reports/figures/fallback-timing-v1.pdf) · [Per-match measurements](reports/fallback-timing-v1/matches.csv) |
| Refinement, sampling and tree search on 24 questions | Across four seeds, 0/24 questions had the same unique winning strategy in both seed halves. The original question of prompt-based topology selection remains open. | [Topology figure](reports/figures/repeat-v1.pdf) · [Study data](reports/repeat-v1-analysis.json) · [Original proposal](docs/proposal.pdf) |

## Retrieve and verify the ZIP

From a checkout of this branch with Git LFS installed, fetch the release object and check it against the published digest.

~~~bash
git lfs install --local
git lfs pull --include="exports/poster-results-v1.zip"
sha256sum -c exports/poster-results-v1.zip.sha256
~~~

## Replay the poster results

From the checkout root, extract the package into a new directory. With the study's pinned CPU Python environment active, the replay reconstructs the seven policy rows and paired scores from the archived generations. The environment used Python 3.12.16. [Dependency pins](requirements-data.lock)

~~~bash
unzip -q exports/poster-results-v1.zip -d poster-replay
cd poster-replay
sha256sum --quiet -c SHA256SUMS
PYTHONPATH=src:. MPLBACKEND=Agg python reproduce_poster.py
~~~
