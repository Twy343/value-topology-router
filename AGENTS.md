# Project instructions

## Objective and scope

Build and test the Value-Based Topology Router described in `docs/proposal.pdf`. The first task is environment setup and a bounded feasibility pilot, not a full benchmark campaign. Investigate whether contextual prompt representations predict the relative usefulness of refinement, parallel sampling, and tree search at comparable compute cost.

Read `CODEX_START.md`, `configs/project.json`, `docs/EXPERIMENT_PLAN.md`, and `reports/STATUS.md` before work. Preserve the proposal PDF. Record refinements to the experimental design in the plan and log.

This is a new project. Do not import prior P1/P2 or DiffusionGemma budgets, stop rules, results, or environment assumptions. Respect applicable parent/global instructions; identify material conflicts instead of silently changing them.

## Autonomy

Once the user starts the task in `CODEX_START.md`, proceed with routine implementation choices and work within the configured limits. You may inspect cluster metadata, read papers and official documentation, install dependencies in an isolated environment, edit this repository, make local commits, and submit/monitor this project's Slurm jobs. Do not stop after presenting a plan when the next authorized step can be completed.

Choose and document reasonable defaults for implementation details. Ask only when missing access, an unresolved policy conflict, a larger resource allowance, or a material change in research scope prevents progress. Diagnose a failed approach and try a justified alternative within budget; do not loop through speculative proposals or manufacture a positive result.

Do not modify unrelated research environments, delete unrelated caches, cancel unrelated jobs, publish the repository, or push changes unless the user separately authorizes it. Local commits are permitted. Do not commit secrets, credentials, weights, or large raw outputs.

## Resources

`configs/project.json` is the source of truth for resource ceilings. Its initial default is 7,200 allocated GPU-seconds (2 GPU-hours), one GPU per job, and one pending/running GPU job at a time. The user may change it before starting. Do not raise ceilings yourself. Setup, model loading, warmup, failed runs, and retries inside GPU allocations all count.

Before each submission, reconcile `reports/resource_ledger.json` with Slurm. Reserve GPU count multiplied by the requested walltime for every pending/running job. Submit only if completed allocation charges plus outstanding full reservations plus the new reservation fit the ceiling. For an active job, its elapsed time is already covered by its full reservation; do not double count it. Replace the reservation with its actual allocation charge when the job terminates. Requeues and restarted allocations also count; disable automatic requeue unless the ledger tracks every attempt. If accounting is uncertain, keep the reservation until reconciled.

Implement a submission/accounting helper before the first GPU job, including the environment smoke. Use Slurm walltime limits to bound allocations. This starter contains instructions and an empty ledger; it does not yet enforce the budget in software. Do not use `--exclusive` or another allocation mode that silently reserves more GPUs than accounted for. Cancel only this project's outstanding jobs if needed to honor the ceiling.

Check actual block and inode quota, all relevant storage locations, and available space. Respect both the proposal's 50 GB / 150,000 inode ceilings and any tighter real limits. Leave headroom and estimate installation plus model plus output footprint before downloads. Do not alter global cache settings or delete existing user files to make room.

## Environment and execution

- Inspect Slurm account, partition, GPU types, driver, CPU/RAM limits, and available Python modules; do not assume a previous project's configuration still applies.
- Use a fresh project environment. Resolve compatible package versions using installed-version documentation, then save exact pins and installation commands.
- Prefer the configured Qwen checkpoint in BF16 if it fits with a conservative context and batch size. Try smaller batches/context before quantization. Log precision changes as separate conditions.
- Run GPU and substantial CPU work through Slurm, never directly on a login node. Use the controller only where cluster policy permits it.
- Measure import, load, and warmup time. Diagnose slow shared-filesystem startup rather than repeatedly spending GPU allocations. Two attempts with the same unexplained failure are enough to stop that route and report the blocker.
- Keep weights in one compatible cache where possible. Node-local staging is optional after checking space and transfer cost; durable outputs must survive job termination.
- Verify CUDA availability, short generation, answer parsing, and costs before a larger run. Record measured peak memory; do not claim fit from checkpoint size alone.

## Scientific requirements

- Freeze the pilot's dataset IDs, split, prompts, seeds, strategy settings, scoring, budget caps, and analysis before collecting its main outcomes. If the design changes after inspecting outcomes, create a new run/version and preserve the original result.
- Keep training, development, and final evaluation problems disjoint. Check normalized text and provenance for overlap, particularly when drawing from a parent dataset that contains benchmark cases. MATH-500 is reserved for later evaluation unless a different documented split is fixed first.
- Use ground truth only for offline evaluation and training labels. Search, refinement, voting, and routing must not receive reference answers or correctness feedback derived from them at inference time.
- Define a single-response reference baseline before using the word "marginal." Keep observed outcomes and costs separate; one binary outcome/cost ratio is not an exact expected marginal-value target.
- Distinguish token embeddings from contextual hidden states. Specify layer, token position/pooling, prompt template, and extraction backend. A second forward pass must be charged, even if the MLP is tiny.
- Define intermediate search scoring and final answer selection separately. Majority voting on complete answers is not an intermediate step verifier. Use a common final selection rule where feasible and account for differences in scoring access; do not claim topology alone explains an uncontrolled comparison.
- Count generation, critique, scoring, repeated prompts, representation extraction, and routing. Report input/output tokens and measured latency separately; tokens are a compute proxy, not exact FLOPs. Fix and record cache/batching conditions for latency comparisons.
- Repeat enough pilot cases to assess stochastic instability within budget. An oracle selection score is an optimistic diagnostic on observed samples, not a realizable routing result.
- Compare a learned router with fixed-strategy, random, and simple-feature baselines on held-out problems under the same budget rule. Avoid training a router on a tiny panel merely to produce a result.

## Implementation and records

Prefer small modules, explicit configuration, and resumable run IDs. Implement focused tests for answer checking, budget accounting, split isolation, and resumption where relevant. Avoid infrastructure that is not needed for the current stage.

Before every run, record source revision, any uncommitted patch, resolved config, model/dataset revisions, seed, and environment. Save per-problem outputs incrementally. A resumed run must skip completed records without silently mixing configurations.

Use compressed JSONL/Parquet shards and compact feature arrays; do not serialize every tree state or every layer/token activation by default. Preserve enough evidence to audit decisions and reported costs. Label smoke data, exploratory data, and final evaluation separately.

Keep `reports/STATUS.md`, `reports/EXPERIMENT_LOG.md`, and the resource ledger current at stage boundaries and before ending a session. Summaries must distinguish observed results, failed/incomplete runs, estimates, and untested ideas. For a fixed problem panel, uncertainty across problems is not independent replication of model training or experiment design.

## Completion or blockers

Finish the authorized stage if feasible. At the budget ceiling, release GPU resources and finish useful CPU analysis. If blocked by scheduling, authentication, environment, or storage, preserve the exact failure and continue independent work that remains useful.

The handoff must state what ran, which controls passed, what was learned, actual costs and outstanding jobs, reproducible commands, and one justified next step. Do not claim that a file was validated on Insomnia when it was only checked elsewhere.
