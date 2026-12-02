# First Codex session

Set up this repository on Insomnia and carry out the initial feasibility pilot. Follow `AGENTS.md` and the editable ceilings in `configs/project.json`. The default GPU ceiling is the suggested 2 GPU-hours, not permission for an open-ended campaign.

## Work sequence

1. Read the proposal, experiment plan, status, and configuration. Inspect applicable instructions and the checkout; preserve user changes.
2. Discover the environment and storage without launching large workloads. Fill in `docs/ENVIRONMENT.md`. Read the most relevant primary references needed to resolve implementation choices; keep this bounded and record unresolved novelty questions.
3. Create the isolated environment, record versions and installation commands, and implement the Slurm submission/resource ledger helper. Resolve the currently null cluster and path fields from observed facts.
4. Prepare a short GPU smoke through Slurm. Check loading, generation, parsing, memory, runtime, and representation extraction on a few development examples. Count this allocation against the ceiling.
5. Implement the baseline and three bounded strategies. Resolve selection/scoring and compute comparability in `docs/EXPERIMENT_PLAN.md`. Add only the tests needed to trust evaluation, accounting, and resumption.
6. Use measured throughput to choose an affordable pilot configuration. Target 32 problems with two seeds, adapting the sample size before freezing the run if needed. Keep final evaluation untouched. Save the frozen configuration and problem IDs before execution.
7. Run and analyze the pilot. If only a subset of strategies can be validated within budget, report it explicitly; do not silently rename a two-strategy comparison as the full proposed experiment.
8. If strategy differences and remaining resources justify a separate router experiment, define disjoint training/development data and compare against simple baselines. Otherwise preserve the pilot and give a concrete next experiment with a cost estimate.

Proceed through these steps without requesting approval for routine decisions already within scope. A smoke is a correctness check, not a positive-result gate. A pilot that shows no useful signal is still a valid outcome.

## Completion record

Update the README with commands that actually work. Write `reports/PILOT_RESULTS.md` with the dataset/splits, strategy definitions, accuracy/cost table, overhead measurements, repeated-run checks, limitations, and next step. If blocked before a pilot, record the observed blocker in `reports/STATUS.md` instead of fabricating a result report.

List pending/running job IDs and reconcile allocation usage. Leave a reproducible checkpoint of the work and local commits for review. No push or publication is part of this initial task.
