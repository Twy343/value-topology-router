# Value-Based Topology Router

Research starter for **Adaptive Test-Time Compute Orchestration**: test whether prompt representations predict which bounded reasoning strategy offers the most useful accuracy gain for its compute cost.

**Status:** repository scaffold only. No dependencies have been installed on Insomnia, no experiment runner is implemented, and no GPU jobs or research results are included.

The original [proposal](docs/proposal.pdf) is included unchanged. Implementation decisions and corrections belong in the [experiment plan](docs/EXPERIMENT_PLAN.md), not in the PDF.

## Put this starter on GitHub

1. Extract `value-topology-router-starter.zip` on your computer.
2. Create a private GitHub repository named `value-topology-router`.
3. Upload the **contents** of the extracted `value-topology-router` folder into the repository root. Do not upload just the ZIP or nest the entire folder beneath another repository directory. Include `.gitignore` and `.gitattributes`.
4. Check that `AGENTS.md`, `README.md`, and `CODEX_START.md` appear at the repository root.

There is no license selection in this starter. Choose a license before a public release.

## Start on Insomnia

Replace `YOUR_USERNAME` with your GitHub account:

```bash
mkdir -p ~/projects
cd ~/projects
git clone https://github.com/YOUR_USERNAME/value-topology-router.git
cd value-topology-router
tmux new -s topology-router
```

For a private repository, use your existing GitHub authentication or the SSH clone URL configured for your account. Never put access tokens in repository files or command examples.

Inside the tmux session, start a fresh Codex session:

```bash
codex --search
```

Paste this instruction:

```text
Read AGENTS.md and CODEX_START.md, then carry out the initial setup and
feasibility pilot. Use the limits in configs/project.json. Proceed through
routine setup, implementation, and Slurm execution without asking me to
approve each step. Keep reports/STATUS.md and the resource ledger current.
```

The starter uses the previously suggested **2 allocated GPU-hours** as its editable initial ceiling, with one GPU job at a time. Review `configs/project.json` before starting if you want a different budget. This is a ceiling, not a target to spend. Starting the task above authorizes work within that scope; merely cloning the repository does not launch anything.

Detach with **Ctrl+B**, then **D**. Reattach with:

```bash
tmux attach -t topology-router
```

Run the controller on a host permitted by cluster policy. Submit GPU and substantial CPU work through Slurm. tmux preserves the terminal across SSH disconnects; it does not restart a crashed agent or prevent a compute job from being preempted. These instructions do not override Codex's own runtime permissions.

## What Codex should do

1. Inspect available cluster resources, storage, caches, and applicable instructions.
2. Create an isolated Python environment with a compatible, pinned PyTorch/vLLM stack.
3. Implement and verify generation, answer evaluation, cost accounting, and resumable outputs.
4. Compare a single-response baseline with bounded refinement, parallel sampling, and tree search on a small development panel.
5. Measure representation extraction overhead and whether strategy outcomes differ enough to support a routing experiment.
6. Produce a result report and the next justified experiment. Train a router only if enough separate training and validation data fit within the budget.

The initial panel is an exploratory screen. It cannot establish publishable routing gains or statistical equivalence between strategies.

## Files

| File | Purpose |
| --- | --- |
| [AGENTS.md](AGENTS.md) | Persistent scope, execution, and research instructions |
| [CODEX_START.md](CODEX_START.md) | First-session task and completion criteria |
| [configs/project.json](configs/project.json) | Editable limits and initial experiment choices |
| [docs/proposal.pdf](docs/proposal.pdf) | Original proposal |
| [docs/EXPERIMENT_PLAN.md](docs/EXPERIMENT_PLAN.md) | Scientific definitions and pilot sequence |
| [docs/ENVIRONMENT.md](docs/ENVIRONMENT.md) | Environment discovery and reproducibility record |
| [reports/STATUS.md](reports/STATUS.md) | Current progress and next action |
| [reports/EXPERIMENT_LOG.md](reports/EXPERIMENT_LOG.md) | Decisions and run summaries |
| [reports/resource_ledger.json](reports/resource_ledger.json) | Initial allocation accounting record |

Codex should create `src/`, `scripts/`, and focused tests as it implements the actual pipeline. Dependency pins and Slurm launch scripts are intentionally deferred until the cluster has been inspected; no placeholder script pretends to be a runnable experiment.

## Storage and reproducibility

Commit source, configurations, dependency locks, small manifests, and summaries. Keep model weights, environments, caches, raw rollouts, and large features out of Git. Use one checkpoint cache where feasible and compressed run records with deterministic case IDs.

The proposal's 50 GB / 150,000 inode ceilings are upper limits, not guaranteed free space. Check actual quota usage before downloading anything. Preserve enough headroom for installation, compilation caches, and outputs. Record authoritative results on persistent cluster storage before releasing a node-local workspace.

Record the model and dataset revisions, prompt templates, seeds, precision, library versions, GPU type, source commit, and complete configuration for every run. Report wall-clock latency separately from token counts and record prefix-cache conditions.

## Reference documentation

- [vLLM installation](https://docs.vllm.ai/en/stable/getting_started/installation/gpu/)
- [vLLM prefix caching](https://docs.vllm.ai/en/stable/features/automatic_prefix_caching/)

Consult documentation matching the installed version. Prefix caching reuses shared-prefix prefill computation; it does not make representation extraction or output generation free.
