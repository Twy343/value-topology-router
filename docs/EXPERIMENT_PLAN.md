# Initial experiment plan

Status: design scaffold; no scientific claims have been validated. The original proposal is preserved as `proposal.pdf`. This document resolves its operational ambiguities as implementation proceeds.

## Primary question

Can a low-cost representation of an input predict which bounded inference strategy will perform best under a specified compute budget, and improve held-out accuracy over a fixed-strategy allocation after routing costs are included?

The initial pilot asks the narrower prerequisite question: do the strategies exhibit reproducible, problem-dependent differences large enough to justify collecting router-training data?

## Decisions to freeze before the pilot

| Decision | Initial direction | Must be resolved |
| --- | --- | --- |
| Base model | Qwen2.5-7B-Instruct | Exact revision, precision, context, template |
| Problems | Math development subset | Dataset/revision, IDs, overlap exclusion |
| Repeats | Two seeds on 32 target problems | Affordable sample size after throughput smoke |
| Reference | One standard response | Prompt, sampling, token cap |
| Compute | Comparable total strategy budgets | Hard caps, cost unit, all scoring overhead |
| Final selection | Common rule where feasible | Parsing, ties, abstentions, candidate counts |
| Tree scoring | Inference-time evidence only | Scorer, branch/prune rules, cost accounting |
| Features | Contextual prompt hidden states | Layer, pooling, backend, reuse/extraction cost |

Null configuration values mean undiscovered or unspecified; they are not defaults that a runner may silently accept. Create a validated resolved run configuration before submission. Model loading smoke may precede the complete strategy design but still requires a resolved model/cluster configuration and a resource reservation.

## Strategies

- **Single response:** a reference generation used to define additional accuracy and compute.
- **Depth:** bounded answer, critique, and rewrite rounds. Include critique and repeated prompt costs; record whether earlier candidates remain eligible for selection.
- **Width:** independent sampled solutions, normalized final-answer aggregation, and a fixed tie rule. Call this majority/self-consistency selection if it uses votes; do not call it best-of-N unless an actual scorer ranks candidates.
- **Tree:** bounded step extensions, branch width/depth, pruning, and terminal completion. Define how intermediate scores are obtained without reference answers. Score computation and completing partial paths consume the same strategy budget.

Fix final selection rules and document any differences in access to intermediate scores. Shared final voting does not by itself control differences in verifier information. Either control those differences with an ablation or limit the interpretation to the implemented strategy packages.

## Outcomes and costs

For each problem, strategy, and seed, retain the final answer, correctness, failure reason, input/output token counts, scorer/critique token counts, latency, and allocation metadata. Evaluate answer normalization and mathematical equivalence on representative cases; never use the evaluator to guide inference.

Let the single-response baseline define reference expected accuracy and cost. Marginal accuracy and compute are differences relative to that reference. Keep raw records and fit success probability and cost separately if useful. A single binary correctness label divided by token cost is not ground truth for an expected marginal-value ratio. Do not divide by zero or negative incremental cost; define how such cases are treated before fitting a value rule.

Choose and document either per-problem or average-budget allocation. Start with explicit per-problem caps for the pilot. For an eventual average-budget policy, tune its tradeoff on development data and evaluate realized accuracy and average cost on held-out data. Highest gain/cost ratio alone is not guaranteed to solve the constrained allocation problem.

Report token costs and wall-clock latency separately. Repeated prompts, KV-cache reuse, branching, and batching can change latency without changing output-token count. Fix cache conditions and measurement boundaries. Account for feature extraction and the router itself; report resident-model latency separately from model startup and total allocation cost.

## Representation feasibility

Select a contextual hidden state at a documented layer and token position/pooling rule. Static token embeddings are a different feature baseline. Record the exact prompt and model/backend used to extract features.

First establish whether the features carry useful predictive information. A separate Transformers extraction pass is acceptable for this diagnostic if needed; count its cost and label it as such. It does not establish zero-overhead production routing. Later integration must measure the actual incremental extraction, transfer, MLP, and any prefill-reuse cost.

Use a small set of prespecified feature choices. If smoke outcomes motivate changes, use fresh development cases for evaluation and record the selection history.

## Stages and decisions

1. **Environment smoke:** loading, generation, memory, costs, evaluator, and one feature extraction. Resolve infrastructure issues before bulk collection.
2. **Strategy pilot:** freeze a small development panel and bounded settings. Run the baseline and three validated strategies with repeated seeds if budget permits.
3. **Headroom analysis:** compare accuracy/cost, per-problem disagreement, failure patterns, and variability across seeds. Compare an observed oracle choice with the best fixed strategy only as an optimistic diagnostic; selection on noisy outcomes overstates attainable gains.
4. **Routing pilot, conditional:** collect enough separate training and development problems to compare a simple-feature classifier/regressor with the representation MLP. Fit on training problems and choose settings on development problems. A 32-problem screen alone does not justify an MLP claim.
5. **Later evaluation:** compare against fixed strategies, random routing, and simple features such as prompt length on untouched problems under the same budget convention. Reserve MATH-500 for this stage. AIME and HumanEval are later extensions, not initial deliverables.

A uniformly strong fixed strategy or unstable differences can be a useful negative result. Do not invent a universal accuracy threshold after viewing results. Choose any formal continuation criterion before the relevant run and state the uncertainty and budget tradeoff.

## Reproducibility and reporting

Use identical problem IDs across compared strategies. Keep stochastic seeds explicit. Repeat selected cases across fresh processes to characterize instability when affordable; exact text equality is not assumed across devices or batching changes.

Report paired comparisons and uncertainty across problems where appropriate, with problems as the sampling unit. Two seeds are not two independent research replications. Log all failed/incomplete runs and distinguish implementation failure from scientific evidence against the hypothesis.

Each stage should finish with a small table of measured outcomes, costs, unresolved limitations, and one justified next experiment. Preserve frozen manifests and source versions. Do not reuse final evaluation outcomes to choose prompts, thresholds, features, or strategy parameters.

## Relation to the proposal

The proposal's low-overhead routing claim is a hypothesis. The common verification claim requires explicit scoring/selection rules. Its marginal-value expression needs a reference action and estimated expected outcomes. These clarifications preserve the research direction while making the pilot interpretable.

Verify the proposal's cited papers from primary sources before asserting novelty. Keep a bounded related-work note as needed; novelty review should inform the experiment rather than replace implementation and measurement.
