"""Stop or continue a bounded sampling stream using only completed model outputs."""
from dataclasses import dataclass
from time import perf_counter_ns

from scripts.vote_stop.policy import VoteState, future_votes
from vtr.evaluation import parse_answer
from vtr.prompts import SOLVE
from vtr.strategies import Budget


@dataclass(frozen=True)
class Observation:
    winner: str | None
    margin: int
    certified: bool
    exhausted: bool

    def stop(self, threshold):
        if self.exhausted:
            return "exhausted"
        if self.certified:
            return "certified"
        if self.winner is not None and self.margin >= threshold:
            return "margin"
        return None


def observe(votes, upper):
    leader = votes.winner()
    runner_up = max((v for a, v in votes.counts.items() if a != leader), default=0)
    margin = votes.counts.get(leader, 0) - runner_up
    return Observation(leader, margin, votes.certified(leader, upper), upper == 0)


def generate(engine, question, config, seed, threshold):
    """Execute the calibrated policy on the project's engine, charging every admitted candidate."""
    if not isinstance(threshold, int) or threshold < 1:
        raise ValueError("A positive integer vote margin is required")
    solve = SOLVE.format(question=question)
    budget = Budget(engine, config, seed)
    votes = VoteState()
    cap, width = config["answer_tokens"], config["width_max"]
    decision_ns = batches = 0
    reason = "exhausted"
    while votes.seen < width:
        size = min(config["max_num_seqs"], width - votes.seen)
        texts = budget.batch("answer", [solve] * size, cap)
        if not texts:
            break
        batches += 1
        start = perf_counter_ns()
        for text in texts:
            votes.add(parse_answer(text))
        upper = future_votes(config["token_budget"] - budget.used, budget.calls[0]["prompt_tokens"],
                             cap, width - votes.seen)
        reason = observe(votes, upper).stop(threshold)
        decision_ns += perf_counter_ns() - start
        if reason:
            break
    return dict(answer=votes.winner(), calls=budget.calls, batches=batches, tokens=budget.used,
                reason=reason or "exhausted", decision_ns=decision_ns)
