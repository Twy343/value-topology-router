"""Reference-free early stopping for a bounded plurality with earliest-candidate ties."""
import time

from vtr.evaluation import parse_answer
from vtr.prompts import SOLVE
from vtr.strategies import Budget


def future_votes(remaining, prompt_tokens, output_cap, width_slots):
    if prompt_tokens <= 0 or output_cap < 0 or remaining < 0 or width_slots < 0:
        raise ValueError("Invalid admission inputs")
    return min(width_slots, max(0, (remaining - output_cap) // prompt_tokens))


class VoteState:
    def __init__(self):
        self.counts = {}
        self.first = {}
        self.seen = 0

    def add(self, answer):
        if answer is not None:
            self.first.setdefault(answer, self.seen)
            self.counts[answer] = self.counts.get(answer, 0) + 1
        self.seen += 1

    def winner(self):
        # Dict iteration preserves first-appearance order on equal counts.
        return max(self.counts, key=self.counts.get, default=None)

    def certified(self, leader, remaining_votes):
        if leader is None or self.counts[leader] < remaining_votes:
            return False
        lead = self.counts[leader]
        for rival, votes in self.counts.items():
            if rival == leader:
                continue
            best = votes + remaining_votes
            if best > lead or (best == lead and self.first[rival] < self.first[leader]):
                return False
        return True

    def stop(self, rule, waves, upper, leader):
        if upper == 0:
            return "exhausted"
        if rule == "one_batch" or (rule == "two_batches" and waves >= 2):
            return "fixed_batches"
        if rule in {"certified", "unanimity"}:
            if self.certified(leader, upper):
                return "certified"
            if rule == "unanimity" and self.seen >= 4 and self.counts.get(leader, 0) == self.seen:
                return "unanimous"
        return None


def generate_certified(engine, question, config, seed):
    start = time.perf_counter()
    budget = Budget(engine, config, seed)
    solve = SOLVE.format(question=question)
    cap = config["answer_tokens"]
    width = config["width_max"]
    state = VoteState()
    decisions, candidates = [], []
    decision_ns = 0
    while len(candidates) < width:
        batch = min(config["max_num_seqs"], width - len(candidates))
        texts = budget.batch("answer", [solve] * batch, cap)
        if not texts:
            raise ValueError("A batch expected to fit was not admitted")
        candidates.extend(texts)
        stamp = time.perf_counter_ns()
        for text in texts:
            state.add(parse_answer(text))
        upper = future_votes(config["token_budget"] - budget.used, budget.calls[0]["prompt_tokens"],
                             cap, width - state.seen)
        leader = state.winner()
        reason = state.stop("certified",len(decisions)+1,upper,leader)
        decision_ns += time.perf_counter_ns() - stamp
        decisions.append(dict(calls=state.seen, spent=budget.used, upper=upper, answer=leader, reason=reason))
        if reason:
            break
    elapsed = time.perf_counter()-start
    return dict(answer=leader,candidates=candidates,candidate_count=len(candidates),calls=budget.calls,
                input_tokens=sum(x["prompt_tokens"] for x in budget.calls),
                output_tokens=sum(x["output_tokens"] for x in budget.calls),token_cost=budget.used,
                latency_seconds=elapsed,decision_seconds=decision_ns/1e9,decisions=decisions,
                verifier_tokens=0,critique_tokens=0)
