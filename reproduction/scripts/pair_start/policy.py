"""Ask for candidates in the specified group sizes and charge their recorded lengths."""
from collections import Counter
from itertools import accumulate
from math import comb
from fractions import Fraction

from scripts.router_live.audit import required_stop
from scripts.sampling_router.policy import observe
from scripts.topology_stop.audit import check
from scripts.vote_stop.policy import VoteState, future_votes
from vtr.evaluation import parse_answer
from vtr.prompts import SOLVE
from vtr.strategies import Budget


POLICIES = ("fixed_two", "pair_start", "four_first", "beta", "full")


def beta_confident(counts, c):
    if not counts:
        return False
    lead, runner = (sorted(counts.values(), reverse=True) + [0])[:2]
    n = lead + runner + 1
    favorable = sum(comb(n, j) for j in range(lead + 1))
    return favorable * c["beta_threshold_denominator"] > 2**n * c["beta_threshold_numerator"]


class CandidateStream:
    """Supply only admitted requests, preserving the recorded order, prompt and seeds."""

    def __init__(self, calls):
        self._calls = iter(calls)
        self.prompt = calls[0]["prompt"]
        self.prompt_tokens = calls[0]["prompt_tokens"]
        self.round_sizes = []

    def encode(self, prompt):
        check(prompt == self.prompt, "Prompt changed")
        return range(self.prompt_tokens)

    def generate(self, requests, temperature=None):
        check(temperature is None, "Decoding settings changed")
        selected = []
        for request in requests:
            call = next(self._calls, None)
            check(call is not None, "Required candidate missing from the full trace")
            observed = tuple(call[k] for k in ("kind", "prompt", "max_tokens", "seed"))
            check(observed == request and call["prompt_tokens"] == self.prompt_tokens, "Candidate identity changed")
            selected.append(call)
        self.round_sizes.append(len(selected))
        return selected


def run(calls, question, seed, c, mode):
    check(mode in POLICIES, "Unknown policy")
    engine = CandidateStream(calls)
    budget = Budget(engine, c, seed)
    state = VoteState()
    prompt = SOLVE.format(question=question)
    reason = "exhausted"
    while state.seen < c["width_max"]:
        size = c["max_num_seqs"]
        if mode == "beta":
            size = 1
        elif mode in ("fixed_two", "pair_start") and state.seen < 2:
            size = 2 - state.seen
        elif mode == "pair_start" and state.seen < 4:
            size = 4 - state.seen
        size = min(size, c["width_max"] - state.seen)
        texts = budget.batch("answer", [prompt] * size, c["answer_tokens"])
        if not texts:
            break
        for text in texts:
            state.add(parse_answer(text))
        upper = future_votes(c["token_budget"] - budget.used, engine.prompt_tokens,
                             c["answer_tokens"], c["width_max"] - state.seen)
        if mode == "fixed_two" and state.seen == 2:
            reason = "fixed_two"
            break
        if mode == "pair_start" and state.seen == 2 and max(state.counts.values(), default=0) == 2:
            reason = "pair_agreement"
            break
        if mode == "beta" and beta_confident(state.counts, c):
            reason = "beta_confidence"
            break
        if mode == "four_first" or (mode == "pair_start" and state.seen >= 4):
            decision = observe(state, upper).stop(c["margin"])
            if decision:
                reason = decision
                break
        if upper == 0:
            break
    check(budget.calls and state.seen == len(budget.calls), "No admitted candidates")
    inp = sum(x["prompt_tokens"] for x in budget.calls)
    return dict(answer=state.winner(), reason=reason, calls=state.seen, rounds=engine.round_sizes,
                input_tokens=inp, output_tokens=budget.used-inp, tokens=budget.used)


def audit_prefix(calls, outcome, c, mode):
    """Independently derive every group boundary and stopping point from prefix sums."""
    answers = [parse_answer(x["text"]) for x in calls]
    costs = [0, *accumulate(x["prompt_tokens"] + x["output_tokens"] for x in calls)]
    prompt = calls[0]["prompt_tokens"]
    cap = c["answer_tokens"]
    start = 0
    rounds = []
    while True:
        target = start + 4
        if mode == "beta":
            target = start + 1
        elif mode in ("fixed_two", "pair_start") and start < 2:
            target = 2
        elif mode == "pair_start" and start < 4:
            target = 4
        stop = min(target, c["width_max"], start + (c["token_budget"] - costs[start]) // (prompt + cap))
        if stop == start:
            reason = "exhausted"
            break
        check(stop <= len(calls), "Audit requested an unavailable suffix")
        rounds.append(stop - start)
        start = stop
        prefix = answers[:stop]
        counts = Counter(a for a in prefix if a is not None)
        first = {a: prefix.index(a) for a in counts}
        remaining = min(c["width_max"]-stop, max(0, (c["token_budget"]-costs[stop]-cap)//prompt))
        reason = None
        if mode == "fixed_two" and stop == 2:
            reason = "fixed_two"
        elif mode == "pair_start" and stop == 2 and prefix[0] is not None and prefix[0] == prefix[1]:
            reason = "pair_agreement"
        elif mode == "beta" and counts:
            lead, runner = (sorted(counts.values(), reverse=True) + [0])[:2]
            # Probability of runner+1 heads arriving before lead+1 tails in fair coin tosses.
            probability = sum(Fraction(comb(runner+k, k), 2**(runner+k+1)) for k in range(lead+1))
            if probability > Fraction(c["beta_threshold_numerator"], c["beta_threshold_denominator"]):
                reason = "beta_confidence"
        elif mode == "four_first" or (mode == "pair_start" and stop >= 4):
            reason = required_stop(counts, first, stop, remaining, "router")
        if reason is None and remaining == 0:
            reason = "exhausted"
        if reason:
            break
    valid = [a for a in answers[:start] if a is not None]
    winner = max(valid, key=valid.count, default=None)
    expected = dict(answer=winner, calls=start, reason=reason, rounds=rounds, input_tokens=start*prompt,
                    output_tokens=costs[start]-start*prompt, tokens=costs[start])
    check(outcome == expected, "Independent decision or cost differs for " + mode)
