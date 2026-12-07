"""Time two independently generated sampling policies with matched candidate seeds."""
from time import perf_counter_ns

from scripts.sampling_router.policy import generate, observe
from scripts.vote_stop.policy import VoteState, future_votes
from vtr.evaluation import parse_answer
from vtr.prompts import SOLVE
from vtr.strategies import Budget


def pair_start(engine, question, config, seed, margin):
    prompt = SOLVE.format(question=question)
    budget = Budget(engine, config, seed)
    votes = VoteState()
    width, cap = config["width_max"], config["answer_tokens"]
    batches = decision_ns = 0
    reason = None
    while votes.seen < width:
        target = 2 if votes.seen < 2 else 4 if votes.seen < 4 else votes.seen + config["max_num_seqs"]
        texts = budget.batch("answer", [prompt] * (min(width, target) - votes.seen), cap)
        if not texts:
            break
        batches += 1
        start = perf_counter_ns()
        for text in texts:
            votes.add(parse_answer(text))
        upper = future_votes(config["token_budget"] - budget.used, budget.calls[0]["prompt_tokens"],
                             cap, width - votes.seen)
        if votes.seen == 2 and max(votes.counts.values(), default=0) == 2:
            reason = "pair_agreement"
        elif votes.seen >= 4:
            reason = observe(votes, upper).stop(margin)
        if not reason and upper == 0:
            reason = "exhausted"
        decision_ns += perf_counter_ns() - start
        if reason:
            break
    return dict(answer=votes.winner(), calls=budget.calls, batches=batches, tokens=budget.used,
                reason=reason or "exhausted", decision_ns=decision_ns)


POLICIES = {"pair_start": pair_start, "four_first": generate}


def execute(engine, config, pair, question, arm, margin):
    start = perf_counter_ns()
    row = POLICIES[arm](engine, question["question"], config, pair["seed"], margin)
    end = perf_counter_ns()
    return dict(**row, start_ns=start, end_ns=end, resident_ns=end-start)
