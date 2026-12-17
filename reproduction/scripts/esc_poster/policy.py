"""Replay complete nonoverlapping windows and reuse the frozen two-first continuation."""
from scripts.pair_start import policy as old
from scripts.topology_stop.audit import check
from vtr.evaluation import parse_answer
from vtr.prompts import SOLVE
from vtr.strategies import Budget

METHODS = ("single", "fixed_two", "missing_only", "pair_start", "esc2", "esc5",
           "beta", "one_batch", "four_first", "full")
NAMES = {"single":"Single sample", "fixed_two":"Fixed two", "missing_only":"Missing-only fallback",
         "pair_start":"Two-first (ours)", "esc2":"ESC-2", "esc5":"ESC-5", "beta":"Adaptive-Consistency",
         "one_batch":"One batch (up to four)", "four_first":"Four-first", "full":"Full bounded voting",
         "random":"Calibrated random mix"}


def plurality(votes):
    valid = [v for v in votes if v is not None]
    return max(valid, key=valid.count, default=None)


def stratum(first):
    check(len(first)==2, "Expected two initial candidates on this panel")
    a,b=first
    if a is None and b is None:
        return "neither_valid"
    if a is None or b is None:
        return "one_valid"
    return "valid_agree" if a==b else "valid_conflict"


def summary(calls, rounds, answer, reason):
    inputs=sum(c["prompt_tokens"] for c in calls)
    outputs=sum(c["output_tokens"] for c in calls)
    return dict(answer=answer,reason=reason,calls=len(calls),rounds=list(rounds),
                input_tokens=inputs,output_tokens=outputs,tokens=inputs+outputs)


def esc(calls, question, seed, cfg, width):
    engine=old.CandidateStream(calls)
    budget=Budget(engine,cfg,seed)
    prompt=SOLVE.format(question=question)
    votes=[]
    while len(votes)<cfg["width_max"]:
        left=width-len(votes)%width
        group=min(left,cfg["max_num_seqs"],cfg["width_max"]-len(votes))
        texts=budget.batch("answer",[prompt]*group,cfg["answer_tokens"])
        if not texts:
            break
        votes.extend(parse_answer(t) for t in texts)
        if len(votes)%width==0:
            block=votes[-width:]
            if block[0] is not None and all(v==block[0] for v in block):
                return summary(budget.calls,engine.round_sizes,block[0],"window")
    return summary(budget.calls,engine.round_sizes,plurality(votes),"exhausted")


def replay(calls,question,seed,cfg,baselines):
    out={m:old.run(calls,question,seed,cfg,m) for m in old.POLICIES}
    for m in old.POLICIES:
        old.audit_prefix(calls,out[m],cfg,m)
    first=[parse_answer(c["text"]) for c in calls[:2]]
    group=stratum(first)
    for width in (2,5):
        out[f"esc{width}"]=esc(calls,question,seed,cfg,width)
    out["single"]=summary(calls[:1],[1],first[0],"fixed_one")
    b=baselines["one_batch"]
    out["one_batch"]=summary(calls[:b["calls"]],[b["calls"]],b["answer"],"fixed_batch")
    # Selecting the continuation's prefix is equivalent to resuming at slot two.
    out["missing_only"]=dict(out["pair_start"] if group=="neither_valid" else out["fixed_two"])
    check(set(out)==set(METHODS) and out["full"]["calls"]==len(calls),"Control frame differs")
    return out,group
