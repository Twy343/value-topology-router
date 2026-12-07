"""Independent offline tests of ESC boundaries, exact Beta confidence and prefix costs."""
from collections import Counter
from fractions import Fraction
from functools import lru_cache
from math import comb,factorial
import re

from scripts.checker_audit.packet import sha
from scripts.topology_stop.audit import check
from vtr.evaluation import number,parse_answer


def describe(c):
    text=c["text"]
    vote=parse_answer(text)
    matches=re.findall(r"\d+\.?\d*",text)
    # Diagnostic reproduces the released GSM8K script's substring before voting.
    literal=matches[-1].strip(".") if matches else None
    marked=bool(re.search(r"(?:FINAL\s*:|####)\s*[^\n]+",text,re.I))
    boxed=bool(re.search(r"\\boxed\{",text))
    return dict(vote=vote,last_number=literal,literal_numeric=number(literal) if literal else None,
                extraction="valid" if vote is not None else "invalid_marker" if marked else
                           "invalid_box" if boxed else "no_marker",
                prompt_tokens=c["prompt_tokens"],output_tokens=c["output_tokens"],seed=c["seed"],
                finish=c["finish_reason"],text_sha256=sha(text.encode()))


def tally(votes):
    counts=Counter(v for v in votes if v is not None)
    return max(counts,key=counts.get,default=None)


@lru_cache(maxsize=None)
def beta_tail(lead,runner):
    # Integrate x**lead * (1-x)**runner on [0,1/2] using exact rational arithmetic.
    lower=sum(Fraction((-1)**i*comb(runner,i),(lead+i+1)*2**(lead+i+1)) for i in range(runner+1))
    normal=Fraction(factorial(lead)*factorial(runner),factorial(lead+runner+1))
    return 1-lower/normal


def beta_expected(votes,cut):
    counts=Counter()
    for i,v in enumerate(votes,1):
        if v is not None:
            counts[v]+=1
        if counts:
            lead,runner=(sorted(counts.values(),reverse=True)+[0])[:2]
            if beta_tail(lead,runner)>cut:
                return i,tally(votes[:i]),"beta_confidence"
    return len(votes),tally(votes),"exhausted"


def window_expected(votes,w):
    for stop in range(w,len(votes)+1,w):
        window=set(votes[stop-w:stop])
        if len(window)==1 and None not in window:
            return stop,votes[stop-1],"window"
    return len(votes),tally(votes),"exhausted"


def verify_prefixes(slots,policies,cfg):
    votes=[c["vote"] for c in slots]
    prompt=slots[0]["prompt_tokens"]
    check(all(c["prompt_tokens"]==prompt for c in slots),"Input prompt changed")
    costs=[0]
    for c in slots:
        costs.append(costs[-1]+prompt+c["output_tokens"])
    reserve=prompt+cfg["answer_tokens"]
    check(costs[-1]<=cfg["token_budget"] and
          (len(slots)==cfg["width_max"] or costs[-1]+reserve>cfg["token_budget"]),
          "Affordable missing candidate in full archive")
    cut=Fraction(cfg["beta_threshold_numerator"],cfg["beta_threshold_denominator"])
    expected={"beta":beta_expected(votes,cut),**{f"esc{w}":window_expected(votes,w) for w in (2,5)}}
    for name,(n,a,reason) in expected.items():
        p=policies[name]
        check((p["calls"],p["answer"],p["reason"])==(n,a,reason),"Independent decision differs: "+name)
    for name,p in policies.items():
        n=p["calls"]
        check(0<n<=len(slots) and sum(p["rounds"])==n and p["input_tokens"]==n*prompt and
              p["tokens"]==costs[n] and p["output_tokens"]==costs[n]-n*prompt,"Cost prefix differs: "+name)
        if name.startswith("esc"):
            w=int(name[3:])
            at=0
            for size in p["rounds"]:
                admitted=min(cfg["max_num_seqs"],w-at%w,cfg["width_max"]-at,(cfg["token_budget"]-costs[at])//reserve)
                check(admitted==size,"ESC physical sub-batch crossed a window or budget")
                at+=size
        p.update(budget_exhausted=costs[n]+reserve>cfg["token_budget"],width_exhausted=n==cfg["width_max"],
                 remaining=cfg["token_budget"]-costs[n],invalid=sum(v is None for v in votes[:n]))
    chosen="pair_start" if all(v is None for v in votes[:2]) else "fixed_two"
    check(policies["missing_only"]==policies[chosen],"Missing-only prefix differs")
