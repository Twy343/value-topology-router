"""Registered randomization and paired warm-time endpoints for the next live panel."""
from collections import Counter, defaultdict
import hashlib

import numpy as np

from scripts.topology_stop.audit import check

PREFIX = "representative-timing-v1/6172904"
ARMS = ("pair_start", "four_first")
BOOTSTRAP_SEED = 6172905


def digest(kind, key):
    return hashlib.sha256(f"{PREFIX}/{kind}/{key}".encode()).hexdigest()


def schedule(pool, n):
    check(0 < n <= len(pool) and n % 2 == 0 and len(pool)==len(set(pool)), "Invalid randomized panel")
    items = []
    for position, index in enumerate(sorted(pool,key=lambda x: digest("draw",x))[:n]):
        qid = f"gsm8k/train/{index}"
        flip = (int(digest("order",position//2)[:8],16) + position%2)%2
        items.append(dict(position=position,index=index,qid=qid,
                          seed=int(digest("seed",qid)[:8],16)%2**31,order=list(ARMS[::-1] if flip else ARMS)))
    check(len({x["seed"] for x in items})==n, "Duplicate selected seed")
    return items


def interval(values):
    return np.quantile(values,[.025,.975]).tolist()


def timing(schedule, physical, draws=10000):
    """Use one pair per question. Preserve the entire schedule when there are partial returns."""
    check(len({r["qid"] for r in schedule})==len(schedule) and
          all(r["position"]==i and sorted(r["order"])==sorted(ARMS) for i,r in enumerate(schedule)),
          "Question schedule is inconsistent")
    by_q = {r["qid"]:{} for r in schedule}
    for r in physical:
        check(r["arm"] in ARMS and r["arm"] not in by_q[r["qid"]], "Repeated physical arm")
        by_q[r["qid"]][r["arm"]]=r
    strata=defaultdict(list)
    blocks=defaultdict(list)
    jobs=defaultdict(list)
    times={a:[] for a in ARMS}
    incomplete=[]
    continuations=0
    scheduled=Counter(r["order"][0] for r in schedule)
    for item in schedule:
        qid=item["qid"]
        if len(by_q[qid])<2:
            incomplete.append(qid)
            continue
        two,four=(by_q[qid][a] for a in ARMS)
        check(two["job"]==four["job"] and two["node"]==four["node"], "Pair spans allocations")
        check(all(np.isfinite(r["resident_ns"]) and r["resident_ns"]>0 for r in (two,four)), "Invalid request time")
        signed=(two["resident_ns"]-four["resident_ns"])/1e9
        strata[item["order"][0]].append(signed)
        blocks[item["position"]//2].append(signed)
        jobs[two["job"]].append(signed)
        for a,r in zip(ARMS,(two,four)):
            times[a].append(r["resident_ns"]/1e9)
        continuations += two["batches"]>1
    result=dict(scheduled=len(schedule), complete=len(schedule)-len(incomplete), incomplete_qids=incomplete,
                scheduled_by_order=dict(scheduled), completed_by_order={a:len(strata[a]) for a in ARMS},
                continuations=continuations, mean_two_minus_four_seconds=None, stratified_95=None,
                fraction_two_first_slower=None, complete_block_95=None, complete_blocks=0)
    rng=np.random.default_rng(BOOTSTRAP_SEED)
    if all(strata[a] for a in ARMS):
        values=[np.array(strata[a]) for a in ARMS]
        result["mean_two_minus_four_seconds"]=float(np.mean([v.mean() for v in values]))
        samples=[v[rng.integers(len(v),size=(draws,len(v)))].mean(axis=1) for v in values]
        result["stratified_95"]=interval(np.mean(samples,axis=0))
    if result["complete"]:
        result["fraction_two_first_slower"]=sum(x>0 for vals in strata.values() for x in vals)/result["complete"]
        result["seconds_by_arm"]={a:dict(zip(("p50","p90","p95"),np.quantile(times[a],[.5,.9,.95]).tolist())) for a in ARMS}
        result["allocations"]={j:dict(n=len(v),mean_two_minus_four_seconds=float(np.mean(v))) for j,v in jobs.items()}
    pairs=np.array([np.mean(v) for v in blocks.values() if len(v)==2])
    result["complete_blocks"]=len(pairs)
    if len(pairs)>1:
        result["complete_block_95"]=interval(pairs[rng.integers(len(pairs),size=(draws,len(pairs)))].mean(axis=1))
    return result
