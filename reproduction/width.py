"""Independent two- and four-sample measurements with question-level paired resampling."""
from collections import Counter, defaultdict
import csv
import io
from itertools import permutations
from statistics import mean

import numpy as np

from release_io import ROOT, read, compare as check_file
from scripts.checker_audit.packet import encoded
from scripts.topology_stop.audit import check

DATA = ROOT / "results/amc-width"
C = read(DATA / "settings.json")
ORDERS = tuple("".join(p) for p in permutations("1234"))


def vote(candidates):
    values = [c["answer"] for c in candidates if c["answer"] is not None]
    counts = Counter(values)
    leaders = [v for v,n in counts.items() if n == max(counts.values())]
    return dict(answer=leaders[0] if leaders else None,tie=len(leaders)>1,
                valid=len(values),samples=len(candidates))


def pair_class(slots):
    check(len(slots) == 2, "Need two issued slots")
    a,b = [c["answer"] for c in slots]
    if a is None or b is None:
        return "both_missing" if a is b else "one_valid"
    return "agree" if a == b else "disagree"


def compare(left,right):
    check(len(left) >= 2 and len(right) >= 2 and [x["seed"] for x in left[:2]] == [x["seed"] for x in right[:2]],
          "Unmatched seeds")
    out = {}
    for field,key in (("text_sha256","text"),("answer","parsed")):
        changed = [int(a[field] != b[field]) for a,b in zip(left[:2],right[:2],strict=True)]
        out.update({key+"_slot1":changed[0],key+"_slot2":changed[1],key+"_either":int(any(changed)),
                    key+"_per_slot":mean(changed)})
    out["two_vote"] = int(vote(left[:2])["answer"] != vote(right[:2])["answer"])
    out["opening_vote"] = int(vote(left)["answer"] != vote(right)["answer"])
    return out


def vote_values(values):
    counts = Counter(x for x in values if x is not None)
    if not counts:
        return None,False
    best = max(counts.values())
    tied = [k for k,n in counts.items() if n==best]
    return tied[0], len(tied)>1


def permutations_for(values):
    check(len(values)==4,"Need one complete physical opening")
    out = []
    for order in ORDERS:
        v = [values[int(i)-1] for i in order]
        a,ta = vote_values(v[:2])
        b,tb = vote_values(v)
        out.append(dict(order=order,two=a,four=b,two_tie=ta,four_tie=tb))
    return out


def orders(rows):
    choices = []
    for r in rows:
        if r["samples"] == 4:
            opts = permutations_for([c["answer"] for c in r["waves"][0]["candidates"]])
            check(len(opts)==C["order_replay"] and opts[0]["order"]=="1234" and
                  (opts[0]["two"],opts[0]["four"])==(r["first_two"],r["answer"]),"Order replay differs")
            choices.append(dict(position=r["position"],qid=r["qid"],seed=r["seed"],choices=opts))
    check(2*len(choices)==len(rows),"Incomplete order analysis")
    return choices


class Bootstrap:
    def __init__(self,rows):
        bands={r["qid"]:r["band"] for r in rows}
        ids=sorted(bands)
        self.index={q:i for i,q in enumerate(ids)}
        rng=np.random.default_rng(C["bootstrap_seed"])
        resamples=[]
        for band in sorted(set(bands.values())):
            group=[i for i,q in enumerate(ids) if bands[q]==band]
            resamples.append(rng.choice(group,(C["bootstrap_draws"],len(group)),replace=True))
        self.draws=np.concatenate(resamples,axis=1) if resamples else None

    def estimate(self,rows,metric):
        if not rows:
            return dict(mean=None,ci95=None,draws=0)
        top=np.zeros(len(self.index))
        n=np.zeros_like(top)
        for r in rows:
            top[self.index[r["qid"]]]+=metric(r)
            n[self.index[r["qid"]]]+=1
        den=n[self.draws].sum(axis=1)
        ok=den>0
        reps=top[self.draws].sum(axis=1)[ok]/den[ok]
        return dict(mean=float(top.sum()/n.sum()),ci95=np.quantile(reps,[.025,.975]).tolist(),draws=int(ok.sum()))


def table(rows):
    f=io.StringIO()
    writer=csv.DictWriter(f,fieldnames=list(rows[0]) if rows else ["position","qid","seed","job"],lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return f.getvalue().encode()


COSTS = ("seconds","batch_seconds","decision_ms","tokens","input_tokens","output_tokens",
         "samples","exhausted","missing","tie","verifier_tokens","extraction_tokens")
SCORES = ("correct","prefix_correct")


def transition(before,after,truth):
    if truth is None:
        return "unscored"
    if before==after or (before!=truth and after!=truth):
        return "unchanged_score"
    if after==truth:
        return "recovered_missing" if before is None else "corrected_number"
    return "lost_to_missing" if after is None else "lost_number"


def cases(streams,keys):
    visits,flat,paired = [],[],[]
    for i,entry in enumerate(orders(streams)):
        group = streams[2*i:2*i+2]
        first = group[0]
        check(len(group)==2 and [r["arm"] for r in group]==first["order"] and set(first["order"])==set(C["arms"])
              and all(r["position"]==i and all(r[k]==first[k] for k in ("qid","job","order","band","seed","prompt_tokens"))
                      for r in group),"Misaligned native measurements")
        y = keys[first["qid"]]["reference"]
        base = {k:first[k] for k in ("position","qid","job","seed","band")}
        base.update(reference=y,order="".join(str(r["samples"]) for r in group))
        row = dict(base)
        slots = {}
        for r in group:
            name = r["arm"].split("_")[0]
            values = slots[name] = r["waves"][0]["candidates"]
            before,after = vote(values[:2]),vote(values)
            check(before["answer"]==r["first_two"] and after["answer"]==r["answer"]
                  and r["samples"]==len(values)==(2 if name=="two" else 4),"Published vote changed")
            data = {k:r[k] for k in ("samples","answer","first_two","input_tokens","output_tokens","tokens",
                                      "batch_seconds","exhausted","verifier_tokens","extraction_tokens")}
            data.update(seconds=r["resident_ns"]/1e9,decision_ms=r["decision_ns"]/1e6,missing=r["answer"] is None,
                        tie=after["tie"],prefix_tie=before["tie"],correct=int(r["answer"]==y) if y is not None else None,
                        prefix_correct=int(r["first_two"]==y) if y is not None else None)
            row[name] = data
            flat.append(dict(base,width=name,**data))
        a,b = row["two"],row["four"]
        cmp = compare(slots["two"],slots["four"])
        opts = entry["choices"]
        effects = [int(o["four"]==y)-int(o["two"]==y) for o in opts] if y is not None else []
        gain = effects.count(1)
        loss = effects.count(-1)
        detail = dict(**cmp,agreement=int(a["answer"]==b["answer"]),both_missing=int(a["missing"] and b["missing"]),
                      native_prefix=pair_class(slots["two"]),prefix=pair_class(slots["four"][:2]),
                      native_change=transition(a["answer"],b["answer"],y),
                      prefix_change=transition(a["answer"],b["first_two"],y),
                      widening_change=transition(b["first_two"],b["answer"],y),
                      gain_orders=gain if effects else None,loss_orders=loss if effects else None,
                      changes_sign=bool(gain and loss) if effects else None,
                      order_mean=mean(effects) if effects else None,
                      widening=effects[0] if effects else None,
                      first_two_change=b["prefix_correct"]-a["correct"] if effects else None,
                      native_delta=b["correct"]-a["correct"] if effects else None,
                      seconds_delta=b["seconds"]-a["seconds"],tokens_delta=b["tokens"]-a["tokens"])
        if effects:
            check(detail["native_delta"]==detail["widening"]+detail["first_two_change"],"Score identity failed")
        row.update(detail)
        visits.append(row)
        paired.append(dict(base,**detail))
    check(len({(r["qid"],r["seed"]) for r in visits})==len(visits),"Duplicate visit")
    return visits,flat,paired


def question_estimator(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r["qid"]].append(r)
    by_question = [dict(qid=q,band=g[0]["band"],visits=g) for q,g in groups.items()]
    boot = Bootstrap(by_question)
    return lambda metric:boot.estimate(by_question,lambda x:mean(metric(r) for r in x["visits"]))


def changes(rows,key):
    counts = Counter(r[key] for r in rows)
    return {k:counts[k] for k in ("corrected_number","lost_number","recovered_missing","lost_to_missing",
                                   "unchanged_score","unscored")}


def diagnostics(rows):
    out = {}
    for k in ("band","seed","order","job","prefix","native_prefix"):
        groups = {}
        for x in sorted({r[k] for r in rows}):
            subset = [r for r in rows if r[k]==x]
            valid = [r for r in subset if r["reference"] is not None]
            groups[str(x)] = dict(visits=len(subset),scored=len(valid),excluded=len(subset)-len(valid),
                questions=len({r["qid"] for r in subset}),two_correct=sum(r["two"]["correct"] for r in valid),
                four_correct=sum(r["four"]["correct"] for r in valid),
                gains=sum(r["native_delta"]==1 for r in valid),losses=sum(r["native_delta"]==-1 for r in valid),
                widening_gains=sum(r["widening"]==1 for r in valid),widening_losses=sum(r["widening"]==-1 for r in valid),
                seconds=mean(r["seconds_delta"] for r in subset),tokens=mean(r["tokens_delta"] for r in subset))
        out[k] = groups
    return out


def summarize(rows):
    valid = [r for r in rows if r["reference"] is not None]
    all_est,score_est = question_estimator(rows),question_estimator(valid)
    policies = {}
    for size in ("two","four"):
        means = {k:all_est(lambda r:r[size][k]) for k in COSTS}
        means.update({k:score_est(lambda r:r[size][k]) for k in SCORES})
        policies[size] = dict(correct=sum(r[size]["correct"] for r in valid),scored=len(valid),
                              missing=sum(r[size]["missing"] for r in rows),exhausted=sum(r[size]["exhausted"] for r in rows),
                              prefix_correct=sum(r[size]["prefix_correct"] for r in valid),means=means)
    delta = {k:all_est(lambda r:r["four"][k]-r["two"][k]) for k in COSTS}
    delta.update({k:score_est(lambda r:r["four"][k]-r["two"][k]) for k in SCORES})
    delta["widen_vote"] = score_est(lambda r:r["widening"])
    delta["permuted"] = score_est(lambda r:r["order_mean"])
    delta["permuted_minus_recorded"] = score_est(lambda r:r["order_mean"]-r["widening"])
    if valid:
        check(abs(delta["correct"]["mean"]-delta["prefix_correct"]["mean"]-delta["widen_vote"]["mean"])<1e-9,
              "Paired score components do not sum")
    diffs = {k:all_est(lambda r:r[k]) for k in ("text_either","parsed_either","two_vote","agreement","both_missing")}
    counts = Counter(r["qid"] for r in rows)
    complete = sum(n==2 for n in counts.values())
    return dict(visits=len(rows),questions=len(counts),both_seeds=complete,scorable_visits=len(valid),
        scorable_questions=len({r["qid"] for r in valid}),unscored_ids=sorted({r["qid"] for r in rows if r["reference"] is None}),
        decision="complete" if complete==C["questions"] and len(rows)==C["visits"] else "incomplete",
        policies=policies,four_minus_two=delta,agreement=sum(r["agreement"] for r in rows),
        both_missing=sum(r["both_missing"] for r in rows),differences=diffs,diagnostics=diagnostics(rows),
        order_pairs=len(rows)*C["order_replay"],scored_order_pairs=len(valid)*C["order_replay"],
        sign_changes=sum(r["changes_sign"] for r in valid),gain_orders=sum(r["gain_orders"] for r in valid),
        loss_orders=sum(r["loss_orders"] for r in valid),
        transitions={k:changes(rows,k+"_change") for k in ("native","prefix","widening")})


def replay():
    streams = read(DATA / "streams.json.gz")
    keys = read(DATA / "references.json")
    check(len(streams) == 432 and set(keys) == {r["qid"] for r in streams}, "AMC coverage")
    visits, flat, paired = cases(streams, keys)
    check_file(DATA / "cases.csv", table(flat))
    check_file(DATA / "visits.csv", table(paired))
    check_file(DATA / "summary.json", encoded(summarize(visits)))
    print("AMC width: 216 independent pairs, both seeds, costs, timing and order sensitivity verified.")
