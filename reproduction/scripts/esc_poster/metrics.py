"""Paired question-level estimates with a shared bootstrap and exact event intervals."""
from functools import lru_cache
from fractions import Fraction

import numpy as np

from scripts.esc_poster.policy import METHODS
from scripts.first_batch.score import event_count
from scripts.topology_stop.audit import check
from vtr.evaluation import correct


@lru_cache(maxsize=None)
def exact(k,n):
    return event_count(k,n)["interval95"]


def bounds(result,field,values):
    result[field+"_lo"],result[field+"_hi"]=map(float,np.quantile(values,[.025,.975]))


def put_rate(result,field,observations,weights,observed=True):
    vals=np.asarray(observations,dtype=float)
    n=len(vals)
    result[field]=float(vals.mean())
    if observed:
        result[field+"_lo"],result[field+"_hi"]=exact(int(vals.sum()),n)
    else:
        bounds(result,field,weights@vals/n)


def resampling(n,draws,seed):
    rng=np.random.default_rng(seed)
    return rng.multinomial(n,np.full(n,1/n),size=draws).astype(float)


def summarize(rows,refs,mix,draws,seed,strata,cases):
    n=len(rows)
    check(len({r["qid"] for r in rows})==n and set(refs)=={r["qid"] for r in rows},"Wrong reference denominator")
    weights=resampling(n,draws,seed)
    arms=(*METHODS,"random")
    prob=float(Fraction(*mix))
    fields=("input_tokens","output_tokens","tokens","calls","budget_exhausted","width_exhausted")
    data={}
    alternatives={m:[(m,1.)] for m in METHODS}
    alternatives["random"]=[("fixed_two",1-prob),("four_first",prob)]
    for m in METHODS:
        out=[r["policies"][m] for r in rows]
        data[m]={k:np.array([p[k] for p in out],dtype=float) for k in fields}
        data[m].update(answer=np.array([p["answer"] for p in out],dtype=object),
              correct=np.array([correct(p["answer"],refs[r["qid"]]) for p,r in zip(out,rows,strict=True)],dtype=float),
              abstain=np.array([p["answer"] is None for p in out],dtype=float),
              exhausted_stop=np.array([p["reason"]=="exhausted" for p in out],dtype=float))
    data["random"]={f:sum(w*data[m][f] for m,w in alternatives["random"])
                    for f in (*fields,"correct","abstain","exhausted_stop")}
    sample_means={}
    policies=[]
    pairs=[]

    def events(a,b):
        agree=np.zeros(n)
        gains=np.zeros(n)
        losses=np.zeros(n)
        for left,lw in alternatives[a]:
            for right,rw in alternatives[b]:
                x,y=data[left],data[right]
                agree+=lw*rw*(x["answer"]==y["answer"])
                gains+=lw*rw*(x["correct"]>y["correct"])
                losses+=lw*rw*(x["correct"]<y["correct"])
        return agree,gains,losses

    for m in arms:
        a=data[m]
        actual=m!="random"
        row=dict(method=m,n=n,expectation=not actual)
        sample_means[m]={}
        for k in ("input_tokens","output_tokens","tokens","calls","correct"):
            sample_means[m][k]=weights@a[k]/n
            if k!="correct":
                row["mean_"+k]=float(a[k].mean())
                bounds(row,"mean_"+k,sample_means[m][k])
        for name,k in (("accuracy","correct"),("budget","budget_exhausted"),("width","width_exhausted"),
                       ("exhaustion_stop","exhausted_stop"),("abstention","abstain")):
            put_rate(row,name,a[k],weights,actual)
            row[name+"_count"]=float(a[k].sum())
        agree,gains,losses=events(m,"full")
        put_rate(row,"agreement_full",agree,weights,actual)
        row["agree_full_count"]=float(agree.sum())
        _,gains,losses=events(m,"fixed_two")
        row["gains_fixed_two"]=float(gains.sum())
        row["losses_fixed_two"]=float(losses.sum())
        policies.append(row)

    for m in arms:
        for comparator in METHODS:
            if m==comparator:
                continue
            a,b=data[m],data[comparator]
            boot_a,boot_b=sample_means[m],sample_means[comparator]
            agreement,gains,losses=events(m,comparator)
            delta=gains-losses
            row=dict(method=m,comparator=comparator,n=n,expectation=m=="random",
                     gains=float(gains.sum()),losses=float(losses.sum()),same=float(agreement.sum()),
                     accuracy_delta=float(delta.mean()),tokens_saved=float((b["tokens"]-a["tokens"]).mean()),
                     fraction_tokens_saved=float(1-a["tokens"].sum()/b["tokens"].sum()),
                     samples_saved=float((b["calls"]-a["calls"]).mean()))
            for k,vals in (("agreement",agreement),("gains_rate",gains),("losses_rate",losses),
                           ("correctness_discordance",gains+losses)):
                put_rate(row,k,vals,weights,m!="random")
            bounds(row,"accuracy_delta",weights@delta/n)
            bounds(row,"tokens_saved",boot_b["tokens"]-boot_a["tokens"])
            bounds(row,"samples_saved",boot_b["calls"]-boot_a["calls"])
            bounds(row,"fraction_tokens_saved",1-boot_a["tokens"]/boot_b["tokens"])
            pairs.append(row)
    by_group={}
    for s in strata:
        sub=[r for r in cases if r["policy"]==s["policy"] and r["group"]==s["group"]]
        if not sub:
            continue
        size=len(sub)
        if s["group"] not in by_group:
            by_group[s["group"]]=resampling(size,draws,seed+1+len(by_group))
        w=by_group[s["group"]]
        for key in ("correct","gained","lost","changed","gained_parse","correct_recovery"):
            s[key+"_rate"]=s[key]/size
            s[key+"_rate_lo"],s[key+"_rate_hi"]=exact(s[key],size)
        delta=np.array([int(c["gained"])-int(c["lost"]) for c in sub])
        s["accuracy_delta_fixed_two"]=float(delta.mean())
        bounds(s,"accuracy_delta_fixed_two",w@delta/size)
        for k in ("additional_tokens","additional_samples"):
            vals=np.array([r[k] for r in sub])
            s["mean_"+k]=float(vals.mean())
            bounds(s,"mean_"+k,w@vals/size)
    check(all(abs((r["gains"]-r["losses"])/n-r["accuracy_delta"])<1e-12 for r in pairs),
          "Paired directions do not reconcile")
    return policies,pairs
