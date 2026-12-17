"""Separate answer conflict from parser recoveries, and audit every consumed ESC window."""
from collections import Counter
from scripts.esc_poster.audit import tally
from scripts.esc_poster.policy import METHODS
from scripts.topology_stop.audit import check
from vtr.evaluation import correct

GROUPS=("valid_agree","valid_conflict","one_valid","neither_valid")


def window_rows(row,ref):
    out=[]
    for mode,w in (("esc2",2),("esc5",5)):
        result=row["policies"][mode]
        votes=[c["vote"] for c in row["slots"][:result["calls"]]]
        for i in range(0,len(votes),w):
            block=votes[i:i+w]
            valid=[v for v in block if v is not None]
            complete=len(block)==w
            unanimous=complete and len(valid)==w and len(set(valid))==1
            final=i+len(block)==len(votes)
            prior=tally(votes[:i])
            without_tail_correct=correct(prior,ref)
            tail_correct=correct(result["answer"],ref)
            out.append(dict(qid=row["qid"],policy=mode,window=1+i//w,size=len(block),target=w,
                complete=complete,final=final,invalid=len(block)-len(valid),all_invalid=not valid,
                complete_invalid_apparent_consensus=complete and 0<len(valid)<w and len(set(valid))==1,
                valid_unanimity=unanimous,unanimity_answer=valid[0] if unanimous else None,
                stopped_by_window=final and result["reason"]=="window",
                votes=block,prior_plurality=prior,with_window_plurality=tally(votes[:i+len(block)]),
                partial_changes_answer=not complete and result["answer"]!=prior,
                partial_gain=not complete and tail_correct and not without_tail_correct,
                partial_loss=not complete and without_tail_correct and not tail_correct))
            check(unanimous==(final and result["reason"]=="window"),"Invalid unanimity stop or missed eligible window")
            check(complete or (final and result["reason"]=="exhausted"),"Incomplete window used for a decision")
    return out


def diagnostics(rows,refs):
    windows=[]
    cases=[]
    invalids=[]
    finish=Counter()
    comparison=Counter()
    strata=[]
    for r in rows:
        qid=r["qid"]
        ref=refs[qid]
        two=r["policies"]["fixed_two"]
        both=r["group"]=="neither_valid"
        base_correct=correct(two["answer"],ref)
        for i,c in enumerate(r["slots"],1):
            valid=c["vote"] is not None
            finish["valid" if valid else "invalid",c["finish"]]+=1
            literal=c["literal_numeric"]
            key=("valid_match" if c["vote"]==literal else "valid_different") if valid else (
                  "invalid_with_last_number" if c["last_number"] is not None else "invalid_without_last_number")
            comparison[key]+=1
            if not valid:
                invalids.append(dict(qid=qid,seed=r["seed"],slot=i,**c))
        windows.extend(window_rows(r,ref))
        for m in METHODS:
            p=r["policies"][m]
            hit=correct(p["answer"],ref)
            cases.append(dict(qid=qid,policy=m,group=r["group"],first=r["slots"][0]["vote"],
                second=r["slots"][1]["vote"],seed=r["seed"],reference=ref,answer=p["answer"],correct=hit,
                stop=p["reason"],samples=p["calls"],invalid=p["invalid"],tokens=p["tokens"],remaining_tokens=p["remaining"],
                input_tokens=p["input_tokens"],output_tokens=p["output_tokens"],budget_exhausted=p["budget_exhausted"],
                width_exhausted=p["width_exhausted"],rounds="/".join(map(str,p["rounds"])),
                additional_samples=p["calls"]-two["calls"],additional_tokens=p["tokens"]-two["tokens"],
                continued_past_two=p["calls"]>2,fallback_trigger=(both if m=="missing_only" else None),
                changed=p["answer"]!=two["answer"],gained=hit and not base_correct,lost=base_correct and not hit,
                gained_parse=both and p["answer"] is not None,correct_recovery=both and hit))
    for group in GROUPS:
        for m in METHODS:
            sub=[c for c in cases if (c["policy"],c["group"])==(m,group)]
            stats={field:sum(r[field] for r in sub) for field in ("correct","changed","gained","lost","gained_parse",
                  "correct_recovery","continued_past_two","additional_tokens","additional_samples","invalid","budget_exhausted")}
            strata.append(dict(group=group,policy=m,n=len(sub),**stats))
    summaries={}
    for m in ("esc2","esc5"):
        sub=[w for w in windows if w["policy"]==m]
        partial=[w for w in sub if not w["complete"]]
        full=[w for w in sub if w["complete"]]
        summaries[m]=dict(complete_windows=len(full),questions_with_complete_window=len({w["qid"] for w in full}),
            no_complete_window=len(rows)-len({w["qid"] for w in full}),unanimous_stops=sum(w["valid_unanimity"] for w in full),
            complete_containing_invalid=sum(w["invalid"]>0 for w in full),all_invalid_complete=sum(w["all_invalid"] for w in full),
            apparent_unanimity_after_ignoring_missing=sum(w["complete_invalid_apparent_consensus"] for w in full),
            partial_windows=len(partial),partial_by_length=dict(sorted(Counter(str(w["size"]) for w in partial).items())),
            partial_containing_invalid=sum(w["invalid"]>0 for w in partial),partial_changed=sum(w["partial_changes_answer"] for w in partial),
            partial_correct_gains=sum(w["partial_gain"] for w in partial),partial_correct_losses=sum(w["partial_loss"] for w in partial))
    invalid_policy={}
    for m in METHODS:
        s=[r for r in cases if r["policy"]==m]
        invalid_policy[m]=dict(invalid_samples=sum(r["invalid"] for r in s),questions_with_invalid=sum(r["invalid"]>0 for r in s),
             only_invalid=sum(r["invalid"]==r["samples"] for r in s),abstained=sum(r["answer"] is None for r in s))
    audit=dict(availability="complete_to_admission_limit",full_stream_candidates=sum(finish.values()),
               invalid_total=len(invalids),invalid_questions=len({r["qid"] for r in invalids}),
               invalid_extraction=dict(Counter(r["extraction"] for r in invalids)),
               finish={"_".join(k):v for k,v in sorted(finish.items())},literal_audit=dict(comparison),
               first_pair=dict(Counter(r["group"] for r in rows)),windows=summaries,policies=invalid_policy)
    return cases,strata,windows,invalids,audit
