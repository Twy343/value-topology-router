"""Portable excerpts from scripts/representative_timing/results.py. Original functions retain their registered bodies."""
from collections import Counter
from statistics import mean
from scripts.representative_timing.design import ARMS
from scripts.checker_audit.packet import encoded
from scripts.vote_stop.common import table_bytes
from vtr.evaluation import correct


def products(items,rows,compared,refs):
    sides={(r["qid"],r["arm"]):r for r in rows}
    cases=[]
    for item in items:
        qid=item["qid"]
        case=dict(position=item["position"],qid=qid,seed=item["seed"],first=item["order"][0],reference=refs.get(qid),
                  complete=qid in compared)
        for a in ARMS:
            side=sides.get((qid,a))
            case[a+"_answer"]=side["answer"] if side else None
            case[a+"_correct"]=correct(side["answer"],refs[qid]) if side else None
            for field in ("input_tokens","output_tokens","resident_ns","batches"):
                case[a+"_"+field]=side[field] if side else None
        case["same_answer"]=(case["pair_start_answer"]==case["four_first_answer"]) if case["complete"] else None
        case["same_common_text"]=compared[qid]["same_text"] if case["complete"] else None
        case["same_common_votes"]=compared[qid]["same_votes"] if case["complete"] else None
        cases.append(case)
    complete=[q for q in cases if q["complete"]]
    arms={}
    for a in ARMS:
        physical=[r for r in rows if r["arm"]==a]
        arms[a]=dict(correct=sum(q[a+"_correct"] for q in complete),abstentions=sum(r["answer"] is None for r in physical),
                     stops=dict(Counter(r["reason"] for r in physical)),
                     means={k:(mean(r[k] for r in physical) if physical else None)
                            for k in ("input_tokens","output_tokens","tokens","batches","resident_ns","decision_ns")})
    summary=dict(scheduled=len(items),complete=len(complete),policies=arms,answers_same=sum(q["same_answer"] for q in complete),
                 two_only_correct=sum(q["pair_start_correct"] and not q["four_first_correct"] for q in complete),
                 four_only_correct=sum(q["four_first_correct"] and not q["pair_start_correct"] for q in complete),
                 same_common_text=sum(q["same_common_text"] for q in complete),
                 same_common_votes=sum(q["same_common_votes"] for q in complete),
                 token_saving_fraction=(1-arms["pair_start"]["means"]["tokens"]/arms["four_first"]["means"]["tokens"]) if complete else None)
    return {"questions.csv":table_bytes(cases),"summary.json":encoded(summary),"references.json":encoded(refs)}
