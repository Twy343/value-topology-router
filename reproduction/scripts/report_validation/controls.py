"""Portable excerpts from scripts/report_validation/controls.py. Original functions retain their registered bodies."""
import json
from fractions import Fraction
from pathlib import Path
import numpy as np
from scripts.checker_audit.packet import sha
from scripts.report_validation.transfer import ARMS, OUT, C, PREDICTIONS
from scripts.topology_stop.audit import check
from scripts.vote_stop.common import table_bytes
from vtr.evaluation import correct
from release_io import read as contents, verify_file as committed, compare as keep, validation_input as pinned, validation_json as save
MODEL = OUT / "control-decisions.json"
SOURCES = (C["primary_source"], C["sensitivity_source"])


def cutoff(by_question):
    target = sum(x["pair_start"] for x in by_question)
    lengths = sorted({x["length"] for x in by_question}, reverse=True)
    candidates = [lengths[0]+1] + lengths
    def distance(t):
        cost = sum(x["four_first"] if x["length"]>=t else x["fixed_two"] for x in by_question)
        return abs(cost-target)
    return min(candidates, key=distance)


def cost_mix(rows):
    remaining = sum(r["pair_start"] - r["fixed_two"] for r in rows)
    possible = sum(r["four_first"] - r["fixed_two"] for r in rows)
    check(possible>0 and 0<=remaining<=possible, "Matched random probability outside [0,1]")
    return Fraction(remaining, possible)


def score():
    committed(MODEL)
    d=json.loads(MODEL.read_bytes())
    check(sha(PREDICTIONS.read_bytes())==d["prediction_sha256"], "Changed candidate prefix")
    rows=contents(PREDICTIONS)
    refs=json.loads(pinned(Path(C["live_archive"])/"references.json").read_bytes())
    table=[]
    summary={}
    for j,source in enumerate(SOURCES):
        items=[]
        for r in rows:
            arms=r["streams"][source]["policies"]
            if not all(arms[a] is not None for a in ARMS):
                continue
            qid=r["qid"]
            items.append((qid,arms,refs[qid]))
        two = np.array([correct(a["pair_start"]["answer"],ref) for _,a,ref in items], dtype=float)
        costs = np.array([[a[k]["tokens"] for k in ("fixed_two","four_first")] for _,a,ref in items])
        scores = np.array([[correct(a[k]["answer"],ref) for k in ("fixed_two","four_first")] for _,a,ref in items], dtype=float)
        rng=np.random.default_rng(6172903+j)
        idx=rng.integers(len(items),size=(C["replicates"],len(items)))
        summary[source]={}
        for method,p in (("prompt_length", np.array([d["length_decisions"][q] for q,_,_ in items])),
                         ("calibrated_random",float(Fraction(*d["calibrated_probability"]))),
                         ("panel_cost_matched_random",float(Fraction(*d["matched_probabilities"][source])))):
            expected=(1-p)*scores[:,0]+p*scores[:,1]
            tokens=(1-p)*costs[:,0]+p*costs[:,1]
            delta=two-expected
            s=dict(n=len(items), mean_tokens=float(tokens.mean()), expected_correct=float(expected.sum()),
                   two_first_correct=int(two.sum()), expected_four_rate=float(np.mean(p)), two_first_minus_control_pp=float(100*delta.mean()),
                   conditional_bootstrap95_pp=np.quantile(100*delta[idx].mean(axis=1),[.025,.975]).tolist())
            if method=="prompt_length":
                s.update(gains=int((delta>0).sum()),losses=int((delta<0).sum()))
            if method=="panel_cost_matched_random":
                check(abs(sum(tokens)-sum(a["pair_start"]["tokens"] for _,a,_ in items))<1e-6,"Expected cost differs")
            summary[source][method]=s
            for (qid,_,_),answer,cost in zip(items,expected,tokens,strict=True):
                table.append(dict(qid=qid,source=source,allocation=method,expected_correct=float(answer),expected_tokens=float(cost)))
    save("controls.json",summary)
    keep(OUT/"controls.csv",table_bytes(table))
