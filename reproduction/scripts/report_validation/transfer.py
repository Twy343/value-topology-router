"""Portable excerpts from scripts/report_validation/transfer.py. Original functions retain their registered bodies."""
import json
from pathlib import Path
import numpy as np
from scripts.pair_live.policy import POLICIES
from scripts.pair_start.policy import CandidateStream, audit_prefix, run
from scripts.report_validation.sizing import wilson
from scripts.checker_audit.packet import sha
from scripts.topology_stop.audit import check
from scripts.vote_stop.common import table_bytes
from vtr.evaluation import correct
from release_io import VALIDATION as OUT, read, read as contents, verify_file as committed, compare as keep, validation_input as pinned, validation_json as save
C = read(OUT / "settings.json")
LOCK = OUT / "prediction-lock.json"
PREDICTIONS = OUT / "predictions.json.gz"


ARMS = ("pair_start", "four_first", "fixed_two")


class MissingSuffix(Exception):
    """Only an unavailable continuation censors a counterfactual."""


class TruncatedStream(CandidateStream):
    def __init__(self, calls):
        super().__init__(calls)
        self.available = len(calls)

    def generate(self, requests, temperature=None):
        if len(requests) > self.available:
            if self.available:
                super().generate(requests[:self.available], temperature)
            raise MissingSuffix
        selected = super().generate(requests, temperature)
        self.available -= len(selected)
        return selected


def replay(calls, question, seed, config, arm):
    if arm == "fixed_two":
        check(len(calls) >= 2, "The archive must supply its physical first two candidates")
        outcome = run(calls, question, seed, config, arm)
    else:
        engine = TruncatedStream(calls)
        try:
            row = POLICIES[arm](engine, question, config, seed, config["margin"])
        except MissingSuffix:
            return None
        inputs = sum(c["prompt_tokens"] for c in row["calls"])
        outcome = dict(answer=row["answer"], reason=row["reason"], rounds=engine.round_sizes,
                       calls=len(row["calls"]), input_tokens=inputs, output_tokens=row["tokens"]-inputs,
                       tokens=row["tokens"])
    audit_prefix(calls, outcome, config, arm)
    return outcome


def difference_bounds(rows, a, b):
    known = [(x[a],x[b]) for x in rows if x[a] is not None and x[b] is not None]
    different = sum(left["answer"] != right["answer"] for left,right in known)
    missing = len(rows) - len(known)
    return dict(total=len(rows), identified=len(known), same=len(known)-different, different=different, missing=missing,
                disagreement_bounds=[different/len(rows),(different+missing)/len(rows)],
                disagreement_wilson95=wilson(different,len(rows)) if not missing else None)


def summarize(rows, refs, seed):
    pair, four = "pair_start", "four_first"
    metrics = difference_bounds(rows,pair,four)
    identified = [(r[pair],r[four],ref) for r,ref in zip(rows, refs, strict=True)
                  if r[pair] is not None and r[four] is not None]
    metrics["policies"] = {}
    for arm in ARMS:
        observed = [(r[arm],ref) for r,ref in zip(rows,refs,strict=True) if r[arm] is not None]
        n = len(observed)
        metrics["policies"][arm] = dict(identified=n, correct=sum(correct(x["answer"],ref) for x,ref in observed),
            abstentions=sum(x["answer"] is None for x,ref in observed),
            extra_rounds=sum(len(x["rounds"])>1 for x,ref in observed),
            input_tokens=sum(x["input_tokens"] for x,ref in observed),
            output_tokens=sum(x["output_tokens"] for x,ref in observed))
    if identified:
        cost = np.array([[a["tokens"],b["tokens"]] for a,b,_ in identified])
        rng = np.random.default_rng(seed)
        sample_sums = cost[rng.integers(len(cost),size=(C["replicates"],len(cost)))].sum(axis=1)
        for arm,other in ((pair,four),(pair,"fixed_two")):
            common = [(r[arm]["answer"],r[other]["answer"],ref) for r,ref in zip(rows,refs,strict=True)
                      if r[arm] is not None and r[other] is not None]
            metrics["accuracy_vs_"+other] = dict(n=len(common),
                gains=sum(correct(a,ref) and not correct(b,ref) for a,b,ref in common),
                losses=sum(correct(b,ref) and not correct(a,ref) for a,b,ref in common))
        metrics["tokens_per_identified_pair"] = dict(two=float(cost[:,0].mean()), four=float(cost[:,1].mean()),
            fraction_saved=float(1-cost[:,0].sum()/cost[:,1].sum()),
            bootstrap95=np.quantile(1-sample_sums[:,0]/sample_sums[:,1],[.025,.975]).tolist())
    return metrics


def score():
    committed(LOCK)
    committed(PREDICTIONS)
    seal = json.loads(LOCK.read_bytes())
    check(sha(PREDICTIONS.read_bytes()) == seal["predictions_sha256"], "Predictions changed after lock")
    rows = contents(PREDICTIONS)
    key = json.loads(pinned(Path(C["live_archive"])/"references.json").read_bytes())
    check(set(key) == {r["qid"] for r in rows}, "Incorrect reference panel")
    refs = [key[r["qid"]] for r in rows]
    sources = (C["primary_source"],C["sensitivity_source"])
    summary = {s:summarize([r["streams"][s]["policies"] for r in rows],refs,C["token_interval_seed"]+j)
               for j,s in enumerate(sources)}
    cross = [{s:r["streams"][s]["policies"]["pair_start"] for s in sources} for r in rows]
    summary["across_streams_two_first"] = difference_bounds(cross, *sources)
    summary["prediction_sha256"] = seal["predictions_sha256"]
    save("transfer.json", summary)
    table = []
    for row,ref in zip(rows,refs,strict=True):
        for s in sources:
            for arm,outcome in row["streams"][s]["policies"].items():
                r = outcome or {}
                table.append(dict(qid=row["qid"], seed=row["seed"], source=s, policy=arm, identified=outcome is not None,
                    answer=r.get("answer"), reference=ref, correct=correct(r.get("answer"),ref) if outcome else None,
                    reason=r.get("reason"), rounds="/".join(map(str,r.get("rounds",[]))), inputs=r.get("input_tokens"),
                    outputs=r.get("output_tokens"), tokens=r.get("tokens")))
    keep(OUT/"replay.csv",table_bytes(table))
    print("Primary reconstructed pairs:", summary[sources[0]]["identified"])
