"""Check every physical wave, cutoff, input and timing before opening references."""
from itertools import groupby
import math

from scripts.checker_audit.packet import sha
from scripts.pair_live.policy import execute
from scripts.pair_live.study import C
from scripts.pair_start.policy import audit_prefix
from scripts.sampling_router.study import RecordedEngine
from scripts.topology_stop.audit import check
from vtr.evaluation import parse_answer
from vtr.prompts import SOLVE


def common(left, right):
    a, b = left["calls"], right["calls"]
    inputs = ("kind","prompt","seed","max_tokens","prompt_tokens")
    all_text = all_votes = True
    different_text = different_votes = 0
    for x, y in zip(a,b):
        check(all(x[k] == y[k] for k in inputs), "Paired candidate inputs or seeds differ")
        text_changed = x["text"] != y["text"]
        vote_changed = parse_answer(x["text"]) != parse_answer(y["text"])
        different_text += text_changed
        different_votes += vote_changed
        all_text &= not text_changed
        all_votes &= not vote_changed
    return dict(candidates=min(len(a),len(b)), same_text=all_text, same_votes=all_votes,
                text_differences=different_text, vote_differences=different_votes)


def project(raw, b, items, qs, bound, replay=False):
    rows, paired, seen_ids = [], {}, set()
    check(len(raw) <= 2*len(items), "Too many physical requests")
    for i, row in enumerate(raw):
        pair, q = items[i//2], qs[i//2]
        arm, calls = pair["order"][i%2], row["calls"]
        check((row["index"],row["qid"],row["arm"],row["seed"],row["binding"],row["model_revision"]) ==
              (i,q["qid"],arm,pair["seed"],bound,b["model_revision"]) and calls and row["job"].isdecimal()
              and row["source_revision"] and row["node"], "Recorded request identity differs")
        groups = [list(g) for _,g in groupby(calls,key=lambda c:c["batch_id"])]
        batch_seconds = 0.
        pos = 0
        for g in groups:
            bid, sec = g[0]["batch_id"], g[0]["batch_latency_seconds"]
            check(bid not in seen_ids and sec > 0 and math.isfinite(sec), "Reused or invalid physical batch")
            seen_ids.add(bid)
            batch_seconds += sec
            for c in g:
                expected_seed = int(sha(f"{pair['seed']}/{pos}".encode())[:8],16) % 2**31
                check(c["seed"] == expected_seed and c["kind"] == "answer" and c["prompt"] == SOLVE.format(question=q["question"])
                      and c["batch_size"] == len(g) and c["batch_latency_seconds"] == sec and c["prompt_tokens"] == q["prompt_tokens"]
                      and c["max_tokens"] == b["answer_tokens"] and 0 <= c["output_tokens"] <= c["max_tokens"]
                      and c["finish_reason"] in ("length","stop") and c["prompt_tokens"]+c["max_tokens"] <= b["max_model_len"],
                      "Candidate fields differ")
                pos += 1
        rounds = [len(g) for g in groups]
        inp, out = sum(c["prompt_tokens"] for c in calls), sum(c["output_tokens"] for c in calls)
        summary = dict(answer=row["answer"], reason=row["reason"], calls=len(calls), rounds=rounds,
                       input_tokens=inp, output_tokens=out, tokens=row["tokens"])
        audit_prefix(calls, summary, dict(b, margin=C["margin"]), arm)
        resident = row["resident_ns"]
        check(row["batches"] == len(groups) and inp+out == row["tokens"] <= b["token_budget"] and
              resident == row["end_ns"]-row["start_ns"] and 0 <= row["decision_ns"] <= resident and
              0 < batch_seconds <= resident/1e9+1e-6, "Request boundaries or physical cost differ")
        if replay:
            engine = RecordedEngine(groups)
            other = execute(engine,b,pair,q,arm,C["margin"])
            check(engine.n == len(calls) and all(other[k] == row[k] for k in ("answer","calls","tokens","reason","batches")),
                  "Streaming replay differs")
        rows.append(dict(qid=q["qid"], index=i, arm=arm, seed=pair["seed"], **summary, batches=len(groups),
                         resident_ns=resident, decision_ns=row["decision_ns"], batch_ns=round(batch_seconds*1e9),
                         job=row["job"], node=row["node"], source_revision=row["source_revision"]))
        if i and row["job"] == raw[i-1]["job"]:
            check(row["start_ns"] >= raw[i-1]["end_ns"], "Overlapping requests")
        if i%2:
            check(raw[i-1]["job"] == row["job"] and raw[i-1]["node"] == row["node"], "Unmatched hardware")
            paired[q["qid"]] = common(raw[i-1],row)
    return rows, paired
