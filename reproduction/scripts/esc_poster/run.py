"""Portable excerpts from scripts/esc_poster/run.py. Original functions retain their registered bodies."""
import csv, json
from io import StringIO
import release_io as archived
from release_io import SAMPLING, read, compress
from scripts.checker_audit.packet import encoded, sha
from scripts.esc_poster.mechanism import diagnostics
from scripts.esc_poster.metrics import summarize
from scripts.topology_stop.audit import check
C = read(SAMPLING / "settings.json")
OLD = SAMPLING / "previous-comparison"


def csv_bytes(rows):
    fields=list(dict.fromkeys(k for r in rows for k in r))
    stream=StringIO(newline="")
    writer=csv.DictWriter(stream,fieldnames=fields,lineterminator="\n")
    writer.writeheader()
    for r in rows:
        writer.writerow({k:json.dumps(v,separators=(",",":")) if isinstance(v,(list,dict)) else v for k,v in r.items()})
    return stream.getvalue().encode()


def score(rows,lock):
    # This is the only evaluation-key access in the study, after both committed locks.
    with archived.archive("evaluation") as get:
        refs=get("assets/data/labels.json.gz")
    cases,strata,windows,invalids,audit=diagnostics(rows,refs)
    policies,pairs=summarize(rows,refs,lock["mixture"],C["bootstrap_draws"],C["bootstrap_seed"],strata,cases)
    ref_file=OLD/"transfer-policies.csv"
    check(sha(ref_file.read_bytes())==read(OLD/"verification.json")["products"][ref_file.name],"Prior score table changed")
    previous={r["qid"]:r for r in csv.DictReader(StringIO(ref_file.read_text())) if r["policy"]=="beta"}
    for case in (r for r in cases if r["policy"]=="beta"):
        old=previous[case["qid"]]
        check((old["answer"] or None)==case["answer"] and (old["correct"] in ("True","1"))==case["correct"] and
              int(old["calls"])==case["samples"] and int(old["tokens"])==case["tokens"] and
              int(old["input_tokens"])==case["input_tokens"] and int(old["output_tokens"])==case["output_tokens"] and
              old["reason"]==case["stop"] and old["round_sizes"]==case["rounds"],"Prior per-question AC score differs")
    check(len(previous)==len(rows),"Missing historical AC score")
    prior_summary=read(OLD/"summary.json")["transfer"]["policies"]["beta"]
    ac=next(r for r in policies if r["method"]=="beta")
    check(ac["accuracy_count"]==prior_summary["correct"] and
          abs(ac["mean_tokens"]-prior_summary["total_tokens"]/len(rows))<1e-12,
          "Historical AC scores or token total differ")
    old_casefile=OLD/"transfer-questions.csv"
    check(sha(old_casefile.read_bytes())==read(OLD/"verification.json")["products"][old_casefile.name],
          "Prior evaluation reference data changed")
    archived_refs={r["qid"]:r["reference"] for r in csv.DictReader(StringIO(old_casefile.read_text()))}
    check(refs==archived_refs,"Reference keys differ from historical scores")
    # Check the aggregated historical row after verifying every unscored decision/cost.
    audit["adaptive_consistency"]=dict(historical_score_table_sha256=sha(ref_file.read_bytes()),calibration_verified=C["calibration_requests"],
        evaluation_verified=len(rows),accuracy_reproduced=True,reported_total_tokens=prior_summary["total_tokens"],
        posterior="Exact Beta integral using top two valid counts with unit pseudocounts, strict > 19/20")
    summary=dict(n=len(rows),policies=policies,groups=audit["first_pair"],mixture=lock["mixture"],
                 bootstrap_draws=C["bootstrap_draws"],bootstrap_seed=C["bootstrap_seed"])
    return {"summary.json":encoded(summary),"policies.csv":csv_bytes(policies),"paired.csv":csv_bytes(pairs),
            "strata.csv":csv_bytes(strata),"cases.csv.gz":compress(csv_bytes(cases)),
            "windows.csv.gz":compress(csv_bytes(windows)),"invalid-candidates.csv.gz":compress(csv_bytes(invalids)),
            "audit.json":encoded(audit)}
