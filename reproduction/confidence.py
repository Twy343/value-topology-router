"""Score tie-breaking controls with a paired, question-level bootstrap."""
from collections import Counter
import math

import numpy as np

from confidence_policy import C, METHODS, marginal, predict
from release_io import ROOT, read, compare as check_file
from scripts.checker_audit.packet import encoded
from scripts.topology_stop.audit import check
from stopping import bootstrap, csv_file, interval_fields

DATA = ROOT / "results/confidence"


def null_tail(probs, observed):
    """Independent draws over fixed per-request distributions. No question sampling assumption."""
    law = np.array([1.])
    for p in probs:
        law = np.convolve(law, [1-p, p])
    check(abs(law.sum()-1) < 1e-12, "Null mass")
    return float(law[observed:].sum())


def paired(triples, key):
    total = sum(n for _, _, n in triples)
    avg = lambda f: sum(n for a, b, n in triples if f(a, b))/total
    return dict(accuracy=avg(lambda a, b: b == key), main=avg(lambda a, b: a == key),
                gain=avg(lambda a, b: a == key and b != key), loss=avg(lambda a, b: a != key and b == key),
                same=avg(lambda a, b: a == b), missing=avg(lambda a, b: b is None))


def summary(rows, keys, weights, mode, method, subset):
    idx = [i for i, r in enumerate(rows) if subset == "panel" or r["tied"]]
    if not idx:
        return None
    sub = [rows[i] for i in idx]
    field = [paired(r[mode][method], keys[r["qid"]]) for r in sub]
    cols = {k: np.array([f[k] for f in field]) for k in field[0]}
    cols["delta"] = cols["gain"]-cols["loss"]
    check(np.allclose(cols["main"]-cols["accuracy"], cols["delta"]), "Paired identity")
    w = weights[:, idx]
    den = w.sum(axis=1)
    ok = den > 0
    dat = np.column_stack(list(cols.values()))
    simulated = (w[ok] @ dat)/den[ok, None]
    ci = np.quantile(simulated, [.025, .975], axis=0)
    intervals = {k+suffix: round(float(x), 10) for i, k in enumerate(cols)
                 for suffix, x in zip(("", "_lo", "_hi"), (dat[:, i].mean(), *ci[:, i]))}
    tail = None
    if mode == "recorded" and method in ("uniform", "shuffle"):
        tail = null_tail(cols["accuracy"], int(round(cols["main"].sum())))
    return dict(panel=rows[0]["panel"], mode=mode, subset=subset, method=method, n=len(idx),
                questions=len({r["qid"] for r in sub}), correct=round(float(cols["accuracy"].sum()), 10),
                confidence_correct=round(float(cols["main"].sum()), 10),
                gains=round(float(cols["gain"].sum()), 10), losses=round(float(cols["loss"].sum()), 10),
                agreement=round(float(cols["same"].sum()), 10), feasible_draws=int(ok.sum()), null_tail=tail,
                **intervals)


def diagnostics(rows, keys, weights):
    def same_law(r):
        a, b = (marginal(r["recorded"][m]) for m in ("uniform", "shuffle"))
        return all(a[v]*b.total() == b[v]*a.total() for v in set(a) | set(b))

    tied = [r for r in rows if r["tied"]]
    extract = lambda field: [r[field] for r in rows]
    costs = {k: extract(k) for k in ("tokens", "issued_tokens", "input_tokens", "output_tokens", "samples",
                                        "issued_samples", "all_positions", "tie_positions")}
    accuracy = lambda r, m: r["original"][m] == keys[r["qid"]]
    by_question = Counter()
    changes = []
    for r in rows:
        a, b = r["original"]["confidence"], r["original"]["earliest"]
        if a != b:
            effect = int(accuracy(r, "confidence"))-int(accuracy(r, "earliest"))
            by_question[r["qid"]] += effect
            changes.append(dict(qid=r["qid"], seed=r["seed"], effect=effect, stress=r["stress_sensitive"],
                                resegmented=r["resegmented"]))
    changed_ids = {v["qid"] for v in changes}
    return dict(visits=len(rows), questions=len({r["qid"] for r in rows}), orders=sum(extract("orders")),
                assignments=sum(extract("assignments")), ties=len(tied), tie_questions=len({r["qid"] for r in tied}),
                correct_among_leaders=sum(keys[r["qid"]] in r["leaders"] for r in tied),
                missing=sum(not r["leaders"] for r in rows), leader_counts=dict(Counter(len(r["leaders"]) for r in tied)),
                changes=changes, distinct_changes=len(changed_ids), both_seeds_changed=len(changes)-len(changed_ids),
                net_by_question=dict(Counter(by_question.values())),
                repeated_gain=sum(v == 2 for v in by_question.values()), repeated_loss=sum(v == -2 for v in by_question.values()),
                full_disagreements=sum(r["original"]["full"] != r["original"]["confidence"] for r in rows),
                stress_sensitive=sum(extract("stress_sensitive")), resegmented=sum(extract("resegmented")),
                excluding_resegmented={m: sum(accuracy(r, m) for r in rows if not r["resegmented"])
                                       for m in ("confidence", "earliest", "full")},
                order_changes={m: sum(len({b for _, b, _ in r["all_orders"][m]}) > 1 for r in rows)
                               for m in ("confidence", "earliest", "shortest", "median", "full")},
                random_laws_differ=sum(not same_law(r) for r in rows),
                costs=interval_fields(weights, costs))


def report(rows, keys):
    tables, seeds, checks = [], [], {}
    for panel in sorted({r["panel"] for r in rows}):
        sub = [r for r in rows if r["panel"] == panel]
        w = bootstrap(sub)
        checks[panel] = diagnostics(sub, keys, w)
        for mode in ("recorded", "all_orders"):
            for subset in ("panel", "ties"):
                for method in METHODS:
                    stats = summary(sub, keys, w, mode, method, subset)
                    if stats:
                        tables.append(stats)
        if panel != "gsm":
            for seed in C["seeds"]:
                group = [r for r in sub if r["seed"] == seed]
                for method in METHODS:
                    values = [paired(r["recorded"][method], keys[r["qid"]]) for r in group]
                    seeds.append(dict(panel=panel, seed=seed, method=method, n=len(group),
                                      ties=sum(r["tied"] for r in group),
                                      **{k: round(math.fsum(v[k] for v in values), 10) for k in values[0]}))
    return {"comparisons.csv": csv_file(tables), "seeds.csv": csv_file(seeds), "diagnostics.json": encoded(checks)}


def stressed(row, eps):
    chosen = row["original"]["confidence"]
    if not row["tied"]:
        return chosen
    scores = {}
    for v in row["leaders"]:
        shifted = (min(1., max(0., p + (-eps if v == chosen else eps)))
                   for slot, p in zip(row["slots"], row["probabilities"], strict=True) if slot[0] == v)
        scores[v] = math.fsum(math.exp(p/C["temperature"]) for p in shifted)
    winners = [v for v, score in scores.items() if score == max(scores.values())]
    check((winners != [chosen]) == row["stress_sensitive"], "Different stress flag")
    return next(slot[0] for slot in row["slots"] if slot[0] in winners)


def inputs(branch):
    if branch == "controls":
        folder = ROOT / "results/stopping"
        rows = [r for r in read(folder / "streams.json.gz") if r["split"] == "evaluation"]
    else:
        folder = DATA
        rows = read(DATA / "native.json.gz")
        batches = [s for s in read(ROOT / "results/amc-width/streams.json.gz") if s["samples"] == 4]
        for row, sample in zip(rows, batches, strict=True):
            check((row["qid"], row["seed"], row["prompt"]) ==
                  (sample["qid"], sample["seed"], sample["prompt_tokens"]), "Request identity")
            check([s[:3] for s in row["slots"]] ==
                  [[c["answer"], c["finish"], c["output_tokens"]] for c in sample["waves"][0]["candidates"]],
                  "Four-candidate stream mismatch")
    return rows, read(folder / "scores.json.gz")


def replay():
    coverage = set()
    sensitivity = read(DATA / "sensitivity.json")
    for branch in ("controls", "replication"):
        streams, scores = inputs(branch)
        eps = C["epsilon"][branch]
        rows = []
        for r in streams:
            panel = {"amc": "numina", "gsm": "gsm", None: "native"}[r.get("domain")]
            start = r["offset"]
            row = predict(r, panel, scores[start:start + len(r["slots"])], eps)
            rows.append(row)
        changed = [stressed(r, eps) for r in rows]
        if branch == "controls":
            keys = read(ROOT / "results/stopping/evaluation-keys.json.gz")
        else:
            keys = {k: v["reference"] for k, v in read(ROOT / "results/amc-width/references.json").items()}
        check(coverage.isdisjoint(keys) and set(keys) == {r["qid"] for r in rows}, "Question overlap or coverage")
        coverage.update(keys)
        for suffix, data in report(rows, keys).items():
            check_file(DATA / (branch + "-" + suffix), data)
        for panel in {r["panel"] for r in rows}:
            original = sensitivity[panel]
            pairs = [(r, a) for r, a in zip(rows, changed, strict=True) if r["panel"] == panel]
            check(sum(a == keys[r["qid"]] for r, a in pairs) == original["stressed_correct"]
                  and sum(a != r["original"]["confidence"] for r, a in pairs) == original["changed_answers"],
                  "Numerical sensitivity")
            correct_leaders = {r["qid"] for r, _ in pairs if r["tied"] and keys[r["qid"]] in r["leaders"]}
            check(len(correct_leaders) == original["correct_leader_questions"], "Correct tie coverage")
    print("Confidence: 588 requests, all tied-leader controls, order averages and numerical checks verified.")
