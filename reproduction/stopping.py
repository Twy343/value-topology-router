"""Replay calibration, sample accounting and stopping rules on the original ordered streams."""
from bisect import bisect_left
from collections import Counter
import csv
from io import StringIO
from itertools import accumulate

import numpy as np

from release_io import ROOT, read, compare as check_file
from scripts.sampling_router.policy import observe
from scripts.topology_stop.audit import check
from scripts.vote_stop.policy import VoteState, future_votes
from stopping_policy import (C, COUNT, METHODS, WEIGHTED, bayesian, calibrate_gate, cisc, count_rules,
                             empirical_prior, reasc)

DATA = ROOT / "results/stopping"
POLICIES = ("full", "first_batch", "margin")


def engine(domain):
    return {**C["domains"][domain], **C["archive_settings"]}


def two_first(votes, costs, prompt, engine):
    """Use the recorded votes with the original bounded two-first batch sizes."""
    state = VoteState()
    cap, budget, width = (engine[k] for k in ("answer_tokens", "token_budget", "width_max"))
    while state.seen < width:
        n = state.seen
        target = 2 if n < 2 else 4 if n < 4 else n + engine["max_num_seqs"]
        count = min(target - n, width - n, (budget - costs[n]) // (prompt + cap))
        if count == 0:
            break
        check(n + count <= len(votes), "Two-first requested an absent archive slot")
        for v in votes[n:n+count]:
            state.add(v)
        if state.seen == 2 and votes[0] is not None and votes[0] == votes[1]:
            return state.seen, state.winner(), "pair_agreement"
        upper = future_votes(budget - costs[state.seen], prompt, cap, width - state.seen)
        if state.seen >= 4:
            reason = observe(state, upper).stop(engine["margin"])
            if reason:
                return state.seen, state.winner(), reason
        if upper == 0:
            break
    return state.seen, state.winner(), "exhausted"


def choose(row, engine, threshold):
    votes = VoteState()
    prompt = row["prompt_tokens"]
    outputs = 0
    seconds = 0.0
    choices = {}
    upper = engine["width_max"]
    for i, batch in enumerate(row["batches"], 1):
        remaining = engine["token_budget"] - votes.seen * prompt - outputs
        admitted = min(engine["max_num_seqs"], engine["width_max"] - votes.seen,
                       remaining // (prompt + engine["answer_tokens"]))
        group = batch["candidates"]
        check(len(group) == admitted and admitted > 0, "Batch differs from native admission")
        for answer, _, length in group:
            votes.add(answer)
            outputs += length
        inputs = votes.seen * prompt
        seconds += batch["seconds"]
        upper = future_votes(engine["token_budget"] - inputs - outputs, prompt, engine["answer_tokens"],
                             engine["width_max"] - votes.seen)
        state = observe(votes, upper)
        prefix = dict(answer=state.winner, batches=i, samples=votes.seen, input_tokens=inputs,
                      output_tokens=outputs, tokens=inputs+outputs, batch_seconds=seconds)
        if i == 1:
            choices["first_batch"] = prefix
        reason = state.stop(threshold)
        if reason and "margin" not in choices:
            choices["margin"] = dict(prefix, reason=reason)
        choices["full"] = prefix
    check(upper == 0 and set(choices) == set(POLICIES), "Truncated or empty archived strategy")
    return dict(key=row["key"], policies=choices)


def voting(row):
    return [slot[0] for slot in row["slots"]]


def segment(row, scores):
    return scores[row["offset"]:row["offset"]+len(row["slots"])]


def priors(rows):
    return {d: empirical_prior(voting(r) for r in rows if r["domain"] == d and r["split"] == "calibration")
            for d in C["domains"]}


def margin(row, cfg):
    batches = []
    start = 0
    for end in row["ends"]:
        # The stopping logic never uses latency. No replay times are inferred here.
        batches.append(dict(candidates=[s[:3] for s in row["slots"][start:end]], seconds=0.))
        start = end
    trace = dict(batches=batches, key=row["qid"], prompt_tokens=row["prompt"])
    d = choose(trace, cfg, cfg["margin"])["policies"]["margin"]
    return d["samples"], d["answer"], d["reason"]


def account(row, decisions):
    out = {}
    p = row["prompt"]
    costs = [0, *accumulate(p+s[2] for s in row["slots"])]
    rescore = [0, *accumulate(p+s[3] for s in row["slots"])]
    votes = voting(row)
    for name, (n, answer, reason) in decisions.items():
        check(0 < n <= len(votes) and (answer in votes[:n] if answer is not None else
              all(v is None for v in votes[:n])), "Unobserved or missing answer")
        issued = row["ends"][bisect_left(row["ends"], n)]
        out[name] = dict(answer=answer, reason=reason, samples=n, issued_samples=issued, tokens=costs[n],
                         issued_tokens=costs[issued], input_tokens=p*n, output_tokens=costs[n]-p*n,
                         issued_input_tokens=p*issued, issued_output_tokens=costs[issued]-p*issued,
                         score_positions=rescore[n] if name in WEIGHTED else 0,
                         exhausted=n == len(votes), issued_exhausted=issued == len(votes),
                         invalid=votes[:n].count(None))
    return out


def key(row):
    return {k: row[k] for k in ("domain", "qid", "seed", "band", "offset")}


def weighted_predictions(rows, scores, params):
    output = []
    for r in rows:
        if r["split"] != "evaluation":
            continue
        fit = params[r["domain"]]
        votes, sub = voting(r), segment(r, scores)
        ds = {f"cisc{b}": cisc(votes, sub, fit["temperature"], b) for b in (2, 5)}
        ds["reasc"] = reasc(votes, sub, fit["reasc"])
        output.append(dict(key(r), policies=account(r, ds)))
    return output


def fit(rows, scores, refs):
    result = {}
    for d in C["domains"]:
        sub = [r for r in rows if r["domain"] == d and r["split"] == "calibration"]
        check(len(sub) == C["domains"][d]["calibration"], "Unexpected calibration panel")
        first = [(segment(r, scores)[0][1], voting(r)[0] == refs[r["qid"]]) for r in sub]
        grid = []
        for t in C["cisc_grid"]:
            right = sum(cisc(voting(r), segment(r, scores), t, C["cisc_budget"])[1] == refs[r["qid"]]
                        for r in sub)
            grid.append([right, t])
        result[d] = dict(n=len(sub), grid=grid, temperature=max(grid)[1], reasc=calibrate_gate(first))
    return result


def csv_file(rows):
    stream = StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode()


def bootstrap(rows):
    """Weights on individual requests. Seeds for one question share every draw count."""
    bands, indices = {}, {}
    for r in rows:
        q = r["qid"]
        check(bands.setdefault(q, r["band"]) == r["band"], "Question changes bands")
    for i, q in enumerate(sorted(bands)):
        indices[q] = i
    rng = np.random.default_rng(C["bootstrap_seed"])
    draws = C["bootstrap_draws"]
    weights = np.zeros((draws, len(indices)), dtype=np.float64)
    for band in sorted(set(bands.values())):
        group = [indices[q] for q, b in bands.items() if b == band]
        weights[:, group] = rng.multinomial(len(group), np.full(len(group), 1/len(group)), draws)
    weights = weights[:, [indices[r["qid"]] for r in rows]]
    check(np.all(weights.sum(axis=1) == len(rows)), "Cluster weights")
    return weights


def interval_fields(weights, fields):
    values = np.column_stack(list(fields.values())).astype(np.float64)
    means = values.mean(axis=0)
    sample = weights@values / len(values)
    lo, hi = np.quantile(sample, [.025, .975], axis=0)
    return {k+suffix: round(float(v), 8) for k, m, a, b in zip(fields, means, lo, hi)
            for suffix, v in (("", m), ("_lo", a), ("_hi", b))}


def grouping(votes):
    if len(votes) < 2:
        return "short"
    a, b = votes[:2]
    if a is None and b is None:
        return "both_missing"
    if a is None or b is None:
        return "one_missing"
    return "valid_agreement" if a == b else "valid_conflict"


def unpack(rows, predictions, refs):
    source = {r["offset"]: r for r in rows if r["split"] == "evaluation"}
    result = []
    for r in predictions:
        stream = source.pop(r["offset"])
        votes = [s[0] for s in stream["slots"]]
        key = refs[r["qid"]]
        changed = [s[2]-s[3] != int(s[1] == "stop") for s in stream["slots"]]
        base = dict(domain=r["domain"], qid=r["qid"], band=r["band"], seed=r["seed"],
                    reference=key, opening=grouping(votes), has_resegmentation=any(changed))
        cases = {}
        for name, p in r["policies"].items():
            n = p["samples"]
            cases[name] = dict(p, correct=p["answer"] == key, missing=p["answer"] is None,
                               resegmented_consulted=any(changed[:n]), same_full=p["answer"] == r["policies"]["full"]["answer"],
                               overrun=p["issued_tokens"]-p["tokens"], total_positions=p["tokens"]+p["score_positions"],
                               total_issued_positions=p["issued_tokens"]+p["score_positions"])
        result.append(dict(base, cases=cases))
    check(not source, "Unscored stream")
    return result


def compare(rows, name, ref, domain, weights):
    a = [r["cases"][name] for r in rows]
    b = [r["cases"][ref] for r in rows]
    gains = [int(x["correct"] and not y["correct"]) for x, y in zip(a, b)]
    losses = [int(y["correct"] and not x["correct"]) for x, y in zip(a, b)]
    agree = [x["answer"] == y["answer"] for x, y in zip(a, b)]
    fields = {field: [x[field]-y[field] for x, y in zip(a, b)] for field in
              ("correct", "samples", "tokens", "issued_tokens", "total_positions", "total_issued_positions")}
    fields.update(agreement=agree, gain_rate=gains, loss_rate=losses)
    return dict(domain=domain, method=name, reference=ref, n=len(rows), gains=sum(gains), losses=sum(losses),
                same=sum(agree), **interval_fields(weights, fields)), gains, losses, agree


def results(cases):
    summary, pairs, groups = [], [], []
    diagnostics = {}
    for domain, cfg in C["domains"].items():
        rows = [r for r in cases if r["domain"] == domain]
        check(len(rows) == cfg["requests"] and len({r["qid"] for r in rows}) == cfg["evaluation"], "Wrong panel")
        weights = bootstrap(rows)
        good = [r for r in rows if not r["has_resegmentation"]]
        diagnostics[domain] = dict(opening=dict(Counter(r["opening"] for r in rows)),
            resegmented=len(rows)-len(good), unflagged_n=len(good), methods={})
        for name in METHODS:
            cases_m = [r["cases"][name] for r in rows]
            fields = {k: [p[k] for p in cases_m] for k in
                      ("samples", "issued_samples", "tokens", "issued_tokens", "input_tokens", "output_tokens",
                       "issued_input_tokens", "issued_output_tokens", "score_positions", "overrun", "total_positions",
                       "total_issued_positions", "exhausted", "issued_exhausted", "missing", "invalid", "same_full")}
            fields["accuracy"] = [p["correct"] for p in cases_m]
            summary.append(dict(domain=domain, method=name, n=len(rows), q=cfg["evaluation"],
                                right=sum(fields["accuracy"]), missing_n=sum(fields["missing"]),
                                exhausted_n=sum(fields["exhausted"]), **interval_fields(weights, fields)))
            diagnostics[domain]["methods"][name] = dict(stops=dict(Counter(p["reason"] for p in cases_m)),
                affected=sum(p["resegmented_consulted"] for p in cases_m),
                unflagged_right=sum(r["cases"][name]["correct"] for r in good))
            for ref in dict.fromkeys(("two_first", "margin", "full", "two", "five", "ac")):
                if name == ref:
                    continue
                pair, gains, losses, agree = compare(rows, name, ref, domain, weights)
                pairs.append(pair)
                if ref != "two_first":
                    continue
                for opening in sorted(set(r["opening"] for r in rows)):
                    idx = [i for i, r in enumerate(rows) if r["opening"] == opening]
                    groups.append(dict(domain=domain, method=name, opening=opening, n=len(idx),
                                       same=sum(agree[i] for i in idx), gains=sum(gains[i] for i in idx),
                                       losses=sum(losses[i] for i in idx)))
    return summary, pairs, groups, diagnostics


def replay():
    rows, scores = read(DATA / "streams.json.gz"), read(DATA / "scores.json.gz")
    calibration = {r["qid"] for r in rows if r["split"] == "calibration"}
    evaluation = {r["qid"] for r in rows if r["split"] == "evaluation"}
    check(calibration.isdisjoint(evaluation), "Calibration overlap")
    check(len(rows) == 628 and sum(len(r["slots"]) for r in rows) == len(scores) == 4450,
          "Candidate coverage")
    params = fit(rows, scores, read(DATA / "calibration-keys.json.gz"))
    check(params == read(DATA / "parameters.json"), "Calibration fit differs")
    models = {d: bayesian(p) for d, p in priors(rows).items()}
    predictions = weighted_predictions(rows, scores, params)
    held = [r for r in rows if r["split"] == "evaluation"]
    for r, pred in zip(held, predictions, strict=True):
        votes = voting(r)
        cfg = engine(r["domain"])
        costs = [0, *accumulate(r["prompt"] + s[2] for s in r["slots"])]
        rules = count_rules(votes, models[r["domain"]])
        rules["margin"] = margin(r, cfg)
        rules["two_first"] = two_first(votes, costs, r["prompt"], cfg)
        check(set(rules) == set(COUNT), "Missing vote policy")
        pred["policies"].update(account(r, rules))
    keys = read(DATA / "evaluation-keys.json.gz")
    check(set(keys) == evaluation, "Scoring key coverage")
    summary, pairs, groups, _ = results(unpack(rows, predictions, keys))
    for filename, table in (("methods.csv", summary), ("paired.csv", pairs), ("opening.csv", groups)):
        check_file(DATA / filename, csv_file(table))
    print("Stopping: 15 methods, 372 requests and all paired estimates verified.")
