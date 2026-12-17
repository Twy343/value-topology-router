"""Stopping controls restricted to the same physical opening of four candidates."""
from itertools import permutations, accumulate
from release_io import ROOT, read, compare as check_file
from scripts.topology_stop.audit import check
from scripts.vote_stop.policy import VoteState
from stopping import bootstrap, csv_file, grouping, interval_fields, priors
from stopping_policy import bayesian, count_rules, tally

DATA = ROOT / "results/four-sample"
METHODS = ("two_first", "f2r", "bayes", "certified", "esc2", "esc5", "ac", "single", "two", "full", "disagree4")


def certified(v):
    state = VoteState()
    for n, a in enumerate(v, 1):
        state.add(a)
        lead = state.winner()
        if n == 4 or state.certified(lead, 4-n):
            return n, lead


def two_first(v):
    if v[0] is not None and v[0] == v[1]:
        return 2, v[0]
    return 4, tally(v)


def predict(batches, prior):
    posterior = bayesian(prior)
    output = []
    for r in batches:
        candidates = r["waves"][0]["candidates"]
        check(len(r["waves"]) == 1 and len(candidates) == 4, "Not one four-slot batch")
        orders = []
        for perm in permutations(candidates):
            votes = [s["answer"] for s in perm]
            costs = list(accumulate(r["prompt_tokens"]+s["output_tokens"] for s in perm))
            check(costs[-1] == r["tokens"], "Issued charge")
            rules = count_rules(votes, posterior)
            rules.update(two_first=two_first(votes), certified=certified(votes))
            choices = {m: [rules[m][0], rules[m][1], costs[rules[m][0]-1]] for m in METHODS}
            check(choices["two_first"][1] == choices["certified"][1] == choices["full"][1] and
                  choices["esc2"] == choices["two_first"] and choices["esc5"] == choices["ac"] == choices["full"],
                  "Short-horizon equivalence violated")
            orders.append(choices)
        check(orders[0]["full"][1] == r["answer"] and orders[0]["two"][1] == r["first_two"], "Archived vote")
        output.append(dict(qid=r["qid"], seed=r["seed"], band=r["band"], prompt=r["prompt_tokens"],
                           issued=r["tokens"], opening=grouping([s["answer"] for s in candidates]), orders=orders))
    return output


def compare(rows, keys):
    weights = bootstrap(rows)
    summary, groups = [], []
    for name in METHODS:
        fields = []
        for r in rows:
            y = keys[r["qid"]]["reference"]
            check(y is not None, "Missing scoring key")
            rr = []
            for ds in r["orders"]:
                n, a, cost = ds[name]
                bn, b, base = ds["two_first"]
                rr.append(dict(accuracy=int(a == y), samples=n, tokens=cost, issued=r["issued"],
                               input_tokens=r["prompt"]*n, output_tokens=cost-r["prompt"]*n, at_four=n == 4,
                               missing=a is None, agreement=a == b, gains=int(a == y and b != y),
                               losses=int(a != y and b == y), delta=int(a == y)-int(b == y), token_change=cost-base))
            fields.append(rr)
        for mode in ("recorded", "all_orders"):
            values = {k: [float(items[0][k]) if mode == "recorded" else
                          sum(p[k] for p in items)/24 for items in fields] for k in fields[0][0]}
            s = interval_fields(weights, values)
            count = lambda k: int(round(sum(values[k])*(24 if mode == "all_orders" else 1)))
            summary.append(dict(method=name, mode=mode, n=len(rows)*(24 if mode == "all_orders" else 1),
                                right=count("accuracy"), gain_n=count("gains"), loss_n=count("losses"),
                                same_n=count("agreement"), cap_n=count("at_four"), missing_n=count("missing"), **s))
            if mode == "recorded":
                for opening in sorted({r["opening"] for r in rows}):
                    idx = [i for i, r in enumerate(rows) if r["opening"] == opening]
                    part = {k: int(sum(values[k][i] for i in idx)) for k in ("accuracy", "agreement", "gains", "losses")}
                    groups.append(dict(method=name, opening=opening, n=len(idx), **part))
    return {"methods.csv": csv_file(summary), "opening.csv": csv_file(groups)}


def replay():
    prior = priors(read(ROOT / "results/stopping/streams.json.gz"))["amc"]
    batches = [s for s in read(ROOT / "results/amc-width/streams.json.gz") if s["samples"] == 4]
    rows = predict(batches, prior)
    keys = read(ROOT / "results/amc-width/references.json")
    check(len(rows) == 216 and len(keys) == 108, "Four-sample panel")
    for name, data in compare(rows, keys).items():
        check_file(DATA / name, data)
    print("Four-sample comparison: 216 requests across all 5,184 candidate orders verified.")
