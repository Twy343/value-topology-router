"""Reference-free distributions on joint answers for bounded, matched candidate streams."""
from collections import Counter, defaultdict
from itertools import permutations
import math
from statistics import median

from release_io import ROOT, read
from scripts.topology_stop.audit import check

C = read(ROOT / "results/confidence/settings.json")

METHODS = ("confidence", "earliest", "uniform", "shuffle", "shortest", "median", "full")
DETERMINISTIC = ("confidence", "earliest", "shortest", "median", "full")


def top(scores):
    return tuple(v for v, x in scores.items() if x == max(scores.values()))


def masses(valid, scores):
    peak = max(scores, default=0.)
    values = defaultdict(list)
    for v, p in zip(valid, scores, strict=True):
        values[v].append(math.exp((p-peak)/C["temperature"]))
    return {v: math.fsum(w) for v, w in values.items()}


def tie_winners(valid, scores, leaders):
    if len(leaders) < 2:
        return leaders
    evidence = masses(valid, scores)
    return top({v: evidence[v] for v in leaders})


def earliest(votes, candidates):
    return next((v for v in votes if v in candidates), None)


def decision(votes, lengths, probs, epsilon):
    check(1 <= len(votes) <= 5 and len(lengths) == len(probs) == len(votes) and
          all(0 < p <= 1 for p in probs), "Unexpected slot counts or confidence")
    valid, scores, times = [], [], defaultdict(list)
    for v, t, p in zip(votes, lengths, probs, strict=True):
        if v is not None:
            valid.append(v)
            scores.append(p)
            times[v].append(t)
    leaders = top(Counter(valid))
    tied = len(leaders) > 1
    options = dict(earliest=leaders, confidence=tie_winners(valid, scores, leaders),
                   full=top(masses(valid, scores)), shortest=top({v: -min(times[v]) for v in leaders}),
                   median=top({v: -median(times[v]) for v in leaders}))
    # Count every assignment to valid positions, including equal score values.
    # Under reordering, only exact ties among the winning masses consult the order.
    shuffled = Counter(tie_winners(valid, order, leaders) for order in permutations(scores))
    check(shuffled.total() == math.factorial(len(scores)), "Incomplete assignments")
    original = {m: earliest(votes, options[m]) for m in DETERMINISTIC}
    chosen = original["confidence"]
    adverse = [max(0., p-epsilon) if v == chosen else min(1., p+epsilon)
               for v, p in zip(valid, scores)]
    uncertain = tied and tie_winners(valid, adverse, leaders) != (chosen,)

    def integrate(orders):
        joint = {m: Counter() for m in METHODS}
        for order in orders:
            main = earliest(order, options["confidence"])
            for m in DETERMINISTIC:
                joint[m][main, earliest(order, options[m])] += 1
            for v in leaders or (None,):
                joint["uniform"][main, v] += 1
            for candidates, n in shuffled.items():
                joint["shuffle"][main, earliest(order, candidates)] += n
        return {m: [[a, b, n] for (a, b), n in pairs.items()] for m, pairs in joint.items()}

    observed = integrate([votes])
    averaged = integrate(permutations(votes))
    check(all(n*max(1, len(leaders)) == math.factorial(len(votes))
              for n in marginal(averaged["earliest"]).values()), "Order average differs from uniform")
    return dict(tied=tied, leaders=list(leaders), original=original, recorded=observed,
                all_orders=averaged, stress_sensitive=uncertain, valid=len(valid),
                assignments=shuffled.total(), orders=math.factorial(len(votes)))


def marginal(triples):
    result = Counter()
    for _, winner, n in triples:
        result[winner] += n
    return result


def predict(row, panel, scores, epsilon):
    n = min(C["panels"][panel]["cap"], len(row["slots"]))
    issued = min(end for end in row["ends"] if end >= n)
    p = row["prompt"]
    slots = row["slots"][:n]
    decision_row = decision([s[0] for s in slots], [s[2] for s in slots],
                            [s[0] for s in scores[:n]], epsilon)
    cost = lambda k: sum(p+s[2] for s in row["slots"][:k])
    projected = sum(p+s[3] for s in slots)
    return dict(panel=panel, qid=row["qid"], seed=row["seed"], band=row["band"],
                slots=slots, probabilities=[s[0] for s in scores[:n]],
                samples=n, issued_samples=issued, tokens=cost(n), issued_tokens=cost(issued),
                input_tokens=n*p, output_tokens=cost(n)-n*p, all_positions=projected,
                tie_positions=projected*int(decision_row["tied"]),
                resegmented=any(s[2]-s[3] != int(s[1] == "stop") for s in slots), **decision_row)
