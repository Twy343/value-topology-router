"""Bounded stream decisions. No file access, targets or label-derived query features."""
from collections import Counter, defaultdict
from fractions import Fraction
from functools import lru_cache
import math

from scripts.esc_poster.audit import beta_expected, tally, window_expected
from release_io import ROOT, read
from scripts.topology_stop.audit import check

C = read(ROOT / "results/stopping/settings.json")

COUNT = ("single", "two", "five", "full", "disagree4", "two_first", "margin",
         "esc2", "esc5", "ac", "f2r", "bayes")
WEIGHTED = ("cisc2", "cisc5", "reasc")
METHODS = COUNT + WEIGHTED


def empirical_prior(streams):
    ranks = [sorted(Counter(v for v in row if v is not None).values(), reverse=True) for row in streams]
    check(any(ranks), "No calibration votes")
    return [[v/sum(row) for v in row] for row in ranks if row]


@lru_cache(maxsize=8192)
def residual(tail, n, limit, boundary):
    """Residual multinomial probability after resolving ties at the last observed rank."""
    # Entries in the table are coefficients of the generating polynomial
    # for the residual count (first index) and number of cutoff ties (second).
    if not n:
        return 1.
    if n > len(tail)*limit:
        return 0.
    dp = {(0, 0): 1.}
    for p in tail:
        new = defaultdict(float)
        for (total, ties), mass in dp.items():
            for k in range(min(limit, n-total)+1):
                new[total+k, ties+(k == limit)] += mass*p**k/math.factorial(k)
        dp = new
    return math.factorial(n)*math.fsum(mass/math.comb(boundary+ties, boundary)
                                      for (total, ties), mass in dp.items() if total == n)


def posterior(prior, n, a, b):
    """Unknown-prior L=3 approximation, with L=2 on a unanimous valid prefix."""
    if not n:
        return 0.
    # For these short bounded counts all nonzero factors fit in binary64.
    terms = []
    for probs in prior:
        for i, p in enumerate(probs):
            if not b:
                terms.append((i, p**n))
                continue
            for j, q in enumerate(probs):
                if i == j:
                    continue
                tail = tuple(v for k, v in enumerate(probs) if k not in (i, j))
                mass = p**a*q**b*residual(tail, n-a-b, b, 1+int(a == b))
                terms.append((i, mass))
    den = math.fsum(v for _, v in terms)
    return math.fsum(v for i, v in terms if i == 0)/den if den else 0.


def bayesian(prior):
    evaluate = lru_cache(maxsize=None)(lambda n, a, b: posterior(prior, n, a, b))

    def decide(votes):
        counts = Counter()
        n = 0
        for i, v in enumerate(votes, 1):
            if v is None:
                continue
            n += 1
            counts[v] += 1
            a, b = (sorted(counts.values(), reverse=True)+[0])[:2]
            if evaluate(n, a, b) >= C["posterior"]:
                return i, tally(votes[:i]), "posterior"
        return len(votes), tally(votes), "exhausted"
    return decide


def first_repeat(votes):
    seen = set()
    for i, v in enumerate(votes, 1):
        if v is not None:
            if v in seen:
                return i, v, "repeat"
            seen.add(v)
    return len(votes), tally(votes), "exhausted"


def count_rules(votes, decide):
    def fixed(n):
        return min(len(votes), n), tally(votes[:n]), "fixed"
    disagree = len(votes) >= 2 and None not in votes[:2] and votes[0] != votes[1]
    return dict(single=fixed(1), two=fixed(2), five=fixed(5), full=fixed(len(votes)),
                disagree4=fixed(4 if disagree else 2), esc2=window_expected(votes, 2),
                esc5=window_expected(votes, 5), ac=beta_expected(votes, Fraction(19, 20)),
                f2r=first_repeat(votes), bayes=decide(votes))


def cisc(votes, scores, temperature, budget):
    n = min(budget, len(votes))
    valid = [(v, s[0]) for v, s in zip(votes[:n], scores[:n], strict=True) if v is not None]
    peak = max((p for _, p in valid), default=0.)
    # Centering and dropping the common softmax denominator preserve the argmax.
    masses = defaultdict(list)
    for v, p in valid:
        masses[v].append(math.exp((p-peak)/temperature))
    return n, max(masses, key=lambda v: math.fsum(masses[v]), default=None), "weighted"


def calibrate_gate(first):
    import statistics
    values = [v for v, _ in first]
    correct = [v for v, ok in first if ok]
    mu, sigma = statistics.fmean(values), statistics.pstdev(values)
    mean_right = statistics.fmean(correct) if correct else None
    cut = None
    for v in sorted(set(values)):
        eligible = [ok for c, ok in first if c >= v]
        if sum(eligible) >= C["gate_accuracy"]*len(eligible):
            cut = v
            break
    gate = None if cut is None or not correct else max(cut, mean_right)
    return dict(mu=mu, sigma=sigma, mean_right=mean_right, cut=cut, gate=gate,
                accepted=sum(gate is not None and c >= gate for c in values))


def reasc(votes, scores, params):
    from scipy.special import betaincc
    gate = params["gate"]
    if votes[0] is not None and gate is not None and scores[0][1] >= gate:
        return 1, votes[0], "gate"
    masses = Counter()
    for i, (v, (_, s)) in enumerate(zip(votes, scores, strict=True), 1):
        if v is not None:
            z = (s-params["mu"])/params["sigma"] if params["sigma"] else 0.
            masses[v] += max(1., math.exp(C["evidence_scale"]*z))
        if i >= 2 and masses:
            a, b = (sorted(masses.values(), reverse=True)+[0.])[:2]
            if betaincc(1+a, 1+b, .5) >= C["posterior"]:
                return i, max(masses, key=masses.get), "weighted_beta"
    return len(votes), max(masses, key=masses.get, default=None), "exhausted"
