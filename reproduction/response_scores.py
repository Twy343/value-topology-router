"""Aggregate visible-token log probabilities and group variable-length scoring requests."""
import math

from scripts.topology_stop.audit import check
from stopping_policy import C


def summarize(pairs):
    """Each pair is log p(observed token), negative mean log p over vocabulary."""
    n = len(pairs)
    w = min(n, C["group_width"])
    check(n and all(math.isfinite(v) for pair in pairs for v in pair), "Empty or nonfinite scores")
    rp = math.exp(math.fsum(v[0] for v in pairs)/n)
    running = [0.]
    for _, c in pairs:
        running.append(running[-1] + c)
    windows = sorted((running[i+w]-running[i])/w for i in range(n-w+1))
    k = math.ceil(len(windows)*C["bottom_fraction"])
    certainty = math.fsum(windows[:k])/k
    check(0 < rp <= 1 and certainty > 0, "Impossible confidence")
    return [rp, certainty]


def batches(tokens, order):
    batch = []
    for i in order:
        width = len(tokens[i][1])
        if (len(batch)+1)*width > C["score_batch_tokens"]:
            yield batch
            batch = []
        batch.append(i)
    if batch:
        yield batch
