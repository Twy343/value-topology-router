"""Focused controls for finite votes, prior marginalization, costs and confidence."""
from itertools import product
import math
import unittest
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "reproduction"))

from response_scores import batches, summarize
from stopping_policy import (bayesian, calibrate_gate, cisc, count_rules, empirical_prior,
                                   first_repeat, posterior, reasc, residual)
from stopping import account


class Controls(unittest.TestCase):
    def test_repeat(self):
        self.assertEqual(first_repeat([None, "x", None, "y", "y", "x"]), (5, "y", "repeat"))
        self.assertEqual(first_repeat([None, None]), (2, None, "exhausted"))
        self.assertEqual(first_repeat([None, "a", "b"]), (3, "a", "exhausted"))

    def test_unknown_prior(self):
        prior = empirical_prior([["a", "a", None], ["a", "b"], [None]])
        self.assertEqual(prior, [[1.], [.5, .5]])
        self.assertAlmostEqual(posterior(prior, 1, 1, 0), .75)
        self.assertAlmostEqual(posterior(prior, 2, 2, 0), 1.25/1.5)
        self.assertAlmostEqual(posterior(prior, 2, 1, 1), .5)
        self.assertEqual(posterior([[1.]], 3, 2, 1), 0.)
        self.assertEqual(bayesian([[.8, .2]])([None, "a", "a", "a"])[0], 4)

    def test_residual_by_enumeration(self):
        tail = (.2, .15, .1, .05)
        for n in range(6):
            for limit, boundary in product((1, 2, 3), (1, 2)):
                # Enumerate the labelled ordered draws, independent of polynomial DP.
                exact = 0.
                for seq in product(range(len(tail)), repeat=n):
                    counts = [seq.count(i) for i in range(len(tail))]
                    if max(counts) <= limit:
                        exact += math.prod(tail[i] for i in seq)/math.comb(boundary+counts.count(limit), boundary)
                self.assertAlmostEqual(exact, residual(tail, n, limit, boundary), places=13)

    def test_rank_likelihood_independent(self):
        prior = [[.5, .3, .2], [.6, .2, .1, .1]]
        for n, a, b in ((3, 1, 1), (4, 2, 1), (5, 2, 2), (6, 3, 2)):
            den = num = 0.
            for dist in prior:
                for seq in product(range(len(dist)), repeat=n):
                    counts = [seq.count(i) for i in range(len(dist))]
                    if sorted(counts, reverse=True)[:2] != [a, b]:
                        continue
                    wt = math.prod(dist[i] for i in seq)
                    den += wt
                    num += wt*(counts[0] == a)/counts.count(a)
            self.assertAlmostEqual(num/den, posterior(prior, n, a, b), places=12)

    def test_window_and_abstention(self):
        p = count_rules([None, None, "x", "x", "x"], bayesian([[1.]]))
        self.assertEqual(p["esc5"], (5, "x", "exhausted"))
        self.assertEqual(p["esc2"], (4, "x", "window"))
        self.assertEqual(p["disagree4"][0], 2)
        self.assertEqual(p["bayes"][0], 3)
        self.assertEqual(count_rules(["3", "4", "4"], bayesian([[1.]]))["disagree4"][:2], (3, "4"))

    def test_cisc(self):
        v = ["a", "b", "b", None]
        scores = [[.8, 0], [.4, 0], [.4, 0], [1., 0]]
        self.assertEqual(cisc(v, scores, .001, 5)[1], "a")
        self.assertEqual(cisc(v, scores, 1., 5)[1], "b")
        self.assertEqual(cisc([None], scores[:1], 1., 2)[1], None)
        self.assertEqual(cisc(["a", "b"], scores[1:3], 1., 2)[1], "a")

    def test_gate(self):
        self.assertIsNone(calibrate_gate([(1., False), (2., False)])["gate"])
        self.assertEqual(calibrate_gate([(1., False), (2., True), (4., True)])["gate"], 3.)
        p = dict(mu=1., sigma=0., gate=2.)
        self.assertEqual(reasc(["a"], [[.7, 2.]], p), (1, "a", "gate"))
        self.assertEqual(reasc(["a"]*5, [[.7, 1.]]*5, p)[0], 4)
        self.assertEqual(reasc([None, "b"], [[.4, 3.], [.7, 1.]], p), (2, "b", "exhausted"))

    def test_confidence_visible_tokens(self):
        pairs = [[math.log(.5), 4.]]*128+[[math.log(.5), 260.]]
        rp, bottom = summarize(pairs)
        self.assertAlmostEqual(rp, .5)
        self.assertEqual(bottom, 4.)
        self.assertEqual(summarize(pairs[-1:])[1], 260.)
        tokens = [[1, [0]*n] for n in (100, 1000, 2000, 2048)]
        self.assertEqual(list(batches(tokens, range(4))), [[0, 1, 2], [3]])

    def test_issued_and_replayed_positions(self):
        row = dict(prompt=10, ends=[3, 4], slots=[["a", "stop", 3, 2]]*4)
        s = account(row, dict(cisc2=(2, "a", "weighted"), full=(4, "a", "fixed")))
        self.assertEqual((s["cisc2"]["tokens"], s["cisc2"]["issued_tokens"], s["cisc2"]["score_positions"]),
                         (26, 39, 24))
        self.assertTrue(s["full"]["exhausted"])
        self.assertEqual(s["full"]["score_positions"], 0)
