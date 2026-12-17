"""Small exact cases for eligibility, shuffling, prefix costs and unknown answers."""
import unittest
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "reproduction"))

from confidence_policy import decision, marginal, predict
from confidence import null_tail, paired


def decide(votes, scores, lengths=None, eps=0):
    return decision(votes, lengths or [5]*len(votes), scores, eps)


class Rules(unittest.TestCase):
    def test_invalid(self):
        r = decide([None, None, None], [.4, .8, .5])
        self.assertFalse(r["tied"])
        self.assertEqual(set(r["original"].values()), {None})
        self.assertEqual(r["recorded"]["uniform"], [[None, None, 1]])

    def test_only_tied(self):
        r = decide(["a", "b", "a"], [.1, .99, .1])
        self.assertFalse(r["tied"])
        self.assertEqual(r["original"]["confidence"], "a")
        self.assertEqual(r["original"]["full"], "b")

    def test_order(self):
        r = decide(["b", "a", None, "b", "a"], [.2, .7, .99, .2, .8], [11, 7, 2, 4, 7])
        self.assertTrue(r["tied"])
        self.assertEqual(r["original"]["confidence"], "a")
        self.assertEqual(r["original"]["earliest"], "b")
        self.assertEqual(r["original"]["shortest"], "b")
        self.assertEqual(r["original"]["median"], "a")
        self.assertEqual(marginal(r["recorded"]["shuffle"]), {"a": 12, "b": 12})
        self.assertEqual(marginal(r["all_orders"]["earliest"]), {"a": 60, "b": 60})
        self.assertEqual(marginal(r["all_orders"]["confidence"]), {"a": 120})

    def test_multiple_leaders_and_duplicate_probabilities(self):
        r = decide(["z", "x", "y"], [.99, .99, .2])
        self.assertEqual(r["original"]["confidence"], "z")
        self.assertEqual(marginal(r["recorded"]["uniform"]), {"x": 1, "y": 1, "z": 1})
        self.assertEqual(marginal(r["recorded"]["shuffle"]), {"z": 4, "x": 2})
        self.assertEqual(marginal(r["all_orders"]["confidence"]), {"x": 3, "z": 3})

    def test_stress(self):
        r = decide(["a", None, "b"], [.913, .99, .914], eps=.001)
        self.assertTrue(r["stress_sensitive"])
        self.assertEqual(r["assignments"], 2)

    def test_budget(self):
        r = dict(qid="q", seed=1729, band=0, prompt=3, ends=[4, 6],
                 slots=[[v, "stop", 6, 5] for v in ["x", "y", "x", "y", None, "x"]])
        row = predict(r, "numina", [[.5, 2]]*6, 0.)
        self.assertEqual((row["tokens"], row["issued_tokens"], row["tie_positions"]), (45, 54, 40))
        self.assertEqual(row["leaders"], ["x", "y"])

    def test_ties_only_among_leaders(self):
        r = decide(["x", "x", "z", "a", "a"], [.1, .1, .999, .15, .15])
        self.assertEqual(r["original"]["confidence"], "a")
        self.assertEqual(r["original"]["full"], "z")
        self.assertEqual(r["assignments"], 120)
        self.assertEqual(set(marginal(r["recorded"]["shuffle"])), {"x", "a"})

    def test_exact_tail_and_fractional_gain(self):
        self.assertAlmostEqual(null_tail([.5, 1/3, 0, .5], 2), 5/12)
        self.assertEqual(null_tail([0., 0.], 0), 1.)
        laws = decide(["x", "y", "z"], [.2, .1, .5])["recorded"]["uniform"]
        comparison = paired(laws, "z")
        self.assertAlmostEqual(comparison["gain"], 2/3)
        self.assertEqual(comparison["loss"], 0)
        self.assertAlmostEqual(comparison["same"], 1/3)

    def test_random_control_not_an_independent_draw(self):
        row = decide(["x", "y", "z"], [.2, .1, .5])
        self.assertEqual(marginal(row["recorded"]["shuffle"]), {"x": 2, "y": 2, "z": 2})
        self.assertEqual(paired(row["recorded"]["uniform"], "x"), paired(row["recorded"]["shuffle"], "x"))
