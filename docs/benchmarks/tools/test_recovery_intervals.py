from unittest import TestCase

import numpy as np

from recovery.intervals import decide, estimate, resamples


class Intervals(TestCase):
    def test_registered_bootstrap_resamples_sorted_paired_effects(self):
        cases = {19: 2.5, 14: 0.1, 21: -1, 20: 1.1, 18: 5.2, 17: -.7}
        starts = sorted(cases)
        draws = np.random.default_rng(20261230).choice([cases[s] for s in starts],
                                                        size=(99999, len(cases)))
        expected = np.percentile(draws.mean(axis=1), [1.25, 98.75])
        row = estimate(cases, coverage=.975)
        self.assertEqual(row["n"], 6)
        self.assertEqual(row["positive"], 4)
        self.assertEqual(row["negative"], 2)
        np.testing.assert_allclose(row["interval"], expected)
        self.assertFalse(resamples(6).flags.writeable)

    def test_missing_and_censored_are_distinct(self):
        self.assertIsNone(estimate({})["mean"])
        one = estimate({1: None, 2: 9216})
        self.assertEqual((one["mean"], one["interval"], one["missing"]), (9216, None, 1))
        self.assertEqual(estimate({1: 9216, 2: 9216})["interval"], [9216, 9216])
        for bad in (float("nan"), [1, 0], float("inf")):
            with self.assertRaises(ValueError):
                estimate({1: bad})
        with self.assertRaises(ValueError):
            estimate({1: 1}, coverage=1)

    def test_direction_is_not_relevance(self):
        self.assertEqual(decide([.01, .09], .1), dict(direction="positive", relevance="within"))
        self.assertEqual(decide([-.18, -.03], .1), dict(direction="negative", relevance="uncertain"))
        self.assertEqual(decide([-1800, -1600], 1536)["relevance"], "negative")
        self.assertEqual(decide([.1, .2], .1)["relevance"], "uncertain")
        self.assertEqual(decide([.11, .13], .1)["relevance"], "positive")
        self.assertEqual(decide(None, .1)["direction"], None)
        with self.assertRaises(ValueError):
            decide([.2, .1], .1)
