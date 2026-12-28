import unittest

import numpy as np

from direct_margin import separate, interventions


class MarginTests(unittest.TestCase):
    def test_exact_cost_and_best_possible_shift(self):
        for v in np.random.default_rng(42).standard_normal((300, 4)):
            case, effect, free, fixed = separate(v, False)
            a, b, c, d = v
            self.assertAlmostEqual(effect-fixed, min(a, -b, -c, d))
            self.assertAlmostEqual(effect-free, (min(a, d)-max(b, c))/2.)
            self.assertLessEqual(free, fixed+1e-14)
            if effect > fixed:
                self.assertEqual(case, "competitor")

    def test_incomplete_pairs_and_ties_are_never_counted_as_success(self):
        for corners, reason in [([-1., 1., 1., -1.], "direction"),
                                ([0., 0., 0., 1.], "spread"),
                                ([2., 1., 1., 2.], "offset")]:
            self.assertEqual(separate(corners, False)[0], reason)
            with self.assertRaises(ValueError):
                separate(corners, True)
        self.assertEqual(separate([1., -1., -1., 1.], True)[0], "complete")

    def test_paired_masks_ignore_unconnected_neurons_and_retain_the_sign(self):
        result = interventions(np.array([1., -.4, 0., 0.]), np.array([-.1, 0., .2, 0.]),
                               np.array([0., .05, .02, 5.]), np.array([True, True, True, False]),
                               .5, .2, np.random.default_rng(4))
        self.assertEqual(result["opposite_overlap"], 1.)
        self.assertAlmostEqual(result["same_loss"], .6)
        self.assertAlmostEqual(result["strength_loss"], -.4)
        self.assertEqual(result["opposite_solved"], 0.)
        self.assertEqual(result["strength_solved"], 1.)


if __name__ == "__main__":
    unittest.main()
