"""Profile selection and verification are independent of local book files."""
import unittest

from direct_intrinsic import BASE, GRID, arrays, assess, plan


class TestIntrinsic(unittest.TestCase):
    def test_ties_prefer_fewer_moments_then_grid_order(self):
        self.assertEqual(len(set(GRID)), 12)
        self.assertEqual([arrays(a) for a in GRID], [0, 1, 1, 0, 1, 1, 1, 2, 2, 1, 2, 2])
        losses = {(14831, a): 3. for a in GRID}
        hits = dict.fromkeys(losses, 5)
        self.assertEqual(assess(losses, hits), (("sgd", "sgd"), [0], False))
        hits[14831, ("slow", "shared")] = 6
        hits[14831, ("adam", "shared")] = 6
        self.assertEqual(assess(losses, hits)[0], ("slow", "shared"))
        losses[14831, ("slow", "adam")] = 2.96
        self.assertTrue(assess(losses, hits)[2])
        with self.assertRaises(ValueError):
            plan(BASE)

    def test_repeat_requires_average_gain_and_all_positive(self):
        best = GRID[-1]
        seeds, arms = plan(best)
        scores = {(s, a): 3. if a == BASE else 2.96 for s in seeds for a in arms}
        self.assertTrue(assess(scores, {}, best)[2])
        scores[14832, best] = 3.
        self.assertFalse(assess(scores, {}, best)[2])
        for s in seeds:
            scores[s, best] = 2.99
        self.assertFalse(assess(scores, {}, best)[2])
