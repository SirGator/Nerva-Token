"""Check the correction and confirmation criteria independently of the GPU."""
import unittest

from direct_balance import ARMS, BASE, select, confirmed


class TestBalance(unittest.TestCase):
    def test_requires_low_initial_saturation_and_both_loss_improvements(self):
        loss = dict.fromkeys(ARMS, 4.)
        sat = dict.fromkeys(ARMS, 0.)
        choice = (526, 1, "uniform")
        loss[choice] = 3.91
        self.assertIsNone(select(loss, sat))
        loss[choice] = 3.85
        sat[choice] = .10
        self.assertIsNone(select(loss, sat))
        sat[choice] = .09
        loss[BASE] = 3.86
        self.assertIsNone(select(loss, sat))
        loss[BASE] = 3.88
        self.assertEqual(select(loss, sat), choice)

    def test_confirm_requires_all_seeds_and_minimum_mean_gain(self):
        ref = [3., 3., 3.]
        self.assertTrue(confirmed(ref, [2.97, 2.98, 2.98]))
        self.assertFalse(confirmed(ref, [2.95, 2.94, 3.]))
        self.assertFalse(confirmed(ref, [2.99, 2.99, 2.99]))
        with self.assertRaises(ValueError):
            confirmed(ref, [2.8, 2.8])

    def test_cost_and_table_order_break_ties(self):
        loss = {a: (4. if a[2] == "raw" else 3.5) for a in ARMS}
        sat = dict.fromkeys(ARMS, .01)
        self.assertEqual(select(loss, sat), (526, 1, "uniform"))
        loss[526, 1, "raw"] = 3.51
        self.assertEqual(select(loss, sat), (526, 2, "uniform"))


if __name__ == "__main__":
    unittest.main()
