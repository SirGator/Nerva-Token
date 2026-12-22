import unittest

from activity_halting_policy import candidates, select


class ActivityHaltingPolicyTests(unittest.TestCase):
    def test_selects_largest_valid_early_count_and_handles_ties(self):
        full = ("full", 0.0)
        low = ("low", 1.0)
        high = ("high", 3.0)
        self.assertEqual(select([(full, 0, 3.0), (low, 30, 3.005), (high, 40, 3.02)], 3.0), low)
        self.assertEqual(select([(low, 30, 3.004), (high, 30, 3.003)], 3.0), high)
        self.assertEqual(select([(low, 30, 3.02)], 3.0), full)
        self.assertEqual(set(candidates([2.0] * 100)), {("low", 2.0), ("high", 2.0)})
        with self.assertRaisesRegex(ValueError, "invalid calibration"):
            candidates([float("nan")])


if __name__ == "__main__":
    unittest.main()
