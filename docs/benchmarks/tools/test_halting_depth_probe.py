import unittest

from halting_depth_probe import carryover, choose_threshold, compare


class HaltingDepthProbeTests(unittest.TestCase):
    def test_confidence_ties_and_worst_seed_are_enforced(self):
        clean = [(3.0, 0.0), (2.0, 0.0), (2.0, 0.0), (1.0, -0.02)]
        costly = [(3.0, 0.0), (2.0, 0.0), (2.0, 0.1), (1.0, -0.02)]
        self.assertEqual(choose_threshold({17: clean, 37: costly}), 3.0)
        early, cost, oracle = compare(costly, 3.0)
        self.assertEqual((early, cost), (1, 0.0))
        self.assertAlmostEqual(oracle, -0.005)

    def test_followup_detects_reversed_early_benefits_and_excludes_short_windows(self):
        rows = [(0.0, -0.5, 8, 0.6), (0.0, -0.5, 8, 0.1), (0.0, -1.0, 7, 9.0)]
        complete, favorable, reversed_count, later = carryover(rows, 8)
        self.assertEqual((complete, favorable, reversed_count), (2, 2, 1))
        self.assertAlmostEqual(later, 0.7 / 16)


if __name__ == "__main__":
    unittest.main()
