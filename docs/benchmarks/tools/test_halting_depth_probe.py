import unittest

from halting_depth_probe import choose_threshold, compare


class HaltingDepthProbeTests(unittest.TestCase):
    def test_confidence_ties_and_worst_seed_are_enforced(self):
        clean = [(3.0, 0.0), (2.0, 0.0), (2.0, 0.0), (1.0, -0.02)]
        costly = [(3.0, 0.0), (2.0, 0.0), (2.0, 0.1), (1.0, -0.02)]
        self.assertEqual(choose_threshold({17: clean, 37: costly}), 3.0)
        early, cost, oracle = compare(costly, 3.0)
        self.assertEqual((early, cost), (1, 0.0))
        self.assertAlmostEqual(oracle, -0.005)


if __name__ == "__main__":
    unittest.main()
