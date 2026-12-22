import unittest

from halting_depth_fit import select


class HaltingDepthFitTests(unittest.TestCase):
    def test_selects_shared_quality_gate_and_rejects_collapsed_depths(self):
        full = {"policy": "full", "loss": "3.0"}
        fast = {"policy": "adaptive", "loss": "3.005", "tolerance": "1.1",
                "depth_counts": "200,824", "iterations": "1848"}
        slow = {**fast, "tolerance": "1.0", "depth_counts": "100,924", "iterations": "1948"}
        collapsed = {**fast, "tolerance": "1.2", "depth_counts": "1020,4", "iterations": "1028"}
        self.assertEqual(select([[full, fast, slow, collapsed]] * 3), "1.1")
        self.assertEqual(select([[full, fast, slow], [full, {**fast, "loss": "3.02"}, slow]]), "1.0")
        self.assertEqual(select([[full, collapsed]]), "fixed")


if __name__ == "__main__":
    unittest.main()
