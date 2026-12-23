import unittest

from halting_depth_fit import select, validate_fit


class HaltingDepthFitTests(unittest.TestCase):
    def test_validates_summary_alongside_training_diagnostics(self):
        full = "updates=3 targets=288 minimum_depth_targets=0 max_steps=2"
        validate_fit("training_edge_slots=72 training_seconds=0.1\n" + full + "\n", 3, "full")
        alternating = full.replace("depth_targets=0", "depth_targets=192")
        validate_fit(alternating, 3, "alternating")
        with self.assertRaisesRegex(ValueError, "training summary"):
            validate_fit(full, 3, "alternating")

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
