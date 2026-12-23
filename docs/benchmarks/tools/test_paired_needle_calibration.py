"""Ensure calibration runs are compared only at matched target budgets."""

import unittest

from paired_needle_calibration import check_budget


class NeedleCalibrationTests(unittest.TestCase):
    def test_requires_matching_delays_targets_and_number_of_updates(self):
        log = "needle_update=1 filler=0 targets=8 loss=3.0\nneedle_update=2 filler=32 targets=8 loss=2.0\n"
        check_budget(log, 2)
        with self.assertRaisesRegex(ValueError, "changed"):
            check_budget(log.replace("targets=8", "targets=4", 1), 2)
        with self.assertRaisesRegex(ValueError, "changed"):
            check_budget(log, 3)
