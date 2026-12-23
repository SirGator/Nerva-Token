"""Ensure calibration runs are compared only at matched target budgets."""

import unittest

from paired_needle_calibration import check_budget, readout_controls, training_arms


class NeedleCalibrationTests(unittest.TestCase):
    def test_requires_matching_delays_targets_and_number_of_updates(self):
        log = "needle_update=1 filler=0 targets=8 loss=3.0\nneedle_update=2 filler=32 targets=8 loss=2.0\n"
        check_budget(log, 2)
        with self.assertRaisesRegex(ValueError, "changed"):
            check_budget(log.replace("targets=8", "targets=4", 1), 2)
        with self.assertRaisesRegex(ValueError, "changed"):
            check_budget(log, 3)

    def test_masked_only_runs_the_two_matched_word_pools(self):
        arms = training_arms(addressed=False, masked_addressed=False, diverse=False, only_masked=True)
        self.assertEqual(arms, ["masked-addressed", "masked-diverse"])

    def test_write_and_ablation_controls_share_the_masked_training_arm(self):
        controls = readout_controls("masked-diverse", ablate_mask=True, all_writes=True)
        self.assertEqual(controls, [
            ("--single-write", "masked-diverse"),
            ("--ablate-archive", "masked-diverse-ablated"),
            (None, "masked-diverse-all-writes"),
        ])
        self.assertEqual(
            readout_controls("memory", ablate_mask=True, all_writes=True), [(None, "memory")]
        )
        self.assertEqual(
            readout_controls("unmasked-diverse", ablate_mask=True, all_writes=True),
            [(None, "unmasked-diverse"), ("--ablate-archive", "unmasked-diverse-ablated")],
        )
