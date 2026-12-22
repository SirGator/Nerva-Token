"""Regression tests for the paired prefix report."""

import unittest
from unittest.mock import patch

from prefix_training_report import compare, compare_readout_histories


class PrefixTrainingReportTests(unittest.TestCase):
    def test_only_prefix_treatment_may_differ(self):
        config = ("normalized-delta", 64, 32, 2048, 262144, 5.0)
        key = ("test", "example.txt")
        cold = (("source.nt", "--prefix-ablation=cold", "--prefix-tokens=256"),
                config, {key: (64, 10, 5.0, 0.995)})
        warm = (("source.nt", "--prefix-ablation=warm", "--prefix-tokens=256"),
                config, {key: (64, 11, 4.875, 0.995)})
        with patch("prefix_training_report.load", side_effect=[cold, warm]):
            self.assertEqual(list(compare("cold", "warm", ["37"]))[0][-3:],
                                 ("-0.125000000", "5.000000", "5.000000"))
        mismatched = (("source.nt", "--prefix-ablation=warm", "--prefix-tokens=64"), *warm[1:])
        with patch("prefix_training_report.load", side_effect=[cold, mismatched]):
            with self.assertRaisesRegex(ValueError, "differ beyond prefix ablation"):
                list(compare("cold", "warm", ["37"]))
        incomplete = (*warm[:2], {key: (63, 11, 4.875, 0.995)})
        with patch("prefix_training_report.load", side_effect=[cold, incomplete]):
            with self.assertRaisesRegex(ValueError, "mismatched targets"):
                list(compare("cold", "warm", ["37"]))

    def test_reports_change_in_memory_effect_after_accounting_for_the_output_head(self):
        cold = ("seed37delta", "example.txt", 64, 12, 192, "0.1", "0.3", "0.2",
                7, 9, "5.0", "4.9", "-0.1")
        warm = ("seed37delta", "example.txt", 64, 12, 192, "0.2", "0.5", "0.3",
                7, 9, "5.1", "4.9", "-0.2")
        paired = (*cold[:5], "0.3", "0.5", "0.2", 9, 9, "4.9", "4.9", "0")
        with patch("prefix_training_report.compare_history", side_effect=[[cold], [warm], [paired]]):
            row, = compare_readout_histories("cold", "warm", ["37-delta"])
        self.assertEqual(row[-6:], ("0.1", "0.2", "5.0", "5.1", "+0.100000000", "-0.100000000"))
