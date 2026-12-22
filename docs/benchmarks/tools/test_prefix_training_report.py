"""Regression tests for the paired prefix report."""

import unittest
from unittest.mock import patch

from prefix_training_report import compare


class PrefixTrainingReportTests(unittest.TestCase):
    def test_only_prefix_treatment_may_differ(self):
        config = ("normalized-delta", 64, 32, 2048, 262144, 5.0)
        key = ("test", "example.txt")
        cold = (("source.nt", "--prefix-ablation=cold", "--prefix-tokens=256"),
                config, {key: (64, 10, 5.0, 0.995)})
        warm = (("source.nt", "--prefix-ablation=warm", "--prefix-tokens=256"),
                config, {key: (64, 11, 4.875, 0.995)})
        with patch("prefix_training_report.load", side_effect=[cold, warm]):
            self.assertEqual(list(compare("cold", "warm", ["37"]))[0][-1], "-0.125000000")
        mismatched = (("source.nt", "--prefix-ablation=warm", "--prefix-tokens=64"), *warm[1:])
        with patch("prefix_training_report.load", side_effect=[cold, mismatched]):
            with self.assertRaisesRegex(ValueError, "differ beyond prefix ablation"):
                list(compare("cold", "warm", ["37"]))
        incomplete = (*warm[:2], {key: (63, 11, 4.875, 0.995)})
        with patch("prefix_training_report.load", side_effect=[cold, incomplete]):
            with self.assertRaisesRegex(ValueError, "mismatched targets"):
                list(compare("cold", "warm", ["37"]))
