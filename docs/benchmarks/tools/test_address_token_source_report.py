"""Check the write-key source intervention's experimental pairing."""

from itertools import product
import unittest

from address_token_source_report import SPLITS, long_recall_rows, paired_rows


class AddressTokenSourceReportTests(unittest.TestCase):
    def test_requires_scalar_control_for_each_intervention(self):
        rows = {(seed, arm, f"{prefix}-{source}-token", "64"): {"source": source}
                for seed, arm, prefix, source in product(
                    ("11", "37", "91"), ("identity", "shared", "separate"),
                    SPLITS.values(), ("value", "address"),
                )}
        control, intervention = paired_rows(rows)
        self.assertEqual(len(control), 27)
        self.assertEqual(control.keys(), intervention.keys())
        del rows["91", "separate", "test-held-out-value-token", "64"]
        with self.assertRaisesRegex(ValueError, "missing or unexpected"):
            paired_rows(rows)

    def test_long_recall_requires_both_delays_for_each_seed_and_arm(self):
        rows = {(seed, arm, "test-held-out-address-token", delay): {}
                for seed, arm, delay in product(
                    ("11", "37", "91"), ("identity", "shared", "separate"), ("256", "1024"),
                )}
        result = long_recall_rows(rows, "address")
        self.assertEqual(len(result), 18)
        self.assertIn(("91", "separate", "test-held-out-orders", "1024"), result)
        del rows["91", "separate", "test-held-out-address-token", "1024"]
        with self.assertRaisesRegex(ValueError, "missing or unexpected"):
            long_recall_rows(rows, "address")
