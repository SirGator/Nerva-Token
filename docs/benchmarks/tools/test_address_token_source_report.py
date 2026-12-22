"""Check the write-key source intervention's experimental pairing."""

from itertools import product
import unittest

from address_token_source_report import SPLITS, paired_rows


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
