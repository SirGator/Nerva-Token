"""Check the pairing and target-weighted address-recall report."""

import unittest

from address_write_rule_report import BUDGET, COUNTS, compare


class AddressWriteRuleReportTests(unittest.TestCase):
    def test_requires_matching_budgets_and_weights_by_targets(self):
        def row(targets, loss):
            return {**dict.fromkeys(BUDGET, "4"), **dict.fromkeys(COUNTS, "1"),
                    "targets": str(targets), "nll": str(loss)}

        first = ("11", "shared", "test", "64")
        second = ("37", "shared", "test", "64")
        baseline = {first: row(8, 1.0), second: row(4, 2.5)}
        candidate = {first: row(8, 1.5), second: row(4, 3.0)}
        result, = compare(baseline, candidate)
        self.assertEqual(result[-3:], ("1.500000000", "2.000000000", "+0.500000000"))

        candidate[second]["updates"] = "5"
        with self.assertRaisesRegex(ValueError, "mismatched budgets"):
            list(compare(baseline, candidate))
