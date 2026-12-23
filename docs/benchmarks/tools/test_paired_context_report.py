"""Verify matching target windows and prefix effects across model arms."""

from itertools import product
import unittest

from paired_context_report import HEADER, report


def sample(changed_position=False):
    lines = ["run log", "\t".join(HEADER)]
    for history, condition in product((64, 240), ("actual", "swapped")):
        position = 513 if changed_position and history == 240 else 257
        transformer = "2.25" if condition == "swapped" else "2.0"
        lines.append(f'"pg55.txt"\t{history}\t16\t{position}\t16\t{condition}\t3.0\t{transformer}')
    return lines


class PairedContextReportTests(unittest.TestCase):
    def test_compares_margins_on_identical_targets(self):
        rows = list(report("\n".join(sample())))
        self.assertEqual(len(rows), 4)
        self.assertEqual(rows[1], ("pg55.txt", 64, 16, "transformer", 1, 16,
                                   "2.000000000", "2.250000000", "+0.250000000"))

    def test_window_details_distinguish_zero_margin_from_no_effect(self):
        lines = sample()
        for history, condition in product((64, 240), ("actual", "swapped")):
            transformer = "1.75" if condition == "swapped" else "2.0"
            lines.append(f'"pg55.txt"\t{history}\t16\t513\t16\t{condition}\t3.0\t{transformer}')
        rows = list(report("\n".join(lines), window_details=True))
        self.assertEqual(rows[0][-5:], ("+0.000000000", 0, 0, 2, "0.000000000"))
        self.assertEqual(rows[1][-5:], ("+0.000000000", 1, 1, 0, "0.250000000"))

    def test_rejects_different_targets_and_missing_pairs(self):
        with self.assertRaisesRegex(ValueError, "target windows differ"):
            list(report("\n".join(sample(changed_position=True))))
        with self.assertRaisesRegex(ValueError, "missing paired condition"):
            list(report("\n".join(sample()[:-1])))


if __name__ == "__main__":
    unittest.main()
