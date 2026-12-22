"""Verify the paired history comparison with unequal target-window sizes."""

from itertools import product
from pathlib import Path
import unittest
from unittest.mock import patch

from associative_history_swaps import HISTORIES, TEST
from pruning_history_report import compare


class PruningHistoryReportTests(unittest.TestCase):
    def test_weights_target_counts_and_preserves_pairing(self):
        actual = {(book, cut, count, history): 2.0 for book, (cut, count), history in
                  product(TEST, ((1025, 16), (1281, 4)), HISTORIES)}
        full = {key: loss + 0.25 for key, loss in actual.items()}
        pruned = {key: loss + (0.25 if key[2] == 16 else -0.5) for key, loss in actual.items()}
        with patch("pruning_history_report.load_windows", side_effect=[actual, full, actual, pruned]):
            rows = list(compare(Path("."), "seed17"))
        self.assertEqual(len(rows), len(TEST) * len(HISTORIES))
        for row in rows:
            self.assertEqual(row[3:], (2, 20, "0.250000000", "0.100000000", "-0.150000000", 2, 1,
                                        "2.000000000", "2.000000000", "+0.000000000"))


if __name__ == "__main__":
    unittest.main()
