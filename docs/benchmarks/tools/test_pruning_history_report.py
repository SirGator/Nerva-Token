"""Verify the paired history comparison with unequal target-window sizes."""

from itertools import product
from pathlib import Path
import unittest
from unittest.mock import patch

from associative_history_swaps import HISTORIES, TEST
from pruning_history_report import compare, topology_interaction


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


    def test_interaction_compares_memory_effects_at_the_same_targets(self):
        actual = {(book, 1025, 16, history): 2.0 for book, history in product(TEST, HISTORIES)}
        full_memory = {key: loss - 0.1 for key, loss in actual.items()}
        pruned_memory = {key: loss - 0.2 for key, loss in actual.items()}
        swapped = {key: loss + 0.2 for key, loss in actual.items()}
        runs = [actual, actual, actual, full_memory, swapped,
                actual, actual, actual, pruned_memory, swapped]
        with patch("pruning_history_report.load_windows", side_effect=runs):
            rows = list(topology_interaction(Path("."), "full", "pruned"))
        self.assertEqual(len(rows), len(TEST) * len(HISTORIES))
        for row in rows:
            self.assertEqual(row[4:], ("+0.300000000", "+0.400000000", "+0.100000000",
                                       "-0.100000000", "-0.200000000", "-0.100000000"))

        other = {(book, cut + 256, count, history): loss
                 for (book, cut, count, history), loss in actual.items()}
        with patch("pruning_history_report.load_windows", side_effect=runs[:5] + [other]):
            with self.assertRaisesRegex(ValueError, "different target windows"):
                list(topology_interaction(Path("."), "full", "pruned"))


if __name__ == "__main__":
    unittest.main()
