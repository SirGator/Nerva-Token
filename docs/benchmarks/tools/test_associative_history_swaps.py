from itertools import product
import unittest

from associative_history_swaps import HISTORIES, TEST, margins


class AssociativeHistorySwapTests(unittest.TestCase):
    def test_requires_matching_windows_and_weights_targets(self):
        actual = {
            (book, position, count, history): 2.0
            for book, (position, count), history in product(
                TEST, ((1025, 16), (1281, 4)), HISTORIES,
            )
        }
        swapped = {key: loss + (0.25 if key[2] == 16 else -0.5) for key, loss in actual.items()}
        rows = margins(actual, swapped)
        self.assertEqual(len(rows), len(TEST) * len(HISTORIES))
        for _, _, tail, windows, predictions, margin in rows:
            self.assertEqual((tail, windows, predictions), (16, 2, 20))
            self.assertAlmostEqual(margin, 0.1)
        short_tail = margins(actual, swapped, tail=1)
        self.assertEqual([row[2] for row in short_tail], [1] * len(rows))
        self.assertEqual([row[3:] for row in short_tail], [row[3:] for row in rows])
        key = next(iter(swapped))
        del swapped[key]
        with self.assertRaisesRegex(ValueError, "target windows differ"):
            margins(actual, swapped)
        del actual[key]
        with self.assertRaisesRegex(ValueError, "target windows differ across histories"):
            margins(actual, swapped)


if __name__ == "__main__":
    unittest.main()
