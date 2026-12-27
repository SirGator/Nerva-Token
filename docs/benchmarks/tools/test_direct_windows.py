"""Interacting windows can help or hurt even when their sum looks small."""
import unittest

from direct_windows import BITS, attribution


class TestContributions(unittest.TestCase):
    def test_signed_and_inactive_windows(self):
        gains = [7, -4, 0, 2]
        scores = [17+sum(x for x, bit in zip(gains, BITS) if mask & bit) for mask in range(16)]
        self.assertEqual(attribution(scores), gains)

    def test_two_windows_needed_together(self):
        scores = [18 if mask & 5 == 5 else 0 for mask in range(16)]
        self.assertEqual(attribution(scores), [9, 0, 9, 0])

    def test_any_window_is_enough(self):
        self.assertEqual(attribution([0]+[1]*15), [0.25]*4)


if __name__ == "__main__":
    unittest.main()
