"""Small counterexamples for decision and distance audit."""
import unittest
from direct_local_bounds import common_until, counts, witness


class Bounds(unittest.TestCase):
    def test_decisions_are_paired_and_the_mapping_matters(self):
        order = (0, 1, 2, 3)
        self.assertEqual(counts("04141404", order, 0), 4)
        self.assertEqual(counts("04141404", order, 1), 0)
        self.assertEqual(counts("04151454", order, 0), 2)
        with self.assertRaises(AssertionError):
            counts("04", order, 0)

    def test_incomparable_history_after_first_difference_or_tie(self):
        self.assertEqual(common_until("0414", "0414"), 4)
        self.assertEqual(common_until("0414", "0404"), 2)
        with self.assertRaises(AssertionError):
            common_until("0415", "0415")

    def test_single_ulp_is_recovered_exactly(self):
        vector = witness("1,1.0000001,0,0,0")
        self.assertEqual(vector[1] - vector[0], 2**-23)
        with self.assertRaises(AssertionError):
            witness("1,nan,0,0,0")
