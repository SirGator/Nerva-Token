"""Check the predeclared minima and paired improvement independently."""
import unittest
from direct_assignment import verdict


class TestAssignment(unittest.TestCase):
    def test_require_every_graph_and_a_mean_of_five(self):
        self.assertEqual(verdict([34, 34, 34], [29, 29, 29]), (True, True))
        self.assertEqual(verdict([48, 33, 48], [5, 5, 5]), (False, True))
        self.assertEqual(verdict([48, 48, 48], [30, 30, 48]), (True, False))
        self.assertEqual(verdict([35, 38, 40], [30, 33, 36]), (True, False))
        with self.assertRaises(ValueError):
            verdict([48], [40])
