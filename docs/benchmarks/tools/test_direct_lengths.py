"""Both lengths use the same phase and total training budget."""
import unittest

from direct_lengths import EXTENDED, GRID, budget


class TestLengths(unittest.TestCase):
    def test_quarter_schedule(self):
        for arm, course in GRID.items():
            with self.subTest(arm=arm):
                self.assertEqual(budget(course, 4), ("FineTuning", 4064256))
                self.assertEqual([budget(course, q)[0] for q in range(5)],
                                 ["Development"] * 3 + ["Consolidation", "FineTuning"])

    def test_reuses_development_and_extends_consolidation(self):
        self.assertEqual(list(EXTENDED), ["mixed", "interleaved", "short-then-mix", "long-then-mix"])
        for arm, course in EXTENDED.items():
            with self.subTest(arm=arm):
                for q in range(4):
                    self.assertEqual(budget(course, q), budget(GRID[arm], q))
                self.assertEqual(budget(course, 4), ("Consolidation", 4064256))
                self.assertEqual(budget(course, 6)[0], "Consolidation")
                self.assertEqual(budget(course, 7)[0], "FineTuning")
                self.assertEqual(budget(course, 8), ("FineTuning", 8128512))
