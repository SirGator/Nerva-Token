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


class TestGrouping(unittest.TestCase):
    def test_answers_are_grouped_by_scene_even_if_shuffled(self):
        from direct_assignment import correct_sets
        from itertools import product
        rows = []
        for a, b in (("Tor", "Bach"), ("Bach", "Tor")):
            for (x, y), q in product([("Hund", "Hahn"), ("Hahn", "Hund")], ("Tor", "Bach")):
                rows.append(dict(prompt=f"<s> Am {a} steht ein {x} . Am {b} steht ein {y} . Vom {q} her",
                                 target="ok", continuation="ok"))
        self.assertEqual(list(map(len, correct_sets(rows[::2]+rows[1::2]))), [4, 2, 1])
        rows[0]["continuation"] = "wrong"
        self.assertEqual(list(map(len, correct_sets(rows))), [3, 1, 0])
        with self.assertRaises(ValueError):
            correct_sets(rows[1:])
        with self.assertRaises(ValueError):
            correct_sets(rows+[rows[0]])
