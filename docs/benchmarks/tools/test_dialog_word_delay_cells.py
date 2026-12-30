import unittest

import dialog_word_delay_cells as c


class MatchedIntervals(unittest.TestCase):
    def test_prompts_form_a_balanced_square_and_interaction_cancels_offsets(self):
        names = list(c.pairs(16608))
        self.assertEqual(len(names), 6)
        for name in names:
            self.assertEqual(len(set(c.prompts(name))), 4)
            self.assertEqual([q[:2] == q[-2:] for q in c.prompts(name)], [True, False, False, True])
        self.assertEqual(c.mixed([[1, 4], [0, 2], [0, 5], [1, 3]]), [0.5, 0])
        self.assertTrue(c.ordered([5, 2, 1, 3]))
        self.assertFalse(c.ordered([2, 2, 1, 3]))
        self.assertTrue(c.reversed_order([0, 5, 4, 1]))
        self.assertFalse(c.reversed_order([1, 1, 1, 1]))
        self.assertLess(c.alignment([-1, 1], [1, -1]), 0)

    def test_equal_duration_and_same_content(self):
        rows = list(c.requests(16608, "transfer"))
        self.assertEqual(len(rows), 6 * 3 * 2 * 3 * 4)
        for row in rows:
            a, b, s, w, ta, tb = row.strip().split("\t")
            self.assertEqual(a, b)
            self.assertEqual(len(bytes.fromhex(a + s)), 5)
            self.assertEqual(w, "2")
            left, right = ta.split(":"), tb.split(":")
            self.assertEqual(left[0], "0")
            self.assertIn(right[0], ("2", "3"))
            self.assertEqual(left[1], right[1])
        self.assertEqual(len(list(c.requests(16608, "population"))), 6 * 3 * 3 * 5 * 4)
        with self.assertRaises(ValueError):
            list(c.requests(16608, "other"))

    def test_malformed_records_are_rejected(self):
        with self.assertRaises(ValueError):
            c.encode(iter(["7\t1\t" + "\t".join(["0"] * 11)]), 16608, "transfer", [])
        with self.assertRaises(ValueError):
            c.finite([0.0, float("inf")], 2)
        with self.assertRaises(ValueError):
            c.finite([0.0, 1.0], 54)
