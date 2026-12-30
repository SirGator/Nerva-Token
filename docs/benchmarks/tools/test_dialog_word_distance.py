import unittest
from collections import Counter

import dialog_word_distance as d


class Distance(unittest.TestCase):
    def setUp(self):
        self.items = d.e.panel(16608)["novel"]

    def test_schedule_does_not_change_query_or_answer(self):
        rows = list(d.requests(self.items))
        self.assertEqual(len(rows), 8064)
        counts = Counter()
        for n, cut, q, line in rows:
            left, t, c, right, generate = line.rstrip("\n").split("\t")
            self.assertEqual((int(t), c, generate), (n, cut, "generate=2"))
            self.assertEqual(bytes.fromhex(left).decode(), q.prompt[:2])
            self.assertEqual(bytes.fromhex(right).decode(), q.prompt[2:])
            counts[n, cut] += 1
        self.assertEqual(set(counts.values()), {144})

    def test_incoming_and_reciprocal_are_distinct(self):
        y = {q.prompt: q.answer for g in self.items for q in g}
        names, row = d.assess(self.items, y)
        self.assertEqual(len(names), 12)
        self.assertEqual((row["incoming"], row["reciprocal"]), (12, 6))
        for q in self.items[0]:
            y[q.prompt] = ".."
        _, row = d.assess(self.items, y)
        self.assertEqual((row["incoming"], row["complete"], row["reciprocal"]), (0, 11, 5))
        self.assertEqual(row["double-dot"], 12)
        # One fixed positive cue can solve a sample without using the history.
        for g in self.items:
            for j, q in enumerate(g):
                y[q.prompt] = "1." if j == 0 else "2."
        _, row = d.assess(self.items, y)
        self.assertEqual((row["incoming"], row["complete"], row["reciprocal"]), (0, 1, 0))
        with self.assertRaises(ValueError):
            d.assess(self.items[:-1], y)
