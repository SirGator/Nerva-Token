import unittest
from collections import Counter

import dialog_identifier_spacing as m


class SpacingTest(unittest.TestCase):
    def test_strictly_equal_exposure(self):
        for arm in m.ARMS:
            plan = m.lessons(arm)
            self.assertEqual(len(plan), 18)
            rows = Counter()
            for step in plan:
                ids = [i for a, b in step for i in range(a, b)]
                self.assertEqual(len(ids), m.B)
                self.assertEqual({i % m.B for i in ids}, set(range(m.B)))
                rows.update(ids)
            self.assertEqual(rows, dict.fromkeys(range(3 * m.B), 6))
        self.assertEqual(m.budget(), (6008088, 963486))

    def test_questions_matched(self):
        rows = m.corpus().splitlines()
        self.assertEqual(len(rows), 3 * m.B)
        for j in range(m.B):
            self.assertEqual(len({v.split("\t")[1] for v in rows[j :: m.B]}), 1)
        cases = [*m.d.questions(), *m.base.task.panel()]
        self.assertEqual(len({q.key for q in cases}), 2560)
        for j in range(512):
            self.assertEqual(len({q.answer for q in cases[j::512]}), 1)
        replies = [
            {"key": q.key, "prompt": q.prompt, "stop": "stop", "text": q.answer, "tokens": 1}
            for q in cases
        ]
        take = m.summarize(replies)
        self.assertEqual(take["all-five"]["both"], 256)
        replies[-1]["text"] = "wrong"
        after = m.summarize(replies)
        self.assertEqual(after["together"], take["together"])
        self.assertEqual(after["three"]["both"], 255)
        with self.assertRaises(ValueError):
            m.summarize(replies[:-1])
