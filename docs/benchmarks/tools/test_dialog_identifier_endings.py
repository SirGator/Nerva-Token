import unittest
from collections import Counter

import dialog_identifier_endings as m


class EndingTest(unittest.TestCase):
    def test_equal_budgets_and_one_example_per_slot(self):
        for arm in m.ARMS:
            lessons = m.lessons(arm)
            self.assertEqual(len(lessons), 18)
            rows = Counter()
            for step in lessons:
                ids = [i for a, b in step for i in range(a, b)]
                self.assertEqual(len(ids), 8064)
                self.assertEqual(len(set(ids)), 8064)
                if arm != "parallel":
                    self.assertEqual({i % 8064 for i in ids}, set(range(8064)))
                rows.update(ids)
            self.assertEqual(rows, dict.fromkeys(range(16128), 9))
        self.assertEqual(m.budget(), (6109254, 963486))

    def test_only_the_period_varies(self):
        rows = m.corpus().splitlines()
        self.assertEqual(len(rows), 16128)
        scoped = set(map(int, m.lex.selection().splitlines()))
        for i, (a, b) in enumerate(zip(rows[: m.B], rows[m.B :], strict=True)):
            self.assertEqual(b, a if i in scoped else a.replace("\t", ".\t"))
        self.assertEqual(m.d.ARMS[0], "late")
        self.assertEqual(m.d.ARMS[-1], "terminal")
        qs = m.probes()
        self.assertEqual(len(qs), 3584)
        self.assertEqual(len({q.key for q in qs}), len(qs))
        for j in range(512):
            self.assertEqual(len({q.answer for q in qs[j::512]}), 1)

    def test_conjunction_scores(self):
        rows = [
            {"key": q.key, "prompt": q.prompt, "stop": "stop", "text": q.answer, "tokens": 1}
            for q in m.probes()
        ]
        v = m.summarize(rows)
        self.assertEqual(v["together"]["all"], (64, 32, 0))
        self.assertEqual(v["punctuation"]["both"], 256)
        # One invalid response spoils the corresponding pair at every level.
        rows[0]["stop"] = "invalid"
        for k in ("together", "positions", "punctuation"):
            self.assertEqual(
                m.summarize(rows)[k], {"correct": 511, "both": 255, "all": (63, 31, 0)}
            )
        with self.assertRaises(ValueError):
            m.summarize(rows[:-1])
