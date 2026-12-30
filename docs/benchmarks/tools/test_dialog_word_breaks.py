import unittest

import dialog_word_breaks as b


class TimingIntersections(unittest.TestCase):
    def test_schedules_align_across_both_questions(self):
        seed = 16530
        _, _, code, _ = b.t.p.m.prepare(seed, "changes")
        self.assertEqual(len(list(b.t.requests(seed, code, b.extra))), 3 * 192)
        for t in b.t.panel(seed):
            whole = code.encode(t[2])
            for i, (_, a, n, tail) in zip((1, 2, -4), b.extra(t), strict=True):
                self.assertEqual(code.encode(a), whole[:i])
                self.assertEqual(code.encode(tail), whole[i:])
                self.assertEqual(n, 1)

    def test_same_id_must_work_in_every_condition(self):
        rows = [{k: (1, True, 4) for k in b.MAP.values()} for _ in range(8)]
        rows[0]["question-before"] = (1, False, 4)
        rows[3]["question-inside"] = (1, False, 4)
        rows[6]["prefix-first"] = (1, False, 4)
        rows[7]["query-start"] = (1, False, 4)
        metrics = b.score(rows, (0, -3, -3))
        self.assertEqual(metrics["natural"], 4)
        self.assertEqual(metrics["trained"], 3)
        self.assertEqual(metrics["trained-square"], 1)
        self.assertEqual(metrics["query"], 2)
        self.assertEqual(metrics["seven"], 2)
        self.assertEqual(metrics["nine"], 1)
        self.assertEqual(metrics["ten"], 0)
        self.assertEqual(metrics["definition-square"], 1)
        with self.assertRaises(ValueError):
            b.score(rows[:-1], (0, -3, -3))
