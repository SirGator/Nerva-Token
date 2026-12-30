import unittest
from collections import Counter

import dialog_assistant_feedback as m


class FeedbackTest(unittest.TestCase):
    def test_exactly_the_first_decision_branches(self):
        rows = m.panel()
        self.assertEqual(len(rows), 556)
        self.assertEqual(
            Counter(q.task for q, _, _ in rows),
            {"word": 96, "change": 96, "evidence": 96, "order": 96, "python": 76, "json": 96},
        )
        for (u, i, j), (v, a, b) in zip(rows[::2], rows[1::2], strict=True):
            self.assertEqual((a, b), (j, i))
            self.assertNotEqual(i, j)
            self.assertNotEqual(u.prompt, v.prompt)
        lines = m.requests(rows).splitlines()
        self.assertEqual(len(lines), 556)
        self.assertTrue(all(v.endswith("\t0\t2") for v in lines))

    def test_wait_changes_only_the_initial_delay(self):
        rows = m.panel()
        original = m.requests(rows).splitlines()
        delayed = m.requests(rows, 3).splitlines()
        self.assertEqual(delayed, [v[:-3] + "3\t2" for v in original])

    def test_one_tick_letters_and_gaps_are_expressed_in_physical_ticks(self):
        plan = m.trainer.recipe("all", 17034)
        plan[5] = 1
        plan += ["--input-pauses", "uniform", 2, 1, "--response-wait", 3]
        rows = m.panel()[:2]
        self.assertTrue(
            all(line.endswith("\t3\t3\t2") for line in m.timed_requests(rows, plan).splitlines())
        )
        with self.assertRaises(ValueError):
            m.requests(rows, period=5)

    def test_observation_invariants(self):
        m.validate((0, 0, 0.0, 0.0, 42, 42, 1.0, 2.0, 1.0, 2.0), 0)
        m.validate((2, 2, 0.04, 1.0, 1, 2, 1.0, 2.0, 0.0, 3.0), 2)
        for row in [
            (0, 1, 1.0, 1.0, 1, 2, 1.0, 1.0, 0.0, 1.0),
            (0, 0, 0.0, 0.0, 1, 2, 1.0, 1.0, 1.0, 1.0),
            (0, 0, 0.0, 0.0, 1, 1, 1.0, 1.0, 1.0, float("nan")),
            (0, 0, 0.0, 0.0, 642, 642, 1.0, 1.0, 1.0, 1.0),
        ]:
            self.assertRaises(ValueError, m.validate, row, 0)
        self.assertRaises(ValueError, m.validate, (2, 2, 0.1, 0.2, 1, 2, 1.0, 2.0, 0.0, 3.0), 2)


if __name__ == "__main__":
    unittest.main()
