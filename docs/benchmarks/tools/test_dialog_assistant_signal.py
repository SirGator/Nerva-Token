import unittest

import dialog_assistant_signal as d


class SignalTest(unittest.TestCase):
    def test_strict_common_prefix_and_terminal(self):
        self.assertEqual(d.fork([7, 4], [7, 4, 8]), ([7, 4], 1, 8))
        self.assertEqual(d.fork([4, 7], [6, 7]), ([], 4, 6))
        with self.assertRaises(ValueError):
            d.fork([7], [7])

    def branch(self, rows, free=(4, 6), mode="intact"):
        return d.decision([3], 4, 6, rows, [{"ids": [3, t]} for t in free], 8, mode)[0]

    def test_net_positive_contrast_can_fail_against_same_foil_or_outside(self):
        a, b = (4, 1, 3.0, 0.0, 4.0), (4, 2, 1.0, 2.0, 3.0)
        c = self.branch([a, b], (4, 4))
        self.assertEqual((c["positive"], c["unbalanced"], c["direction"], c["both"]), (1, 1, 0, 0))
        c = self.branch([a, (7, 2, 2.0, 1.0, 3.0)], (4, 7))
        self.assertEqual(
            (c["positive"], c["unbalanced"], c["direction"], c["outsider"]), (1, 0, 1, 1)
        )
        c = self.branch([a, (6, 1, 2.0, 1.0, 3.0)])
        self.assertEqual((c["both"], c["free"]), (1, 1))

    def test_intervention_control_and_free_prefix(self):
        a = (4, 1, 3.0, 0.0, 4.0)
        b = (6, 1, 3.0, 0.0, 4.0)
        self.assertRaises(ValueError, self.branch, [a, b], mode="empty")
        self.assertRaises(ValueError, self.branch, [a, b], (4, 4))
        self.assertRaises(ValueError, self.branch, [a, (6, 1, float("nan"), 0.0, 4.0)])
        c = self.branch([a, (4, 2, 0.0, 3.0, 4.0)], mode="empty")
        self.assertEqual((c["both"], c["positive"]), (0, 0))
        c, _ = d.decision([3], 4, 6, [a, b], [{"ids": [2, 4]}, {"ids": [3, 6]}], 8, "intact")
        self.assertEqual((c["both"], c["free"], c["reachable"]), (1, 0, 0))

    def test_reversible_observations(self):
        q, p = list(d.t.cases("word", "pair"))[:2]
        prefix = {q.prompt: [3], p.prompt: [3, 7], q.answer: [4], p.answer: [6]}
        rows = ["3\t\t4\t6\t4\t1\t1\t0\t2\n", "3,7\t\t6\t4\t6\t1\t1\t0\t2\n"]
        pairs = [("pair", q, p)]
        self.assertEqual(len(d.pack(iter(rows), pairs, prefix)), d.FMT.size * 2)
        with self.assertRaises(ValueError):
            d.pack(iter(rows[::-1]), pairs, prefix)
        with self.assertRaises(ValueError):
            d.pack(iter(rows * 2), pairs, prefix)


if __name__ == "__main__":
    unittest.main()
