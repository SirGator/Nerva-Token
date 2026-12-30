import unittest

import dialog_word_delay_onset as x


class Onset(unittest.TestCase):
    def test_matched_budgets_and_exposure(self):
        for names, cost in [
            (("none",), 0),
            (("start", "near", "edge", "later"), 1),
            (("far", "warm", "full"), 4),
        ]:
            for name in names:
                self.assertEqual(x.onset_budget(name), cost * 2448 * 24)
        g, s, o = x.plan(16530, "spread-more-none")
        a, b, c = x.plan(16530, "spread-more-near")
        self.assertEqual((g, s, o), (a, b, c[:-3]))
        self.assertEqual(c[-3:], ["--quiet-start", "0,1,2", "1"])
        tasks = list(x.requests(g["novel"]))
        self.assertEqual(len(tasks), 5 * 9 * 144)
        for i, j, q, line in tasks:
            left, n, _, right, onset, generation = line.rstrip().split("\t")
            self.assertEqual(bytes.fromhex(left + right).decode(), q.prompt)
            self.assertEqual((n, onset, generation), (str(j), f"onset={i}", "generate=2"))

    def test_joint_over_all_conditions(self):
        t = {(a, b): {"AB", "BA"} for a in range(3) for b in range(9)}
        t[2, 7] = {"AB", "CA"}
        self.assertEqual(x.intersection(t, range(3), range(9)), {"AB"})
        self.assertEqual(x.intersection(t, range(2), range(9)), {"AB", "BA"})
