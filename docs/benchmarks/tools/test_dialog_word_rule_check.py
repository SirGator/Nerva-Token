import unittest
from collections import Counter

import dialog_word_rule_check as q

s, u = q.s, q.u


def labels(seed):
    a = []
    b = []
    for (part, age), words in s.episodes(seed):
        if part == "same" and age == 15:
            replies = [[v.answer for v in s.trajectory(i, words)] for i in range(2)]
            a.append(((part, age), words, replies))
    for part, age, words, at, options in u.cases(seed):
        if part == "neutral":
            replays = {o: [v.answer for v in u.turns(words, at, o)] for o in options}
            b.append((part, age, words, at, replays))
    return a, b


class RuleCheck(unittest.TestCase):
    def test_require_22_complete_trajectories_for_the_same_pair(self):
        seed = 16531
        a, b = labels(seed)
        self.assertEqual(Counter(q.families(seed, a, b).values()), {22: 72})
        a[0][-1][0][0] = ".."
        b[0][-1][0, 0][-1] = ".."
        b[1][-1][1, 0][1] = ".."
        self.assertEqual(Counter(q.families(seed, a, b).values()), {20: 1, 21: 1, 22: 70})
        with self.assertRaises(ValueError):
            q.families(seed, a, b[1:])

    def test_only_order_changes_on_repetition(self):
        n = s.UPDATES
        seq = q.batches(16530, 3)
        self.assertEqual(seq[: 2 * n], q.batches(16530, 2))
        self.assertEqual(seq[:n], q.batches(16530, 1))
        for j in (1, 2):
            self.assertEqual(Counter(seq[:n]), Counter(seq[j * n : j * n + n]))
            self.assertNotEqual(seq[:n], seq[j * n : j * n + n])

    def test_boundaries(self):
        by = {}
        for i, k in enumerate(q.SEEDS):
            by[k, q.PRIMARY] = Counter(
                {
                    "joint": 72 if i < 15 else 0,
                    ("all", 16): 144 if i < 16 else 0,
                    "eight": 36 if i < 16 else 0,
                }
            )
            by[k, q.SHORT] = Counter(joint=57 if i < 15 else 0)
            by[k, q.FEEDFORWARD] = Counter(joint=62 if i < 15 else 0)
        self.assertTrue(all(v[-1] for v in q.evaluate(by).values()))
        by[q.SEEDS[0], q.PRIMARY]["joint"] -= 1
        by[q.SEEDS[0], q.PRIMARY]["eight"] -= 1
        self.assertFalse(q.evaluate(by)["primary"][-1])
        self.assertFalse(q.evaluate(by)["transfer"][-1])
