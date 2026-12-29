import unittest
from collections import Counter

import dialog_word_rehearsal as x


def groups(seq):
    return Counter(g[j : j + 6] for g in seq for j in range(0, 24, 6))


class RehearsalTest(unittest.TestCase):
    def test_equal_budgets_and_shared_complete_four_epochs(self):
        seed = 16530
        source, _, code, _ = x.tail.prepare(seed, "finish")
        ref = source + source[::2]
        same = groups(ref)
        counts = code.usage(ref)
        for arm in x.ARMS:
            seq, opts, ports, ids = x.prepare(seed, arm)
            self.assertEqual(len(seq), 5724)
            self.assertEqual(groups(seq), same)
            self.assertEqual(code.vocab, ports.vocab)
            self.assertEqual(code.usage(seq), counts)
            self.assertEqual(len(ids.splitlines()), 144)
            self.assertEqual(opts[-3:], ["--phase-ends", "954", "1908"])
            if arm not in ("blocked", "throughout"):
                self.assertEqual(seq[:3816], source)
            if arm != "together":
                self.assertEqual(Counter(seq), Counter(ref))

    def test_changed_question_order_or_history_is_detected(self):
        obs = [{"sha256": str(i), "questions": "q", "ids": [[0, 1]]} for i in range(4)]
        ref = {"runs": [{"seed": 7, "arm": "finish", "observations": obs}]}
        after = [dict(o) for o in obs] + [{}, {}]
        data = {"runs": [{"seed": 7, "arm": "changes", "observations": after}]}
        x.compare(data, ref)
        after[2]["ids"] = [[1, 0]]
        with self.assertRaises(ValueError):
            x.compare(data, ref)
