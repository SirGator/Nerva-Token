import unittest
from collections import Counter

import dialog_word_rule_transfer as tx
import dialog_word_standing_rule_check as check

s = check.s


class StandingRule(unittest.TestCase):
    def test_matched_orders_one_cue_per_trajectory(self):
        for plan in ("repeat", "distinct"):
            seen = set(s.n.names(16530, s.r.BALANCED))
            if plan == "repeat":
                seen.update(a + a for a in s.r.LETTERS)
            counts = []
            for n in (1, 4, 12):
                seq = s.batches(16530, plan, n, 6)
                total = Counter()
                for batch in seq:
                    self.assertEqual(len(batch), 24)
                    for i in range(0, 24, 2 * n):
                        a, b = batch[i : i + n], batch[i + n : i + 2 * n]
                        for j, (u, v) in enumerate(zip(a, b, strict=True)):
                            word = u.prompt[-3:-1]
                            self.assertIn(word, seen)
                            self.assertEqual(u, s.cue(0, word, j == 0))
                            self.assertEqual(v, s.cue(1, word, j == 0))
                            total[word] += 1
                counts.append(total)
            self.assertEqual(set(counts[0]), seen)
            self.assertEqual(len(set(counts[0].values())), 1)
            self.assertEqual(counts, [counts[0]] * 3)
        with self.assertRaises(ValueError):
            s.batches(16530, "repeat", 8, 6)

    def test_neutral_prompts_no_answer_leak(self):
        seed = 16930
        for (kind, age), items in s.episodes(seed):
            a, b = (s.trajectory(role, items) for role in (0, 1))
            self.assertEqual(a[0].prompt[1:], b[0].prompt[1:])
            self.assertEqual([x.prompt for x in a[1:]], [x.prompt for x in b[1:]])
            self.assertNotEqual(a[-1].answer, b[-1].answer)
            if kind == "same":
                self.assertEqual(len(a), age + 1)
                self.assertEqual([x.answer for x in a[:-1]], [x.answer for x in b[:-1]])
            else:
                self.assertTrue(all(u.answer != v.answer for u, v in zip(a, b, strict=True)))
        self.assertEqual(len(tx.matched(seed)), 72)
        key, items = tx.matched(seed)[0]
        self.assertEqual(key, ("same", 15))
        rows = list(s.requests([(key, items)], "traces"))
        self.assertEqual([i for i, row in enumerate(rows) if "carry" not in row], [0, 16])
        self.assertEqual([i for i, row in enumerate(rows) if "traces" in row], [15, 31])

    def test_earlier_error_loses_pair_even_with_correct_final(self):
        rows = [(("same", 1), ("CC", "AB"), (("C.", "A."), ("..", "B.")))]
        c = s.outcomes(rows)
        self.assertEqual((c["final", 1], c["strict", 1]), (1, 0))
        c = s.outcomes([(("sequence", 2), ("AB", "CD"), (("A.", "C."), ("A.", "D.")))])
        self.assertEqual((c["both", 2], c["all", 2]), (1, 0))

    def test_timing_and_counterfactual(self):
        q = tx.encoded(("AA", "BB", "CF"), 1, 2).strip().split("\t")
        self.assertEqual(
            [bytes.fromhex(f).decode() for f in q[:3]], ["1AA?A.BB?B.C", "2AA?A.BB?B.C", "F?"]
        )
        self.assertEqual(q[3:], ["2", "4:2,9:2", "4:2,9:2"])
        with self.assertRaises(ValueError):
            tx.encoded(("AB", "CF"), 1, 1)
        for i, k in enumerate(tx.paths.GROUPS):
            c = tx.judges([int(bool(j & (1 << i))) for j in range(16)], "AB")
            self.assertEqual((c[k], c[k + "-alone"], c["mixed"]), (1, 1, 0))
        c = tx.judges([int(j > 0) for j in range(16)], "AB")
        self.assertEqual((c["eligible"], c["mixed"]), (1, 1))
        self.assertFalse(tx.judges([0] * 16, "AB"))

    def test_static_only_disables_short_writes(self):
        opts = check.settings(16928, check.ARMS[check.PRIMARY])
        without = check.settings(16928, check.ARMS[check.STATIC])
        self.assertEqual(
            [(a, b) for a, b in zip(opts, without, strict=True) if a != b], [("0.65", "0")]
        )
