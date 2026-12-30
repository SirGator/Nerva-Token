import unittest
from collections import Counter

import dialog_assistant_contrast as c


class MatchedLessons(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.info = c.outline()
        cls.plan = c.schedule(cls.info, c.trainer.SEED)

    def test_equal_coverage_different_orders_and_matched_questions(self):
        self.assertEqual(len(self.plan), 24)
        self.assertEqual(len({tuple(x) for x in self.plan}), 24)
        for e, epoch in enumerate(self.plan, 1):
            ids = [j for a, z in epoch for j in range(a, z)]
            self.assertEqual(sorted(ids), list(range(c.SIZE)))
            self.assertEqual(
                [ids[i : i + 64] for i in range(0, c.SIZE, 64)],
                c.batches(self.info["lengths"], c.trainer.SEED, e),
            )
            for i in range(0, len(ids), 4):
                rows = ids[i : i + 4]
                if rows[0] < c.SYNTH:
                    self.assertEqual(rows, list(range(rows[0], rows[0] + 4)))
                else:
                    for x, y in zip(rows[::2], rows[1::2], strict=True):
                        self.assertLessEqual(
                            abs(self.info["lengths"][x] - self.info["lengths"][y]), 16
                        )

    def test_matching_exposures_and_distinct_supplement(self):
        for arm, expected in zip(c.ARMS, [0, 331560, 323160], strict=True):
            counts = c.plan(self.info, self.plan, arm)
            self.assertEqual(len(counts), 4704)
            self.assertEqual(
                list(map(sum, zip(*counts, strict=True))), [9278208, 1396392, expected]
            )
            row = {"update": 4704, "targets": 1396392, "transitions": 9278208}
            if expected:
                row["interval_mass"] = row["targets"] + expected
            c.exposure([row], counts)
            row["interval_mass"] = row["targets"] + expected + 1
            self.assertRaises(ValueError, c.exposure, [row], counts)
            params = c.settings(arm, c.trainer.SEED)
            self.assertIn("--lessons", params)
            self.assertEqual("--contrast-order" in params, arm != "quartets")
        self.assertRaises(ValueError, c.plan, self.info, [self.plan[0][1:]], "span")
        self.assertRaises(ValueError, list, c.spans([4, 5, 7, 6]))

    def test_objective_is_signed_for_costs_and_gains(self):
        rows = {
            "quartets": Counter(pair=32, phrase=2, other_right=300),
            "first": Counter(pair=56, phrase=10, other_right=276, pair_other=40),
            "span": Counter(pair=50, pair_other=52),
        }
        self.assertEqual(c.criteria(rows), (True, True))
        rows["first"]["other_right"] -= 1
        rows["span"]["pair"] -= 1
        self.assertEqual(c.criteria(rows), (False, False))

    def test_different_pairs_cannot_share_credit(self):
        qs = list(c.t.cases("order", "pair"))[:4]
        replies = [
            {
                "key": q.key,
                "prompt_sha256": c.b.sha(q.prompt),
                "tokens": 2,
                "prompt_tokens": 2,
                "text": q.answer,
                "stop": "stop",
            }
            for q in qs
        ]
        self.assertEqual(c.matched(c.SIMPLE, qs, replies)["simple"], 2)
        for i in (0, 3):
            replies[i]["text"] = "?"
        self.assertEqual(c.matched(c.SIMPLE, qs, replies)["simple"], 0)
        self.assertRaises(ValueError, c.matched, c.SIMPLE, qs[::-1], replies[::-1])


if __name__ == "__main__":
    unittest.main()
