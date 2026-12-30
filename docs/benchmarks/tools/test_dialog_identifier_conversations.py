import unittest
from collections import Counter

import dialog_identifier_conversations as x
import dialog_identifier_cycles as cycles


class MultiRequest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = x.cases()
        cls.order = x.requests(cls.cases)

    def test_schedule(self):
        self.assertEqual(len(self.order), 3072 * 8)
        self.assertEqual(len({q.prompt for q in self.cases}), 3072)
        for i in range(8):
            self.assertEqual(Counter(self.order[i::8]), Counter(self.cases))
        for i in range(0, len(self.order), 8):
            self.assertEqual(len(set(self.order[i : i + 8])), 8)
        self.assertEqual(
            Counter(map(x.category, self.cases)),
            {
                "terminal": 512,
                "late": 512,
                "letters": 512,
                "combination": 256,
                "permutation": 256,
                "paraphrase": 256,
                "digits": 256,
                "fresh": 256,
                "identifier": 256,
            },
        )

    def test_timing(self):
        t = x.p.budget()[0]
        self.assertEqual(x.recipe(1), x.p.recipe(x.SEED))
        for n in x.COUNTS:
            self.assertEqual(x.p.budget(turns=n), (t + 145152 - 145152 // n, 963486))
        for n in (0, -1, 3, 7, 33):
            with self.assertRaises(ValueError):
                x.p.budget(turns=n)
            with self.assertRaises(ValueError):
                x.p.base.engines.direct(None, [1], turns=n)

    def test_mixed_counts_include_the_actual_number_of_links(self):
        for k, links in (("pairs", 72576), ("quarter", 54432), ("half", 36288), ("four", 72576)):
            self.assertEqual(x.p.scheduled_budget(cycles.recipe(k)), (6109254 + links, 963486))
        for value in ("0", "1,3", "2,0", "2,", "1", "1,1"):
            with self.assertRaises(ValueError):
                x.p.scheduled_budget(["--turns", value])
        for n in x.COUNTS:
            self.assertEqual(x.p.scheduled_budget(x.recipe(n)), x.p.budget(turns=n))

    def test_isolated_answer_and_resets_are_checked(self):
        old = {
            q.key: {
                "key": q.key,
                "prompt": q.prompt,
                "text": q.answer,
                "ids": [2, 1],
                "tokens": 2,
                "stop": "stop",
                "prompt_tokens": 2,
            }
            for q in self.cases
        }
        rows = [old[q.key] for q in self.order]
        rows[1] = dict(rows[1], text="bad")
        rows[-1] = dict(rows[-1], text="bad")
        c = x.measure(old, self.cases, rows)
        self.assertEqual(
            (c[1, "correct"], c[2, "lost"], c[3, "complete"], c[8, "complete"]),
            (3072, 1, 3071, 3070),
        )
        self.assertEqual(c["retained"], 3072 - len({self.order[i].key for i in (1, -1)}))
        self.assertEqual(sum(c["positions", i] for i in range(9)), 3072)
        self.assertEqual(sum(i * c["positions", i] for i in range(9)), len(rows) - 2)
        self.assertEqual(
            sum(c["retained", k] for k in set(map(x.category, self.cases))), c["retained"]
        )
        rows[8] = dict(rows[8], text="bad")
        with self.assertRaises(ValueError):
            x.measure(old, self.cases, rows)
