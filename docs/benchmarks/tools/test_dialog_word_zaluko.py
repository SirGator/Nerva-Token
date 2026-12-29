import unittest
from collections import Counter
from itertools import chain

import dialog_word_zaluko as z


class WordTest(unittest.TestCase):
    def test_unseen_triples_but_familiar_parts(self):
        for seed in z.SEEDS:
            train, new = [z.names(seed, k) for k in (z.TRAIN, z.NEW)]
            self.assertEqual(len(set(train + new)), 36)
            self.assertIn("Zaluko", new)
            self.assertIn("Koluza", new)
            for i in (0, 2):
                self.assertLessEqual({x[i : i + 4] for x in new}, {x[i : i + 4] for x in train})
            for i in (0, 2, 4):
                for pool in (train, new):
                    self.assertEqual(len(Counter(x[i : i + 2] for x in pool)), 6)
                    self.assertEqual(
                        {len(pool) // 6}, set(Counter(x[i : i + 2] for x in pool).values())
                    )
            for pool in (train, new):
                examples = list(z.triples(pool))
                self.assertTrue(all(len(set(t)) == 3 for t in examples))
                for i in (0, 1, 2):
                    self.assertEqual(
                        Counter(t[i] for t in examples), {x: len(pool) - 1 for x in pool}
                    )

    def test_context_controls_and_coverage(self):
        groups = z.panel(16530)
        qs = z.b.questions(groups)
        self.assertEqual(len(qs), len({q.prompt for q in qs}))
        self.assertEqual(len(qs), 5510)
        self.assertTrue(set("".join(q.prompt + q.answer for q in qs)) <= set(z.ALPHABET))
        for k in z.QUERY:
            counts = Counter(q.answer for q in chain.from_iterable(groups[k]))
            self.assertEqual(len(counts), 3)
            self.assertEqual(set(counts.values()), {528})
        self.assertEqual(
            {
                len(q.prompt)
                for q in qs
                if q.prompt.startswith("Ein ")
                and q not in list(chain.from_iterable(groups["single"]))
            },
            {81},
        )
        self.assertEqual(
            groups["value"][0][3].prompt,
            "Ein Zaluko ist ein Wolf. Ein Lukofe ist ein Rabe. Wie viele Beine hat ein Zaluko?",
        )
        self.assertEqual([q.answer for q in groups["value"][0][3:6]], ["4.", "2.", "?."])
        self.assertEqual([q.answer for q in groups["position"][0][3:6]], ["1.", "2.", "?."])
        with self.assertRaises(ValueError):
            z.group("a", "b", "a", "position")

    def test_refusal_is_distinct_from_guessing(self):
        groups = z.panel(16530)
        qs = z.b.questions(groups)
        for word, unknown, hidden in [("?.", 12, 0), ("2.", 0, 12), ("4.", 0, 12), ("xx", 0, 0)]:
            s = z.evaluate(groups, dict.fromkeys((q.prompt for q in qs), word))
            self.assertEqual((s["bare"]["exact"], s["bare"]["hidden"]), (unknown, hidden))
            self.assertEqual(s["value"]["complete"], 0)
            self.assertEqual(s["value"]["rejected"], 132 if word == z.UNKNOWN else 0)
        out = z.evaluate(groups, {q.prompt: q.answer for q in qs})
        self.assertEqual(out["value"]["full"], 132)
        self.assertEqual(out["both"]["complete"], 132)

    def test_curriculum_matches_tasks(self):
        seed = 16530
        ref = z.training(seed, "staged")
        for arm in ("mixed", "repeat", "combined"):
            seq = z.training(seed, arm)
            self.assertEqual(len(seq), 4416)
            self.assertEqual(Counter(chain.from_iterable(seq)), Counter(chain.from_iterable(ref)))
            if arm != "combined":
                self.assertEqual(Counter(seq), Counter(ref))
            else:
                for batch in seq:
                    for q, r in zip(batch[:12], batch[12:], strict=True):
                        self.assertEqual(
                            (q.prompt[:50], q.prompt[-7:]), (r.prompt[:50], r.prompt[-7:])
                        )
        self.assertNotIn(
            z.UNKNOWN, {q.answer for q in chain.from_iterable(z.training(seed, "known"))}
        )
        self.assertEqual(z.training(seed, "contrast"), z.training(seed, "contrast-2"))
