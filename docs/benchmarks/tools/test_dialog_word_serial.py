import unittest
from collections import Counter
from itertools import chain, combinations, permutations, product

import dialog_word_serial as s


class SpellTest(unittest.TestCase):
    def test_orders_are_disjoint_but_projections_match(self):
        for seed in s.SEEDS:
            panel = s.panel(seed)
            parts = panel["train"][21:], panel["novel"]
            words = []
            for groups in parts:
                self.assertEqual(len(groups), 10)
                block = set()
                for g in groups:
                    self.assertEqual(
                        {q.prompt for q in g},
                        {"".join(p) + "?" for p in permutations(g[0].answer[:-1])},
                    )
                    for q in g:
                        self.assertEqual(q.answer, q.prompt[:-1] + ".")
                        block.add(q.answer[:-1])
                self.assertEqual(len(block), 60)
                for i, j in combinations(range(3), 2):
                    self.assertEqual(
                        Counter((a[i], a[j]) for a in block),
                        Counter({p: 2 for p in permutations(s.ALPHABET, 2)}),
                    )
                words.append(block)
            self.assertFalse(words[0] & words[1])
            qs = s.b.questions(panel)
            self.assertEqual(len(qs), 612)
            self.assertEqual(len({q.prompt for q in qs}), 612)
            self.assertEqual({q.limit for q in qs}, {5})
            self.assertEqual(
                {q.prompt[:3] for q in qs if len(q.prompt) == 4},
                {"".join(p) for p in product(s.ALPHABET, repeat=3)},
            )

    def test_order_is_the_only_difference_between_staged_and_mixed(self):
        seed = s.SEEDS.start
        g = s.panel(seed)
        a, b, c = (s.batches(seed, arm, g) for arm in s.ARMS)
        self.assertEqual(Counter(a), Counter(b))
        self.assertNotEqual(a, b)
        self.assertTrue(all(len(q.prompt) < 4 for q in chain.from_iterable(a[:375])))
        for t in (a, b, c):
            self.assertEqual(len(t), 1500)
            self.assertEqual({len(k) for k in t}, {24})
            self.assertTrue(set(chain.from_iterable(t)) <= set(chain.from_iterable(g["train"])))
        self.assertEqual(
            Counter(len(q.prompt) for q in chain.from_iterable(a)), {2: 3600, 3: 10800, 4: 21600}
        )
        self.assertEqual(set(chain.from_iterable(c)), set(chain.from_iterable(g["train"][21:])))

    def test_correct_order_and_first_stop(self):
        block = s.orders("ACB")
        y = {q.prompt: q.answer + "X" for q in block}
        self.assertEqual(s.score([block], y)["complete"], 1)
        y["ACB?"] = "ABC.X"
        y["ABC?"] = "ABCX."
        y["BCA?"] = "B.CA."
        c = s.score([block], y)
        self.assertEqual(
            [c[k] for k in ("exact", "complete", "items", "ended", "spelled")], [3, 0, 4, 4, 4]
        )
        self.assertEqual(c["position", 2], 4)
        y["ABC?"] = "ABC."
        with self.assertRaises(ValueError):
            s.score([block], y)


if __name__ == "__main__":
    unittest.main()
