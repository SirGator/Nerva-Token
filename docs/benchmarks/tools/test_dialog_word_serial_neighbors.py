import unittest
from collections import Counter
from itertools import chain

import dialog_word_serial_neighbors as x


class ImmediateNeighbors(unittest.TestCase):
    def test_exact_contrast_and_equal_frequency_per_pass(self):
        for seed in x.s.SEEDS:
            parts = x.h.partitions(seed)
            seen = x.triples(parts["triple"])
            for later in (False, True):
                group = x.neighbors(parts, later)
                self.assertEqual(len(group), 90)
                self.assertEqual(Counter(y for _, *ys in group for y in ys), Counter(seen * 3))
                for q, a, b in group:
                    differing = [i for i in range(3) if q.prompt[i] != a.prompt[i]]
                    self.assertEqual(len(differing), 1)
                    i = differing[0]
                    self.assertEqual(q.prompt.count(q.prompt[i]), 2)
                    self.assertEqual(q.prompt.index(q.prompt[i]) != i, later)
                    self.assertEqual([j for j in range(3) if q.prompt[j] != b.prompt[j]], [i])
                    self.assertNotEqual(a, b)

    def test_only_completed_words_move_in_shift_control(self):
        seed = x.s.SEEDS.start
        parts = x.h.partitions(seed)
        old = x.h.batches(seed, "balanced", parts)
        plans = {o: x.plan(seed, o, parts) for o in x.ORDERS}
        only_long = {}
        for name, plan in plans.items():
            self.assertEqual(len(plan), len(old))
            for a, b in zip(plan, old, strict=True):
                if len(b[0].prompt) < 4:
                    self.assertEqual(a, b)
                else:
                    self.assertTrue(all(len(item.prompt) == 4 for item in a))
            self.assertEqual(Counter(chain.from_iterable(plan)), Counter(chain.from_iterable(old)))
            only_long[name] = [a for a in plan if len(a[0].prompt) == 4]
        self.assertEqual(x.together(old, parts), Counter({0: 7200}))
        self.assertEqual(x.together(plans["near"], parts)[0], 0)
        self.assertEqual(x.together(plans["near"], parts)[1], 0)
        for i in range(0, 900, 5):
            n, c, j = ([*chain.from_iterable(only_long[key][i : i + 5])] for key in x.ORDERS)
            self.assertEqual(n[::3], c[::3])
            self.assertEqual(Counter(n), Counter(j))
            for k in (1, 2):
                neighbors = n[k::3]
                self.assertEqual(c[k::3], neighbors[-8:] + neighbors[:-8])

    def test_rule_uses_losses_and_wins(self):
        a = [Counter(single=6, pair=30, full=6, repeat=30) for _ in range(6)]
        b = [Counter(single=6, pair=30, full=6, repeat=21) for _ in range(6)]
        self.assertTrue(x.contrast(a, b)[-1])
        a[0]["pair"] = 19
        self.assertFalse(x.contrast(a, b)[-1])
        a[0]["pair"] = 30
        b[0]["full"] = 10
        self.assertFalse(x.contrast(a, b)[-1])
        b[0]["full"] = 9
        b[0]["repeat"] = 22
        self.assertFalse(x.contrast(a, b)[-1])


if __name__ == "__main__":
    unittest.main()
