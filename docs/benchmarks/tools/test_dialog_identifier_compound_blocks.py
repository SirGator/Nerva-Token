import unittest
from collections import Counter
from itertools import combinations, product

import dialog_identifier_compound_blocks as t


class GroupedNames(unittest.TestCase):
    def test_exact_training_cycles(self):
        edges = {tuple(t.x.TOKENS.index(v) for v in pair) for pair in t.x.pairs(False)}
        actual, diagonal = [], []
        for quad in t.CYCLES:
            self.assertEqual(len(set(quad)), 4)
            self.assertTrue(set(combinations(sorted(quad), 2)) <= edges)
            diagonal.extend([quad[:2], quad[2:]])
            actual.extend(tuple(sorted(pair)) for pair in product(quad[:2], quad[2:]))
        self.assertEqual(Counter(actual), {key: 1 for key in edges})
        self.assertEqual(len(set(diagonal)), 48)
        self.assertEqual(Counter(g for g, k, d in t.exercises()), {i: 14 for i in range(24)})
        self.assertEqual(Counter(k for g, k, d in t.exercises()), {i: 42 for i in range(8)})
        self.assertEqual(len(set(t.exercises())), 336)

    def test_paired_examples_and_full_budget(self):
        ordinary = list(t.samples("second"))
        shared = set(map(int, t.selection().splitlines()))
        self.assertEqual(Counter(ordinary[i] for i in shared), Counter(t.common()))
        self.assertEqual(
            Counter(q for q in ordinary if q.group != "compound"), Counter(t.common() + t.common())
        )
        cases = {q.answer for q in t.x.cases()}
        self.assertTrue(cases.isdisjoint(q.answer for q in ordinary))
        parts = [q for q in ordinary if q.group == "compound"]
        self.assertEqual(Counter(Counter(q.name for q in parts).values()), {28: 192})
        self.assertEqual(Counter(Counter(q.answer for q in parts).values()), {2: 2688})
        self.assertEqual(len({q.prompt for q in parts}), 5376)
        for mode in ("first", "second", "alternate", "shuffle"):
            rows = list(t.samples(mode))
            self.assertEqual(Counter(rows), Counter(ordinary))
            for i in range(0, len(rows), 32):
                self.assertEqual(
                    rows[i + t.block_size(i // 32) : i + 32],
                    ordinary[i + t.block_size(i // 32) : i + 32],
                )
                if mode == "shuffle":
                    continue
                self.assertCountEqual(rows[i : i + 32], ordinary[i : i + 32])
                for j in range(i, i + 32, 2):
                    a, b = rows[j : j + 2]
                    if j in shared:
                        self.assertEqual(a, b)
                        continue
                    self.assertEqual((a.op, a.n), (b.op, b.n))
                    self.assertEqual(a.prompt.replace(a.name, "?"), b.prompt.replace(b.name, "?"))
                    eq = [x == y for x, y in zip(a.name.split("_"), b.name.split("_"), strict=True)]
                    self.assertEqual(
                        eq,
                        [True, False] if t.axis_at(mode, i // t.x.B) == "second" else [False, True],
                    )

    def test_interval_mass_rejects_reallocation(self):
        plan = t.lessons()
        curves = []
        prev = 0
        for e, epoch in enumerate(plan):
            start = (e % 2) * t.x.B
            self.assertEqual(sorted(i for i, j in epoch), list(range(start, start + t.x.B, 32)))
            self.assertEqual({j - i for i, j in epoch}, {32})
            for i, (lo, hi) in enumerate(epoch):
                prev += 200
                curves.append(
                    {
                        "update": e * 252 + i + 1,
                        "targets": prev,
                        "train_objective": 1.0,
                        "interval_mass": 200 + t.block_size(lo // 32) // 2,
                    }
                )
        t.check_weight(curves, True, plan)
        curves[0]["interval_mass"] += 1
        curves[1]["interval_mass"] -= 1
        with self.assertRaises(ValueError):
            t.check_weight(curves, True, plan)
        with self.assertRaises(ValueError):
            t.check_weight(curves, False, plan)

    def test_strict_controls(self):
        def row(n, c):
            return c, {"final": {("novel", "together"): (0, n)}}

        by = {"second": row(96, 697), "packed": row(76, 800)}
        self.assertTrue(t.difference(by, "second", "packed")[-1])
        for bad in (row(95, 697), row(110, 696)):
            by["second"] = bad
            self.assertFalse(t.difference(by, "second", "packed")[-1])


if __name__ == "__main__":
    unittest.main()
