import unittest
from collections import Counter

import dialog_identifier_compound as c


class Compound(unittest.TestCase):
    def test_components_and_roles_are_balanced(self):
        self.assertEqual(set(c.TOKENS), set(c.p.NAMES))
        groups = [c.pairs(True), c.pairs(False)[:24], c.pairs(False)]
        for rows, k in zip(groups, (3, 3, 12), strict=True):
            self.assertEqual(Counter(x for pair in rows for x in pair), {s: k for s in c.TOKENS})
        self.assertTrue(set(groups[0]).isdisjoint(groups[2]))
        self.assertIn(("preis", "gesamt"), groups[0])
        for kind in c.FORMATS:
            practice = list(c.assignments(kind))
            names = Counter(q.name for q in practice)
            self.assertEqual((len(names), set(names.values())), (192, {14}))
            labels = {q.answer for q in practice}
            views = [list(c.test_items(k, kind)) for k in (True, False)]
            for j, view in enumerate(views):
                for i in (0, 1):
                    self.assertEqual(
                        Counter(a.name.split("_")[i] for a in view), {s: 24 for s in c.TOKENS}
                    )
                self.assertEqual({q.name in names for q in view}, {j == 0})
                self.assertTrue(labels.isdisjoint(q.answer for q in view))
                for a, b in zip(view[::2], view[1::2], strict=True):
                    self.assertEqual((a.op, a.n), (b.op, b.n))
                    self.assertEqual(a.name.split("_"), b.name.split("_")[::-1])
            self.assertEqual(
                [q.op + str(q.n) for q in views[0]], [q.op + str(q.n) for q in views[1]]
            )

    def test_lexical_rows_and_half_blocks(self):
        epochs = c.schedule("mix")
        self.assertEqual(len(epochs), 18)
        for ranges in epochs:
            self.assertEqual(
                sorted(i % c.B for lo, hi in ranges for i in range(lo, hi)), list(range(c.B))
            )
        self.assertEqual(c.budget("mix"), (6179670, 999270))
        self.assertEqual(c.budget("stream"), (6252246, 999270))
        self.assertEqual(c.budget("middle"), c.budget("late"))
        a, b = [c.block(k).splitlines() for k in ("terminal", "late")]
        shared = {i for i, (l, r) in enumerate(zip(a, b, strict=True)) if l == r}
        self.assertEqual(shared, set(map(int, c.lex.selection().splitlines())))
        self.assertEqual(sum(i not in shared for i in range(c.SPLIT)), 1368)
        for left, right in zip(a, b, strict=True):
            if left != right:
                self.assertEqual(left.replace("\t", ".\t"), right)

    def test_score_requires_all_roles_and_punctuation(self):
        panel = c.cases()
        records = [
            {"prompt": q.prompt, "key": q.key, "text": q.answer, "stop": "stop", "tokens": 7}
            for q in panel
        ]
        g = c.grades(panel, records)
        self.assertEqual(g["novel", "all"], (384, 192, 24))
        records[1]["text"] = records[0]["text"]
        records[386]["stop"] = "length"
        records[4]["text"] = "print('anything')"
        g = c.grades(panel, records)
        self.assertEqual(g["novel", "terminal"][:3], (382, 190, 23))
        self.assertEqual(g["novel", "terminal"][-2], 1)
        self.assertEqual(g["novel", "together"], (381, 189, 23))
        self.assertEqual(g["known", "together"], (384, 192, 24))
        with self.assertRaises(ValueError):
            c.grades(panel, records[:-1])
        with self.assertRaises(ValueError):
            c.grades(panel, records[::-1])

    def test_reference_is_balanced_and_decision_fixed(self):
        panel = list(c.reference_items())
        self.assertEqual(len({q.key for q in panel}), 96)
        self.assertEqual(Counter(q.op for q in panel), {op: 12 for op in c.p.OPS})
        self.assertEqual(Counter(q.name for q in panel), {q.name: 2 for q in panel})
        fake = {
            k: (n, {"final": {("novel", "together"): (0, a)}})
            for k, n, a in (("mix", 800, 96), ("late", 903, 76), ("terminal", 900, 54))
        }
        self.assertEqual(c.decision(fake), (96, 20, -103, True))
        fake["terminal"] = (900, {"final": {("novel", "together"): (0, 77)}})
        self.assertFalse(c.decision(fake)[-1])
