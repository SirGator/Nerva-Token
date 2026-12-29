import unittest
from collections import Counter
from itertools import chain

import dialog_word_equality as e
import dialog_word_equality_lessons as v
import dialog_word_order_check as c


class EqualityLessonTest(unittest.TestCase):
    def test_only_a_complete_binary_judgement_counts(self):
        names = e.panel(16530)["novel"]
        cases = list(chain.from_iterable(names))
        yes = e.metrics(names, {q.prompt: "1." for q in cases})
        no = e.metrics(names, {q.prompt: "2." for q in cases})
        self.assertEqual((yes["same"], no["same"], no["reverse_reject"]), (12, 0, 12))
        for scores in (yes, no):
            self.assertEqual((scores["complete"], scores["reverse"]), (0, 0))
        expected = {q.prompt: q.answer for q in cases}
        scores = e.metrics(names, expected)
        self.assertEqual([scores[k] for k in ("complete", *e.CATEGORIES)], [12, 12, 12, 12, 96])
        q = next(q for q in cases if q.answer == "1.")
        expected[q.prompt] = "1?"
        partial = e.metrics(names, expected)
        self.assertEqual([partial[k] for k in ("complete", *e.CATEGORIES)], [11, 11, 11, 11, 88])

    def test_contrasts(self):
        for kind, n in (
            ("reverse", 18),
            ("all", 306),
            ("first", 36),
            ("last", 36),
            ("stratified", 864),
        ):
            pairs = list(e.contrasts(16530, kind))
            self.assertEqual(len(pairs), n)
            for x, y in pairs:
                self.assertEqual(x.prompt[:2], y.prompt[:2])
                self.assertEqual((x.answer, y.answer), ("1.", "2."))
        for k, m in (("near", 8), ("cross", 16), ("twin", 16)):
            pairs = list(v.foils(16530, k))
            self.assertEqual(len(pairs), 18 * m)
            held = {q.prompt[:2] for q in chain.from_iterable(e.panel(16530)["novel"])}
            self.assertTrue(
                all(set(q.prompt.split("?")).isdisjoint(held) for q in chain.from_iterable(pairs))
            )

    def test_order_and_exposure(self):
        seen = {}
        for arm in c.ARMS:
            g, t, opts = c.plan(16608, arm)
            self.assertEqual((len(t), opts[5], opts[-1]), (2448, "1", "2"))
            self.assertTrue(
                all(len(batch) == 24 and sum(q.answer == "1." for q in batch) == 12 for batch in t)
            )
            seen[arm] = Counter(t)
            probes = c.b.questions(g)
            self.assertEqual(len(probes), len({x.prompt for x in probes}))
            self.assertTrue(all(len(x.prompt) == (5 if arm in "AB" else 7) for x in probes))
            if arm == "A":
                for half, expected in [(t[:1224], (14688, 0, 0)), (t[1224:], (7344, 3672, 3672))]:
                    counts = Counter(
                        e.n.relation(*q.prompt.split("?"))
                        for q in chain.from_iterable(half)
                        if q.answer == "2."
                    )
                    self.assertEqual(tuple(counts[x] for x in e.CATEGORIES[:3]), expected)
        self.assertEqual(seen["A"], seen["B"])
        self.assertEqual(seen["C"], seen["D"])
        for arm in "CEF":
            bare = Counter()
            for batch, n in seen[arm].items():
                bare[tuple(e.w.Case(q.prompt.replace("|", ""), q.answer) for q in batch)] += n
            self.assertEqual(bare, seen["A"])
