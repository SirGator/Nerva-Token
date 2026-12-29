import unittest
from collections import Counter
from itertools import chain

import dialog_word_zaluko_hints as h


class HintTest(unittest.TestCase):
    def setUp(self):
        self.g = h.panel(16530)
        self.qs = h.b.questions(self.g)

    def test_controlled_counterfactual(self):
        self.assertEqual(len(self.qs), len({q.prompt for q in self.qs}))
        for animal, answer in h.z.CATEGORY.items():
            a = h.hint("Zaluko", "Zaluko", animal)
            c = h.hint("Zaluko", "Lukofe", animal)
            self.assertEqual((a.answer, c.answer), (answer, h.z.UNKNOWN))
            self.assertEqual(a.prompt.split("Wie")[0], c.prompt.split("Wie")[0])
            self.assertIn(c, self.qs)
        self.assertEqual(
            Counter(q.answer for group in h.singles(16530) for q in group),
            dict.fromkeys(("2.", "4.", "?."), 1104),
        )

    def test_selective_credit(self):
        y = {q.prompt: q.answer for q in self.qs}
        perfect = h.evaluate(self.g, y)
        self.assertEqual(perfect["consistent"]["complete"], 12)
        self.assertEqual(perfect["consistent"]["specific"], 24)
        self.assertEqual(perfect["consistent"]["credit"], 24)
        # A category-only rule gets all valid questions but fails all absent ones.
        for group in self.g["absent-single"]:
            for q, v in zip(group, h.z.CATEGORY.values(), strict=True):
                y[q.prompt] = v
        x = h.evaluate(self.g, y)
        self.assertEqual(x["single"]["exact"], 24)
        self.assertEqual(x["absent-single"]["copied"], 264)
        self.assertEqual(x["consistent"]["credit"], 2)
        self.assertEqual(x["consistent"]["profiles"], 2)
        self.assertEqual(x["consistent"]["complete"], 0)
        for q in chain.from_iterable(self.g["absent-single"]):
            y[q.prompt] = "invalid"
        self.assertEqual(h.selectivity(self.g, y)["credit"], 2)
        unknown = dict.fromkeys(y, h.z.UNKNOWN)
        self.assertEqual(h.selectivity(self.g, unknown)["credit"], 0)
        self.assertEqual(h.evaluate(self.g, unknown)["absent-single"]["paired"], 0)

    def test_singleton_does_not_count_as_switch(self):
        rows = self.g["bare"]
        counts = h.b.diagnostics(rows, dict.fromkeys((g[0].prompt for g in rows), h.z.UNKNOWN))
        self.assertEqual((counts["exact"], counts["switch"]), (12, 0))

    def test_same_evidence_different_schedules(self):
        ref = h.training(16530, "staged")
        for arm in ("last", "repeat", "shuffle", "paired"):
            seq = h.training(16530, arm)
            self.assertEqual(Counter(chain.from_iterable(ref)), Counter(chain.from_iterable(seq)))
            self.assertNotEqual(seq, ref)
            if arm != "paired":
                self.assertEqual(Counter(seq), Counter(ref))
        self.assertEqual(h.training(16530, "double"), h.z.training(16530, "value"))
