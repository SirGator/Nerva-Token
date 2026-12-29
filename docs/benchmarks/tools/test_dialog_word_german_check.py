import unittest
from collections import Counter

import dialog_word_german_check as x


class GermanStudyTest(unittest.TestCase):
    def test_controls_change_only_planned_exposures(self):
        seed = 16530
        items = x.examples(seed, "alternate")
        regular, mix, full = [x.training(seed, k, items) for k in x.ARMS]
        self.assertEqual(len(items["novel"]), 132)
        self.assertEqual(len(regular), 4896)
        self.assertEqual(Counter(regular), Counter(mix))
        self.assertEqual(regular[:2448], mix[:2448])
        self.assertEqual(regular[-2:], mix[-2:])
        self.assertNotEqual(regular, mix)
        for arm, budget in ((regular, 264384), (mix, 264384), (full, 705024)):
            self.assertEqual(sum(len(q.answer) for batch in arm for q in batch), budget)
        for i, batch in enumerate(regular[2448:]):
            self.assertEqual({len(q.answer) for q in batch}, {1 + 5 * (i % 2)})
        self.assertEqual(
            x.complete(items, {q.prompt: q.answer for group in items["novel"] for q in group}),
            set(range(132)),
        )

    def test_thresholds_pair_by_seed(self):
        toy = {
            (s, k): [set(range(100 + (14 if k == "alternate" and s < x.SEEDS.start + 14 else 0)))]
            for s in x.SEEDS
            for k in x.ARMS
        }
        self.assertEqual(x.count(toy, "shuffle", 1), (196, 14))
        self.assertEqual(x.count(toy, "full", -13), (196, 20))
