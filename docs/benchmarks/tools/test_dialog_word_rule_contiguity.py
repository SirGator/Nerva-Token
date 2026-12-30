import unittest
from collections import Counter
from itertools import product

import dialog_word_rule_contiguity as t


class Contiguity(unittest.TestCase):
    def test_content_is_disjoint_and_balanced_across_boundary(self):
        for seed in t.SEEDS:
            source = t.l.contents(seed)["train"] + [(w, w) for w in t.l.WORDS]
            for i in range(t.SPAN // 32):
                other = t.partners(source, seed, i)
                self.assertCountEqual(other.keys(), source)
                self.assertCountEqual(other.values(), source)
                self.assertTrue(all(set(a).isdisjoint(b) for a, b in other.items()))

    def test_rank_changes_and_same_outcomes(self):
        a, b = ("Berg", "Zug"), ("Wald", "Haus")
        for v in range(4):
            groups = {k: list(t.group(a, b, v, True, k)) for k in ("repeat", "same", "switch")}
            for kind, group in groups.items():
                self.assertCountEqual(group, groups["repeat"])
                for first, second in zip(group[::2], group[1::2], strict=True):
                    i, j = (t.l.RANKS.index(q.prompt.split()[2]) for q in (first, second))
                    self.assertEqual(i == j, kind == "repeat")
                    self.assertEqual(i % 2 == j % 2, kind != "switch")
                    self.assertEqual(
                        a.index(first.answer[:-1]) == b.index(second.answer[:-1]), kind != "switch"
                    )
                self.assertEqual(
                    list(t.group(a, b, v, False, kind)), list(t.group(a, b, v, False, "repeat"))
                )

    def test_exact_balance_per_batch_and_both_gaps_on_the_same_seed(self):
        vocab = None
        for split, gap in enumerate(t.GAPS):
            a = t.batches(16530, gap, "repeat")
            code, _ = t.l.vocabulary(a)
            if vocab is not None:
                self.assertEqual(vocab, code.vocab)
            vocab = code.vocab
            prompts = {q.prompt for row in a for q in row}
            self.assertEqual(len(prompts), 24 * 12)
            for label, _, _, v, k, q in t.l.contexts(16530):
                self.assertEqual(
                    q.prompt in prompts, label == "train" and t.l.group(split, v, k) != "test"
                )
            for kind in ("same", "switch"):
                b = t.batches(16530, gap, kind)
                t.compare_batches(a, b, kind)
                self.assertEqual([Counter(row) for row in a], [Counter(row) for row in b])
                changed = list(b)
                changed[0] = b[0][::-1]
                with self.assertRaises(ValueError):
                    t.compare_batches(a, changed, kind)
            for timing in ("single", "linked"):
                cfg = t.settings(16530, (timing, gap, "repeat"))
                self.assertEqual(
                    t.l.lex.sequence_count(a, cfg), 51840 - (12288 if timing == "linked" else 0)
                )

    def test_interaction_counts_graphs_once(self):
        by = {}
        for s, g, p in product(t.SEEDS, t.GAPS, t.PLANS):
            n = dict(zip(t.PLANS, (5, 8, 6, 5, 6), strict=True))[p]
            by[s, g, p, t.l.EPOCHS] = {("novel", "all"): n, ("novel", "seen", "full"): 10}
        self.assertEqual(t.evaluate(by), (64, 80, 24, 4, 16, 16, True))
        by[t.SEEDS[1], "omit", "single-same", t.l.EPOCHS]["novel", "all"] += 1
        self.assertFalse(t.evaluate(by)[-1])
