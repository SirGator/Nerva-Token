import unittest
from collections import Counter
from itertools import chain, product

import dialog_word_shortcuts as s
import dialog_word_syllables as m


class SwapTest(unittest.TestCase):
    def test_strict_holdout(self):
        for seed in (*m.z.SEEDS, 16770):
            train, novel = m.words(seed)
            self.assertEqual(len(train), 72)
            self.assertEqual(len(novel), 48)
            self.assertEqual(len(set(train + novel)), 120)
            self.assertFalse(set(map(m.bag, train)) & set(map(m.bag, novel)))
            self.assertIn("Zaluko", novel)
            for a in train:
                self.assertEqual(
                    Counter(m.relation(a, c) for c in train),
                    {"match": 1, "changes": 5, "order": 5, "other": 61},
                )

    def test_silent_pairs_are_not_complete(self):
        _, names = m.words(16531)
        qs = m.n.probes(names)
        y = {q.prompt: q.answer for q in qs}
        out = s.order_effects(names, y, 96)
        self.assertEqual((out["order_n"], out["order_bad"], out["blind_order"]), (480, 0, 0))
        for a, b, (i, v) in product(names, names, m.z.CATEGORY.items()):
            if a[:2] == b[:2] and m.bag(a) == m.bag(b):
                y[m.h.hint(a, b, i).prompt] = v
        out = s.order_effects(names, y, 0)
        self.assertEqual((out["order_bad"], out["blind_order"], out["suffix_error"]), (96, 96, 0))
        self.assertEqual(sum(out[k] for k in ("blind1", "blind2", "blind3")), 0)
        self.assertEqual(m.x.evaluate(names, names, y)["complete"], 0)
        with self.assertRaises(AssertionError):
            s.order_effects(names, y, 1)

    def test_matched_budgets_and_contrasts(self):
        ref = {}
        for arm in m.ARMS:
            seq, opts, code, idx = m.prepare(16530, arm)
            self.assertEqual(len(seq), 3816)
            self.assertEqual(len(idx.splitlines()), 144)
            self.assertEqual(len(code.vocab), 67)
            usage = code.usage(seq)
            self.assertEqual(ref.setdefault("usage", usage), usage)
            self.assertEqual(list(map(sum, usage)), [2423160, 183168])
            self.assertEqual(
                sum(q.prompt.startswith("Wie") for q in chain.from_iterable(seq)), 3816
            )
            self.assertEqual(
                Counter(q.answer for q in chain.from_iterable(seq)),
                dict.fromkeys(("2.", "4.", "?."), 30528),
            )
            if arm not in ("changes", "order"):
                self.assertEqual(ref.setdefault("batches", Counter(seq)), Counter(seq))
            else:
                kinds = {
                    m.relation(q.prompt.split(" ")[1], q.prompt.split(" ")[-1][:-1])
                    for q in set(chain.from_iterable(seq))
                    if q.prompt.startswith("Ein") and q.answer == m.z.UNKNOWN
                }
                self.assertEqual(kinds, {arm, "other"})
            if arm in ("mix", "plastic", "none"):
                self.assertEqual(ref.setdefault("mix", seq), seq)
            self.assertEqual(opts[8], "plastic" if arm == "plastic" else "fixed")
