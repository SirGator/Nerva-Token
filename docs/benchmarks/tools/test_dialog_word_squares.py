import unittest
from collections import Counter
from itertools import chain, product

import dialog_word_squares as s


class SquareLessons(unittest.TestCase):
    def test_every_known_name_appears_in_both_roles(self):
        for seed in s.m.z.SEEDS:
            train, held = s.m.words(seed)
            seen = Counter()
            for group in s.comparisons(seed):
                a, b = (q.prompt.split()[1] for q in group[:2])
                self.assertEqual(b, a[:2] + a[4:] + a[2:4])
                self.assertLess(a, b)
                seen.update((a, b))
                self.assertEqual(
                    [x.answer for x in group], ["4.", "?.", "?.", "4.", "2.", "?.", "?.", "2."]
                )
                for animal in s.m.z.CATEGORY:
                    for i, j in product((a, b), repeat=2):
                        self.assertIn(s.m.h.hint(i, j, animal), group)
            self.assertEqual(seen, Counter(train))
            self.assertFalse(set(map(s.m.bag, train)) & set(map(s.m.bag, held)))

    def test_same_material_for_all_schedules(self):
        seed = 16530
        original, args, code, _ = s.tail.prepare(seed, "finish")
        both, settings, next_code, _ = s.prepare(seed, "late")
        self.assertEqual((code.vocab, args), (next_code.vocab, settings))
        self.assertEqual(both[: s.m.HALF], original[: s.m.HALF])
        b = both[s.m.HALF :]
        self.assertEqual(len(b), 12 * s.PASSES)
        expected = Counter(chain.from_iterable(s.comparisons(seed)))
        self.assertEqual(len(expected), 288)
        for k in range(s.PASSES):
            self.assertEqual(Counter(chain.from_iterable(b[k * 12 : (k + 1) * 12])), expected)
        for arm in s.ARMS:
            other = s.order(both[: s.m.HALF], b, arm, seed)
            self.assertEqual(Counter(both), Counter(other))
        with self.assertRaises(ValueError):
            s.order([], b, "late", seed)
        with self.assertRaises(ValueError):
            s.prepare(seed, "missing")
