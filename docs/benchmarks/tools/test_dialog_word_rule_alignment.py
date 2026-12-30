import unittest
from collections import Counter
from itertools import product

import dialog_word_rule_alignment as x


class AlignedContrasts(unittest.TestCase):
    def test_equal_comparison_counts_and_common_finish(self):
        for seed in x.SEEDS:
            series = x.l.batches(seed, "bridge")
            controls = None
            for name in x.PLANS:
                order = x.cycle(seed, name)
                groups = x.comparisons(series, order)
                self.assertEqual(sum(groups.values()), 25920)
                self.assertEqual(
                    sum(n for (a, b), n in groups.items() if a.answer != b.answer), 19440
                )
                self.assertTrue(
                    all(
                        a.prompt.split(" Wort. ")[1] == b.prompt.split(" Wort. ")[1]
                        for a, b in groups
                    )
                )
                if name in x.PLANS[:3]:
                    key = (groups, order.split("/")[176:])
                    if controls is None:
                        controls = key
                    self.assertEqual(key, controls)

    def test_each_of_four_matchings_covers_all_rows_with_opposing_targets(self):
        for seed, i in product(x.SEEDS, range(2)):
            rows = list(x.l.instructions(seed, "bridge", i))
            pairs = Counter()
            for kind in x.KINDS:
                order = x.layout(seed, i, kind)
                self.assertEqual(sorted(order), list(range(8)))
                for a, b in zip(order[::2], order[1::2], strict=True):
                    (v, k), (u, h) = rows[a], rows[b]
                    self.assertEqual(((v + k) % 2, (u + h) % 2), (0, 1))
                    self.assertEqual(int(v != u) + int(k != h), 1 + int(kind.startswith("both")))
                    change = "verb" if v % 2 != u % 2 else "rank"
                    self.assertTrue(kind.endswith(change))
                    pairs[a, b] += 1
            self.assertEqual(pairs, Counter(product(range(0, 8, 2), range(1, 8, 2))))

    def test_permutation_and_length_fail_closed(self):
        for order in ["8@0,1,2,3,4,5,6,6", "7@0,1,2,3,4,5,6,7"]:
            with self.assertRaises(ValueError):
                x.comparisons([], order)
        with self.assertRaises(ValueError):
            x.comparisons([tuple(range(24))] * 9, "8@0,1,2,3,4,5,6,7")
        with self.assertRaises(ValueError):
            x.schedule("other")
