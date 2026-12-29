import unittest
from itertools import combinations, product

import dialog_word_order_spacing as m


class TestSpacing(unittest.TestCase):
    def test_exact_cross_order_distances_including_ties(self):
        for v in product((-1.0, 0.0, 2.0), repeat=6):
            x, y = v[:3], v[3:]
            xy = [(x[i], y[j]) for i, j in combinations(range(3), 2)]
            yx = [(x[j], y[i]) for i, j in combinations(range(3), 2)]
            delta = min(max(abs(a - c), abs(b - d)) for (a, b), (c, d) in product(xy, yx))
            self.assertEqual(m.margin(x, y), delta)
            self.assertEqual(delta == 0, bool(set(xy) & set(yx)))

    def test_first_and_last_are_necessary_but_not_sufficient(self):
        self.assertEqual(m.margin([0, 0, 1], [5, 5, 8]), 0)
        self.assertEqual(m.margin([0, 0, 1], [5, 8, 8]), 1)
        self.assertEqual(m.margin([0, 1, 0], [5, 6, 8]), 0)
