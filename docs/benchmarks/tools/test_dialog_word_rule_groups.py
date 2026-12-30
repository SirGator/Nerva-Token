import unittest

import dialog_word_rule_groups as g


class Groups(unittest.TestCase):
    def test_signed_contrasts_and_stable_ties(self):
        cells = [53, 25, 24, 28]
        a = [1, 0.5, 0.5, 0.75]
        b = [-1, 0.25, 0.25, 1]
        z = [-1, 0.5, 0.5, 0.5]
        self.assertEqual(g.rank(cells, [(a, b), (z, a)]), [28, 24, 25, 53])
        # Opposite differences cancel and stable ID resolves ties.
        self.assertEqual(g.rank(cells, [(a, b), (b, a)]), sorted(cells))
        with self.assertRaises(ValueError):
            g.rank(cells, [(z, a[:-1])])
        with self.assertRaises(ValueError):
            g.rank(cells, [(z, [float("inf")] * 4)])

    def test_controls_same_width_and_independent_of_order(self):
        a = list(range(22, 86))
        first = g.groups(16531, a)
        other = g.groups(16531, a[::-1])
        self.assertEqual(len(first), 57)
        for k, sub in first.items():
            label, n = k
            self.assertEqual(len(sub), n)
            self.assertEqual(len(set(sub)), n)
            if isinstance(label, int):
                self.assertEqual(sub, other[k])
            elif label == "low":
                self.assertEqual(sub, other["high", n][::-1])
        with self.assertRaises(ValueError):
            g.groups(16531, a[:-1] + a[:1])
