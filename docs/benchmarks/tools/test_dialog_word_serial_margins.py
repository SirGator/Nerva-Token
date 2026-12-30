import unittest

import dialog_word_serial_margins as m


class Gaps(unittest.TestCase):
    def test_equal_and_unequal_gaps(self):
        for x in (-1000.0, -0.5, 0.0, 1.0, 1000.0):
            _, a, b = m.score(x, x)
            self.assertEqual(a, b)
        c, joint, own = m.score(7.0, -1.0)
        self.assertEqual(
            [c[k] for k in ("both", "right", "shift", "hidden", "small")], [0, 0, 1, 1, 1]
        )
        self.assertLess(joint, 0.01)
        self.assertGreater(own, 0.5)
        self.assertEqual(m.score(0.0, 0.0)[1:], (0.5, 0.5))

    def test_one_known_prefix_and_two_possible_suffixes(self):
        items = list(m.pairs())
        self.assertEqual(len(items), 60)
        self.assertEqual(len({x[0] for x in items}), 30)
        for i, (p, q, a, x) in enumerate(items):
            self.assertEqual(p, a + a + x + "?")
            self.assertEqual(q, a + x + (a if i % 2 == 0 else x) + "?")
            self.assertNotEqual(a, x)
        for line in m.request().splitlines():
            self.assertEqual(line.split("\t")[3:], ["0", "1,2,3,4", "1,2,3,4"])


if __name__ == "__main__":
    unittest.main()
