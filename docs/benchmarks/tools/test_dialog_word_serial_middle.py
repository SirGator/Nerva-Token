import math
import unittest
from collections import Counter

import dialog_word_serial_middle as m


class MiddleTest(unittest.TestCase):
    def test_pairs_and_schedule(self):
        for seed in m.s.SEEDS:
            rows = list(m.pairs(seed))
            self.assertEqual(Counter(k for k, *_ in rows), {True: 30, False: 30})
            for a, b in zip(rows[:30], rows[30:], strict=True):
                self.assertEqual(a[1:3], b[1:3])
                self.assertEqual(set(a[1:] + b[3:]), set(m.s.ALPHABET))
            lines = m.requests(seed).splitlines()
            self.assertEqual(len(lines), 240)
            for i, line in enumerate(lines):
                a, b, t, wait = line.split("\t")
                self.assertEqual(wait, "0")
                lft, rgt, suffix = [bytes.fromhex(v).decode() for v in (a, b, t)]
                self.assertEqual(len(lft), m.TIMES[i % 4])
                self.assertEqual(lft[0] + lft[2:], rgt[0] + rgt[2:])
                self.assertNotEqual(lft[1], rgt[1])
                self.assertEqual((lft + suffix)[-2:], "?" + lft[0])

    def test_relative_rank_is_not_a_free_choice(self):
        v = [-3.0] * 11
        v[0], v[1], v[2] = 2.0, 1.0, 3.0
        self.assertGreater(m.margin(v, "A", "B"), 0)
        self.assertEqual(m.neuron(v), "C")
        v[3] = math.nan
        with self.assertRaises(ValueError):
            m.neuron(v)

    def test_wrong_clocks_or_missing_masks_are_rejected(self):
        for line in ("9\t0\t0", "10\t12\t0", "10\t0\t" + "0\t" * 11):
            with self.assertRaises(ValueError):
                m.pack([line])


if __name__ == "__main__":
    unittest.main()
