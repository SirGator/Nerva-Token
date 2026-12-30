import unittest
from collections import Counter
from itertools import chain

import dialog_word_serial_contrast as c


class GroupTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.seed = c.s.SEEDS.start
        cls.parts = c.h.partitions(cls.seed)
        cls.plan = c.program(cls.seed, cls.parts)

    def test_same_exposure_and_clock(self):
        old = c.h.batches(self.seed, "balanced", self.parts) * 4
        self.assertEqual(len(self.plan), 6000)
        self.assertEqual(Counter(chain.from_iterable(old)), Counter(chain.from_iterable(self.plan)))
        self.assertEqual(c.settings(self.seed, "plain"), c.v.settings(self.seed, "strong-both"))
        for arm in c.ARMS:
            opts, wait = c.settings(self.seed, arm)
            self.assertEqual(wait, 1)
            self.assertEqual(
                opts[: len(c.settings(self.seed, "plain")[0])], c.settings(self.seed, "plain")[0]
            )

    def test_only_second_target_differs_in_the_scored_prefix(self):
        first, second = [], []
        for batch in self.plan:
            self.assertEqual(list(c.pairs(batch, "plain")), [])
            a, b = (list(c.pairs(batch, arm)) for arm in ("outer", "back"))
            self.assertEqual(a, b)
            first.extend(a)
            second.extend(b)
        self.assertEqual(len(first), 9600)
        self.assertEqual(len(set(second)), 30)
        self.assertEqual(set(Counter(first).values()), {320})
        malformed = list(c.quartets(self.parts)[0])
        malformed[0], malformed[1] = malformed[1], malformed[0]
        self.assertRaises(ValueError, list, c.pairs(malformed, "outer"))

    def test_check_denominator_and_exposure(self):
        row = {"update": 6000, "targets": 504000, "train_objective": 0.1, "interval_mass": 542400}
        c.check_mass({"curve": [row]}, self.plan, "outer")
        self.assertRaises(ValueError, c.check_mass, {"curve": [row]}, self.plan, "plain")
        row["interval_mass"] -= 1
        self.assertRaises(ValueError, c.check_mass, {"curve": [row]}, self.plan, "back")

    def test_practical_thresholds(self):
        ref = [Counter(front=160, back=150, full=9, outer=30)] * 6
        before = [Counter(front=160, back=149, full=9, outer=36)] * 6
        self.assertTrue(c.effect(before, ref)[2])
        before[0] = Counter(front=150, back=149, full=9, outer=36)
        self.assertFalse(c.effect(before, ref)[2])


if __name__ == "__main__":
    unittest.main()
