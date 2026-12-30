import unittest
from collections import Counter

import dialog_word_serial_temperature as a


class Temperatures(unittest.TestCase):
    def test_only_temperature_changes(self):
        k = a.s.SEEDS.start
        for arm, (clock, v) in a.ARMS.items():
            p, r, t, w = a.program(k, arm)
            prior = a.t.program(k, "balanced-" + clock)
            self.assertEqual((p, r, t[:-2], w), prior)
            self.assertEqual(t[-2:], ["--temperature", v])

    def test_cutoffs_and_damage(self):
        trial = Counter(full=42, triple=342, single=30, pair=176, front=144, outer=144, back=144)
        self.assertTrue(a.candidate(trial))
        for key in trial:
            changed = trial.copy()
            changed[key] -= 1
            self.assertFalse(a.candidate(changed))
        left = [Counter(full=8, pair=30, single=6, outer=0)] * 6
        right = [Counter(full=8, pair=30, single=6, outer=9)] * 6
        self.assertTrue(a.contrast(left, right)[-1])
        self.assertFalse(
            a.contrast(left, right[:-1] + [Counter(full=4, outer=10, pair=30, single=6)])[-1]
        )
        self.assertFalse(
            a.contrast(left, right[:-1] + [Counter(full=8, outer=10, pair=18, single=6)])[-1]
        )


if __name__ == "__main__":
    unittest.main()
