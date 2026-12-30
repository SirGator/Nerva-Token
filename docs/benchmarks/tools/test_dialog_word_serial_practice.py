import unittest
from collections import Counter

import dialog_word_serial_practice as p


class PracticeTest(unittest.TestCase):
    def row(self, n=24, full=7):
        return Counter(
            {
                "single": 6,
                "pair": 30,
                "triple": 57,
                "front": 24,
                "outer": n,
                "back": 24,
                "full": full,
            }
        )

    def test_quality_requires_individual_and_aggregate_success(self):
        rows = [self.row() for _ in range(20)]
        self.assertTrue(p.criteria(rows))
        rows[0]["triple"] -= 1
        self.assertFalse(p.criteria(rows))
        self.assertFalse(p.criteria([self.row(21, 6)] * 10 + [self.row(30, 10)] * 10))
        self.assertFalse(p.criteria(rows[:19]))

    def test_effect_needs_matched_gains_without_losing_new_words(self):
        standard = [self.row(21)] * 20
        self.assertTrue(p.effect([self.row()] * 20, standard)[-1])
        self.assertFalse(p.effect([self.row(20)] * 10 + [self.row(30)] * 10, standard)[-1])
        self.assertFalse(p.effect([self.row(30, 6)] * 20, standard)[-1])

    def test_start_phases_and_old_seeds(self):
        self.assertFalse(set(p.SEEDS) & set(range(17035, 17061)))
        for arm in p.ARMS:
            opts, gap = p.d.settings(p.SEEDS[0], arm, repeats=p.REPEATS)
            self.assertEqual(opts[0], "24")
            self.assertEqual(opts[-3:], ["--phase-ends", "1500", "3000"])
            self.assertEqual(gap, 1)


if __name__ == "__main__":
    unittest.main()
