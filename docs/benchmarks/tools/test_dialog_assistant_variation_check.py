import unittest

import dialog_assistant_variation_check as c


class CheckVariation(unittest.TestCase):
    def test_schedule(self):
        plan = list(c.schedule())
        self.assertEqual(len(plan), 12)
        self.assertEqual({(arm, seed) for arm in c.ARMS for seed in c.SEEDS}, set(plan))
        self.assertNotIn(c.v.trainer.SEED, c.SEEDS)
        self.assertEqual([x for x, _ in plan[::2]], list(c.ARMS) * 3)

    def test_gains_need_five_wins(self):
        def values(gain, fresh):
            return {
                "expression-all4": 10 + gain,
                "expression-both": 5 + fresh,
                "expression-single": 80 - gain // 3,
            }

        by = {
            "simple": [values(0, 0) for _ in c.SEEDS],
            "extended": [values(12, 8) for _ in c.SEEDS],
        }
        self.assertEqual(c.criteria(by), (True, True))
        by["extended"][:2] = [values(0, 0), values(24, 16)]
        self.assertEqual(c.criteria(by), (True, True))
        by["extended"][2:4] = [values(0, 0), values(24, 16)]
        self.assertEqual(c.criteria(by), (False, False))
        by["extended"].pop()
        self.assertRaises(ValueError, c.criteria, by)


if __name__ == "__main__":
    unittest.main()
