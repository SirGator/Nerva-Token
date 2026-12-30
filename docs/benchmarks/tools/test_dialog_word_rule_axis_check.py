import unittest

import dialog_word_rule_axis_check as a
import dialog_word_rule_trial as trial


class IndependentContrast(unittest.TestCase):
    def setUp(self):
        self.by = {
            (s, name): {a.SINGLE: 12, a.ROWS: 0, "joint": 0} for s in a.SEEDS for name in a.ARMS
        }
        for i, s in enumerate(a.SEEDS[:14]):
            self.by[s, "verb-contrast"].update(
                {
                    "joint": 21 if i == 0 else 15,
                    a.ROWS: 28 if i == 0 else 20,
                    a.SINGLE: 0 if i == 0 else 12,
                }
            )
            self.by[s, "both-contrast"][a.ROWS] = 56 if i == 0 else 40

    def test_matched_budgets_and_new_starts(self):
        self.assertFalse(set(a.SEEDS) & (set(a.a.SEEDS) | set(trial.SEEDS)))
        self.assertEqual(len(a.SEEDS) * len(a.ARMS), 80)
        for axis in ("verb", "both"):
            opts = [a.a.settings(a.SEEDS[0], a.ARMS[f"{axis}-{k}"]) for k in ("plain", "contrast")]
            self.assertEqual(opts[0] + ["--contrast-prefix", "1", "1", "1"], opts[1])

    def test_thresholds_inclusive(self):
        result = a.evaluate(self.by)
        self.assertEqual(result["corrections"], (216, 14, 6, True))
        self.assertEqual(result["application"], (288, 14, 6, True))
        self.assertEqual(result["alternation"], (576, 14, 6, True))
        self.assertTrue(result["primary"][0])

    def test_require_matched_wins_and_retain_single(self):
        self.by[a.SEEDS[0], "verb-contrast"]["joint"] += 15
        self.by[a.SEEDS[1], "verb-contrast"]["joint"] = 0
        self.assertFalse(a.evaluate(self.by)["primary"][0])
        self.by[a.SEEDS[1], "verb-contrast"]["joint"] = 15
        self.by[a.SEEDS[2], "verb-contrast"][a.SINGLE] -= 1
        self.assertFalse(a.evaluate(self.by)["primary"][0])


if __name__ == "__main__":
    unittest.main()
