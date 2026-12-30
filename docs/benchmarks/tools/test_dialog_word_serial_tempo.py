import unittest

import dialog_word_serial_tempo as t


class TempoTest(unittest.TestCase):
    def test_control_and_stimulus_budgets(self):
        for seed in t.x.SEEDS:
            self.assertEqual(t.settings(seed, "input"), t.x.settings(seed))
        self.assertEqual([t.ticks(arm) for arm in t.CLOCKS], [19, 20, 13, 14, 19, 26])
        for a, (before, after, out) in t.CLOCKS.items():
            settings = t.settings(17035, a)
            self.assertEqual(settings[5], "1")
            self.assertEqual(int(settings[settings.index("--response-wait") + 1]), after)
            self.assertEqual("--input-pauses" in settings, bool(before))
            self.assertEqual("--output-wait" in settings, bool(out))
            self.assertEqual(after >= 2, a != "input")

    def test_total_and_individual_thresholds(self):
        self.assertTrue(t.partial([1770, 1062, 708, 0], 6910))
        self.assertFalse(t.partial([1770, 1062, 707, 1], 6910))
        self.assertFalse(t.partial([1770, 1062, 708, 0], 6909))
        self.assertRaises(
            ValueError,
            t.verify,
            {"version": 1, "engine": "changed"},
            {"version": 1, "engine": "old"},
        )


if __name__ == "__main__":
    unittest.main()
