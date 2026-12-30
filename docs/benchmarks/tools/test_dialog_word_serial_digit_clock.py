import unittest

import dialog_word_serial_digit_clock as c


class DigitClockTest(unittest.TestCase):
    def test_decision_points(self):
        for arm in ("swap", "spaced", "held"):
            self.assertEqual(c.times(arm), (13, 16, 19, 22, 25))
        self.assertEqual(c.times("short"), (9, 12, 15, 18, 21))
        self.assertEqual(c.times("extended"), (17, 20, 23, 26, 29))
        self.assertEqual(c.settings(17111, "swap"), c.d.settings(17111, "swap"))
        for arm, (period, gap, response, output) in c.CLOCKS.items():
            args = c.settings(17111, arm)
            self.assertEqual(str(period), args[5])
            self.assertEqual(int(args[args.index("--response-wait") + 1]), response)
            self.assertEqual(int(args[args.index("--output-wait") + 1]), output)
            self.assertEqual("--input-pauses" in args, bool(gap))
            if gap:
                self.assertEqual(args[-3:], ["even", "4", "1"])

    def test_preserve_known(self):
        a = [{"correct": 1600, "known": 7400} for _ in range(4)]
        b = [{"correct": 1400, "known": 7500} for _ in range(4)]
        self.assertTrue(c.benefit(a, b)[-1])
        b[0]["known"] += 1
        self.assertFalse(c.benefit(a, b)[-1])


if __name__ == "__main__":
    unittest.main()
