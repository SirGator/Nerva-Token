import unittest

import dialog_word_serial_digit_rhythm as r


class DigitPulseTest(unittest.TestCase):
    def test_equal_budgets_and_actual_waits(self):
        self.assertEqual(len(r.ARMS), 6)
        for arm, (label, width) in r.ARMS.items():
            args = r.settings(17113, arm)
            self.assertEqual(args[3], str(width))
            self.assertEqual(args[5], "1")
            self.assertEqual(args[-4:], ["--input-pauses", "uniform", str(r.GAPS[label][0]), "1"])
            self.assertEqual(args[args.index("--output-wait") + 1], "2")
            self.assertEqual("--response-wait" in args, label != "spread")
        self.assertEqual(r.times("spread"), r.c.times("spaced"))
        self.assertEqual(r.times("regular"), (15, 18, 21, 24, 27))

    def test_replay_checks_intermediate_outputs_and_models(self):
        obs = dict.fromkeys(("options", "sha256", "outputs", "questions"), "a")
        run = {"seed": 1, "train": "t", "plan": "p", "final": "z", "observations": [obs, obs]}
        r.compare_exports(run, run)
        for key in obs:
            edited = {**run, "observations": [{**obs, key: "b"}, obs]}
            with self.assertRaises(ValueError):
                r.compare_exports(run, edited)


if __name__ == "__main__":
    unittest.main()
