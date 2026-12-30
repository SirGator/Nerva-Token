import unittest

import dialog_word_serial_adaptation as a


class SecondState(unittest.TestCase):
    def test_existing_paths_crossed_once(self):
        old, delay = a.c.settings(17035, "outer")
        combinations = {("none", 0)}
        for name, (s, k) in a.ARMS.items():
            settings, wait = a.settings(17035, name)
            self.assertEqual(wait, delay)
            self.assertEqual(settings[: len(old)], old)
            self.assertEqual("--input-feedback" in settings, k == 4)
            self.assertEqual("--slow-state" in settings, s != "none")
            combinations.add((s, k))
        self.assertEqual(combinations, {(s, k) for s in a.SLOW for k in (0, 4)})

    def test_logged_parameters_and_cost(self):
        row = {"neurons": 46, "edges": 713}
        self.assertEqual(a.parameters("none-4", [row]), [])
        self.assertRaises(ValueError, a.parameters, "negative-4", [row])
        row.update(slow_retention="0.9", slow_input="0.1", slow_coupling="0.5")
        self.assertRaises(ValueError, a.parameters, "none-4", [row])
        self.assertEqual(a.parameters("negative-4", [row]), [(0.9, 0.1, 0.5)])
        for k, bad in (("slow_retention", "1.1"), ("slow_input", "nan"), ("edges", "712")):
            self.assertRaises(ValueError, a.parameters, "positive-4", [{**row, k: bad}])


if __name__ == "__main__":
    unittest.main()
