import unittest
from collections import Counter

import dialog_word_serial_digit_feedback as f


class ReturnTest(unittest.TestCase):
    def setUp(self):
        self.q = f.w.Case("7021?", "7021.")
        self.req = list(f.probes(self.q))
        self.queries = [self.q]
        # At clock 16 silence allows the second digit to win. Any returned
        # input wins over the second, including the correct first digit.
        self.lines = []
        for i, (t, _) in enumerate(self.req):
            token = 7 if i < 5 else max(0, i - 6)
            self.lines.append(str(t) + " " + " ".join(str(int(j == token)) for j in range(12)))

    def test_equal_clocks(self):
        self.assertEqual(len(self.req), 16)
        self.assertEqual(self.req[5], (16, "373032313f\t11\tintact\t\n"))
        self.assertEqual(self.req[13], (16, "373032313f\t8\tintact\t\tstimulus=37/2\n"))
        self.assertEqual([x[0] for x in self.req[:5]], [13, 14, 14, 15, 15])

    def test_silence_reverses_repetition(self):
        raw = f.pack(self.lines, self.queries)
        counts, diffs = f.count(self.queries, {"7021?": "7721."}, raw)
        self.assertEqual(counts["fixed_repeat"], 1)
        self.assertEqual(counts["absent_own"], 6)
        self.assertEqual(counts["gained"], 1)
        self.assertEqual(diffs, [2.0])
        with self.assertRaises(ValueError):
            f.count(self.queries, {"7021?": "7021."}, raw)
        for lines in (self.lines[:-1], self.lines + self.lines[:1], self.lines[::-1]):
            with self.assertRaises(ValueError):
                f.pack(lines, self.queries)

    def test_keep_all_cases_and_benefit_threshold(self):
        raw = f.pack(self.lines, self.queries)
        first = f.w.Case("7721?", "7721.")
        copy = f.pack(self.lines, [first])
        counts, diffs = f.count([first], {"7721?": "7721."}, copy)
        self.assertEqual(counts["reached"], 0)
        self.assertEqual(counts["repeat_correct"], 1)
        self.assertEqual(diffs, [])
        with self.assertRaises(ValueError):
            f.count([first], {"7721?": "7721."}, raw)
        wins = [Counter(quiet=117) for _ in range(3)]
        self.assertTrue(f.benefit([*wins, Counter()]))
        self.assertFalse(f.benefit([*wins, Counter(right=1)]))
        self.assertFalse(f.benefit([Counter(quiet=400), Counter(), Counter(), Counter()]))


if __name__ == "__main__":
    unittest.main()
