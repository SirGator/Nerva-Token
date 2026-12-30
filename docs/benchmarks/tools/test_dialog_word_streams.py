import unittest
from collections import Counter

import dialog_word_streams as y


class PositionControls(unittest.TestCase):
    def test_exact_balance_per_position_without_lookahead(self):
        a, b = 16888, 16889
        cols = list(y.columns(a))
        self.assertEqual(len(cols), 32)
        self.assertEqual(cols[:8], list(y.columns(a, 8)))
        self.assertNotEqual(cols[:8], list(y.columns(b, 8)))
        for col in cols:
            self.assertEqual(Counter(col), Counter(cols[0]))
            self.assertEqual(len(set(col)), 144)
            self.assertEqual(Counter(q.answer for q in col), {"1.": 144, "2.": 144})
            self.assertEqual(set(Counter(q.prompt[:2] for q in col).values()), {24})
        self.assertEqual(len(set(map(tuple, cols))), 32)

    def test_clock_carries_everything_until_next_trajectory(self):
        lines = y.requests(16888, 3, 7).splitlines()
        self.assertEqual(len(lines), 288 * 7)
        for i, line in enumerate(lines):
            self.assertEqual("carry" in line, i % 7 != 0)
            self.assertEqual("onset=3" in line, i % 7 != 0)
            self.assertIn("generate=2", line)

    def test_error_propagation_is_descriptive_and_unfiltered(self):
        a = y.d.e.example("AB", "AB")
        b = y.d.e.example("AB", "BA")
        stream = [[a, b, b, a]]
        base = {a.prompt: a.answer, b.prompt: b.answer}
        c = y.outcomes(stream, [["1.", "..", "1.", "1."]], base)
        self.assertEqual([c["complete", j] for j in range(1, 5)], [1, 0, 0, 0])
        self.assertEqual((c["repeat", "n"], c["changed", "n"]), (1, 2))
        self.assertEqual((c["error", True], c["error", False]), (1, 1))
        self.assertEqual((c["after", True], c["after", False]), (1, 2))
        with self.assertRaises(ValueError):
            y.outcomes(stream, [["..", "1.", "2.", "1."]], base)
