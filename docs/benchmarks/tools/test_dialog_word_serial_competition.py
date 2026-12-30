import unittest
from collections import Counter

import dialog_word_serial_competition as d


class CompetitionTest(unittest.TestCase):
    def test_equal_coverage_of_all_competing_middle_letters(self):
        tot = Counter((a, x) for a, l, r in d.pairs() for x in (l, r))
        self.assertEqual(len(tot), 30)
        self.assertEqual(set(tot.values()), {4})
        for name, ticks in zip(d.v.CLOCKS, [5, 8, 6, 9], strict=True):
            text, t = d.stimuli("strong-" + name)
            self.assertEqual(t, ticks)
            self.assertEqual(len(text.splitlines()), 60)
            for line in text.splitlines():
                p, q, first, pause, *gaps = line.split("\t")
                x, y, a = map(bytes.fromhex, (p, q, first))
                self.assertEqual(x[:1] + x[2:], a + a + b"?")
                self.assertEqual(y[:1] + y[2:], a + a + b"?")
                self.assertNotEqual(x[1], y[1])
                self.assertEqual(pause, "0")
                if gaps:
                    self.assertEqual(gaps[0], gaps[1])
                    self.assertEqual(len(gaps[0].split(",")), ticks - 5)
                else:
                    self.assertEqual(ticks, 5)

    def test_foil_can_beat_all_new_middle_letters(self):
        options = d.s.ALPHABET[1:]
        obs = {x: tuple(2 if z == "A" else int(z == x) for z in d.w.SYMBOLS) for x in options}
        raw = {"A" + x + "A?": "AAA.." for x in options}
        c, diffs = d.test_options("A", obs, raw)
        self.assertEqual(diffs, [-1] * 5)
        self.assertEqual([c[k] for k in ("above", "second", "forced", "right")], [5, 5, 0, 0])
        raw["ABA?"] = "ABA.."
        self.assertRaises(ValueError, d.test_options, "A", obs, raw)
        self.assertRaises(ValueError, d.test_options, "A", {}, raw)

    def test_expired_clock_or_missing_mask(self):
        self.assertRaises(ValueError, d.pack, ["6 0" + " 0" * 11], 5)
        self.assertRaises(ValueError, d.pack, ["5 0" + " 0" * 11], 5)


if __name__ == "__main__":
    unittest.main()
