import unittest

import dialog_word_delay_persistence as x


class Persistence(unittest.TestCase):
    def test_sufficient_threshold_conditions(self):
        self.assertTrue(x.persistent(2, -0.3, 0.51, -0.1))
        for m, b, u, v in [
            (1, -0.3, 0.7, -0.1),
            (2, 0.3, 0.7, -0.1),
            (2, -0.3, 0.5, -0.1),
            (2, -0.3, 0.51, 0.0),
            (-2, -0.3, 0.7, -0.1),
        ]:
            self.assertFalse(x.persistent(m, b, u, v))

    def test_two_positions_and_four_clean_controls(self):
        items = list(x.stimuli())
        self.assertEqual(len(items), 3 * 14 * 6)
        for t in x.PHASE:
            for n in x.DURATIONS:
                rows = [(a, b, line) for off, d, a, b, line in items if (off, d) == (t, n)]
                for i in range(6):
                    self.assertEqual(sum(a == i for a, b, _ in rows), 1)
                    self.assertEqual(sum(b == i for a, b, _ in rows), 1)
                    self.assertEqual(sum(i not in (a, b) for a, b, _ in rows), 4)
                for a, b, line in rows:
                    text, gap, duration = line.rstrip().split("\t")
                    self.assertEqual(bytes.fromhex(text).decode(), x.PORTS[a] + x.PORTS[b])
                    self.assertEqual(gap, f"0:{t}" if t else "-")
                    self.assertEqual(int(duration), n)
