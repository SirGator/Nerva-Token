import unittest

import dialog_word_rule_order as d


class OrderDiagnostics(unittest.TestCase):
    def test_clock_and_pause_alignment_after_second_cue(self):
        names = ("AA", "BB", "CC", "DD")
        for p in d.u.POLICIES:
            text, gaps = d.prefix(names, p, 2)
            self.assertEqual(
                bytes.fromhex(text).decode(),
                str(1 + p[0]) + "AA?A.BB?B.CC?C." + str(1 + p[1]) + "DD?D.",
            )
            self.assertEqual(gaps, "4:2,9:2,14:2,20:2")
        with self.assertRaises(ValueError):
            d.prefix(("AA", "AB", "CC"), (0, 1), 2)
        with self.assertRaises(ValueError):
            d.prefix(("AA", "CC"), (1, 0), 2)

    def test_all_query_prefixes_end_at_population_sample(self):
        cells = {(a, w, p): (t, s) for (a, w, p), t, s in d.positions(16532, 3, 2)}
        self.assertEqual(len(cells), 120)
        trials = list(d.exchanges(16532, 3, 2))
        self.assertEqual(len(trials), 360)
        for (age, words), t, row in trials:
            x, y, q, wait, l, r = row.strip().split("\t")
            self.assertEqual(wait, "2")
            self.assertEqual(bytes.fromhex(q).decode(), words[-1] + "?")
            self.assertEqual(len(words), age + 4)
            self.assertEqual(l, r)
            self.assertEqual(sorted(bytes.fromhex(x)), sorted(bytes.fromhex(y)))
            self.assertNotEqual(x, y)
            for raw, p in zip((x, y), d.ORDERS, strict=True):
                clock, expected = cells[age, words[:-1], p]
                self.assertEqual(f"{raw}\t{l}\t0\n", expected)
                self.assertEqual(t, clock + 11)
                self.assertEqual(clock, 3 * len(bytes.fromhex(raw)) + 2 * len(l.split(",")))

    def test_cell_groups_disjoint(self):
        y = [0.0] * 25
        for slot, group in (
            (0, "other"),
            (6, "cue"),
            (7, "cue"),
            (10, "other"),
            (11, "output"),
            (21, "output"),
            (22, "core"),
        ):
            z = y.copy()
            z[slot] = -0.3
            expected = {"cue": 0, "other": 0, "output": 0, "core": 0}
            expected[group] = 0.3
            self.assertEqual(d.distances(y, z), expected)
        with self.assertRaises(ValueError):
            d.distances(y, y[:-1])
        with self.assertRaises(ValueError):
            d.distances(y, y[:-1] + [float("nan")])
