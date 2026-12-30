import unittest

import dialog_word_decision_cells as d


class DecisionCells(unittest.TestCase):
    def test_interaction_does_not_follow_from_one_question(self):
        same = [(4, 2.0), (7, -2.0)]
        swap = [(7, -1.0), (4, 1.0)]
        a = same + swap + swap + same * 31
        b = same + swap + [(4, 5.0), (7, -5.0)] + same * 31
        row = d.square(a, b, 4, 7)
        self.assertTrue(row["ok"])
        self.assertEqual(row["initial"], 8.0)
        self.assertEqual(row["single"][0], (0, 0, 0.0))
        self.assertEqual(row["whole"], (1, 1, 3.0))
        self.assertTrue(row["shortfall"])
        self.assertFalse(row["reverse_sum"])
        self.assertEqual(row["residual"], 3.0)
        symmetric = d.square(a, a, 4, 7)
        self.assertEqual(symmetric["single"][0], (1, 1, 3.0))
        self.assertFalse(symmetric["shortfall"])
        self.assertEqual(symmetric["residual"], 0.0)
        opposite = d.square(b, b, 4, 7)
        self.assertTrue(opposite["reverse_sum"])
        self.assertEqual(opposite["residual"], 6.0)

    def test_top_outputs_check_all_competitors(self):
        same = [(4, 2.0), (7, -2.0)]
        partial = [(8, -1.0), (4, 1.0)]
        a = same + partial * 33
        row = d.square(a, a, 4, 7)
        self.assertEqual(row["whole"], (0, 1, 3.0))
        self.assertFalse(row["shortfall"])
        with self.assertRaises(ValueError):
            d.square(a, a[:-1], 4, 7)
        with self.assertRaises(ValueError):
            d.square(same + [(7, 3.0), (4, -2.0)] * 33, a[:2] + [(7, -2.0), (4, 2.0)] * 33, 4, 7)

    def test_cell_selection_prioritizes_whole_squares(self):
        cells = [(0, 1, 20.0)] * 32
        cells[12] = (1, 1, 1.0)
        self.assertEqual(d.winner([{"single": cells}]), 12)
        cells[14] = (1, 1, 1.0)
        self.assertEqual(d.winner([{"single": cells}]), 12)
        cells[14] = (1, 1, 5.0)
        self.assertEqual(d.winner([{"single": cells}]), 14)
        with self.assertRaises(ValueError):
            d.winner([])

    def test_equal_timings_and_questions_at_both_cuts(self):
        seed = 16768
        _, _, code, _ = d.p.m.prepare(seed, "changes")
        familiar, novel = [list(d.trials(seed, code, x)) for x in (True, False)]
        self.assertEqual(len(familiar), 768)
        self.assertEqual(len(novel), 768)
        self.assertEqual(len({t[0] for t in novel}), 24)
        self.assertFalse({x[-1] for x in familiar} & {x[-1] for x in novel})
        for row in (familiar, novel):
            for (cut, *_), animal, q, clock, t, trial in row:
                x, y, tail, wait, *last = trial.strip().split("\t")
                self.assertEqual(
                    len(code.encode(bytes.fromhex(x).decode())), 23 if cut == "before" else 27
                )
                self.assertEqual(len(x), len(y))
                self.assertEqual(bool(tail), cut == "before")
                self.assertEqual((wait, last[-1]), ("2", "single"))
                self.assertEqual((t, len(last)), (29, 1) if clock == "natural" else (30, 3))
