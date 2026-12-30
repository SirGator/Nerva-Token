import unittest

import dialog_word_single_cells as c


class SingleTransfers(unittest.TestCase):
    def test_isolated_branch_can_move_without_changing_token(self):
        block = [(4, 2.0), (7, -3.0), (7, -3.0), (4, 2.0)] + [(4, 2.0), (7, -3.0)] * 32
        block[4:6] = [(4, 1.0), (7, -1.0)]
        block[-2:] = [(7, -1.0), (4, 1.0)]
        x = c.effects(block, 4, 7, 0)
        self.assertTrue(x["eligible"])
        self.assertEqual(x["change"], 5.0)
        self.assertEqual(x["selected"]["delta"], 1.5)
        self.assertTrue(x["selected"]["toward"])
        self.assertFalse(x["selected"]["any"])
        self.assertEqual(x["whole"]["delta"], 5.0)
        y = c.effects(block, 4, 7, 31)
        self.assertTrue(y["selected"]["both"])
        self.assertEqual(len(y["others"]), 31)
        metrics = c.metrics([dict(**u, seed=1, pair=(4, 7), step=6) for u in (x, y)])
        self.assertEqual(metrics["eligible"], 2)
        self.assertEqual(metrics["all-positive"], 1)
        self.assertEqual(metrics["whole-both"], 2)
        self.assertEqual(metrics["cell-both"], 1)
        self.assertEqual(metrics["others-both"], 1)
        self.assertEqual(metrics["top"], 1)
        block[0] = (10, 2.0)
        miss = c.effects(block, 4, 7, 31)
        self.assertFalse(miss["eligible"])
        self.assertEqual(c.metrics([dict(**miss, seed=1, pair=(4, 7), step=6)])["cell-both"], 0)

    def test_complementary_questions_require_all_four_changes(self):
        def row(index, changed):
            return {
                "arm": "x",
                "seed": 3,
                "step": 24,
                "cell": 88,
                "clock": "test",
                "query": index,
                "animal": "Wolf",
                "eligible": True,
                "selected": {"both": changed, "delta": 1},
                "whole": {"both": True},
            }

        a = row(0, True)
        b = row(3, False)
        self.assertEqual(next(c.complementary([a, b]))[1:], (True, False, True, True))
        self.assertEqual(next(c.complementary([a, row(3, True)]))[1:], (True, True, True, True))
        for bad in ([a], [a, a], [a, row(2, True)]):
            with self.assertRaises(ValueError):
                list(c.complementary(bad))

    def test_outsider_or_label_wins_with_fixed_tie_break(self):
        sample = c.outcomes([(0.0, 1.0, 1.0, 12)] * 68, 4, 7)
        self.assertEqual(sample[0], (12, -1))
        self.assertEqual(c.outcomes([(0.0, 1.0, 1.0, 1)] * 68, 4, 7)[0][0], 7)
        with self.assertRaises(ValueError):
            c.outcomes([(0.0, 1.0, 1.0, 7)] * 68, 4, 7)
        with self.assertRaises(ValueError):
            c.outcomes([(0.0, 1.0, 1.0, 2)] * 66, 4, 7)

    def test_pairing_switches_the_definition_only(self):
        seed = 16768
        _, _, code, _ = c.p.m.prepare(seed, "changes")
        pair = next(c.pop.pairs(seed, code))[2:]
        keys = {(s, *pair) for s in c.pop.STEPS}
        grid = list(c.trials(seed, code, keys))
        self.assertEqual(len(grid), 24 * 5)
        rows = list(c.rhythm.panel(seed))
        for (stage, *_), _, j, name, _, command in grid:
            a, b, tail, wait, x, y, flag = command.strip().split("\t")
            self.assertEqual(bytes.fromhex(a + tail).decode(), rows[j][2])
            self.assertEqual(bytes.fromhex(b + tail).decode(), rows[j ^ 2][2])
            self.assertEqual(stage, 1 + len(code.encode(bytes.fromhex(a).decode())))
            self.assertTrue(rows[j][1])
            self.assertFalse(rows[j ^ 2][1])
            self.assertEqual(name, c.CLOCKS[int(x) - 3])
            self.assertEqual((x, wait, flag), (y, "2", "single"))
        self.assertEqual(list(c.trials(seed, code, set())), [])
        self.assertEqual(c.labels([9, 7]), ["0", "15", "2", "13", "a/9", "b/9", "a/7", "b/7"])
