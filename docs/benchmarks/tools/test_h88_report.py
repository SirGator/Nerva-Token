"""Synthetic H88 order, budget, calibration and exact-threshold checks."""

import io
from itertools import product
import unittest
from unittest.mock import patch

import h88_report as analysis
from test_h85_report import source


def sample():
    yield "\t".join(analysis.HEADER)
    for seed, case, arm in product(analysis.SEEDS, analysis.TARGETS, analysis.ARMS):
        orders = list(analysis.random_orders(seed))
        for block, filler, story in product(analysis.BLOCKS, analysis.FILLERS, analysis.STORIES):
            order = "-" if not block else analysis.FIXED.get(arm, orders[block-1])
            words = "a b c d e f g"
            count = 8 if seed <= 12808 else 7
            if arm == "Interleaved" and block == 4 and case == ("Sommer", "Hahn") and story < count:
                words = " ".join(analysis.TARGETS[case])
            yield "\t".join(map(str, (seed, *case, arm, block, order, 5500*block, 4475, .01, filler, story, words)))


class OrderTests(unittest.TestCase):
    def test_schedule_and_rates(self):
        self.assertEqual(list(analysis.random_orders(12801)), ["1302", "1320", "2130", "0321"])
        cells = analysis.read(source(sample()))
        with patch("sys.stdout", new_callable=io.StringIO) as out:
            analysis.report(cells)
        self.assertIn("Balanced\tInterleaved\t4\t22000\t66375\t1440\t5.417\t5.417\t5.417", out.getvalue())
        self.assertIn("Balanced\tInterleaved\tprimary\t5.417\t8/10\tpass\t78\t0", out.getvalue())
        self.assertIn("Drawn\tInterleaved\tdiagnostic\t5.417\t8/10\t-", out.getvalue())
        cells[12808, "Interleaved", "Balanced", 4]["exact"] -= 1
        with patch("sys.stdout", new_callable=io.StringIO) as out:
            analysis.report(cells)
        self.assertIn("Balanced\tInterleaved\tprimary\t5.347\t7/10\tfail", out.getvalue())

    def test_distinct_forward_and_exposure_costs(self):
        gain, net, forward, area = analysis.efficiency([8, 24, 21, 32, 30])
        self.assertEqual(gain, 22)
        self.assertEqual(net, 1)
        self.assertAlmostEqual(forward, 22000/48475)
        self.assertEqual(area, 24)

    @patch.object(analysis, "SEEDS", range(12801, 12802))
    def test_invalid_corpus(self):
        rows = list(sample())
        for index, field, value in ((1, 0, "0"), (1, 2, "Katze"), (1, 8, "nan"), (2, 8, "0.5"),
                                    (1, 7, "0"), (49, 5, "0123"), (49, 6, "5501"),
                                    (1, 11, "a b c d e f"), (241, 11, "a b c d e f h")):
            changed = rows[index].split("\t")
            changed[field] = value
            with self.subTest(field=field, value=value), self.assertRaisesRegex(ValueError, "condition|loss|budget|tokens|initial"):
                analysis.read(source(rows[:index] + ["\t".join(changed)]))
        for bad in (rows[:-1], [*rows, rows[1]]):
            with self.assertRaises(ValueError):
                analysis.read(source(bad))
