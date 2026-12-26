"""Synthetic H85 transfer tests including exact reproduction of the main run."""

import io
from itertools import product
import unittest
from unittest.mock import patch

import h85_transfer as analysis
from test_h85_report import sample as main_sample, source


def sample():
    yield "\t".join(analysis.HEADER)
    for row in main_sample():
        seed, arm, gap, story, season, animal, generated = row.split("\t")
        if arm not in analysis.ARMS or gap != "64":
            continue
        for filler, fit in product(analysis.FILLERS, analysis.FITS):
            words = generated
            if fit != "Full":
                words = " ".join(analysis.TARGETS[season, animal])
                if (season, animal) == ("Sommer", "Hahn"):
                    words = words.replace("donnert", "schneit")
            elif filler == "Drawn":
                words = "a b c d e f g"
            yield "\t".join((seed, arm, filler, fit, story, season, animal, words))


class TransferTests(unittest.TestCase):
    def test_cli_rates_and_held_pairs(self):
        files = {"input": source(sample()), "main": source(main_sample())}
        with patch("sys.argv", ["report", "input", "--main", "main"]), \
                patch.object(analysis, "Path", files.__getitem__), patch("sys.stdout", new_callable=io.StringIO) as out:
            analysis.main()
        lines = out.getvalue().splitlines()
        self.assertEqual(len(lines), 27)
        self.assertIn("Fast\tBalanced\tFull\t80.000\t80.000\t80.000", lines)
        self.assertIn("End\tDrawn\tFull\t0.000\t0.000\t0.000", lines)
        self.assertIn("Fast\tBalanced\tFull\t1440" + "\t80.000"*4 + "\t0.000\t100.000", lines)
        self.assertIn("End\tDrawn\tFull\t1440" + "\t0.000"*6, lines)
        self.assertIn("Fast\tDrawn\tHoldout\t1440\t100.000\t83.333\t83.333\t97.619\t83.333\t83.333", lines)
        for fit in ("Holdout", "Reweighted"):
            self.assertIn(f"End\tBalanced\t{fit}\t240" + "\t100.000"*4 + "\t0.000\t100.000", lines)

    def test_design_and_reproduction(self):
        rows = list(sample())
        self.assertEqual(len(rows), 17281)
        main = source(list(main_sample()))
        for old, new in (("Balanced", "Invalid"), ("Full", "Head"), (" er ", "  er "), (" er ", " ")):
            with self.subTest(new=new), self.assertRaises(ValueError):
                analysis.read(source([rows[0], rows[1].replace(old, new)]), main)
        for bad in (rows[:-1], [*rows, rows[1]]):
            with self.assertRaises(ValueError):
                analysis.read(source(bad), main)
        # A different wrong word must fail even when hit counts are unchanged.
        index = next(i for i, row in enumerate(rows) if "Balanced\tFull" in row and row.endswith("e f g"))
        rows[index] = rows[index][:-1] + "z"
        with self.assertRaisesRegex(ValueError, "differs from H85"):
            analysis.read(source(rows), main)
