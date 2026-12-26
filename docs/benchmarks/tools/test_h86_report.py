"""Synthetic H86 paired gains, interaction, corpus and reference checks."""

import io
from itertools import product
import unittest
from unittest.mock import patch

import h86_report as analysis
from test_h85_report import sample as main_sample, source
from test_h85_transfer import sample as transfer_sample


def sample():
    yield "\t".join(analysis.HEADER)
    for row in transfer_sample():
        seed, arm, filler, fit, story, season, animal, generated = row.split("\t")
        if arm != "Fast" or int(story) not in analysis.STORIES:
            continue
        for n, count, mode in product(analysis.NEURONS, analysis.TRAINING, analysis.ARMS):
            words = generated if mode == "Fast" else "a b c d e f g"
            yield "\t".join((seed, str(n), str(count), mode, filler, fit, story, season, animal, words))


class ReportTests(unittest.TestCase):
    @patch.object(analysis, "STORIES", range(2))
    def test_cli_and_reference(self):
        files = {"data": source(sample()), "transfer": source(transfer_sample()), "main": source(main_sample())}
        with patch("sys.argv", ["report", "data", "--baseline", "transfer", "--main", "main"]), \
                patch.object(analysis, "Path", files.__getitem__), patch("sys.stdout", new_callable=io.StringIO) as out:
            analysis.main()
        lines = out.getvalue().splitlines()
        self.assertEqual(len(lines), 110)
        self.assertIn("128\t48\tFast\tBalanced\tFull\t120\t80.000\t80.000\t80.000\t0.000\t100.000", lines)
        self.assertIn("256\t144\tFast\tDrawn\tReweighted\t120\t100.000\t83.333\t83.333\t83.333\t83.333", lines)
        self.assertIn("256\t48\tMirror\tDrawn\tFull\t120" + "\t0.000"*5, lines)

    def test_contrasts_and_consistency(self):
        cells = {}
        for seed, n, count, arm, filler, fit in product(analysis.SEEDS, analysis.NEURONS,
                analysis.TRAINING, analysis.ARMS, analysis.FILLERS, analysis.FITS):
            exact = {(128, 48): 60, (128, 144): 75, (256, 48): 70, (256, 144): 80}[n, count]
            if arm == "Predict":
                exact = 68 if seed <= 12208 else 67
            elif arm == "Mirror":
                exact = 60 if seed != 12208 else 61
            cells[seed, n, count, arm, filler, fit] = analysis.Counts(exact=exact)
        self.assertEqual(analysis.contrasts(cells, 12201, "Balanced", "Full"),
                         dict(A_data=15, B_size=10, C_both=20, interaction=-5,
                              **{"Predict-Fast": 8, "Predict-Mirror": 8}))
        with patch("sys.stdout", new_callable=io.StringIO) as out:
            analysis.report(cells)
        self.assertIn("Balanced\tReweighted\tprimary\tPredict-Fast\t5.417\t8/10\tyes", out.getvalue())
        self.assertIn("Drawn\tReweighted\tdiagnostic\tPredict-Mirror\t5.347\t7/10\tno", out.getvalue())
        self.assertIn("Balanced\tFull\tdiagnostic\tinteraction\t-3.472\t0/10\tno", out.getvalue())

    @patch.object(analysis, "STORIES", range(1))
    def test_invalid_corpus(self):
        rows = list(sample())
        prior = analysis.h85_transfer.read(source(transfer_sample()), source(main_sample()))
        with patch.object(analysis.h85_transfer, "read", return_value=prior):
            for old, new in (("128", "2560"), ("48", "49"), ("Fast", "End"), (" er ", "  er ")):
                with self.subTest(new=new), self.assertRaisesRegex(ValueError, "condition|tokens"):
                    analysis.read(source([rows[0], rows[1].replace(old, new)]))
            for bad in (rows[:-1], [*rows, rows[1]]):
                with self.assertRaises(ValueError):
                    analysis.read(source(bad))
            # A different wrong answer must fail even with unchanged hit counts.
            i = next(i for i, row in enumerate(rows) if "128\t48\tFast\tDrawn\tReweighted" in row
                     and "Sommer\tHahn" in row)
            rows[i] = rows[i].replace("schneit", "regnet")
            with self.assertRaisesRegex(ValueError, "differs from H85"):
                analysis.read(source(rows))
