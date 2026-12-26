"""Synthetic H86 D matching, fold consistency and exact gain checks."""

import io
from itertools import product
import unittest
from unittest.mock import patch

import h86_joint as analysis
from test_h85_report import sample as main_sample, source
from test_h85_transfer import sample as transfer_sample


def sample():
    yield "\t".join(analysis.HEADER)
    for seed, omit, step, filler, story, case in product(
            analysis.SEEDS, analysis.TARGETS, analysis.STEPS, analysis.FILLERS, analysis.STORIES, analysis.TARGETS):
        loss = 2 if step == 0 or seed == 12210 else 1
        words = " ".join(analysis.TARGETS[case])
        if case == omit and case == ("Sommer", "Hahn"):
            fixed = 8 if seed <= (12208 if filler == "Balanced" else 12207) else 7
            if step == 0 or story >= fixed:
                words = words.replace("donnert", "schneit")
        elif case != omit and step == 0:
            words = "a b c d e f g"
        yield "\t".join(map(str, (seed, *omit, step, loss, filler, story, *case, words)))


class JointTests(unittest.TestCase):
    def test_cli_rates_and_losses(self):
        files = {"data": source(sample()), "transfer": source(transfer_sample()), "main": source(main_sample())}
        with patch("sys.argv", ["report", "data", "--baseline", "transfer", "--main", "main"]), \
                patch.object(analysis, "Path", files.__getitem__), patch("sys.stdout", new_callable=io.StringIO) as out:
            analysis.main()
        lines = out.getvalue().splitlines()
        self.assertIn("Balanced\theld\t0\t1440\t100.000" + "\t83.333"*4, lines)
        self.assertIn("Balanced\theld\t3\t1440\t100.000\t88.750\t88.750\t88.194\t88.889", lines)
        self.assertIn("Drawn\tseen\t0\t7200" + "\t0.000"*5, lines)
        self.assertIn("Drawn\tseen\t3\t7200" + "\t100.000"*5, lines)
        self.assertIn("Balanced\theld\tprimary\t5.417\t8/10\tyes", out.getvalue())
        self.assertIn("Drawn\theld\tdiagnostic\t5.347\t7/10\tno", out.getvalue())
        self.assertEqual(lines[-1], "60\t2\t1.1\t54")

    @patch.object(analysis, "STORIES", range(1))
    def test_invalid_rows_and_design(self):
        rows = list(sample())
        prior = analysis.h85_transfer.read(source(transfer_sample()), source(main_sample()))
        with patch.object(analysis.h85_transfer, "read", return_value=prior):
            for idx, bad in ((1, "Herbst"), (3, "1"), (4, "-1"), (4, "inf"), (4, "nan"),
                             (5, "Invalid"), (6, "1"), (8, "Katze"), (9, "a b c d e f")):
                changed = rows[1].split("\t")
                changed[idx] = bad
                with self.subTest(value=bad), self.assertRaisesRegex(ValueError, "condition|loss|tokens"):
                    analysis.read(source([rows[0], "\t".join(changed)]))
            for bad in (rows[:-1], [*rows, rows[1]]):
                with self.assertRaises(ValueError):
                    analysis.read(source(bad))
            with self.assertRaisesRegex(ValueError, "loss"):
                analysis.read(source([*rows[:2], rows[2].replace("\t2\tBalanced", "\t3\tBalanced")]))
            i = next(i for i, row in enumerate(rows) if "Sommer\tHahn\t0\t2\tDrawn\t0\tSommer\tHahn" in row)
            rows[i] = rows[i].replace("schneit", "regnet")
            with self.assertRaisesRegex(ValueError, "differs from H85"):
                analysis.read(source(rows))
