"""Synthetic tests for H70-N paired prediction and both key positions."""

import csv
import io
from itertools import product
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import h70_prediction_report as report


def sample():
    for fillers, delays in report.SETS.values():
        for s, f, d, comp, score in product(report.SEEDS, fillers, delays,
                                             report.COMPARISONS, report.SCORES):
            wins, ties, right = 86, 1, 60
            if comp == "Key":
                wins, ties = 72, 0
            if comp.startswith("Zero"):
                wins, ties, right = 79 + int(f in (8201, 8301)), 0, 60.25
            scale = 10 if score == "Extra" else 1
            yield dict(seed=s, filler_seed=f, delay=d, comparison=comp, score=score,
                       trials=144, wins=wins, ties=ties, left_sum=60 * scale, right_sum=right * scale)


def tsv(rows):
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=report.HEADER, delimiter="\t")
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue()


def read(rows):
    return report.read([SimpleNamespace(open=lambda **kwargs: io.StringIO(tsv(rows)))])


class PredictionTests(unittest.TestCase):
    def test_both_positions_and_half_ties(self):
        rows = read(sample())
        self.assertEqual(len(rows), 4860)
        for position in ("First", "Second"):
            # Normal and Swap have 692/1152. Zero trails by 58/1152.
            for name, changes in (("Swap" + position, dict(ties=0)),
                                  ("Zero" + position, dict(ties=1)),
                                  ("Zero" + position, dict(right_sum="59.25")),
                                  (position, dict(ties=0))):
                with self.subTest(name=name, changes=changes):
                    key = (8101, 8201, 64, name, "Gain")
                    if name == position:
                        rows[8101, 8201, 64, "Zero" + position, "Gain"]["wins"] -= 1
                    saved = rows[key]
                    self.assertTrue(report.passes(rows, 8101, "Mixed"))
                    rows[key] = dict(saved, **changes)
                    self.assertFalse(report.passes(rows, 8101, "Mixed"))
                    self.assertTrue(report.passes(rows, 8101, "Periodic"))
                    rows[key] = saved

    def test_design_controls_and_bounds(self):
        rows = list(sample())
        for comp, score, change, reason in (
                ("Key", "Error", dict(ties=1), "asymmetric"),
                ("Key", "Gain", dict(right_sum=59), "asymmetric"),
                ("First", "Gain", dict(left_sum=145), "bounds"),
                ("Second", "Extra", dict(right_sum=66356), "bounds"),
                ("New", "Error", dict(right_sum=61), "right_sum"),
                ("Distractor", "Extra", dict(left_sum=610), "left_sum")):
            i = next(i for i, r in enumerate(rows) if r["comparison"] == comp and r["score"] == score)
            with self.subTest(comp=comp, score=score), self.assertRaisesRegex(ValueError, reason):
                read([*rows[:i], dict(rows[i], **change), *rows[i+1:]])
        with self.assertRaisesRegex(ValueError, "unmatched"):
            read([*rows[:-1], dict(rows[-1], delay=64)])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            read([*rows, rows[0]])

    def test_combine_and_decisions(self):
        rows = list(sample())
        for row in rows:
            if row["comparison"] == "SwapSecond" and row["score"] == "Gain":
                if row["seed"] > (8107 if row["delay"] == 90 else 8108):
                    row["ties"] = 0
        data = tsv(reversed(rows))
        for options, size in ((["--combine"], 4860), ([], 162)):
            out, err = io.StringIO(), io.StringIO()
            with patch("sys.argv", ["report", *options, "data"]), \
                    patch.object(report.Path, "open", return_value=io.StringIO(data)), \
                    patch("sys.stdout", out), patch("sys.stderr", err):
                report.main()
            data = out.getvalue()
            self.assertEqual(len(data.splitlines()), size + 1)
        self.assertEqual(len(err.getvalue().splitlines()), 4)
        self.assertIn("Immediate\t0\t8/10\tpass", err.getvalue())
        self.assertIn("Mixed\t64\t8/10\tpass", err.getvalue())
        self.assertIn("Periodic\t64\t8/10\tpass", err.getvalue())
        self.assertIn("Cycle\t90\t7/10\tfail", err.getvalue())
