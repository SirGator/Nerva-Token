"""Synthetic H70-M checks for the paired controls, design, and thresholds."""

import csv
import io
from itertools import product
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import h70_novelty_report as report


def sample():
    for fillers, delays in report.SETS.values():
        for s, f, d, comparison, score in product(report.SEEDS, fillers, delays,
                                                   report.COMPARISONS, report.SCORES):
            w, t = (72, 0) if comparison == "Key" else (86, 1) if score == "Pattern" else (79, 0)
            yield dict(seed=s, filler_seed=f, delay=d, comparison=comparison, score=score,
                       trials=144, wins=w, ties=t, left_sum="60.0000", right_sum=60)


def positions():
    for row in sample():
        if row["comparison"] == "Correct":
            yield row
            yield dict(row, comparison="Late", left_sum=80, right_sum=40)
            yield dict(row, comparison="Contrast", left_sum=70 + 1e-12, right_sum=50)


def tsv(rows):
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=report.HEADER, delimiter="\t")
    writer.writeheader()
    writer.writerows(rows)
    return SimpleNamespace(open=lambda **kwargs: io.StringIO(buffer.getvalue()))


def read(rows):
    return report.read([tsv(rows)])


class NoveltyTests(unittest.TestCase):
    def test_pooled_half_ties_and_thresholds(self):
        rows = read(sample())
        self.assertEqual(len(rows), 4760)
        summary = report.totals(rows, report.SEEDS, range(7201, 7205), 64, "Correct", "Pattern")
        self.assertEqual(summary, dict(trials=5760, wins=3440, ties=40, left_sum=2400, right_sum=2400))
        self.assertTrue(report.passes(rows, 7101, "Immediate", "Correct"))
        rows[7101, 0, 0, "Correct", "Pattern"]["ties"] = 0  # 172/288 below 60%
        rows[7101, 0, 0, "Correct", "Amount"]["wins"] = 70
        self.assertFalse(report.passes(rows, 7101, "Immediate", "Correct"))
        amount = rows[7101, 7201, 64, "New", "Amount"]
        amount["wins"] += 1  # 58/1152 above 5 pp, 57/1152 below
        self.assertTrue(report.passes(rows, 7101, "Mixed", "New"))
        amount["ties"] += 1
        self.assertFalse(report.passes(rows, 7101, "Mixed", "New"))
        self.assertTrue(report.passes(rows, 7101, "Periodic", "New"))

    def test_invalid_cells(self):
        row = next(sample())
        report.audit_cell((), dict(row, left_sum=60 + 1e-9))
        for change in (dict(trials=143), dict(wins=-1), dict(ties=73), dict(wins=71),
                       dict(left_sum=60 + 1e-7), dict(right_sum="nan"), dict(left_sum="inf"),
                       dict(left_sum=-1), dict(left_sum=66356, right_sum=66356),
                       dict(score="NoRefractory", left_sum=145, right_sum=145)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                report.audit_cell((), dict(row, **change))

    def test_unmatched_design_and_shared_sides(self):
        rows = list(sample())
        with self.assertRaisesRegex(ValueError, "duplicate"):
            read(rows + rows[:1])
        with self.assertRaisesRegex(ValueError, "unmatched"):
            read(rows[:-1])
        with self.assertRaisesRegex(ValueError, "unmatched"):
            read([dict(rows[0], filler_seed=7201), *rows[1:]])
        for comp, side in (("New", "right_sum"), ("Distractor", "left_sum")):
            with self.subTest(comp=comp), self.assertRaisesRegex(ValueError, side):
                read(dict(row, **{side: 61}) if row["comparison"] == comp else row for row in rows)

    def test_positions_reference_and_contrast(self):
        original = tsv(sample())
        rows = list(positions())
        for index, change, error in ((0, dict(wins=78), "reference"),
                                     (0, dict(left_sum=60 + 1e-12), "reference"),
                                     (2, dict(left_sum=70.001), "Contrast left_sum"),
                                     (2, dict(right_sum=49), "Contrast right_sum"),
                                     (1, dict(comparison="New"), "unmatched")):
            altered = rows.copy()
            altered[index] = dict(rows[index], **change)
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, error):
                report.read([tsv(altered)], original)

    def test_position_cli_round_trip_without_decisions(self):
        original = tsv(sample())
        data = tsv(reversed(list(positions()))).open()
        for options, size in ((["--combine"], 3570), ([], 105)):
            out, err = io.StringIO(), io.StringIO()
            with patch("sys.argv", ["report", "--positions", "original", *options, "data"]), \
                    patch.object(report.Path, "open", side_effect=[data, original.open()]), \
                    patch("sys.stdout", out), patch("sys.stderr", err):
                report.main()
            self.assertEqual(err.getvalue(), "")
            self.assertEqual(len(out.getvalue().splitlines()), size + 1)
            data = io.StringIO(out.getvalue())
