"""Synthetic H70-N checks for pooled controls and exact decision boundaries."""

import csv
import io
from itertools import product
from unittest.mock import patch
import unittest

import h70_plasticity_report as report


def sample():
    for fillers, delays in report.SETS.values():
        for s, f, d, arm in product(report.SEEDS, fillers, delays, report.ARMS):
            # Across four fillers the margins are 192, 77, -115 and -28 counts.
            extra = 3 if f in (8201, 8301) else 0
            selective = {"Off": 0, "Shadow": 200, "Predict": 248}.get(arm, 228 + extra)
            margin = 28 + extra if arm == "Shadow" else 0
            yield dict(seed=s, filler_seed=f, delay=d, arm=arm, trials=960, before_all=600,
                       paired_update=570, paired_preserved=500 + margin, before_and_after=400,
                       confirmed=540 + margin, ignored=520 + margin, selective=selective,
                       new_all=100 + margin // 4)


def tsv(rows):
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=report.HEADER, delimiter="\t")
    writer.writeheader()
    writer.writerows(rows)
    buffer.seek(0)
    return buffer


class PlasticityTests(unittest.TestCase):
    def test_restoration_requires_the_same_immediate_predictions(self):
        rows = [dict(r, arm="Restore") for r in sample() if r["arm"] == "Predict"]
        paths = [report.Path("restore.tsv")]
        reference = report.Path("predict.tsv")
        with patch.object(report.Path, "open", side_effect=[tsv(rows), tsv(sample())]):
            self.assertEqual(len(report.read_restore(paths, reference)), 170)
        rows[0]["confirmed"] += 1
        with patch.object(report.Path, "open", side_effect=[tsv(rows), tsv(sample())]):
            with self.assertRaisesRegex(ValueError, "without fillers"):
                report.read_restore(paths, reference)

    def test_exact_pooled_thresholds(self):
        with patch.object(report.Path, "open", return_value=tsv(sample())):
            rows = report.read([report.Path("test.tsv")])
        self.assertEqual(len(rows), 850)
        for arm, field in (("Shadow", "selective"), ("Uniform", "selective"),
                           ("Zero", "selective"), ("Shadow", "paired_preserved"),
                           ("Shadow", "confirmed"), ("Shadow", "ignored"), ("Shadow", "new_all")):
            with self.subTest(arm=arm, field=field):
                row = rows[8101, 8204, 64, arm]
                self.assertTrue(report.passes(rows, 8101, "Mixed"))
                row[field] += 1
                self.assertFalse(report.passes(rows, 8101, "Mixed"))
                self.assertTrue(report.passes(rows, 8101, "Periodic"))
                row[field] -= 1

    def test_design_and_counts(self):
        rows = list(sample())
        for change in (dict(arm="Pattern"), dict(seed=7101), dict(filler_seed=8201),
                       dict(before_all=601), dict(selective=401), dict(new_all=241)):
            data = tsv([dict(rows[0], **change), *rows[1:]])
            with self.subTest(change=change), patch.object(report.Path, "open", return_value=data):
                with self.assertRaises(ValueError):
                    report.read([report.Path("test.tsv")])

    def test_combine_and_decisions(self):
        rows = list(sample())
        for row in rows:
            if row["arm"] == "Zero" and row["seed"] > (8108 if row["filler_seed"] < 8300 else 8107):
                row["selective"] += 1
        data = tsv(reversed(rows))
        for options, size in ((["--combine"], 850), ([], 25)):
            out, err = io.StringIO(), io.StringIO()
            with patch("sys.argv", ["report", *options, "data"]), \
                    patch.object(report.Path, "open", return_value=data), \
                    patch("sys.stdout", out), patch("sys.stderr", err):
                report.main()
            self.assertEqual(len(out.getvalue().splitlines()), size + 1)
            data = io.StringIO(out.getvalue())
        self.assertIn("Mixed\t64\t8/10\tpass", err.getvalue())
        self.assertIn("Periodic\t64\t7/10\tfail", err.getvalue())
