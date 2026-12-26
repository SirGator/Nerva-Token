"""Synthetic H70-M checks for selective correction and new binding counts."""

import csv
import io
from itertools import product
from types import SimpleNamespace
import unittest

import h70_correction_report as report


def sample():
    for fillers, delays in report.SETS.values():
        for s, f, d, arm in product(report.SEEDS, fillers, delays, report.ARMS):
            selective = {"Off": 100, "Shadow": 200, "Pattern": 248, "Matched": 228}[arm]
            margin = 28 if arm == "Shadow" else 0
            yield dict(seed=s, filler_seed=f, delay=d, arm=arm, trials=960, before_all=600,
                       paired_update=570, paired_preserved=500 + margin, before_and_after=400,
                       confirmed=540 + margin, ignored=520 + margin, selective=selective,
                       new_all=100 + margin // 4)


def read(rows):
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=report.HEADER, delimiter="\t")
    writer.writeheader()
    writer.writerows(rows)
    return report.read([SimpleNamespace(open=lambda **kwargs: io.StringIO(buffer.getvalue()))])


class CorrectionTests(unittest.TestCase):
    def test_exact_pooled_thresholds(self):
        rows = read(sample())
        self.assertEqual(len(rows), 680)
        summary = report.totals(rows, report.SEEDS, report.SETS["Mixed"][0], 64, "Pattern")
        self.assertEqual(summary["trials"], 38400)
        self.assertEqual(summary["new_all"], 4000)
        # Largest allowed increase in one control cell, then one count too many.
        for arm, field, extra in (("Shadow", "selective", 0), ("Matched", "selective", 3),
                                  ("Shadow", "paired_preserved", 3), ("Shadow", "confirmed", 3),
                                  ("Shadow", "ignored", 3), ("Shadow", "new_all", 0)):
            with self.subTest(arm=arm, field=field):
                row = rows[7101, 7201, 64, arm]
                row[field] += extra
                self.assertTrue(report.passes(rows, 7101, "Mixed"))
                row[field] += 1
                self.assertFalse(report.passes(rows, 7101, "Mixed"))
                self.assertTrue(report.passes(rows, 7101, "Periodic"))
                row[field] -= extra + 1

    def test_cell_bounds_and_intersections(self):
        row = next(sample())
        for change in (dict(trials=959), dict(before_all=601), dict(new_all=241),
                       dict(confirmed=961), dict(selective=-1), dict(before_and_after=501),
                       dict(before_all=960, paired_update=960, paired_preserved=960),
                       dict(selective=401), dict(confirmed=960, ignored=960)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                report.audit_cell((), dict(row, **change))
        report.audit_cell((), dict(row, confirmed=960, ignored=960, selective=400, new_all=240))

    def test_design(self):
        rows = list(sample())
        with self.assertRaisesRegex(ValueError, "duplicate"):
            read(rows + rows[:1])
        with self.assertRaisesRegex(ValueError, "unmatched"):
            read(rows[:-1])
        with self.assertRaisesRegex(ValueError, "unmatched"):
            read([dict(rows[0], filler_seed=7301), *rows[1:]])
