"""Synthetic controls for H70-J cross-filler aggregation."""

import csv
import io
from itertools import product
from types import SimpleNamespace
import unittest

import h70_cross_report as report


def sample():
    for seed, prefix, train, test in product(report.SEEDS, report.PREFIXES, (0, *report.FILLERS), report.FILLERS):
        hits = 30 if train == 0 else 100
        if prefix == "Open" and train == test:
            hits += 1 if seed <= 2008 else -1
        yield dict(seed=seed, prefix=prefix, train_filler=train, filler_seed=test,
                   trials=240, all_correct=hits, correct=500)


def read(rows):
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=report.HEADER, delimiter="\t")
    writer.writeheader()
    writer.writerows(rows)
    return report.read([SimpleNamespace(open=lambda **kwargs: io.StringIO(buffer.getvalue()))])


class CrossTests(unittest.TestCase):
    def test_denominators_and_strict_wins(self):
        rows = read(sample())
        self.assertEqual(len(rows), 400)
        self.assertEqual(report.totals(rows, "Open", report.SEEDS), {
            "Short": [9600, 1200, 20000],
            "Matched": [9600, 4024, 20000],
            "Cross": [28800, 12000, 60000],
        })
        self.assertEqual(report.wins(rows, "Open"), 8)
        self.assertEqual(report.wins(rows, "Prefix"), 0)

    def test_invalid_cells_and_incomplete_design(self):
        rows = list(sample())
        for field, value, message in (
            ("train_filler", 2105, "unmatched"), ("filler_seed", 0, "unmatched"),
            ("prefix", "Both", "unmatched"), ("trials", 239, "counts"),
            ("correct", 119, "counts"), ("correct", 751, "counts"),
        ):
            with self.subTest(field=field, value=value), self.assertRaisesRegex(ValueError, message):
                read([dict(rows[0], **{field: value}), *rows[1:]])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            read(rows + rows[:1])
        with self.assertRaisesRegex(ValueError, "unmatched"):
            read(rows[:-1])
