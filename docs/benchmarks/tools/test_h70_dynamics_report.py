"""H70-I cohort, control and percentage-point checks on synthetic counts."""

import csv
import io
from itertools import product
from types import SimpleNamespace
import unittest

import h70_dynamics_report as report


def sample():
    seeds, fillers = report.COHORTS["test"]
    for s, f, d, arm in product(seeds, fillers, report.DELAYS, report.ARMS):
        paired = 0 if arm == "Erased" else 208
        # At 64 the four-filler totals are 592 for H, 515 for G and Instant,
        # 438 for C-F and 400 for A and B. Two points require 77 of 3840.
        hits = 100
        if arm == "H":
            hits = 148 if d == 64 else 52
        elif arm in ("G", "Instant"):
            hits = 129 - int(d == 64 and f == 1909)
        elif arm in ("C", "D", "E", "F"):
            hits = 110 - int(d == 64 and f in (1907, 1909))
        yield dict(seed=s, filler_seed=f, delay=d, arm=arm, trials=960,
                   before_all=710, unchanged_correct=4512, update_correct=2 * paired,
                   old_recalled=300, paired_update=paired, paired_preserved=500,
                   paired_all=paired, before_and_after=0 if arm == "Erased" else hits)


def read(rows):
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=report.HEADER, delimiter="\t")
    writer.writeheader()
    writer.writerows(rows)
    return report.read([SimpleNamespace(open=lambda **kwargs: io.StringIO(buffer.getvalue()))])


class DynamicsTests(unittest.TestCase):
    def test_decision_boundaries(self):
        rows = read(sample())
        self.assertEqual(len(rows), 1200)
        fillers = (1901, 1903, 1907, 1909)
        baseline = dict(benefit=True, history=True, combination=True, tuning=True)
        self.assertEqual(report.decisions(rows, 1801, fillers), baseline)
        for delay, control, criterion in (
            (0, "A", "benefit"), (16, "A", "benefit"),
            (64, "A", "benefit"), (64, "B", "benefit"),
            (64, "Instant", "history"), (64, "G", "tuning"),
            *((64, arm, "combination") for arm in ("C", "D", "E", "F")),
        ):
            with self.subTest(delay=delay, control=control):
                row = rows[1801, 1909, delay, control]
                row["before_and_after"] += 1
                self.assertEqual(report.decisions(rows, 1801, fillers), {**baseline, criterion: False})
                row["before_and_after"] -= 1

    def test_rejects_incomplete_design_and_invalid_controls(self):
        cells = read(sample())
        for key, field, value, message in (
            ((1801, 1901, 0, "H"), "filler_seed", 1905, "unmatched"),
            ((1810, 1903, 16, "A"), "seed", 1811, "unmatched"),
            ((1801, 1907, 64, "Instant"), "arm", "I", "unmatched"),
            ((1810, 1909, 64, "G"), "trials", 961, "trial counts"),
            ((1801, 1907, 0, "A"), "before_all", 711, "zero-delay"),
            ((1810, 1903, 64, "Erased"), "old_recalled", 2, "erased"),
        ):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, message):
                changed = cells.copy()
                changed[key] = dict(cells[key], **{field: value})
                read(changed.values())
        rows = list(cells.values())
        with self.assertRaisesRegex(ValueError, "duplicate"):
            read(rows + rows[:1])
        with self.assertRaisesRegex(ValueError, "unmatched"):
            read(rows[:-1])
