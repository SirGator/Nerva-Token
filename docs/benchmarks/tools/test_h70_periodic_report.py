"""Synthetic H70-K checks for both transfer margins and pooled repetitions."""

import csv
import io
from itertools import product
from types import SimpleNamespace
import unittest

import h70_periodic_report as report


def sample():
    for cohort, (seeds, fillers) in report.COHORTS.items():
        for seed, f, delay, arm in product(seeds, fillers, report.DELAYS, report.ARMS):
            hits = 100
            if arm.startswith("Other-"):
                hits = 148 if cohort == "periodic" and delay == 64 else 72
            elif arm.startswith("Seen-"):
                hits = 220
            yield dict(seed=seed, filler_seed=f, delay=delay, arm=arm, trials=960,
                       before_all=500, update_correct=820, old_recalled=300, unchanged_correct=4100,
                       paired_update=400, paired_preserved=500, paired_all=234, before_and_after=hits)


def read(rows):
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=report.HEADER, delimiter="\t")
    writer.writeheader()
    writer.writerows(rows)
    return report.read([SimpleNamespace(open=lambda **kwargs: io.StringIO(buffer.getvalue()))])


class PeriodicTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = read(sample())

    def test_pooled_counts_and_positive_margin(self):
        self.assertEqual(len(self.rows), 5400)
        for cohort, size, hits in (("random", 480, 72), ("periodic", 120, 148)):
            totals = report.totals(self.rows, *report.COHORTS[cohort], 64, "Other")
            self.assertEqual((totals["trials"], totals["before_and_after"]), (size * 960, size * hits))
        self.assertTrue(report.passes(self.rows, 2601))
        rows = self.rows.copy()
        key = (2601, 2804, 64, "Other-3")
        rows[key] = dict(rows[key], before_and_after=147)
        self.assertFalse(report.passes(rows, 2601))
        self.assertTrue(report.passes(rows, 2602))

    def test_negative_margin_at_each_length(self):
        for delay in report.DELAYS:
            # At zero the same miss repeats for every filler. Otherwise the
            # largest allowed deficit across 48 cells is 1,382 of 46,080.
            affected = [f for _, fillers in report.COHORTS.values() for f in fillers] if delay == 0 else [2716]
            remaining = 2 if delay == 0 else 1382 - 48 * 28
            for extra in (0, 1):
                rows = self.rows.copy()
                for f in affected:
                    key = (2601, f, delay, "Other-3")
                    rows[key] = dict(rows[key], before_and_after=72 - remaining - extra)
                self.assertEqual(report.passes(rows, 2601), extra == 0)

    def test_zero_delay_and_complete_groups(self):
        rows = self.rows.copy()
        for f in report.COHORTS["periodic"][1]:
            key = (2601, f, 0, "Other-1")
            rows[key] = dict(rows[key], old_recalled=301)
        with self.assertRaisesRegex(ValueError, "zero-delay"):
            read(rows.values())
        rows = self.rows.copy()
        key = (2601, 2701, 64, "Seen-3")
        rows[key] = dict(rows[key], before_all=501)
        with self.assertRaisesRegex(ValueError, "before_all"):
            read(rows.values())
