"""Synthetic H70-K checks for pooling, inclusive margins and paired controls."""

import csv
import io
from itertools import product
from types import SimpleNamespace
import unittest

import h70_diversity_report as report


def sample():
    for seeds, fillers in report.COHORTS.values():
        for s, f, d, arm in product(seeds, fillers, report.DELAYS, report.ARMS):
            high = "-D216-" in arm
            yield dict(seed=s, filler_seed=f, delay=d, arm=arm, trials=960,
                       before_all=596 if high else 500, update_correct=820, old_recalled=300,
                       unchanged_correct=4100, paired_update=372 if high else 400,
                       paired_preserved=500, paired_all=234,
                       before_and_after=(148 if d == 64 else 72) if high else 100)


def read(rows):
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=report.HEADER, delimiter="\t")
    writer.writeheader()
    writer.writerows(rows)
    return report.read([SimpleNamespace(open=lambda **kwargs: io.StringIO(buffer.getvalue()))])


class DiversityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = read(sample())

    def test_denominators_and_positive_thresholds(self):
        self.assertEqual(len(self.rows), 15600)
        for (seeds, fillers), boundary in product(report.COHORTS.values(), report.BOUNDARIES):
            for group, repetitions in (("Legacy", 1), ("D216", 3)):
                totals = report.totals(self.rows, seeds, fillers, boundary, 64, group)
                self.assertEqual(totals["trials"], len(seeds) * len(fillers) * repetitions * 960)
            baseline = dict(joint=True, recall=True, legacy=True)
            self.assertEqual(report.decisions(self.rows, 2201, fillers, boundary), baseline)
            for arm, metric, step, name in (
                ("D4-3", "before_and_after", 1, "joint"),
                ("D4-2", "before_all", 4, "recall"),
                ("Legacy", "before_and_after", 1, "legacy"),
            ):
                key = (2201, fillers[-1], 64, f"{boundary}-{arm}")
                rows = self.rows.copy()
                rows[key] = dict(rows[key], **{metric: rows[key][metric] + step})
                self.assertEqual(report.decisions(rows, 2201, fillers, boundary), {**baseline, name: False})

    def test_negative_three_point_margins(self):
        for _, fillers in report.COHORTS.values():
            for delay, metric in ((0, "before_and_after"), (16, "before_and_after"), (64, "paired_update")):
                # The baseline is 28 hits behind per cell. At delay zero an
                # extra miss affects every filler of the same repetition.
                affected = fillers if delay == 0 else fillers[-1:]
                n = 3 * len(fillers)
                remaining = (n * 960 * 3 // 100 - n * 28) // len(affected)
                for extra in (0, 1):
                    rows = self.rows.copy()
                    for f in affected:
                        key = (2201, f, delay, "Open-D216-3")
                        rows[key] = dict(rows[key], **{metric: rows[key][metric] - remaining - extra})
                    self.assertEqual(report.decisions(rows, 2201, fillers, "Open")["joint"], extra == 0)

    def test_cross_cohort_zero_delay_and_four_query_groups(self):
        rows = self.rows.copy()
        for f in report.COHORTS["periodic"][1]:
            key = (2201, f, 0, "LiveOpen-D24-2")
            rows[key] = dict(rows[key], old_recalled=301)
        with self.assertRaisesRegex(ValueError, "across cohorts"):
            read(rows.values())
        rows = self.rows.copy()
        key = (2201, 2301, 64, "Open-Legacy")
        rows[key] = dict(rows[key], before_all=501)
        with self.assertRaisesRegex(ValueError, "before_all"):
            read(rows.values())
