"""Synthetic H70-L designs at the exact integer decision boundaries."""

import csv
import io
from itertools import product
from types import SimpleNamespace
import unittest

import h70_repetition_report as report


def sample():
    for seed, f, delay, arm in product(report.SEEDS, report.FILLERS, report.DELAYS, report.ARMS):
        treatment = arm.startswith(("Agreement-", "Depression-"))
        hits = 216 if treatment else 244
        if delay == 64 and f in report.SETS["R16"]:
            hits = 148 if treatment else 100
            if arm.startswith("Half-"):
                # Across 36 cells, 692 extra hits just reach two points.
                hits = 129 - int(arm == "Half-3" and f <= 6408)
        yield dict(seed=seed, filler_seed=f, delay=delay, arm=arm, trials=960,
                   before_all=500, update_correct=820, old_recalled=300, unchanged_correct=4100,
                   paired_update=372 if treatment else 400, paired_preserved=500,
                   paired_all=290, before_and_after=hits)


def read(rows):
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=report.HEADER, delimiter="\t")
    writer.writeheader()
    writer.writerows(rows)
    return report.read([SimpleNamespace(open=lambda **kwargs: io.StringIO(buffer.getvalue()))])


class RepetitionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = read(sample())

    def test_pooled_denominators_and_positive_margins(self):
        self.assertEqual(len(self.rows), 12960)
        counts = report.totals(self.rows, report.SEEDS, "R16", "Agreement", 64)
        self.assertEqual((counts["trials"], counts["before_and_after"]), (360 * 960, 360 * 148))
        baseline = dict(Agreement=True, Depression=True, drop=True)
        self.assertEqual(report.decisions(self.rows, 6101), baseline)
        for filler, arm, delta, failed in (
            (6412, "Agreement-3", -1, {"Agreement"}),
            (6412, "Depression-1", -1, {"Depression"}),
            (6412, "Off-2", 1, {"Agreement", "Depression", "drop"}),
            (6412, "Half-2", 1, {"Agreement", "Depression"}),
            (6212, "Off-3", -1, {"drop"}),
        ):
            key = (6101, filler, 64, arm)
            rows = self.rows.copy()
            rows[key] = dict(rows[key], before_and_after=rows[key]["before_and_after"] + delta)
            results = report.decisions(rows, 6101)
            self.assertEqual({name for name, passed in results.items() if not passed}, failed)

    def test_three_point_loss_bounds(self):
        for delay, filler, metric in (
            (0, 6201, "before_and_after"), (16, 6201, "before_and_after"),
            (64, 6201, "before_and_after"), (64, 6201, "paired_update"), (64, 6401, "paired_update"),
        ):
            # A deficit of 1,036 in 34,560 trials passes, 1,037 fails.
            # At zero the same loss repeats for each of the 12 fillers.
            remaining = 2 if delay == 0 else 1036 - 28 * 36
            for extra in (0, 1):
                rows = self.rows.copy()
                for f in report.FILLERS if delay == 0 else (filler,):
                    key = (6101, f, delay, "Agreement-3")
                    rows[key] = dict(rows[key], **{metric: rows[key][metric] - remaining - extra})
                self.assertEqual(report.decisions(rows, 6101)["Agreement"], extra == 0)

    def test_matched_prefixes_and_four_query_groups(self):
        for key, field, value, message in (
            ((6110, 6412, 16, "Depression-2"), "old_recalled", 301, "R4/R16"),
            ((6101, 6201, 64, "Off-1"), "before_all", 501, "before_all"),
        ):
            rows = self.rows.copy()
            rows[key] = dict(rows[key], **{field: value})
            with self.assertRaisesRegex(ValueError, message):
                read(rows.values())
        rows = self.rows.copy()
        for f in report.SETS["R4"]:
            key = (6101, f, 0, "Half-1")
            rows[key] = dict(rows[key], old_recalled=301)
        with self.assertRaisesRegex(ValueError, "zero-delay"):
            read(rows.values())
