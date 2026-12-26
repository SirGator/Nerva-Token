"""Synthetic H70-J trials at the decision boundaries, including live erasure."""

import csv
import io
from itertools import product
from types import SimpleNamespace
import unittest

import h70_continuous_report as report


def sample():
    seeds, fillers = report.COHORTS["test"]
    for seed, filler, delay, arm in product(seeds, fillers, report.DELAYS, report.ARMS):
        # A two-point margin over 3,840 trials first passes at 77 extra hits.
        extra = int(delay == 64 and filler == 2109)
        hits = {
            "Open": 101, "Query": 101, "Prefix": 120 + extra, "Both": 120 + extra,
            "LiveOpen": 148 if delay == 64 else 150, "Live": 196 if delay == 64 else 102,
            "LiveInstant": 177 - extra, "LiveReset": 177 - extra,
            "LiveErased": 100 + extra - int(delay == 64 and filler == 2101),
        }
        yield dict(seed=seed, filler_seed=filler, delay=delay, arm=arm, trials=960,
                   before_all=710, unchanged_correct=4512, update_correct=416,
                   old_recalled=300, paired_update=208, paired_preserved=500,
                   paired_all=208, before_and_after=hits[arm])


def read(rows):
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=report.HEADER, delimiter="\t")
    writer.writeheader()
    writer.writerows(rows)
    return report.read([SimpleNamespace(open=lambda **kwargs: io.StringIO(buffer.getvalue()))])


class ContinuousTests(unittest.TestCase):
    def test_decision_boundaries_and_variable_live_erasure(self):
        rows = read(sample())
        self.assertEqual(len(rows), 1080)
        fillers = (2101, 2103, 2107, 2109)
        erased = [rows[2001, f, 64, "LiveErased"]["before_and_after"] for f in fillers]
        self.assertEqual(erased, [99, 100, 100, 101])
        baseline = dict(benefit=True, prefix=True, history=True, trace=True)
        self.assertEqual(report.decisions(rows, 2001, fillers), baseline)
        for delay, control, criterion in (
            (0, "LiveOpen", "benefit"), (16, "LiveOpen", "benefit"), (64, "LiveOpen", "benefit"),
            (64, "Open", "prefix"), (64, "Query", "prefix"),
            (64, "LiveReset", "history"), (64, "LiveInstant", "history"),
            (64, "LiveErased", "trace"),
        ):
            with self.subTest(delay=delay, control=control):
                row = rows[2001, 2109, delay, control]
                row["before_and_after"] += 1
                self.assertEqual(report.decisions(rows, 2001, fillers), {**baseline, criterion: False})
                row["before_and_after"] -= 1

    def test_rejects_bad_design_and_zero_delay_discrepancies(self):
        cells = read(sample())
        for key, field, value, message in (
            ((2001, 2101, 16, "Open"), "filler_seed", 2105, "unmatched"),
            ((2010, 2103, 64, "Both"), "seed", 2011, "unmatched"),
            ((2001, 2107, 16, "LiveInstant"), "arm", "Instant", "unmatched"),
            ((2010, 2109, 64, "Live"), "trials", 961, "trial counts"),
            ((2001, 2107, 0, "LiveErased"), "before_all", 711, "zero-delay"),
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
