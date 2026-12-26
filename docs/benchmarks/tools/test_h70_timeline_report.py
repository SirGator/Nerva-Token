"""Check H70-J timeline controls, paired retention and ten-point thresholds."""

import csv
import io
from itertools import product
from types import SimpleNamespace
import unittest

import h70_timeline_report as report


def tsv(fields, rows):
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=fields, delimiter="\t")
    writer.writeheader()
    writer.writerows(rows)
    return SimpleNamespace(open=lambda **kwargs: io.StringIO(buffer.getvalue()))


def reference():
    for s, f, d, arm in product(report.SEEDS, report.FILLERS, report.continuous.DELAYS, report.continuous.ARMS):
        yield dict(seed=s, filler_seed=f, delay=d, arm=arm, trials=960, before_all=400 if d else 640,
                   update_correct=0, old_recalled=0, unchanged_correct=0, paired_update=0,
                   paired_preserved=0, paired_all=0, before_and_after=0)


def sample():
    for s, f, p, d, m in product(report.SEEDS, report.FILLERS, report.PREFIXES, report.DELAYS, report.MODES):
        initial = 165 if m in ("NoMarker", "Decay") else 160
        hits = 124 if m in ("Pause", "Restore") else 100
        yield dict(seed=s, filler_seed=f, prefix=p, delay=d, mode=m, trials=240, initial_correct=initial,
                   all_correct=hits if d else initial, kept=80 if d else initial, correct=760)


def read(rows):
    return report.read([tsv(report.HEADER, rows)], tsv(report.continuous.HEADER, reference()))


class TimelineTests(unittest.TestCase):
    def test_exact_threshold_across_fillers(self):
        rows = read(sample())
        self.assertEqual(len(rows), 4000)
        for prefix, mode in product(report.PREFIXES, ("Pause", "Restore")):
            with self.subTest(prefix=prefix, mode=mode):
                self.assertTrue(report.passes(rows, 2001, prefix, mode))
                rows[2001, 2109, prefix, 64, mode]["all_correct"] -= 1
                self.assertFalse(report.passes(rows, 2001, prefix, mode))

    def test_controls_counts_and_reference(self):
        cells = read(sample())
        for d, mode, field, value, message in (
            (0, "Full", "kept", 159, "zero-delay retention"),
            (0, "Pause", "correct", 759, "zero-delay or decay"),
            (0, "NoMarker", "correct", 759, "zero-delay or decay"),
            (4, "Decay", "correct", 759, "zero-delay or decay"),
            (4, "Restore", "kept", 125, "intersection"),
            (4, "Full", "kept", 19, "intersection"),
            (16, "Full", "all_correct", 101, "H70-J Open"),
            (24, "Pause", "initial_correct", 159, "changed initial"),
            (48, "Full", "correct", 399, "individual hits"),
            (48, "Full", "correct", 821, "individual hits"),
            (64, "Full", "delay", 65, "unmatched"),
        ):
            key = (2001, 2107, "Open", d, mode)
            with self.subTest(key=key, field=field, value=value), self.assertRaisesRegex(ValueError, message):
                changed = cells.copy()
                changed[key] = dict(cells[key], **{field: value})
                read(changed.values())
        rows = list(cells.values())
        with self.assertRaisesRegex(ValueError, "duplicate"):
            read(rows + rows[:1])
        with self.assertRaisesRegex(ValueError, "unmatched"):
            read(rows[:-1])
