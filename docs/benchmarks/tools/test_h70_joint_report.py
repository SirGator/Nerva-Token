"""Synthetic H70-F controls and exact percentage-point boundaries."""

import csv
import io
from itertools import product
from types import SimpleNamespace
import unittest

import h70_joint_report as report


def sample():
    prior = report.update.read([report.REFERENCE])
    for cohort, (seeds, fillers) in report.COHORTS.items():
        for s, f, d, arm in product(seeds, fillers, report.DELAYS, report.ARMS):
            if cohort == "original" and arm == "Baseline":
                yield dict(prior[s, f, d, "Learned"], arm=arm)
                continue
            p = {"Joint": 244, "HeadOnly": 196, "Erased": 0}.get(arm, 100)
            joint = arm == "Joint"
            yield dict(seed=s, filler_seed=f, delay=d, arm=arm, trials=960,
                       before_all=752 if joint else 800, unchanged_correct=4512 if joint else 4800,
                       update_correct=2 * p, old_recalled=300, paired_update=p, paired_preserved=500,
                       paired_all=p, before_and_after=p)


def read(rows):
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=report.HEADER, delimiter="\t")
    writer.writeheader()
    writer.writerows(rows)
    return report.read([SimpleNamespace(open=lambda **kwargs: io.StringIO(buffer.getvalue()))])


class JointTests(unittest.TestCase):
    def test_decisions_require_both_lengths_and_preservation(self):
        rows = read(sample())
        self.assertEqual(len(rows), 720)
        for delay, arm, metric, drop, criterion in (
            (0, "Joint", "before_all", 1, "joint"),
            (16, "Joint", "unchanged_correct", 1, "joint"),
            (16, "Joint", "before_and_after", 97, "joint"),
            (16, "Joint", "before_and_after", 1, "gate_gain"),
            (0, "HeadOnly", "before_and_after", 1, "head_gain"),
        ):
            with self.subTest(metric=metric, criterion=criterion):
                row = rows[1009, 937, delay, arm]
                row[metric] -= drop - 1
                self.assertTrue(report.decisions(rows, 1009, (929, 937))[criterion])
                row[metric] -= 1
                self.assertFalse(report.decisions(rows, 1009, (929, 937))[criterion])
                row[metric] += drop

    def test_invalid_rows_and_mixed_cohorts(self):
        cells = read(sample())
        for key, field, value, message in (
            ((801, 911, 0, "Baseline"), "filler_seed", 929, "unmatched"),
            ((801, 911, 0, "HeadOnly"), "paired_update", 961, "incompatible"),
            ((801, 911, 0, "HeadOnly"), "before_all", 799, "zero-delay"),
            ((1061, 937, 64, "Erased"), "old_recalled", 2, "erased"),
            ((801, 911, 16, "Baseline"), "old_recalled", 0, "H70-E"),
        ):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, message):
                changed = cells.copy()
                changed[key] = dict(cells[key], **{field: value})
                read(changed.values())
        rows = list(cells.values())
        with self.assertRaisesRegex(ValueError, "duplicate"):
            read(rows + rows[:1])
        with self.assertRaisesRegex(ValueError, "unmatched"):
            read(rows[:-1])
