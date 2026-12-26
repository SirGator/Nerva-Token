"""Synthetic H70-L controls for matched prior counts and descriptive wins."""

import csv
import io
from itertools import product
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import h70_release_report as report


def sample():
    for d, fillers in report.CONDITIONS.values():
        for s, f, arm in product(report.SEEDS, fillers, report.ARMS):
            yield dict(seed=s, filler_seed=f, delay=d, arm=arm, trials=960,
                       before_all=500 + 4 * int(arm[-1]), update_correct=820, old_recalled=300,
                       unchanged_correct=4100, paired_update=372 + int(s <= 6103),
                       paired_preserved=500, paired_all=290, before_and_after=148 + int(s <= 6108))


def read(rows):
    prior = {(r["seed"], r["filler_seed"], r["delay"], "Depression-" + r["arm"][-1]):
             dict(r, paired_update=372, before_and_after=148) for r in sample()}
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=report.HEADER, delimiter="\t")
    writer.writeheader()
    writer.writerows(rows)
    with patch.object(report.repetition, "read", return_value=prior):
        return report.read([SimpleNamespace(open=lambda **kwargs: io.StringIO(buffer.getvalue()))])


class ReleaseTests(unittest.TestCase):
    def test_matched_totals_and_strict_wins(self):
        rows, controls = read(sample())
        self.assertEqual(len(rows), 750)
        for condition, count in (("Immediate", 30), ("R1", 360), ("R16", 360)):
            self.assertEqual(report.totals(rows, condition)["trials"], count * 960)
            self.assertEqual(report.wins(rows, controls, condition, "paired_update"), 3)
            self.assertEqual(report.wins(rows, controls, condition, "before_and_after"), 8)

    def test_invalid_interventions(self):
        rows = list(sample())
        for field, value, message in (("before_all", 508, "differs"), ("filler_seed", 6202, "unmatched"),
                                      ("paired_update", 900, "incompatible")):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, message):
                read([dict(rows[0], **{field: value}), *rows[1:]])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            read(rows + rows[:1])
        with self.assertRaisesRegex(ValueError, "unmatched"):
            read(rows[:-1])
