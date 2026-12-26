"""Verify the H70-G design and exact five-point thresholds."""

import csv
import io
from itertools import product
from pathlib import Path
from statistics import mean
from types import SimpleNamespace
import unittest

import h70_read_report as report


def sample():
    prior = report.joint.read([report.REFERENCE], controls=True)
    for cohort, (seeds, fillers) in report.COHORTS.items():
        for s, f, d, arm in product(seeds, fillers, report.DELAYS, report.ARMS):
            if cohort in report.joint.COHORTS and arm == "OpenRead":
                yield dict(prior[s, f, d, "JointLong"], arm=arm)
                continue
            paired = 0 if arm == "Erased" else 160
            hits = {"Adaptive": 148 if d == 64 else 52, "QueryOnly": 148, "Erased": 0}
            yield dict(seed=s, filler_seed=f, delay=d, arm=arm, trials=960,
                       before_all=750, unchanged_correct=4512, update_correct=2 * paired,
                       old_recalled=300, paired_update=paired, paired_preserved=500,
                       paired_all=paired, before_and_after=hits.get(arm, 100))


def read(rows):
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=report.HEADER, delimiter="\t")
    writer.writeheader()
    writer.writerows(rows)
    return report.read([SimpleNamespace(open=lambda **kwargs: io.StringIO(buffer.getvalue()))])


class ReadTests(unittest.TestCase):
    def test_selected_read_rule_reproduces_its_nested_control(self):
        root = Path(__file__).resolve().parents[1]
        cells = report.read([root / "h70-read.tsv"])
        # The selected trace coefficient is zero, so both controls are identical.
        for (s, f, d, arm), row in cells.items():
            if arm == "Scalar":
                self.assertEqual(dict(row, arm="TraceOnly"), cells[s, f, d, "TraceOnly"])

    def test_validation_replays_the_two_search_graphs(self):
        root = Path(__file__).resolve().parents[1]
        with (root / "h70-read-validation.tsv").open() as stream:
            rows = list(csv.DictReader(stream, delimiter="\t"))
        fit = (881, 883)
        expected = set(fit).union(*(seeds for seeds, _ in report.COHORTS.values()))
        self.assertEqual(sorted(int(r["seed"]) for r in rows), sorted(expected))
        with (root / "h70-read-fit.tsv").open() as stream:
            trials = list(csv.DictReader(stream, delimiter="\t"))
        for arm, stage in (("scalar", "0"), ("adaptive", "4")):
            selected = min(float(r["nll"]) for r in trials if r["stage"] == stage)
            actual = mean(float(r[arm]) for r in rows if int(r["seed"]) in fit)
            self.assertEqual(actual, selected)

    def test_control_thresholds(self):
        rows = read(sample())
        self.assertEqual(len(rows), 1440)
        for delay, control, criterion in (
            (0, "OpenRead", "adaptive"), (16, "OpenRead", "adaptive"),
            (64, "OpenRead", "adaptive"), (64, "Scalar", "adaptive"),
            (64, "TraceOnly", "adaptive"), (64, "OpenRead", "query"),
            (64, "StaticQuery", "query"), (64, "PrefixOnly", "prefix"),
        ):
            with self.subTest(delay=delay, control=control, criterion=criterion):
                row = rows[1103, 947, delay, control]
                self.assertTrue(report.decisions(rows, 1103, (941, 947))[criterion])
                row["before_and_after"] += 1
                self.assertFalse(report.decisions(rows, 1103, (941, 947))[criterion])
                row["before_and_after"] -= 1

    def test_rejects_mixed_cohorts_and_invalid_controls(self):
        cells = read(sample())
        for key, field, value, message in (
            ((801, 911, 0, "Adaptive"), "filler_seed", 941, "unmatched"),
            ((1103, 941, 16, "Adaptive"), "filler_seed", 929, "unmatched"),
            ((1103, 941, 16, "Scalar"), "trials", 961, "trial counts"),
            ((1103, 947, 0, "TraceOnly"), "before_all", 749, "zero-delay"),
            ((1103, 947, 64, "Erased"), "old_recalled", 2, "erased"),
            ((801, 911, 16, "OpenRead"), "old_recalled", 0, "JointLong"),
            ((1009, 937, 64, "OpenRead"), "old_recalled", 0, "JointLong"),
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
