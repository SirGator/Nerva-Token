"""Synthetic H70-O checks for event budgets and conservation errors."""

import csv
import io
from itertools import product
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import h70_credit_budget_report as report


def sample():
    for fillers, delays in report.SETS.values():
        for s, f, d, ctx, event in product(report.SEEDS, fillers, delays, report.CONTEXTS, report.EVENTS):
            yield dict(seed=s, filler_seed=f, delay=d, context=ctx, event=event,
                       steps=report.EVENTS[event], pairs=42, budget="10.0000", moved=5,
                       advantage=40, max_error=1e-5 if s == 9105 else 1e-8)


def tsv(rows):
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=report.HEADER, delimiter="\t")
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue()


def read(rows):
    return report.read([SimpleNamespace(open=lambda **kwargs: io.StringIO(tsv(rows)))])


class CreditBudgetTests(unittest.TestCase):
    def test_bounds_and_roundoff(self):
        row = next(sample())
        n = row["steps"]
        report.audit_cell((), dict(row, budget=2048 * 1.8 * n, pairs=1024 * n, max_error=1e-5))
        report.audit_cell((), dict(row, moved=5 + 1e-12, advantage=40 + 1e-11))
        report.audit_cell((), dict(row, pairs=0, moved=0, advantage=0, max_error=0))
        for change in (dict(steps=n-1), dict(pairs=-1), dict(pairs=1024*n+1), dict(pairs=0),
                       dict(budget=2048*1.8*n+1), dict(moved=5.00001), dict(advantage=40.00001),
                       dict(max_error=1.00001e-5), dict(budget="nan"), dict(moved="inf"),
                       dict(advantage=-1), dict(max_error=-1e-12), dict(pairs=0, moved=1e-12, advantage=0)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                report.audit_cell((), dict(row, **change))

    def test_design_and_immediate_controls(self):
        rows = list(sample())
        for change in (dict(filler_seed=9201), dict(steps=960), dict(event="Unknown"),
                       dict(pairs="1.5"), dict(max_error=1e-7)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                read([dict(rows[0], **change), *rows[1:]])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            read(rows + rows[:1])
        with self.assertRaisesRegex(ValueError, "unmatched"):
            read(rows[:-1])

    def test_combine_and_maximum(self):
        data = tsv(reversed(list(sample())))
        for options, size in ((["--combine"], 720), ([], 24)):
            out = io.StringIO()
            with patch("sys.argv", ["report", *options, "data"]), \
                    patch.object(report.Path, "open", return_value=io.StringIO(data)), \
                    patch("sys.stdout", out):
                report.main()
            data = out.getvalue()
            self.assertEqual(len(data.splitlines()), size + 1)
            if options:
                self.assertIn("10.0000", data)
        self.assertIn("Mixed\tLive\tChange\t76800\t1680\t400.0\t200.0\t1600.0\t1e-05", data)
        self.assertIn("Immediate\tRestore\tNew\t2400\t420\t100.0\t50.0\t400.0\t1e-05", data)
