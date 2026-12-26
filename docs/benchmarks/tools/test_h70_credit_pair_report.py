"""Synthetic H70-O controls for the single-pair audit."""

import csv
import io
from itertools import product
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import h70_credit_pair_report as report


def sample():
    for fillers, delays in report.SETS.values():
        for s, f, d, ctx in product(report.SEEDS, fillers, delays, report.CONTEXTS):
            yield dict(seed=s, filler_seed=f, delay=d, context=ctx, trials=1900, skipped=20,
                       delta="20.000", top_gap=40, other_gap=10, top_margin=-1, other_margin=2,
                       top_wins=920, top_ties=10, other_wins=950, other_ties=21,
                       top_better=930, equal=8, top_spare=4, other_spare=-3,
                       top_gained=10, top_lost=20, other_gained=5, other_lost=6,
                       max_error=1e-5 if s == 9107 else 1e-8)


def tsv(rows):
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=report.HEADER, delimiter="\t")
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue()


class CreditPairTests(unittest.TestCase):
    def test_bounds_and_skips(self):
        row = next(sample())
        report.audit_cell((), dict(row, delta=1710, top_gap=7600, other_gap=7600, max_error=1e-5))
        for change in (dict(trials=0, skipped=1920), dict(skipped=21), dict(trials=1921, skipped=-1),
                       dict(delta=0), dict(delta=1710.01), dict(top_gap=7601), dict(other_gap=41),
                       dict(other_gap=0), dict(top_margin="nan"), dict(other_spare="-inf"),
                       dict(top_wins=1891), dict(other_ties=951), dict(top_better=1893),
                       dict(equal=-1), dict(top_lost=1891), dict(other_gained=1895),
                       dict(max_error=1.0001e-5), dict(max_error=-1e-10)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                report.audit_cell((), dict(row, **change))

    def test_design(self):
        rows = list(sample())
        for invalid in (rows[:-1], rows + rows[:1], [dict(rows[0], delay=0, filler_seed=0), *rows[1:]],
                        [dict(rows[0], top_wins="1.5"), *rows[1:]]):
            with self.assertRaises(ValueError):
                report.read([SimpleNamespace(open=lambda **kwargs: io.StringIO(tsv(invalid)))])

    def test_combine_and_summarize(self):
        data = tsv(reversed(list(sample())))
        for options, size in ((["--combine"], 160), ([], 4)):
            out, err = io.StringIO(), io.StringIO()
            with patch("sys.argv", ["report", *options, "data"]), \
                    patch.object(report.Path, "open", return_value=io.StringIO(data)), \
                    patch("sys.stdout", out), patch("sys.stderr", err):
                report.main()
            data = out.getvalue()
            self.assertEqual(len(data.splitlines()), size + 1)
            self.assertEqual(err.getvalue(), "")
            if options:
                self.assertIn("9101\t9201\t64\tLive\t1900\t20\t20.000", data)
        summary = next(csv.DictReader(io.StringIO(data), delimiter="\t"))
        for metric, expected in (("trials", 76000), ("skipped", 800), ("top_margin", -40),
                                 ("other_spare", -120), ("top_ties", 400), ("other_lost", 240),
                                 ("max_error", 1e-5)):
            self.assertEqual(float(summary[metric]), expected)
