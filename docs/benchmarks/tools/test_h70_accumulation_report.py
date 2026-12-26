"""Synthetic checks of H70-L cell constraints and pooled thresholds."""

import csv
import io
from contextlib import redirect_stderr, redirect_stdout
from itertools import product
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import h70_accumulation_report as report


def sample():
    for name, fillers in report.SETS.items():
        for seed, f, rule, delay in product(report.SEEDS, fillers, report.RULES, report.DELAYS):
            high = name == "R16" and delay == 64 and rule == "Off"
            raw = 11000 if high else 10000
            yield dict(seed=seed, filler_seed=f, rule=rule, delay=delay, edges=report.EDGES,
                       clip_events=3000, saturated=1329 if high else 100, sum_raw=raw,
                       sum_effective=raw if rule == "Off" else raw // 2, sum_net=4950 if high else 4000,
                       sum_drift_sq=36 if high else 25, sum_initial_sq=500,
                       sum_depression=2000 if rule == "Depression" else 0)


def read(rows):
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=report.HEADER, delimiter="\t")
    writer.writeheader()
    writer.writerows(rows)
    return report.read([SimpleNamespace(open=lambda **kwargs: io.StringIO(buffer.getvalue()))])


class AccumulationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = read(sample())

    def test_complete_design_and_thresholds(self):
        self.assertEqual(len(self.rows), 2880)
        total = report.totals(self.rows, report.SEEDS, report.SETS["R1"], "Off", 64)
        self.assertEqual((total["edges"], total["sum_effective"]), (120 * 122880, 120 * 10000))
        rows = self.rows.copy()
        key = (6101, 6401, "Off", 64)
        # 14,746 extra saturated edges reach 1 percentage point, 14,745 do not.
        rows[key] = dict(rows[key], saturated=1327)
        self.assertTrue(all(report.decisions(rows, 6101).values()))
        for metric, change in (("saturated", dict(saturated=1326)),
                               ("effective", dict(sum_raw=10999, sum_effective=10999)),
                               ("coherence", dict(sum_net=4949)), ("drift", dict(sum_drift_sq=35))):
            one = rows.copy()
            one[key] = dict(rows[key], **change)
            self.assertEqual([k for k, v in report.decisions(one, 6101).items() if not v], [metric])
            self.assertTrue(all(report.decisions(one, 6102).values()))

    def test_coherence_uses_ratio_of_sums(self):
        rows = self.rows.copy()
        # A low ratio on the heavier cell makes a mean of ratios overoptimistic.
        for f, raw, net in ((6401, 10000, 7000), (6402, 12000, 2899)):
            key = (6101, f, "Off", 64)
            rows[key] = dict(rows[key], sum_effective=raw, sum_raw=raw, sum_net=net)
        self.assertFalse(report.decisions(rows, 6101)["coherence"])

    def test_rejects_bad_cells(self):
        key = (6101, 6201, "Off", 16)
        for field, value in (("edges", 1), ("clip_events", report.EDGES * 16 + 1),
                             ("saturated", -1), ("sum_initial_sq", "NaN"), ("sum_drift_sq", "inf"),
                             ("sum_raw", -1), ("sum_net", 11000), ("sum_effective", 4999),
                             ("sum_depression", 1), ("sum_initial_sq", 100000)):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, f"{field}|damping"):
                read([dict(self.rows[key], **{field: value})])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            read([self.rows[key]] * 2)
        with self.assertRaisesRegex(ValueError, "missing"):
            read([self.rows[key]])

    def test_rejects_changed_start_or_mismatched_prefix(self):
        for field, delay, pattern in (("sum_initial_sq", 64, "sum_initial_sq"), ("sum_net", 16, "prefix")):
            rows = self.rows.copy()
            key = (6103, 6412, "Depression", delay)
            rows[key] = dict(rows[key], **{field: 400})
            with self.assertRaisesRegex(ValueError, pattern):
                read(rows.values())

    def test_combine_order_and_separate_eight_graph_decisions(self):
        rows = self.rows.copy()
        for seed in range(6101, 6104):
            key = (seed, 6401, "Off", 64)
            rows[key] = dict(rows[key], sum_drift_sq=35, sum_net=4949 if seed < 6103 else 4950)
        with patch.object(report, "read", return_value=rows), patch("sys.argv", ["report", "data"]):
            out, err = io.StringIO(), io.StringIO()
            with redirect_stdout(out), redirect_stderr(err):
                report.main()
            self.assertEqual(len(out.getvalue().splitlines()), 25)
            self.assertIn("coherence\t8/10\tpass", err.getvalue())
            self.assertIn("drift\t7/10\tfail", err.getvalue())
            combined = io.StringIO()
            with patch("sys.argv", ["report", "--combine", "data"]), redirect_stdout(combined):
                report.main()
        combined.seek(0)
        restored = report.read([SimpleNamespace(open=lambda **kwargs: combined)])
        self.assertEqual(list(restored), sorted(rows))
        self.assertEqual(restored, rows)
