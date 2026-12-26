"""Synthetic controls for H70-N coefficient restoration, erasure and retention."""

import io
from itertools import product
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import h70_forecast_memory_report as report
from test_h70_prediction_report import sample as prediction_sample, tsv


def sample():
    for r in prediction_sample():
        position = r["comparison"]
        if r["delay"] == 90 or position not in ("First", "Second"):
            continue
        yield r
        yield dict(r, comparison="Restore" + position, wins=80 if r["delay"] else r["wins"])
        yield dict(r, comparison="Reset" + position, wins=70)
    for fillers, delays in report.SETS.values():
        for s, f, d, comp in product(report.SEEDS, fillers, delays, report.COMPARISONS):
            right = 144 * 38400 if comp.endswith("First") else 8100 + s
            left = right - d
            if comp.startswith("Restore"):
                left = right
            if comp.startswith("Reset"):
                left = 0
            yield dict(seed=s, filler_seed=f, delay=d, comparison=comp, score="Retention",
                       trials=144, wins=0, ties=144 if left == right else 0,
                       left_sum=left, right_sum=right)


class ForecastMemoryTests(unittest.TestCase):
    def test_combine_and_summarize(self):
        data = tsv(reversed(list(sample())))
        reference = tsv(prediction_sample())
        for options, size in ((["--combine"], 4080), ([], 120)):
            out, err = io.StringIO(), io.StringIO()
            streams = [io.StringIO(data), io.StringIO(reference)]
            with patch("sys.argv", ["report", "--reference", "original", *options, "data"]), \
                    patch.object(report.Path, "open", side_effect=streams), \
                    patch("sys.stdout", out), patch("sys.stderr", err):
                report.main()
            data = out.getvalue()
            self.assertEqual(len(data.splitlines()), size + 1)
            self.assertEqual(err.getvalue(), "")
        self.assertIn("Periodic\t64\tResetSecond\tRetention\t5760\t0\t0\t0.0\t", data)

    def test_reference_and_interventions(self):
        rows = list(sample())
        original = tsv(prediction_sample())
        reference = report.prediction.read([SimpleNamespace(open=lambda **kw: io.StringIO(original))])
        for comp, d, score, change, error in (
                ("First", 64, "Error", dict(left_sum="60.00000000001"), "reference"),
                ("Second", 16, "Extra", dict(wins=85), "reference"),
                ("RestoreSecond", 0, "Gain", dict(ties=0), "reference"),
                ("First", 0, "Retention", dict(ties=143), "preserved"),
                ("First", 16, "Retention", dict(right_sum=144 * 38400 + 1), "bounds"),
                ("Second", 16, "Retention", dict(left_sum=0, right_sum=0), "invalid"),
                ("Second", 64, "Retention", dict(wins=1), "invalid"),
                ("Second", 64, "Retention", dict(left_sum=20000), "invalid"),
                ("RestoreFirst", 64, "Retention", dict(left_sum=1), "preserved"),
                ("ResetFirst", 0, "Retention", dict(ties=1), "reset"),
                ("ResetSecond", 16, "Retention", dict(left_sum=1), "reset"),
                ("ResetSecond", 64, "Retention", dict(right_sum=1), "initial"),
                ("Second", 64, "Gain", dict(delay=90, filler_seed=8401), "unmatched")):
            i = next(i for i, r in enumerate(rows)
                     if (r["comparison"], r["delay"], r["score"]) == (comp, d, score))
            data = tsv([*rows[:i], dict(rows[i], **change), *rows[i+1:]])
            with self.subTest(comp=comp, change=change), \
                    patch.object(report.prediction, "read", return_value=reference):
                with self.assertRaisesRegex(ValueError, error):
                    report.read([SimpleNamespace(open=lambda **kw: io.StringIO(data))])
