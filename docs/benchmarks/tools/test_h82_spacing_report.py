"""Regression checks for the two paired H82 controls."""

from contextlib import redirect_stdout
import io
from pathlib import Path
from types import SimpleNamespace
import unittest

import h82_spacing_report as timing

ROOT = Path(__file__).resolve().parents[1]
SPACING = ROOT / "h82-spacing.tsv"
READOUT = ROOT / "h82-readout.tsv"


def altered(path, field, value):
    header, row, rest = path.read_text().split("\n", 2)
    values = row.split("\t")
    values[header.split("\t").index(field)] = value
    text = "\n".join((header, "\t".join(values), rest))
    return SimpleNamespace(open=lambda **kwargs: io.StringIO(text))


class PairedTimingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.main = timing.read_main(ROOT / "h82.tsv")
        cls.rows = timing.read(SPACING, cls.main)

    def test_paired_transfer(self):
        with redirect_stdout(io.StringIO()) as out:
            timing.report(self.rows)
            timing.readout_report(READOUT, self.rows)
        lines = out.getvalue().splitlines()
        self.assertIn("Periodic\tFast\t1200\t1012\t115\t9.58\t8\t905", out.getvalue())
        self.assertIn("fit\tPeriodic\tFast\tvaried\t115\t732\t61.00\t73.67\t88.25\t86.08\t641\t24", lines)
        self.assertIn("balanced\tPeriodic\tFast\t905\t578\t63.87", lines)

    def test_spacing_must_keep_time_and_original_trials(self):
        for field in ("ticks", "write", "lost", "both_spared"):
            with self.subTest(field=field), self.assertRaises(ValueError):
                timing.read(altered(SPACING, field, "0"), self.main)

    def test_new_head_must_reproduce_controls_and_balance_gains_and_losses(self):
        for field in ("seed", "var_write", "fit_all", "fit_var_gained", "fit_var_spared", "balanced_all"):
            with self.subTest(field=field), self.assertRaises(ValueError):
                timing.readout_report(altered(READOUT, field, "0"), self.rows)

    def test_recovered_cases_must_have_been_lost_first(self):
        for head in timing.HEADS:
            with self.subTest(head=head), self.assertRaisesRegex(ValueError, "inconsistent recovery"):
                timing.readout_report(altered(READOUT, head + "_recovered", "120"), self.rows)
