"""Synthetic H84 design, joint decision and interaction checks."""

import csv
import io
from itertools import product
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import h84_report as analysis


def sample():
    for seed, kind, (arm, tick) in product(analysis.SEEDS, analysis.KINDS, analysis.POINTS):
        test = arm in ("Hold", "Fast") and tick == 16
        rms = 0.8 if seed % 2 else 0
        yield dict(seed=seed, kind=kind, arm=arm, tick=tick, trials=972,
                   old=648 if test else 599, new=681 if test else 700, both=449 if test else 400,
                   fit_old=607 if arm == "NoInhib" else 510, fit_new=600, fit_both=320,
                   rms=rms, spread=rms/2)


def source(rows):
    buf = io.StringIO()
    writer = csv.DictWriter(buf, analysis.HEADER, delimiter="\t")
    writer.writeheader()
    writer.writerows(rows)
    return SimpleNamespace(open=lambda **kwargs: io.StringIO(buf.getvalue()))


class ReportTests(unittest.TestCase):
    def test_cli_joint_seeds_and_aggregation(self):
        rows = list(sample())
        for r in rows:
            if r["tick"] == 16 and r["arm"] in ("Hold", "Fast"):
                offset = int(r["arm"] == "Hold" and r["kind"] == "Periodic")
                if r["seed"] in (12101 + offset, 12102 + offset):
                    r["both"] -= 1
        with patch("sys.argv", ["report", "input"]), patch.object(analysis, "Path", return_value=source(rows)), \
                patch("sys.stdout", new_callable=io.StringIO) as out:
            analysis.main()
        text = out.getvalue()
        self.assertIn("Mixed\tHold\t16\t9720\t66.667", text)
        self.assertIn("\t0.565685425\t0.282842712\n", text)
        self.assertIn("Mixed\t16\t5.041\t-9.979\n", text)
        for kind in analysis.KINDS:
            self.assertIn(f"Hold\t{kind}\t8/10\tpass", text)
        self.assertIn("Hold\tjoint\t7/10\tfail", text)
        self.assertIn("Fast\tjoint\t8/10\tpass", text)

    def test_exact_thresholds(self):
        rows = analysis.read(source(sample()))
        self.assertEqual(len(rows), 920)
        case = (12101, "Mixed")
        for control in ("Start", "Off", "Isolated"):
            ref = rows[case + (control, 0 if control == "Start" else 16)]
            with patch.dict(ref, old=600):
                self.assertFalse(analysis.passes(rows, *case, "Hold"))
            ref["old"] = 598
        self.assertTrue(analysis.passes(rows, *case, "Hold"))
        for change in (dict(old=647), dict(new=680), dict(both=448)):
            with patch.dict(rows[case + ("Hold", 16)], change):
                self.assertFalse(analysis.passes(rows, *case, "Hold"))

    def test_invalid_cells_and_design(self):
        rows = list(sample())
        for change in (dict(trials=971), dict(old=973), dict(new=-1), dict(both=326), dict(both=600),
                       dict(fit_both=137), dict(fit_both=511), dict(rms=1.1), dict(rms=float("nan")),
                       dict(spread=float("inf")), dict(spread=-0.1), dict(spread=0.81)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                analysis.audit(dict(rows[0], **change))
        analysis.audit(dict(rows[0], spread=0.80000000001))
        for bad in (rows[:-1], [*rows, rows[0]], [dict(rows[0], tick=4), *rows[1:]]):
            with self.assertRaises(ValueError):
                analysis.read(source(bad))
