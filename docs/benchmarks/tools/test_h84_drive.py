"""Synthetic controls and contrasts for the exploratory H84 drive run."""

import csv
import io
from itertools import product
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import h84_drive as analysis
import test_h84_report as prior


def sample():
    ref = {(r["seed"], r["kind"], r["arm"], r["tick"]): r for r in prior.sample()}
    for seed, kind, arm, stage in product(analysis.SEEDS, analysis.KINDS, analysis.ARMS, analysis.STAGES):
        if stage in analysis.REFERENCE:
            row = ref[(seed, kind, *analysis.REFERENCE[stage])]
            counts = {m: row[m] for m in analysis.HEADER[4:]}
            if arm == "Late":
                counts["old"] -= 1  # Late training includes different post-Start states
        else:
            old, fit = {"Key": (729, 243), "Other": (486, 729), "Wait": (243, 486),
                        "KeyReset": (729, 243), "MarkerReset": (486, 729)}.get(stage, (324, 324))
            counts = dict(trials=972, old=old, new=324, both=108, fit_old=fit, fit_new=324,
                          fit_both=108, rms=0 if stage == "WaitReset" else 0.1, spread=0)
        yield dict(seed=seed, kind=kind, arm=arm, stage=stage, **counts)


def source(rows):
    buf = io.StringIO()
    writer = csv.DictWriter(buf, analysis.HEADER, delimiter="\t")
    writer.writeheader()
    writer.writerows(rows)
    return SimpleNamespace(open=lambda **kwargs: io.StringIO(buf.getvalue()))


class DriveTests(unittest.TestCase):
    def test_cli_and_contrasts(self):
        files = {"drive": source(sample()), "main": prior.source(prior.sample())}
        with patch("sys.argv", ["report", "drive", "--main", "main"]), \
                patch.object(analysis, "Path", files.__getitem__), patch("sys.stdout", new_callable=io.StringIO) as out:
            analysis.main()
        lines = out.getvalue().splitlines()
        self.assertEqual(len(lines), 157)
        self.assertIn("Mixed\tRest\tQuiet16\t9720\t66.667", out.getvalue())
        self.assertIn("\t0.565685425\t0.282842712\n", out.getvalue())
        self.assertIn("Periodic\tLate\tOn\t25.000\t50.000\t-50.000\t-25.000", lines)
        self.assertIn("Mixed\tTonic\tResetOff\t0.000\t0.000\t0.000\t0.000", lines)
        self.assertIn("Mixed\told\t10/10\t25.000\t25.000", lines)
        self.assertIn("Periodic\tboth\t0/10\t0.000\t0.000", lines)

    def test_controls_and_design(self):
        rows = list(sample())
        main = prior.source(prior.sample())
        self.assertEqual(len(analysis.read(source(rows))), 1260)
        for arm, stage, field in (
                ("Rest", "Start", "new"), ("Rest", "Quiet16", "both"), ("Rest", "Quiet64", "rms"),
                ("Rest", "Off16", "fit_new"), ("Rest", "Off64", "spread"), ("Late", "Start", "fit_old"),
                ("Rest", "Off64", "old"), ("Rest", "WaitReset", "rms"), ("Tonic", "KeyResetOff", "spread"),
                ("Rest", "WaitReset", "old"), ("Late", "MarkerResetOff", "both"),
                ("Tonic", "KeyResetOff", "fit_old"), ("Tonic", "OtherResetOff", "fit_both")):
            row = next(r for r in rows if r["arm"] == arm and r["stage"] == stage)
            delta = 0.01 if field in ("rms", "spread") else 1
            with self.subTest(stage=stage, field=field), patch.dict(row, {field: row[field] + delta}), \
                    self.assertRaises(ValueError):
                analysis.read(source(rows), main)
        for bad in (rows[:-1], [*rows, rows[0]], [dict(rows[0], stage="Quiet"), *rows[1:]]):
            with self.assertRaises(ValueError):
                analysis.read(source(bad))
