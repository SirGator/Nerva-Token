"""Synthetic H82 controls for local writing, paired decisions and interactions."""

import csv
from decimal import Decimal
import io
from itertools import product
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import h82_report as h82


def sample():
    for seed, (pulse, inhibit, mode), (kind, delay) in product(h82.SEEDS, h82.DESIGN, h82.CONDITIONS):
        n = 120 if delay else 60
        events = n * (44 + 4 * delay)
        capacity = events * 2048
        phases = {"End": (0, 0, 0, capacity), "Half": (0, capacity, 0, 0)}.get(
            mode, (100, 200, 300, 400))
        local = mode == "Local"
        hits = n // 3 + 3 * local + 6 * (mode == "Fast")
        if pulse == "Overlap" and inhibit:
            hits += 5 if local else -2
        part = n - 30 + int(not local)
        yield dict(seed=seed, pulse=pulse, inhibit=inhibit, mode=mode, kind=kind, delay=delay,
                   trials=n, kept=part, corrected=part, spared=part, all=hits, distinct=n // 3,
                   h_rms=.05, s_rms=.01, events=events, **dict(zip(h82.PHASES, phases)),
                   changed=900, write=110 if local else 100, scale=.5)


def source(rows):
    buf = io.StringIO()
    writer = csv.DictWriter(buf, h82.HEADER, delimiter="\t")
    writer.writeheader()
    writer.writerows(rows)
    return SimpleNamespace(open=lambda **kwargs: io.StringIO(buf.getvalue()))


class LocalTimingTests(unittest.TestCase):
    def test_exact_paired_thresholds(self):
        rows = h82.read(source(sample()))
        self.assertEqual(len(rows), 330)
        row = rows[11101, "Rect", 0, "Local", "Mixed", 64]
        for field, value in (("all", 42), ("kept", 89), ("spared", 89), ("corrected", 89),
                             ("write", Decimal("110.00001")), ("write", Decimal("89.99999"))):
            with self.subTest(field=field, value=value):
                old = row[field]
                self.assertTrue(h82.passes(rows, 11101, "End"))
                row[field] = value
                self.assertFalse(h82.passes(rows, 11101, "End"))
                row[field] = old
        row["write"] = Decimal(90)
        self.assertTrue(h82.passes(rows, 11101, "Half"))
        rows[11101, "Rect", 0, "Late", "Periodic", 64]["write"] = Decimal(99)
        rows[11101, "Rect", 0, "Local", "Periodic", 64]["write"] = Decimal(110)
        self.assertFalse(h82.passes(rows, 11101, "Late"))

    def test_joint_graphs_and_contrasts(self):
        rows = h82.read(source(sample()))
        for i, control in enumerate(h82.CONTROLS):
            rows[11101+i, "Rect", 0, control, "Periodic", 64]["all"] += 1
        with patch("sys.stdout", new_callable=io.StringIO) as out:
            h82.report(rows)
            self.assertIn("Local/joint\t7/10\tfail", out.getvalue())
            self.assertEqual(out.getvalue().count("9/10\tpass"), 3)
            rows[11101, "Rect", 0, "End", "Periodic", 64]["all"] -= 1
            h82.report(rows)
            self.assertIn("Local/joint\t8/10\tpass", out.getvalue())
        lines = out.getvalue().splitlines()
        for name, effect in (("Fast-Local", "2.500"), ("End_interaction", "-1.667"),
                             ("Local_interaction", "4.167")):
            row = next(line for line in lines if line.startswith(f"Mixed\t64\t{name}\t"))
            self.assertEqual(row.split("\t")[6], effect)

    def test_schema_phases_and_calibration(self):
        rows = list(sample())
        for mode, change in (
                ("End", dict(p1=1)), ("End", dict(p4=0)), ("End", dict(scale=.51)),
                ("Half", dict(p3=1)), ("Half", dict(p2=1)), ("Local", dict(p4=-1)),
                ("Local", dict(p1=2048 * 60 * 44 + 1)), ("Local", dict(changed=1001)),
                ("Local", dict(mode="Unknown")), ("Local", dict(inhibit=2)),
                ("Local", dict(events=0)), ("Local", dict(distinct=61)),
                ("Local", dict(all=31)), ("Local", dict(kept=60, corrected=60, spared=60)),
                ("Local", dict(scale=.25)), ("Local", dict(write="nan")), ("Fast", dict(s_rms=1.81))):
            i = next(i for i, row in enumerate(rows) if row["mode"] == mode)
            with self.subTest(change=change), self.assertRaises(ValueError):
                h82.read(source([*rows[:i], dict(rows[i], **change), *rows[i+1:]]))
        for damaged in (rows[:-1], [*rows, rows[0]]):
            with self.assertRaises(ValueError):
                h82.read(source(damaged))

    def test_cli_reports_sums_and_write_control(self):
        with patch("sys.argv", ["report", "recall"]), patch.object(h82, "Path", return_value=source(sample())), \
                patch("sys.stdout", new_callable=io.StringIO) as out:
            h82.main()
        table = csv.DictReader(out.getvalue().splitlines()[:34], delimiter="\t")
        row = next(r for r in table if r["mode"] == "Local" and r["kind"] == "Mixed")
        self.assertEqual([row[m] for m in h82.PHASES], ["1000", "2000", "3000", "4000"])
        self.assertEqual(row["changed"], "9000")
        self.assertEqual(row["write_delta_pct_vs_rect0_end"], "10.000")
        self.assertEqual(row["write_ok_graphs"], "10")
