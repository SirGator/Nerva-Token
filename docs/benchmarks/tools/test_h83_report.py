"""Synthetic H83 checks for cross-condition decisions and frozen controls."""

import csv
from decimal import Decimal
import io
from itertools import product
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import h83_report as h83


def sample():
    for seed, mode, (kind, time) in product(h83.SEEDS, h83.MODES, h83.CONDITIONS):
        test = mode == "Predict"
        row = dict(seed=seed, mode=mode, kind=kind, time=time, trials=120, ticks=144000,
                   scale=.5 if mode == "End" else .25, write=110 if test else 100,
                   all=43 if test else 40, frozen_all=30 if test else 40)
        for field in h83.PARTS:
            row[field] = 90 if test else 91
            row["frozen_" + field] = 85 if test else 91
        yield row


def probe():
    for seed, kind in product(h83.SEEDS, h83.KINDS):
        pairs = 4 if kind == "Immediate" else 8
        n = 0 if kind == "Periodic" else pairs
        if kind == "Immediate" and seed <= 11402:
            n = 2 * (seed - 11401)
        higher = n == 4
        yield dict(seed=seed, kind=kind, pairs=pairs, missing=pairs-n,
                   confirm=2.5 if higher else .75*n, correct=3.5 if higher else .75*n,
                   rank2=2*n if higher else n)


def source(rows, header=h83.HEADER):
    buf = io.StringIO()
    writer = csv.DictWriter(buf, header, delimiter="\t")
    writer.writeheader()
    writer.writerows(rows)
    return SimpleNamespace(open=lambda **kwargs: io.StringIO(buf.getvalue()))


class PredictionTests(unittest.TestCase):
    def test_probe_excludes_missing_pairs_from_both_sides(self):
        files = {"data": source(sample()), "probe": source(probe(), h83.PROBE)}
        with patch("sys.argv", ["report", "data", "--probe", "probe"]), \
                patch.object(h83, "Path", files.__getitem__), patch("sys.stdout", new_callable=io.StringIO) as out:
            h83.main()
        immediate, mixed, periodic = csv.DictReader(out.getvalue().splitlines()[-4:], delimiter="\t")
        self.assertEqual(immediate["valid"], "34")
        self.assertEqual(immediate["missing"], "6")
        self.assertEqual(immediate["positive_graphs"], "8")
        self.assertEqual(immediate["valid_graphs"], "9")
        self.assertEqual(immediate["rank_pct"], "97.059")
        self.assertEqual(immediate["mirror_rank_pct"], "2.941")
        for field, value in (("q_confirm", 21.5), ("q_correct", 29.5), ("q_delta", 8),
                             ("mirror_confirm", 29.5), ("mirror_correct", 21.5), ("mirror_delta", -8)):
            self.assertAlmostEqual(float(immediate[field]), value / 34)
        self.assertEqual(mixed["rank_pct"], "50.000")
        self.assertEqual(mixed["positive_graphs"], "0")
        self.assertEqual(periodic["q_confirm"], "n/a")
        self.assertEqual(periodic["rank_pct"], "n/a")
        self.assertEqual(periodic["valid_graphs"], "0")

    def test_invalid_probe_totals_and_grid(self):
        rows = list(probe())
        for i, change in ((0, dict(missing=5)), (0, dict(correct=.5)), (1, dict(missing=-1)),
                          (1, dict(pairs=9)), (1, dict(confirm=3.99)), (1, dict(correct=8.1)),
                          (1, dict(confirm="nan")), (1, dict(rank2=17)), (1, dict(rank2=-1)),
                          (3, dict(pairs=5)), (3, dict(kind="Invalid"))):
            with self.subTest(change=change), self.assertRaises(ValueError):
                h83.read_probe(source([*rows[:i], dict(rows[i], **change), *rows[i+1:]], h83.PROBE))
        for invalid in (rows[:-1], [*rows, rows[0]]):
            with self.assertRaises(ValueError):
                h83.read_probe(source(invalid, h83.PROBE))

    def test_exact_thresholds_and_control_denominator(self):
        rows = h83.read(source(sample()))
        self.assertEqual(len(rows), 160)
        test, ref = (rows[11401, m, "Mixed", "Regular"] for m in ("Predict", "Fast"))
        self.assertTrue(h83.passes(test, ref))
        self.assertTrue(h83.passes(dict(test, write=Decimal("90")), ref))
        self.assertFalse(h83.passes(test, dict(ref, write=Decimal("99.999"))))
        for field, value in (("all", 42), ("kept", 89), ("corrected", 89), ("spared", 89),
                             ("write", Decimal("89.99999")), ("write", Decimal("110.00001"))):
            with self.subTest(field=field, value=value):
                self.assertFalse(h83.passes(dict(test, **{field: value}), ref))

    def test_same_graph_must_pass_all_eight_comparisons(self):
        rows = h83.read(source(sample()))
        for seed, mode, case in ((11401, "Mirror", h83.CONDITIONS[0]),
                                 (11402, "Mirror", h83.CONDITIONS[1]),
                                 (11403, "Fast", h83.CONDITIONS[3])):
            rows[seed, mode, *case]["write"] = Decimal(99)
        with patch("sys.stdout", new_callable=io.StringIO) as out:
            h83.report(rows)
            self.assertIn("Predict/Mirror\tall\tall\t8/10\tpass", out.getvalue())
            self.assertIn("Predict/Fast\tall\tall\t9/10\tpass", out.getvalue())
            self.assertIn("Predict/joint\tPeriodic\tVaried\t9/10\tpass", out.getvalue())
            self.assertIn("Predict/joint\tall\tall\t7/10\tfail", out.getvalue())
            rows[11403, "Fast", "Periodic", "Varied"]["write"] = Decimal(100)
            h83.report(rows)
            self.assertIn("Predict/joint\tall\tall\t8/10\tpass", out.getvalue())

    def test_design_bounds_and_frozen_identity(self):
        rows = list(sample())
        for mode, change in (
                ("End", dict(scale=.51)), ("Fast", dict(frozen_corrected=90)),
                ("Fast", dict(frozen_all=41)), ("Mirror", dict(ticks=144001)),
                ("Predict", dict(trials=119)), ("Predict", dict(scale=0)),
                ("Predict", dict(scale=1.1)), ("Predict", dict(scale=.3)),
                ("Predict", dict(write="nan")), ("Predict", dict(write=0)),
                ("Predict", dict(all=91)), ("Predict", dict(kept=121)),
                ("Predict", dict(frozen_kept=-1)), ("Predict", dict(frozen_all=14)),
                ("Predict", dict(time="Other")), ("Predict", dict(mode="Unknown"))):
            i = next(i for i, row in enumerate(rows) if row["mode"] == mode)
            with self.subTest(change=change), self.assertRaises(ValueError):
                h83.read(source([*rows[:i], dict(rows[i], **change), *rows[i+1:]]))
        for invalid in (rows[:-1], [*rows, rows[0]]):
            with self.assertRaises(ValueError):
                h83.read(source(invalid))
        for text in ("bad\theader\n", "\t".join(h83.HEADER) + "\n11401\tFast\n"):
            with self.assertRaises(ValueError):
                h83.read(SimpleNamespace(open=lambda **kwargs: io.StringIO(text)))

    def test_cli_rates_and_paired_write_control(self):
        data = list(sample())
        for row in data:
            if row["mode"] == "Predict" and row["seed"] in (11401, 11402):
                row["write"] += 1 if row["seed"] == 11401 else -1
        with patch("sys.argv", ["report", "input"]), patch.object(h83, "Path", return_value=source(data)), \
                patch("sys.stdout", new_callable=io.StringIO) as out:
            h83.main()
        table = csv.DictReader(out.getvalue().splitlines()[:17], delimiter="\t")
        row = next(r for r in table if r["mode"] == "Predict")
        self.assertEqual(row["all_pct"], "35.833")
        self.assertEqual(row["frozen_all_pct"], "25.000")
        self.assertEqual(row["write_delta_pct_vs_fast"], "10.000")
        self.assertEqual(row["write_ok_graphs"], "9")
