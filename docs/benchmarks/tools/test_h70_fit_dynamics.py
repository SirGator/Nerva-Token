"""Check H70-I search order and frozen validation with synthetic losses."""

import contextlib
import csv
import io
from itertools import product
from math import isfinite
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import h70_fit_dynamics as fit
import h70_dynamics_report as report

ROOT = Path(__file__).resolve().parents[1]


def archive(suffix):
    with (ROOT / f"h70-dynamics-{suffix}.tsv").open() as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


class FitDynamicsTests(unittest.TestCase):
    def test_archived_candidates_and_graph_separation(self):
        test, _ = report.COHORTS["test"]
        self.assertEqual(len(set((*fit.SEARCH, *fit.VALIDATION, *test))), 22)
        expected = archive("fit")
        losses = {}
        for r in expected:
            arm = r["name"] if r["name"] in ("A", "B") else "H"
            params = tuple(float(r[k]) for k in fit.AXES) if arm == "H" else ()
            for seed in fit.SEARCH:
                losses[seed, arm, params] = float(r[f"seed_{seed}"])
        g, h, trials = self.search(lambda *key: losses[key])
        self.assertEqual(trials, expected)
        self.assertEqual(g, (0.5, 0.5, 0, 0))
        self.assertEqual(h, (0.125, 0.875, 0, 0))
        self.assertEqual(len(report.read([ROOT / "h70-dynamics.tsv"])), 1200)

    def test_archived_control_design_and_validation_nll(self):
        validation = {int(r["seed"]): r for r in archive("validation")}
        self.assertEqual(sorted(validation), list(fit.VALIDATION))
        strengths = [(0.125, 0, 0, 0), (0, 0.875, 0, 0), (0.125, 0.875, 0, 0)]
        strengths += [(0, 0, 0, x) for x in (0, 1/1024, 1/256, 1/64, 1/16, 1/8, 1/4, 1/2)]
        remaining = set(product(fit.VALIDATION, strengths))
        for row in archive("controls"):
            seed = int(row["seed"])
            params = tuple(float(row[k]) for k in fit.AXES)
            remaining.remove((seed, params))
            self.assertEqual(int(row["queries"]), 192)
            self.assertTrue(0 <= int(row["equal"]) <= 192)
            self.assertEqual(float(row["rms"]) == 0, int(row["equal"]) == 192)
            for field in ("nll", "rms"):
                self.assertTrue(isfinite(float(row[field])) and float(row[field]) >= 0)
            for k, arm in [(2, "H"), (3, "A"), (-1, "F")]:
                if params == strengths[k]:
                    self.assertEqual(row["nll"], validation[seed][arm])
        self.assertFalse(remaining)

    def search(self, score):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            g, h = fit.search(score, 4)
        return g, h, list(csv.DictReader(output.getvalue().splitlines(), delimiter="\t"))

    def test_strict_ties_and_subset_order(self):
        g, h, rows = self.search(lambda seed, arm, params: 1.0)
        self.assertEqual(g, (0.5, 0.5, 0, 0))
        self.assertEqual(h, g)
        self.assertEqual([r["name"] for r in rows[:17]],
                         "A B C D E F CD CE CF DE DF EF CDE CDF CEF DEF CDEF".split())
        self.assertEqual([r["stage"] for r in rows], ["0"] * 17 + ["1"] * 4 + ["2"] * 4)
        self.assertEqual([(float(r["C"]), float(r["D"])) for r in rows[17:21]],
                         list(product((0.25, 0.75), repeat=2)))

    def test_both_rounds_change_only_selected_axes(self):
        def loss(seed, arm, params):
            if not params:
                return 0.0  # A and B cannot win even with lower losses.
            self.assertEqual(arm, "H")
            return (seed - 1701) + sum((x - y) ** 2 for x, y in zip(params, (0.125, 0, 0.875, 0)))

        g, h, rows = self.search(loss)
        self.assertEqual(g, (0.5, 0, 0.5, 0))
        self.assertEqual(h, (0.125, 0, 0.875, 0))
        self.assertEqual([float(rows[-3][f"seed_{s}"]) for s in fit.SEARCH], list(range(6)))
        self.assertEqual(float(rows[-3]["nll"]), 2.5)
        g, h, rows = self.search(lambda s, a, p: sum((x - 0.75) ** 2 for x in p))
        self.assertEqual((g, h, len(rows)), ((0.5,) * 4, (0.75,) * 4, 17 + 16 + 16))

    def test_frozen_validation_cli(self):
        params = ("0.125", "0", "0.875", "0")
        output = io.StringIO()
        with patch.object(sys, "argv", ["fit", "--validate", *params]), \
                patch.object(fit.subprocess, "check_output", return_value="1.25") as run, \
                contextlib.redirect_stdout(output):
            fit.main()
        table = output.getvalue().splitlines()
        self.assertEqual(table[0].split(), "seed A B C D E F G H Instant".split())
        self.assertEqual([int(row.split()[0]) for row in table[1:]], list(range(1751, 1757)))
        rules = [("A",), ("B",)]
        rules.extend(("H", *(0.5 if i == j else 0 for i in range(4))) for j in range(4))
        rules.extend([("H", 0.5, 0, 0.5, 0), ("H", 0.125, 0, 0.875, 0), ("Instant", 0.125, 0, 0.875, 0)])
        commands = [c.args[0] for c in run.call_args_list]
        self.assertTrue(all(c[1] == "--h70-dynamics-loss" for c in commands))
        self.assertCountEqual([(int(c[2]), c[3], *map(float, c[4:])) for c in commands],
                              [(s, *r) for s, r in product(fit.VALIDATION, rules)])

    def test_invalid_loss(self):
        for invalid in (-1.0, float("nan"), float("inf")):
            with self.assertRaisesRegex(ValueError, "invalid H70-I loss"):
                self.search(lambda s, a, p: invalid)
