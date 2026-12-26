"""Synthetic H70-O controls for paired trials and integer decision boundaries."""

import csv
import io
from itertools import product
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import h70_credit_report as report


def sample():
    for fillers, delays in report.SETS.values():
        for s, f, d, ctx, arm in product(report.SEEDS, fillers, delays, report.CONTEXTS, report.ARMS):
            first = int(f == fillers[0])
            delta = {"Credit": 19 + first, "RandomA": 10, "RandomB": -10}.get(arm, 0)
            lost = 0 if arm == "Predict" else 15
            drop = 9 + 2 * first if arm == "Credit" else 0
            yield dict(seed=s, filler_seed=f, delay=d, context=ctx, arm=arm, trials=960,
                       before_all=600, paired_update=570 - drop, paired_preserved=500 - drop,
                       before_and_after=400, confirmed=540 - drop, ignored=520 - drop,
                       selective=200 + delta, new_all=100 - (2 + first if arm == "Credit" else 0),
                       gained=lost + delta, lost=lost)


def tsv(rows):
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=report.HEADER, delimiter="\t")
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue()


def read(rows):
    return report.read([SimpleNamespace(open=lambda **kwargs: io.StringIO(tsv(rows)))])


class CreditTests(unittest.TestCase):
    def test_exact_pooled_thresholds(self):
        rows = read(sample())
        self.assertEqual(len(rows), 900)
        # 77 gains, 38 tolerated losses on the main measures, 9 on new bindings.
        checks = [(arm, "selective") for arm in ("Predict", "Reverse", "RandomA", "RandomB")]
        checks += [("Predict", field) for field in ("paired_update", "paired_preserved",
                                                   "confirmed", "ignored", "new_all")]
        for arm, field in checks:
            with self.subTest(arm=arm, field=field):
                row = rows[9101, 9201, 64, "Live", arm]
                self.assertTrue(report.passes(rows, 9101, "Mixed", "Live"))
                row[field] += 1
                self.assertFalse(report.passes(rows, 9101, "Mixed", "Live"))
                self.assertTrue(report.passes(rows, 9101, "Mixed", "Restore"))
                self.assertTrue(report.passes(rows, 9101, "Periodic", "Live"))
                row[field] -= 1

    def test_design_and_pairs(self):
        rows = list(sample())
        for arm, change, error in (
                ("Predict", dict(gained=1, lost=1), "against itself"),
                ("Credit", dict(before_all=596), "before_all"),
                ("Credit", dict(gained=34), "paired"),
                ("Credit", dict(gained=221, lost=201), "paired"),
                ("Credit", dict(gained=19, lost=-1), "paired"),
                ("Credit", dict(gained=401, lost=381), "paired"),
                ("Credit", dict(confirmed=510), "immediate"),
                ("Credit", dict(new_all=241), "invalid"),
                ("Reverse", dict(context="Other"), "unmatched")):
            i = next(i for i, r in enumerate(rows) if r["arm"] == arm and r["context"] == "Restore")
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, error):
                read([*rows[:i], dict(rows[i], **change), *rows[i+1:]])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            read(rows + rows[:1])

    def test_combine_and_decisions(self):
        rows = list(sample())
        for row in rows:
            if row["arm"] == "Credit" and row["delay"] == 64:
                if row["seed"] > (9108 if row["context"] == "Live" else 9107):
                    row["selective"] -= 1
                    row["gained"] -= 1
        data = tsv(reversed(rows))
        for options, size in ((["--combine"], 900), ([], 30)):
            out, err = io.StringIO(), io.StringIO()
            with patch("sys.argv", ["report", *options, "data"]), \
                    patch.object(report.Path, "open", return_value=io.StringIO(data)), \
                    patch("sys.stdout", out), patch("sys.stderr", err):
                report.main()
            data = out.getvalue()
            self.assertEqual(len(data.splitlines()), size + 1)
        self.assertEqual(len(err.getvalue().splitlines()), 4)
        self.assertIn("Mixed\tLive\t8/10\tpass", err.getvalue())
        self.assertIn("Periodic\tRestore\t7/10\tfail", err.getvalue())
