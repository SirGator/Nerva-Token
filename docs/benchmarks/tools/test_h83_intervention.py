"""Synthetic H83 checks for matched baselines and signed retrieval effects."""

import csv
import io
from itertools import product
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import h83_intervention as analysis
import test_h83_decode as prior


def sample():
    for seed, kind, stimulus, writes, stage in product(
            analysis.SEEDS, analysis.KINDS, analysis.INPUTS, analysis.WRITES, analysis.STAGES):
        old = {"Key": 729, "Wait": 486, "KeyOff": 405, "WaitOff": 648}.get(stage, 486)
        old -= int(stage == "Key" and writes == "Hold" and seed != 11401)
        yield dict(seed=seed, kind=kind, input=stimulus, writes=writes, stage=stage, trials=972,
                   old=old, new=324 if stimulus == "Silent" else 729)


def source(rows):
    buf = io.StringIO()
    writer = csv.DictWriter(buf, analysis.HEADER, delimiter="\t")
    writer.writeheader()
    writer.writerows(rows)
    return SimpleNamespace(open=lambda **kwargs: io.StringIO(buf.getvalue()))


class InterventionTests(unittest.TestCase):
    def test_cli_rates_and_contrasts(self):
        files = {"input": source(sample()), "decode": prior.source(prior.sample())}
        with patch("sys.argv", ["report", "input", "--decode", "decode"]), \
                patch.object(analysis, "Path", files.__getitem__), patch("sys.stdout", new_callable=io.StringIO) as out:
            analysis.main()
        lines = out.getvalue().splitlines()
        self.assertEqual(len(lines), 123)
        self.assertIn("Mixed\tValue\tFast\tOn\t75.000\t50.000\t25.000\t10", lines)
        self.assertIn("Mixed\tValue\tKey\t9720\t75.000\t75.000\t74.907\t75.000\t9", lines)
        self.assertIn("Periodic\tSilent\tFast\t25.000\t-25.000\t50.000\t25.000", lines)

    def test_controls_and_design(self):
        rows = list(sample())
        self.assertEqual(len(analysis.read(source(rows))), 1680)
        for stage, stimulus, change in (
                ("T1", "Value", dict(old=485)), ("T1", "Value", dict(new=728)),
                ("T4", "Value", dict(old=485)), ("T4", "Value", dict(new=728)),
                ("WaitOff", "Silent", dict(new=323)), ("Wait", "Value", dict(old=973)),
                ("T2", "Silent", dict(trials=971)), ("T3", "Value", dict(writes="Unknown"))):
            i = next(i for i, r in enumerate(rows) if r["stage"] == stage and r["input"] == stimulus)
            with self.subTest(stage=stage, change=change), self.assertRaises(ValueError):
                analysis.read(source([*rows[:i], dict(rows[i], **change), *rows[i+1:]]),
                              prior.source(prior.sample()))
        for bad in (rows[:-1], [*rows, rows[0]]):
            with self.assertRaises(ValueError):
                analysis.read(source(bad))
