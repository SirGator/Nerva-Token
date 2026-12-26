import contextlib
import csv
import io
from pathlib import Path
import unittest

from h70_fit_read import fit


class ReadSearchTests(unittest.TestCase):
    def test_strict_improvement_and_finite_loss(self):
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(fit(lambda _: 1.0, 2), (0, 0, 0, 0, 0))
            self.assertEqual(fit(lambda p: float(p[0] == 0), 2), (-1, 0, 0, 0, 0))
            with self.assertRaises(ValueError):
                fit(lambda _: float("nan"), 1)

    def test_archived_search_replays_stages_and_all_candidates(self):
        log = (Path(__file__).resolve().parents[1] / "h70-read-fit.tsv").read_text()
        trials = list(csv.DictReader(log.splitlines(), delimiter="\t"))
        self.assertEqual(len(trials), 31)
        losses = {tuple(int(r[f"c{i}"]) for i in range(5)): float(r["nll"]) for r in trials}
        with contextlib.redirect_stdout(io.StringIO()) as output:
            self.assertEqual(fit(losses.__getitem__, 2), (6, -12, 16, 0, 0))
        self.assertEqual(output.getvalue(), log)
