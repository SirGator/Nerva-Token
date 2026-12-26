import contextlib
import csv
import io
from pathlib import Path
import unittest

from h70_fit_local import INITIAL, fit


class SearchTests(unittest.TestCase):
    def test_strict_improvement_and_tie_break(self):
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(fit(lambda _: 1.0, 2, 2), INITIAL)
            self.assertEqual(fit(lambda p: float(p == INITIAL), 1, 2), (-7, 8, 0, 0))
            with self.assertRaises(ValueError):
                fit(lambda _: float("nan"), 1, 1)

    def test_replay_search_decisions(self):
        directory = Path(__file__).resolve().parents[1]
        for task, rounds, selected in [
            ("recall", 4, (-3, 12, 0, 8)),
            ("book", 2, (-5, 8, -12, 0)),
        ]:
            with self.subTest(task=task):
                with (directory / f"h70-local-{task}-fit.tsv").open() as stream:
                    log = stream.read()
                trials = list(csv.DictReader(log.splitlines(), delimiter="\t"))
                losses = {tuple(float(row[f"c{i}"]) for i in range(4)): float(row["nll"])
                          for row in trials}
                with contextlib.redirect_stdout(io.StringIO()) as output:
                    self.assertEqual(fit(losses.__getitem__, rounds, 2), selected)
                self.assertEqual(output.getvalue(), log)


if __name__ == "__main__":
    unittest.main()
