"""Check graph separation, loss aggregation and held-out H70-H decisions."""

from contextlib import redirect_stderr, redirect_stdout
import csv
from io import StringIO
import unittest

import h70_fit_multigraph as study
from h70_multigraph_report import COHORTS


class SearchTests(unittest.TestCase):
    def test_graph_partitions_are_disjoint(self):
        groups = [study.SEARCH, study.VALIDATION, *(seeds for seeds, _ in COHORTS.values())]
        self.assertEqual(list(map(len, groups)), [10] * 4)
        self.assertEqual(len(set().union(*groups)), 40)
        self.assertEqual(study.SEARCH[:2], (881, 883))

    def test_rule_uses_all_graphs_and_deterministic_ties(self):
        def score(seed, params):
            # Two old seeds favor -1, all eight added seeds favor +1.
            target = -1 if seed in (881, 883) else 1
            return float(abs(params[0] - target))

        with redirect_stdout(StringIO()) as log:
            self.assertEqual(study.search(score, 3), (1, 0, 0, 0, 0))
        rows = list(csv.DictReader(log.getvalue().splitlines(), delimiter="\t"))
        self.assertEqual(len(rows), 31)
        self.assertEqual(tuple(rows[0]), study.HEADER)
        for row in rows:
            values = [float(row[f"seed_{s}"]) for s in study.SEARCH]
            self.assertEqual(float(row["nll"]), sum(values) / len(values))
        with redirect_stdout(StringIO()), self.assertRaises(ValueError):
            study.search(lambda seed, params: float("nan") if seed == 1208 else 1.0, 2)

    def test_frozen_validation_and_margins(self):
        self.assertTrue(study.validation_passes(0.39, 0.41, 0.40))
        self.assertFalse(study.validation_passes(0.389999, 0.41, 0.40))
        self.assertFalse(study.validation_passes(0.39, 0.409999, 0.40))
        selected = (6, 8, 0, 6, 0)

        def score(seed, params):
            self.assertIn(seed, study.VALIDATION)
            return {(): 0.4, study.PAIR: 0.45, (6, 0, 0, 6, 0): 0.4,
                    selected: 0.4 if seed <= 1308 else 0.42}[params]

        with redirect_stdout(StringIO()), redirect_stderr(StringIO()) as log:
            self.assertEqual(study.validate(score, selected, 2), list(range(1301, 1309)))
        self.assertIn("8/10 pass", log.getvalue())
