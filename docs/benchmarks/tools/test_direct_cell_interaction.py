"""Crossed-history comparisons must retain both the graph and its full intervention grid."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import tempfile
import unittest

from direct_cell_interaction import summarize
from direct_interaction import lib, read, write


class TestCellInteraction(unittest.TestCase):
    def setUp(self):
        rows = read(lib.ROOT / "direct-interaction/results.tsv")
        self.arms = {"base": (14804,), "selected": (14805,)}
        self.rows, self.ref = [], {k: {} for k in self.arms}
        for tag, (seed,) in self.arms.items():
            for r in rows:
                if int(r["seed"]) == seed:
                    sample = dict(r, profile=tag, seed="1")
                    self.rows.append(sample)
                    self.ref[tag][1, 0, int(r["book"])] = sample

    def evaluate(self, rows):
        with tempfile.TemporaryDirectory() as temp, redirect_stdout(StringIO()):
            directory = Path(temp)
            write(directory / "results.tsv", rows)
            return summarize(directory, ((1,), self.arms, self.ref))

    def test_graph_hashes_are_specific_to_the_profile(self):
        self.assertEqual(len(self.evaluate(self.rows)), 4)
        wrong = dict(self.rows[0], sha256=self.rows[-1]["sha256"])
        with self.assertRaises(ValueError):
            self.evaluate([wrong, *self.rows[1:]])

    def test_rejects_missing_or_duplicated_cells(self):
        for rows in [self.rows[1:], self.rows + self.rows[:1], self.rows[:18]]:
            with self.assertRaises(ValueError):
                self.evaluate(rows)
