"""Checks for H70-M's independent, additive measurement audit."""

import unittest

import h70_components_report as report


class ComponentsTests(unittest.TestCase):
    def test_partial_sums_cannot_be_exchanged(self):
        row = dict(seed=7101, filler_seed=0, delay=0, comparison="Correct", trials=144,
                   current=0, reference=-1, alignment=3, depression=-1, refractory=0.5)
        scores = {(7101, 0, 0, "Correct", metric):
                  dict(trials=144, left_sum=value, right_sum=0)
                  for metric, value in (("Direction", 2), ("NoRefractory", 1), ("Pattern", 1.5))}
        report.check(row, scores)
        for changes in (dict(trials=143), dict(alignment=2, depression=0),
                        dict(depression=0, refractory=-0.5), dict(current=1, reference=-2),
                        dict(refractory=0), dict(reference="NaN")):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                report.check(dict(row, **changes), scores)
