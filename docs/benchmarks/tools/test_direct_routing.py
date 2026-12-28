"""Ranking and matching on the full bias by gain grid."""
import unittest

from direct_routing import BASE, GRID, assess, name, plan, profile


class TestRouting(unittest.TestCase):
    def test_selection_uses_hits_gain_then_distance_from_zero_bias(self):
        scores = {(14841, a): 3. for a in GRID}
        hits = dict.fromkeys(scores, 100)
        self.assertEqual(len(scores), 12)
        self.assertEqual(assess(scores, hits), ((0, 0), [0], False))
        hits[14841, BASE] = 201
        hits[14841, (-1, 8)] = 101
        hits[14841, (0, 32)] = 101
        self.assertEqual(assess(scores, hits)[0], (-1, 8))
        scores[14841, (-1, 128)] = 2.95
        self.assertTrue(assess(scores, hits)[2])
        with self.assertRaises(ValueError):
            plan(BASE)

    def test_numeric_csv_representation_matches_frozen_files(self):
        for a in GRID:
            record = dict(source_bias=str(float(a[0])), source_gain=str(float(a[1])))
            self.assertEqual(name(14841, profile(record)), name(14841, a))
        self.assertEqual(len({name(14841, a) for a in GRID}), 12)

    def test_one_impaired_graph_disqualifies(self):
        winner = GRID[-1]
        seeds, arms = plan(winner)
        scores = {(s, a): 3. if a == BASE else 2.96 for s in seeds for a in arms}
        self.assertTrue(assess(scores, {}, winner)[2])
        scores[14842, winner] = 3.01
        self.assertFalse(assess(scores, {}, winner)[2])
