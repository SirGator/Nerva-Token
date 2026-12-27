"""Test ranking and replication without running the network."""
import unittest
from direct_drive import BASE, GRID, assess, plan


class TestDrive(unittest.TestCase):
    def test_tie_breaks_and_reference_cannot_select_itself(self):
        losses = {(14821, d): 3. for d in GRID}
        hits = dict.fromkeys(losses, 5)
        self.assertEqual(assess(losses, hits), ((3, .02, 1), [0], False))
        hits[14821, (4, .08, 4)] = 6
        self.assertEqual(assess(losses, hits)[0], (4, .08, 4))
        losses[14821, (3, .16, 1)] = 2.95
        self.assertTrue(assess(losses, hits)[2])
        with self.assertRaises(ValueError):
            plan(BASE)

    def test_require_mean_gain_and_improvement_on_each_graph(self):
        best = GRID[-1]
        seeds, drives = plan(best)
        scores = {(s, d): 3. if d == BASE else 2.96 for s in seeds for d in drives}
        self.assertTrue(assess(scores, {}, best)[2])
        scores[14823, best] = 3.
        self.assertFalse(assess(scores, {}, best)[2])
        for s in seeds:
            scores[s, best] = 2.99
        self.assertFalse(assess(scores, {}, best)[2])
