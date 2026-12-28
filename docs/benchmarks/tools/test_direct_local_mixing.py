from unittest import TestCase

from direct_local_mixing import GRID, REF, audit, measure, select


class MixedSources(TestCase):
    def test_polarity_and_orientation(self):
        # Both raw sources prefer the diagonal. The second is inhibitory.
        strengths = [[.8, 0, 0, 0, .6], [.2, 0, 0, 0, .2],
                     [.3, 0, 0, 0, .1], [.7, 0, 0, 0, .9]]
        d, n, f, r = measure(strengths)
        self.assertAlmostEqual(d, .4)
        self.assertAlmostEqual(f, .4)
        self.assertAlmostEqual(r, .4)
        self.assertEqual(n, 2)
        self.assertEqual(measure([x[:4] for x in strengths])[:2], (0., 1))

    def test_reject_duplicate_and_unpaired(self):
        row = dict(seed="1", profile="3/3/0/3", color="0", operation="2",
                   sources=",".join(["0"]*246))
        with self.assertRaises(AssertionError):
            audit([row, row], [REF], [1])
        with self.assertRaises(AssertionError):
            audit([row], [REF], [1])

    def test_selection_respects_single_factors_and_ties(self):
        self.assertEqual(len(set(GRID)), 320)
        stats = dict.fromkeys(GRID, (0, 0., 0.))
        stats[17, 7, 2, 6] = (1, 0., 0.)
        best = select(stats)
        self.assertEqual(best, {"joint": (17, 7, 2, 6), "gains": REF, "gate": REF,
                                "period": (3, 3, 0, 2), "base": REF})
