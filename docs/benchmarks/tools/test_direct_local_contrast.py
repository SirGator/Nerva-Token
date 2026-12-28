"""Small exact checks for the within-graph contrast calculation."""
import unittest

import numpy as np

from direct_local_contrast import decomposition


class TestWordContrasts(unittest.TestCase):
    def test_main_effects_and_pure_interactions(self):
        for seed, shift in [(0, 0), (1, 3)]:
            # At tick 1, each verb has effect +7 for its own animal and -1
            # otherwise. Tick 2 depends on the modal alone. At tick 3,
            # the correct verb changes sign with the held-out combination.
            values = np.zeros((8, 4, 7, 21))
            for i in range(8):
                col = 8 + (i + shift) % 8
                values[i, :, 1, col] = 7
                values[:, (seed+i) % 4, 2, col] = -7
            effects = decomposition(values, seed, shift)
            np.testing.assert_allclose(effects[:5, 1], [0, 7, 0, 0, 7])
            np.testing.assert_allclose(effects[:5, 2], [0, 0, -6, 0, -6])
            self.assertEqual(list(effects[5:, 1]), [24, 8])
            # Subtract both marginal means and add back the grand mean.
            mixed = values[..., 1, :] * values[..., 2, :]
            values[..., 3, :] = (mixed - mixed.mean(axis=1, keepdims=True)
                                 - mixed.mean(axis=0, keepdims=True) + mixed.mean(axis=(0, 1)))
            effects = decomposition(values, seed, shift)
            np.testing.assert_allclose(effects[:3, 3], 0, atol=1e-12)
            self.assertLess(effects[3, 3], 0)
            self.assertAlmostEqual(effects[3, 3], effects[4, 3])

    def test_competing_output_and_ties_do_not_count(self):
        values = np.zeros((8, 4, 7, 21))
        for i in range(8):
            values[i, :, :, 8+i] = 1
        values[:, :, 1, 20] = 1
        values[:, :, 2, 20] = 2
        scores = decomposition(values, 0, 0)
        np.testing.assert_equal(scores[5:, 1:3], 0)
        np.testing.assert_equal(scores[5:, 0], [24, 8])
        values[0, 0, 0, 0] = 1
        with self.assertRaises(AssertionError):
            decomposition(values, 0, 0)


if __name__ == "__main__":
    unittest.main()
