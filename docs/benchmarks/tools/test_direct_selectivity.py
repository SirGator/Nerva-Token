import unittest

import numpy as np

from direct_selectivity import contrast, diagonal, separation, winners, access


class SelectivityTests(unittest.TestCase):
    def test_removal_preserves_both_margins_and_requires_interaction(self):
        full = np.random.default_rng(42).standard_normal((12, 4, 109))
        additive = full - diagonal(full)
        np.testing.assert_allclose(contrast(additive), 0., atol=1e-14)
        for a, b in ((0, 1), (2, 3), (0, 2), (1, 3)):
            np.testing.assert_allclose(additive[:, a] + additive[:, b],
                                       full[:, a] + full[:, b], atol=1e-14)
        np.testing.assert_allclose(diagonal(full/3.) + diagonal(2.*full/3.),
                                   diagonal(full), atol=1e-14)
        np.testing.assert_array_equal(winners(np.array([[0., 1., 1.], [2., 0., 1.]])), [2, 0])

    def test_joint_gap_differs_from_transfer_and_from_a_large_contrast(self):
        # The two intervals overlap, but neither midpoint transfers.
        x = np.array([[10., 0., 0., 10.], [18., 8., 8., 18.]])[..., None]
        gap, transfer, joint = separation(x)
        np.testing.assert_array_equal(gap, 10.)
        self.assertFalse(transfer.any())
        self.assertEqual(joint.item(), 2.)
        np.testing.assert_array_equal(separation(-x)[2], joint)
        self.assertLess(separation(np.stack([x[0], -x[1]]))[2].item(), 0.)
        x = np.array([[0., 1., 1., 10.], [0., 1., 1., 10.]])[..., None]
        self.assertTrue((contrast(x) > 1).all())
        self.assertTrue((separation(x)[0] < 0.).all())

    def test_sources_with_two_contacts_cancel_before_counting_contributors(self):
        graph = dict(roles=np.array([2, 3, 2]), src=np.array([0, 0, 1]), dst=np.array([2, 3, 3]))
        states = np.zeros((2, 4, 2, 3))
        states[:, (0, 3), 0, 0] = 1.
        signals = np.zeros((2, 4, 3, 2))
        signals[:, (0, 3), :, 1] = [1., 1., -.5]
        for r in access({}, graph, states, signals, np.array([[2, 3, 3, 2]]*2)):
            self.assertEqual((r["connected"], r["connected_separating"]), (2, 1))
            self.assertEqual((r["contributors"], r["half"]), (1, 1))
            self.assertEqual(float(r["total"]), .25)
            self.assertEqual(float(r["absolute_selected"]), 0.)


if __name__ == "__main__":
    unittest.main()
