import unittest
from copy import deepcopy

import dialog_word_rule_replay as u


class ReplayTest(unittest.TestCase):
    def test_compare_every_epoch_trajectory_and_frozen_stream(self):
        original = u.r.read(u.ORIGINAL)["runs"][0]
        self.assertTrue(u.identical(original, original))
        other = deepcopy(original)
        other["curve"][0]["seconds"] = "100"
        self.assertTrue(u.identical(original, other))
        for field in ("sha256", "bytes", "ids", "questions"):
            changed = deepcopy(original)
            changed["observations"][1][field] = None
            self.assertFalse(u.identical(original, changed))
        for field in ("inputs", "records"):
            changed = deepcopy(original)
            changed["stream"][field] = None
            self.assertFalse(u.identical(original, changed))
        other["curve"][0]["update"] = "0"
        self.assertFalse(u.identical(original, other))

    def test_known_comparisons_and_same_resampling_unit(self):
        self.assertTrue(set(u.SEEDS).isdisjoint(u.t.SEEDS))
        self.assertEqual(len(set(u.SEEDS) | set(u.t.SEEDS)), 40)
        self.assertEqual(u.bootstrap([6] * 4, n=200), (24, 24))
        self.assertEqual(u.bootstrap([-7] * 9, n=200), (-63, -63))
        self.assertEqual(u.bootstrap([1, -1], n=200), (-2, 2))
        self.assertEqual(u.bootstrap([-1, 1, 7], n=500), u.bootstrap([-1, 1, 7], n=500))
