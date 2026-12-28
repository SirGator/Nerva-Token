"""Ablations must share the same frozen network and teacher-forced targets."""
import unittest
from direct_local_current import ACTIONS, MASS, TASKS, cost, fraction, validate


class LocalCurrentTests(unittest.TestCase):
    def setUp(self):
        self.row = dict(scored=22, max_error=0, contacts=10691, inhibitory=981)
        self.row.update(dict.fromkeys(MASS, 0.))
        for a in ACTIONS:
            self.row.update({a+"_loss": 66., a+"_hits": 8, a+"_changes": 0})

    def test_decisions_are_paired(self):
        self.assertEqual(len(set(TASKS)), 24)
        validate(self.row, (10691, 981))
        for key, value in [("scored", 21), ("max_error", .00011), ("ip", -1.),
                           ("en", float("nan")), ("contacts", 10690), ("inhibitory", 980),
                           ("live_changes", 1), ("drop_en_hits", 10), ("drop_i_loss", 1.),
                           ("stream_i_loss", float("inf")), ("drop_reversed_changes", 23)]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate(dict(self.row, **{key: value}), (10691, 981))
        validate(dict(self.row, drop_ip_hits=9, drop_ip_changes=1), (10691, 981))

    def test_reversal_is_mass_weighted_and_loss_per_target(self):
        rows = [dict(self.row, ep=2., en=1.), dict(self.row, ep=2., en=5.)]
        self.assertEqual(fraction(rows, "en", "ep"), .6)
        self.assertEqual(cost(rows, "live"), 3.)


if __name__ == "__main__":
    unittest.main()
