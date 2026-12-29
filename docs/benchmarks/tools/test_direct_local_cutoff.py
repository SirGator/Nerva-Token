"""The source cutoff is exactly one FP32 step above the midpoint."""
from direct_local_cutoff import ARMS, CUTOFF, check_setting, check_sign, current
import unittest


class Cutoff(unittest.TestCase):
    def test_strictly_positive_source(self):
        row = dict(source_bias="0", source_gain="0.5", source_cutoff="0.50000006")
        check_setting(row)
        check_setting(dict(row, source_cutoff=CUTOFF))
        for key, v in (("bias", 1), ("gain", -.5), ("cutoff", .5),
                       ("cutoff", "NaN"), ("cutoff", .500001)):
            with self.assertRaises(ValueError):
                check_setting({**row, "source_" + key: v})

    def test_current_magnitude_and_predictions_both_matter(self):
        row = dict(max_error=0, inhibitory=0, en=0., ip=0., ep=1.)
        row["in"] = 0.
        row.update({a+"_"+k: "0" for a in current.ACTIONS for k in ("loss", "hits", "changes")})
        for a in ARMS:
            check_sign(row, a)
        for k in ("en", "ip", "max_error", "drop_reversed_loss", "drop_en_changes", "drop_ip_hits"):
            with self.assertRaises(ValueError):
                check_sign({**row, k: 1e-10}, "both")
        for k in ("in", "inhibitory", "drop_i_loss", "stream_i_changes"):
            check_sign({**row, k: 1}, "both")
            for arm in ("prune-i", "refill-e"):
                with self.assertRaises(ValueError):
                    check_sign({**row, k: 1}, arm)
