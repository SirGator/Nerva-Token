"""Audit matched contact histories without a corpus or GPU."""
import unittest
from direct_local_books import STEPS, TEST, compare_contacts, decision, decode, lib, plan, validate


class BookGrowthTests(unittest.TestCase):
    def setUp(self):
        self.arms = ["local", "random"]
        self.rows = [dict(seed=16410, arm=arm, receiver=i, offset="0", contacts="1:270:E:0.1,80:274:I:0.5")
                     for arm in self.arms for i in range(135, 270)]
        self.runs = {(arm, 16410): {0: dict(edges=21200 + 2 * 135)} for arm in self.arms}

    def test_schedule_and_heldout_books(self):
        self.assertEqual(len(plan(None)[0]), 5)
        self.assertEqual(plan("structure")[0], ("structure", "random-reset", "fixed"))
        self.assertTrue(set(TEST).isdisjoint(lib.TRAIN + lib.VALID + lib.TEST))
        self.assertTrue(set(plan(None)[1]).isdisjoint(plan("local")[1]))
        self.assertTrue(decision([.03] * 4 + [-.01], [.01] * 3 + [-.02]))
        self.assertFalse(decision([.019] * 5, [.019] * 4))
        self.assertFalse(decision([.05] * 5, [.1, .1, 0., 0.]))

    def test_sign_order_timing_and_identity(self):
        self.rows[0]["contacts"] = "1:271:E:0.2,80:279:I:0.3"
        self.assertEqual(compare_contacts(self.rows, self.runs)["local", 16410], (270, 2, 2, 135, 270))
        for bad in ["2:270:E:0.1,80:274:I:0.5", "1:274:I:0.1,80:270:E:0.5", "1:270:E:0.1", ""]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                compare_contacts([dict(self.rows[0], contacts=bad)] + self.rows[1:], self.runs)
        with self.assertRaises(ValueError):
            compare_contacts(self.rows[:-1], self.runs)

    def test_contact_limits(self):
        self.assertEqual(decode(dict(offset="0", contacts="")), (0, []))
        for bad in ["0:270:E:0", "1:271:I:0.1", "1:270:E:0.1,2:270:E:0.1", "1:526:E:0", "2:270:E:nan"]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                decode(dict(offset="0", contacts=bad))

    def test_fixed_curve_constraints(self):
        rows = [dict(arm="fixed", seed=16410, stage="validation", book=b, cells=526, k=2, scale="loop",
                     strategy="interleaved", unique=16384, updates=k, train_targets=k*352, local_steps=0,
                     phase="Development" if k <= 256 else "Consolidation" if k <= 512 else "FineTuning",
                     growth_seconds=0, train_seconds=k, elapsed_seconds=1200, edges=32000,
                     nll=4., scored=5632, hits=400, samples=1, peak_rss_kib=1, sampled_peak_mib=1,
                     backend="cuda", model_bytes=1, sha256="aa"*32) for k in STEPS for b in lib.VALID]
        validate(rows, ["fixed"], [16410], False)
        for key, wrong in (("train_targets", 12000), ("growth_seconds", 8), ("book", 205),
                           ("stage", "no-write"), ("edges", 31999), ("nll", "nan")):
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate(rows[:-1] + [dict(rows[-1], **{key: wrong})], ["fixed"], [16410], False)


if __name__ == "__main__":
    unittest.main()
