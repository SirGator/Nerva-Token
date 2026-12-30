import unittest

import dialog_word_serial_separate as s


class SeparateTest(unittest.TestCase):
    def test_only_loss_kind_changes(self):
        for suffix in ("", "-full"):
            x, wait = s.settings(17035, "joint" + suffix)
            y, w = s.settings(17035, "separate" + suffix)
            self.assertEqual(wait, w)
            self.assertEqual(x[:-1], y[:-1])
            self.assertEqual((x[-1], y[-1]), ("assignment", "separate"))

    def test_exact_costs(self):
        plan = s.c.program(17035, s.c.h.partitions(17035))
        for cap, n in ((2, 9600), (3, 52800)):
            self.assertEqual(sum(s.count(b, cap) for b in plan), n)
        row = {"update": 6000, "targets": 504000, "interval_mass": 556800}
        s.check_mass({"curve": [row]}, plan, "joint-full")
        row["interval_mass"] += 1
        self.assertRaises(ValueError, s.check_mass, {"curve": [row]}, plan, "separate-full")

    def test_baseline_requires_unchanged_intermediate_graphs(self):
        obs = {"sha256": "one", "outputs": "ABC."}
        ref = {"seed": 0, "final": "x", "train": "y", "plan": "z", "observations": [obs]}
        s.reproduced(ref, ref)
        for k in ("sha256", "outputs"):
            self.assertRaises(
                ValueError, s.reproduced, dict(ref, observations=[dict(obs, **{k: "changed"})]), ref
            )


if __name__ == "__main__":
    unittest.main()
