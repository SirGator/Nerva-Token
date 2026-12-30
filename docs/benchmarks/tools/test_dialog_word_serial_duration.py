import unittest

import dialog_word_serial_duration as d


class DurationTest(unittest.TestCase):
    def test_only_extend_the_final_phase(self):
        for arm in d.ARMS:
            before, wait = (
                d.c.settings(17035, "plain") if arm == "plain" else d.m.settings(17035, arm)
            )
            after, gap = d.settings(17035, arm)
            self.assertEqual(wait, gap)
            self.assertEqual(before[0], "4")
            self.assertEqual(after, ["12", *before[1:], "--phase-ends", "1500", "3000"])

    def test_prefix_rejects_changed_answers_or_exports(self):
        v = {"sha256": "one", "outputs": "ABC."}
        r = {"seed": 17035, "arm": "plain", "observations": [v] * 4}
        q = dict(r, observations=[v] * 12)
        d.prefix(q, r)
        for k in ("sha256", "outputs"):
            a = dict(q, observations=[v, v, v, dict(v, **{k: "wrong"})] + [v] * 8)
            self.assertRaises(ValueError, d.prefix, a, r)
        self.assertRaises(ValueError, d.prefix, dict(q, seed=17034), r)

    def test_mass_covers_the_entire_extension(self):
        seed = 17035
        batches = d.c.program(seed, d.c.h.partitions(seed)) * 3
        row = {
            "update": 18000,
            "interval_mass": 3 * (504000 + 4 * 9600),
            "targets": 3 * 504000,
            "train_objective": 0,
        }
        d.c.check_mass({"curve": [row]}, batches, "outer", repeats=3)
        self.assertRaises(ValueError, d.c.check_mass, {"curve": [row]}, batches, "outer")


if __name__ == "__main__":
    unittest.main()
