import unittest

import dialog_word_delay_training as t


class DelayTraining(unittest.TestCase):
    def test_matched_computation_and_examples(self):
        seed = 16530
        for keys, mean in [
            (("one", "within", "outer", "near", "post", "second"), 1),
            (("four", "wide", "spread", "edge", "middle", "after"), 4),
        ]:
            for k in keys:
                self.assertEqual(t.budget(t.ARMS[k]), 2448 * 24 * mean)
        with self.assertRaises(ValueError):
            t.budget(("within", 2, (1, 2), 2))
        a, base, opts = t.plan(seed, "plain")
        for arm in ("one", "within", "spread", "after", "second"):
            g, s, o = t.plan(seed, arm)
            self.assertEqual((g, s, o[:-4]), (a, base, opts))
            self.assertTrue(set(t.ARMS[arm][2]).issubset(t.d.DELAYS))
        self.assertEqual(
            t.plan(seed, "within")[2][-4:], ["--input-pauses", "within", "0,2:1,2:2", "1"]
        )
        self.assertEqual(
            t.plan(seed, "post")[2][-4:], ["--input-pauses", "within", "0,3:1,3:2", "1"]
        )
