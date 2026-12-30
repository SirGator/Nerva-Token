import unittest

import dialog_word_initial_time as x


class QuietStart(unittest.TestCase):
    def test_equal_costs_with_matched_means(self):
        for part, count in [("all", 3816), ("late", 1908)]:
            for tag in ("one", "edge", "range", "rare"):
                self.assertEqual(x.extra_ticks(f"{tag}-{part}"), count)
            for tag in ("three", "wide"):
                self.assertEqual(x.extra_ticks(f"{tag}-{part}"), 3 * count)
            for delays, start in x.ARMS.values():
                self.assertEqual((3817 - start) % len(delays), 0)
                self.assertEqual(x.m.HALF % len(delays), 0)

    def test_pure_timing_change(self):
        a, b, c, d = x.j.tail.prepare(16530, "finish")
        for arm, ints, start in [("rare-all", "0,0,3", "1"), ("wide-late", "0,1,2,3,4,8", "1909")]:
            seq, opts, code, indices = x.prepare(16530, arm)
            self.assertEqual((seq, code.vocab, indices), (a, c.vocab, d))
            self.assertEqual(opts, b + ["--quiet-start", ints, start])
        with self.assertRaises(ValueError):
            x.verify({"seeds": [16530], "arms": list(x.ARMS)})
