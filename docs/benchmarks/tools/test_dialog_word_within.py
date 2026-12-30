import unittest

import dialog_word_within as b


class WithinBatch(unittest.TestCase):
    def test_unchanged_timing_histogram_and_learning_set(self):
        for name, (sites, start) in b.ARMS.items():
            source = b.q.g.ARMS if name in b.LOCAL else b.q.ARMS
            self.assertEqual((sites, start), source[name])
            self.assertEqual((b.m.HALF * 2 + 1 - start) % len(sites.split(",")), 0)
        for arm, source in (("g012-late", b.q.g), ("both", b.q)):
            a, args, x, ids = b.prepare(16530, arm)
            c, opts, y, lines = source.prepare(16530, arm)
            self.assertEqual((a, x.vocab, ids), (c, y.vocab, lines))
            self.assertEqual(args[-3], "within")
            args[-3] = "choose"
            self.assertEqual(args, opts)
