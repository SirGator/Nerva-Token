import unittest

import dialog_word_delay_transfer as x


class OrderTransfer(unittest.TestCase):
    def test_matched_histories(self):
        rows = list(x.trials(16848))
        self.assertEqual(len(rows), 6 * 7 * 4 * 2)
        for (_, n, t), u, v, cmd in rows:
            a, b, c, w, *g = cmd.rstrip().split("\t")
            self.assertEqual((len(a) // 2, len(b) // 2, w), (t, t, "2"))
            self.assertEqual(bytes.fromhex(a + c).decode(), u)
            self.assertEqual(bytes.fromhex(b + c).decode(), v)
            self.assertEqual(v, u[1] + u[0] + u[2:])
            self.assertEqual(g, [] if not n else [f"2:{n}"] * 2)

    def test_strict_attribution_checks_every_mask_and_both_queries(self):
        a, b = x.y.x.A, x.y.x.B
        for bit, group in enumerate(x.GROUPS):
            rows = [[z if i & (1 << bit) else y for i in range(16)] for y, z in ((a, b), (b, a))]
            c = x.classify(rows)
            self.assertEqual((c["eligible"], c[group], c["mixed"]), (1, 1, 0))
            rows[1][3] = x.y.x.DOT
            c = x.classify(rows)
            self.assertEqual((c[group], c["mixed"], c[group + "-alone"]), (0, 1, 1))
            rows[0][15] = a
            self.assertFalse(x.classify(rows))
        with self.assertRaises(ValueError):
            x.classify([[a, b]])
