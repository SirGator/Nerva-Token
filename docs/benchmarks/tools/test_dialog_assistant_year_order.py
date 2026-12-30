import unittest

import dialog_assistant_year_order as y
from dialog_coverage import Port


class AdjacentTest(unittest.TestCase):
    def test_equal_content_and_time(self):
        q = y.b.t.Case("read-0", "read", "X1971!", "1971")
        ports = [Port(0, 0, b""), Port(0, 1, b"")] + [
            Port(2, 3, d.encode()) for d in "0123456789X!"
        ]
        lex = {p.text.decode(): i for i, p in enumerate(ports) if p.text}
        aa, bb, ab, ba = y.quadruple(q, 1, "12")
        self.assertEqual([x.answer for x in (aa, bb, ab, ba)], ["1111", "1221", "1121", "1211"])
        key = ("dev", 1, "12")
        pairs = [(key, aa, bb), (key, ab, ba)]
        idx = {word: [lex[c] for c in word] for word in y.s.queries(pairs)}
        self.assertEqual(y.check_encoding(idx, pairs, ports), [4])
        idx[ab.prompt][1] = lex["9"]
        self.assertRaises(ValueError, y.check_encoding, idx, pairs, ports)

    def test_content_only_cannot_select(self):
        first, second, order = y.effects(50, -30, 3, 3)
        self.assertEqual((first, second, order), (40, 40, 0))
        c, values = y.score(
            ((2, 1, 7, 0, 9), (3, 1, 7, 0, 9), (4, 2, 4, 0, 9), (4, 3, 0, 4, 9)), 2, 3, 5
        )
        self.assertEqual(values, (7, 7, 0))
        self.assertTrue(c["content"])
        self.assertTrue(c["repeated"])
        self.assertTrue(c["same"])
        self.assertFalse(c["both"])
        self.assertFalse(c["direction"])

    def test_score_orientation_and_reversal(self):
        a, b = (2, 1, 5, 0, 6), (3, 1, 5, 0, 6)
        c, x = y.score((a, b, a, b), 2, 3, 5)
        self.assertEqual(x, (10, 0, 10))
        self.assertTrue(c["direction"] and c["both"] and not c["back"])
        wrong_a, wrong_b = (3, 2, 0, 5, 6), (2, 2, 0, 5, 6)
        r, z = y.score((a, b, wrong_a, wrong_b), 2, 3, 5)
        self.assertEqual(z, (0, 10, -10))
        self.assertTrue(r["back"] and not r["direction"])
        self.assertRaises(ValueError, y.margin, (3, 1, 2, 0, 1), 2, 3, 5)


if __name__ == "__main__":
    unittest.main()
