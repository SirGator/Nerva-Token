import unittest

import dialog_word_delay_scores as x


class DelayScores(unittest.TestCase):
    def test_strict_vs_sign_vs_rank_and_reversal(self):
        groups = x.d.e.panel(16608)["novel"]

        def scores(sign, offset, dot):
            y = {}
            for group in groups:
                for q in group:
                    v = [-5.0] * len(x.w.SYMBOLS)
                    v[x.A] = offset + (1 if q.answer == "1." else -1) * sign
                    v[x.B] = 0.0
                    v[x.DOT] = dot
                    y[q.prompt] = v
            return x.panel(groups, y)

        ordinary, gaps = scores(1, 0, -1)
        self.assertEqual((ordinary["strict"], ordinary["rank"], ordinary["ordered"]), (12, 12, 6))
        self.assertEqual(gaps, [1.0] * 6)
        hidden, _ = scores(1, 0, 9)
        self.assertEqual(
            (hidden["strict"], hidden["sign"], hidden["rank"], hidden["dot"]), (0, 12, 12, 144)
        )
        bias, _ = scores(1, 3, 9)
        self.assertEqual(
            (bias["sign"], bias["rank"], bias["ordered"], bias["separate"]), (0, 12, 0, 6)
        )
        inv, gaps = scores(-1, 0, 9)
        self.assertEqual((inv["negative"], inv["opposite"], inv["robust"]), (6, 6, 0))
        self.assertEqual(gaps, [-1.0] * 6)
        flat, _ = scores(0, 0, 9)
        self.assertEqual(
            (flat["negative"], flat["positive"], flat["separate"], flat["opposite"]), (0, 0, 0, 0)
        )

    def test_reversal_requires_more_than_a_shift(self):
        before = x.contrast((5, 1, 1, 5))
        after = x.contrast((2, 8, 8, 2))
        shift = x.contrast((6, 2, 2, 6))
        self.assertEqual(x.reversals([before, before], [after, shift]), [(5, 3)])
        with self.assertRaises(ValueError):
            x.reversals([before], [(-1, -2, 8)])

    def test_bad_scores_are_rejected(self):
        for v in ([0] * 10, [1] * 10 + [float("nan")]):
            with self.assertRaises(ValueError):
                x.finite(v)
