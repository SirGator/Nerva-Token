import unittest

import dialog_word_clock_transfer as x
import dialog_word_suffix as tail


class ClockTest(unittest.TestCase):
    def test_compare_order_and_gaps_separately(self):
        _, _, code, _ = tail.prepare(16530, "finish")
        rows = list(x.comparisons(16530, code))
        self.assertEqual(len(rows), 96 * 12)
        for stage, kind, _, _, left, right, ticks, row in rows:
            a, b, c, w, i, j = row.strip().split("\t")
            self.assertEqual((left[0] == right[0], a == b), (kind.startswith("time"),) * 2)
            self.assertEqual((left[1] == right[1], i == j), (kind.startswith("order"),) * 2)
            self.assertEqual(ticks, len(code.encode(bytes.fromhex(a + c).decode())) + 1 + int(w))
            self.assertTrue({int(i), int(j)}.issubset({3, 5}))
            self.assertIn(stage, x.STAGES)

    def test_timing_effect_in_the_core(self):
        y, n = 4, 6
        ok = [n if m & 1 else y for m in range(16)]
        lost = [n] * 16
        ans = x.segment(y, n, [ok, lost, [n if m & 2 else y for m in range(16)], lost])
        self.assertEqual(ans["lost"], 1)
        self.assertEqual(ans[0, "only_inputs"], 1)
        self.assertEqual(ans["recover", 13], 1)
        self.assertEqual(ans["recover", 14], 0)
        self.assertEqual(ans["new_any"], 0)
        with self.assertRaises(ValueError):
            x.segment(y, n, [ok, lost, lost, lost])
