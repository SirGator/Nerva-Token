import unittest

import dialog_word_baseline as b
import dialog_word_suffix as tail


class RestTest(unittest.TestCase):
    def test_solved_pairs_must_persist_with_the_same_query(self):
        def row(a, b):
            return {"natural": (0, a), "delay": (0, b)}

        ok = row(True, True)
        rows = [ok, ok, row(False, True), row(True, False)]
        self.assertEqual(b.o.stable(rows, ["natural"]), (1, 0))
        self.assertEqual(b.o.stable(rows, ["delay"]), (1, 0))
        self.assertEqual(b.o.stable(rows, ["natural", "delay"]), (0, 0))
        self.assertEqual(b.o.stable([ok] * 4, ["natural", "delay"]), (2, 1))
        with self.assertRaises(ValueError):
            b.o.stable(rows[:3], ["natural"])

    def test_stronger_earlier_pulse_need_not_mean_an_increasing_response(self):
        before, after, contrast = b.decompose(0.5, 0.375, 0.25)
        self.assertEqual((before, after, contrast), (0.25, -0.125, 0.125))
        self.assertEqual(contrast, before + after)
        self.assertEqual(b.decompose(0.5, 0.375, 0.5), (0, -0.125, -0.125))

    def test_initial_quiet_does_not_change_within_word_tokenization(self):
        _, _, code, _ = tail.prepare(16530, "finish")
        for row in b.o.rhythm.panel(16530):
            ids = code.encode(row[2])
            for kind, left, n, right in b.o.before(row):
                self.assertEqual(ids, code.encode(left) + code.encode(right))
                if kind.startswith("gap-"):
                    self.assertEqual(n, 1)
                    self.assertEqual(
                        len(code.encode(left)), {3: 1, 4: 2, 6: 3, 8: 4, 10: 5}[len(left)]
                    )
                elif kind.startswith("quiet-"):
                    self.assertEqual(left, "")
                    self.assertEqual(n, int(kind.split("-")[1]))
                    self.assertTrue({n + 2, n + 3}.issubset(b.QUIET))
                else:
                    self.assertEqual((kind, n), ("natural", 0))
