import itertools
import unittest
from collections import Counter

import dialog_identifier_compound_return as c


class NameFeedback(unittest.TestCase):
    def test_matched_controls(self):
        for known in (True, False):
            for form in c.x.FORMATS:
                qs = list(c.x.test_items(known, form))
                values = [c.parts(q) for q in qs]
                self.assertEqual(
                    Counter(z for _, _, z in values), Counter({s: 24 for s in c.x.TOKENS})
                )
                for i in range(0, len(qs), 16):
                    self.assertEqual(len({v[2] for v in values[i : i + 16]}), 8)
                for (a, b, z), other in zip(values[::2], values[1::2], strict=True):
                    self.assertNotIn(z, (a, b))
                    self.assertEqual((b, a, z), other)
                for q in qs:
                    for required, left, right in c.probes(q):
                        self.assertEqual(
                            (left, right), tuple(required + t for t in q.name.split("_"))
                        )

    def test_margin_for_both_correct_orders(self):
        for numbers in itertools.product(range(-2, 3), repeat=4):
            context, repeat, bias, margin = c.decompose(*numbers)
            self.assertEqual(margin, min(-numbers[0], numbers[3]))
            self.assertEqual(context > repeat + abs(bias), numbers[0] < 0 and numbers[3] > 0)

    def test_pure_context_and_pure_repetition(self):
        panel = list(c.x.test_items(False, "late"))[:2]
        a, b, z = c.parts(panel[0])
        ports = {a: 5, b: 10, z: 12, "_": 6}
        left = (5, 1, 1.0, 0.0)
        right = (10, 2, 0.0, 1.0)
        reverse_left = (10, 1, 1.0, 0.0)
        reverse_right = (5, 2, 0.0, 1.0)

        def evaluate(forward, back):
            return c.analysis(iter([left, *forward, reverse_left, *back]), panel, ports, None)

        counts, terms = evaluate([right] * 3, [reverse_right] * 3)
        self.assertEqual(terms, (1, 0, 0, 1))
        self.assertEqual(counts["paired"], 1)
        self.assertEqual(counts["invariant"], 1)
        other = (12, 2, -1.0, -1.0)
        counts, terms = evaluate([left, right, other], [reverse_left, reverse_right, other])
        self.assertEqual(terms, (0, 1, 0, -1))
        self.assertEqual(counts["repeated"], 2)
        self.assertEqual(counts["follows"], 2)
        self.assertEqual(counts["paired"], 0)
        with self.assertRaises(ValueError):
            c.analysis(iter([left] * 8), panel, ports, [{"ids": [9, 6]}, {"ids": [10, 6]}])
