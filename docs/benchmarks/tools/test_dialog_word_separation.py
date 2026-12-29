import unittest
from collections import Counter

import dialog_word_names as n
import dialog_word_separation as s


class PairedTrajectories(unittest.TestCase):
    def test_swapping_changes_the_required_output_without_changing_the_question(self):
        for seed in s.b.SEEDS:
            labels = {q.prompt: q.answer for q in s.b.questions(n.panels(seed, "contrast"))}
            counts = Counter()
            for a, z, p, q, wait in s.pairs(seed):
                self.assertEqual(len(p), len(q))
                if wait:
                    counts[n.relation(a, z)] += 1
                    self.assertEqual(p[-3:], q[-3:])
                    self.assertNotEqual(labels[p], labels[q])
                    self.assertEqual(p[2:4] + p[6:8], q[2:4] + q[6:8])
            self.assertEqual(
                counts, {"reverse": 24, "same-first": 24, "same-last": 24, "different": 192}
            )

    def test_reject_short_extra_nonfinite_and_misaligned_archives(self):
        rows = [f"{2 * len(p) + t} 11 0 32 0.3 11 0.1 945 0.4" for _, _, p, _, t in s.pairs(16530)]
        self.assertEqual(s.parse(16530, rows), [[0.0, 0.3, 0.1, 0.4]] * 660)
        for bad in [rows[:-1], rows + rows[:1], rows[::-1]]:
            with self.assertRaises(ValueError):
                s.parse(16530, bad)
        for v in ("11 nan", "11 inf", "11 -1", "12 0"):
            with self.assertRaises(ValueError):
                s.parse(16530, [rows[0].replace("11 0 ", v + " "), *rows[1:]])
