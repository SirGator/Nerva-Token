import unittest
from collections import Counter

import dialog_word_positions as x


class PositionTest(unittest.TestCase):
    def test_each_name_has_the_planned_amount_of_every_contrast(self):
        for arm, sizes in x.CONTRASTS.items():
            table = x.partners(16530, arm)
            self.assertEqual(len(table), 72)
            for a, items in table.items():
                counts = Counter()
                for b in items:
                    if b == a[:2] + a[4:] + a[2:4]:
                        counts[0] += 1
                    else:
                        (k,) = x.m.x.distance(a, b)
                        counts[k + 1] += 1
                self.assertEqual(tuple(counts[i] for i in range(4)), sizes)

    def test_input_and_target_counts_and_bare_locations(self):
        seq, opts, code, ids = x.tail.prepare(16530, "finish")
        counts = code.usage(seq)

        def bare(batches):
            return [q.prompt.startswith("Wie") for g in batches for q in g]

        for arm in x.ARMS:
            other, opt, v, idx = x.prepare(16530, arm)
            self.assertEqual((opt, v.vocab, idx), (opts, code.vocab, ids))
            self.assertEqual(seq[: x.m.HALF], other[: x.m.HALF])
            self.assertEqual(bare(other), bare(seq))
            self.assertEqual(v.usage(other), counts)
