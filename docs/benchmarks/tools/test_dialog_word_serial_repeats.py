import unittest
from collections import Counter
from itertools import chain

import dialog_word_serial_repeats as h


class RepeatedLettersTest(unittest.TestCase):
    def test_isolated_position_of_duplication(self):
        seed = h.s.SEEDS.start
        g = h.partitions(seed)
        ref = h.s.batches(seed, "mixed", h.s.panel(seed))
        summary = None
        for arm in h.KINDS:
            plan = h.batches(seed, arm, g)
            changed = [(a, b) for a, b in zip(ref, plan, strict=True) if a != b]
            self.assertEqual(len(changed), 300)
            before, after = zip(*changed, strict=True)

            def freq(rows):
                return Counter(
                    (i, c) for q in chain.from_iterable(rows) for i, c in enumerate(q.answer)
                )

            self.assertEqual(freq(before), freq(after))
            self.assertEqual(len(set(chain.from_iterable(after))), 90 if arm == "balanced" else 30)
            self.assertTrue(all(len(set(q.answer[:-1])) == 2 for q in chain.from_iterable(after)))
            if arm != "balanced":
                i, j = ((0, 1), (0, 2), (1, 2))[h.KINDS.index(arm)]
                self.assertTrue(all(q.answer[i] == q.answer[j] for q in chain.from_iterable(after)))
                words = ["".join(dict.fromkeys(q.answer)) for q in chain.from_iterable(after)]
                if summary is None:
                    summary = words
                self.assertEqual(words, summary)

    def test_new_words_do_not_appear_in_any_plan(self):
        for seed in h.s.SEEDS:
            g = h.partitions(seed)
            panel = h.pool(g)
            q = h.b.questions(panel)
            self.assertEqual(len(set(q)), 612)
            self.assertEqual(len(q), 612)
            self.assertEqual(
                len(
                    set(chain.from_iterable(panel["novel"]))
                    & set(chain.from_iterable(panel["train"]))
                ),
                0,
            )
            for k in h.KINDS:
                self.assertLessEqual(
                    set(chain.from_iterable(h.batches(seed, k, g))),
                    set(chain.from_iterable(panel["train"])),
                )


if __name__ == "__main__":
    unittest.main()
