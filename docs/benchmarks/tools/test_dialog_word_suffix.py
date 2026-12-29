import unittest
from collections import Counter
from itertools import chain

import dialog_word_suffix as x


class SuffixTest(unittest.TestCase):
    def test_examples_are_reassigned_without_changing_token_exposure(self):
        ref = {}
        original, _, code, _ = x.m.prepare(16530, "order")
        usage = code.usage(original)
        bare = [q.prompt.startswith("Wie") for q in chain.from_iterable(original)]
        for arm in x.ARMS:
            seq, opts, observed, idx = x.prepare(16530, arm)
            self.assertEqual(len(seq), 3816)
            self.assertEqual(observed.vocab, code.vocab)
            self.assertEqual(len(idx.splitlines()), 144)
            self.assertEqual(code.usage(seq), usage)
            if arm in ("start", "finish", "mix", "shuffle"):
                self.assertEqual(ref.setdefault("ordered", Counter(seq)), Counter(seq))
            else:
                self.assertEqual(
                    bare, [q.prompt.startswith("Wie") for q in chain.from_iterable(seq)]
                )
            if arm in ("only", "fast", "two"):
                self.assertEqual(ref.setdefault("only", seq), seq)
            self.assertEqual(int(opts[5]), 2 if arm == "two" else 1)

    def test_exclusive_negative_is_a_swap_of_the_last_two(self):
        seq, _, _, _ = x.prepare(16530, "only")
        negative = 0
        for batch in seq:
            for q in batch:
                if q.prompt.startswith("Wie"):
                    self.assertEqual(q.answer, "?.")
                    continue
                a = q.prompt.split(" ")[1]
                b = q.prompt.split(" ")[-1][:-1]
                if q.answer == "?.":
                    self.assertEqual(a[:2] + a[4:] + a[2:4], b)
                    negative += 1
                else:
                    self.assertEqual(a, b)
        self.assertEqual(negative, 26712)
