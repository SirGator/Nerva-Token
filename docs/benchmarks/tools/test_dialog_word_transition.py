import unittest
from collections import Counter
from itertools import chain

import dialog_word_dynamics as dynamics
import dialog_word_extended as x
import dialog_word_focus as focus
import dialog_word_names as n
import dialog_word_transition as t


class TransferTests(unittest.TestCase):
    def test_controlled_exposure_in_review(self):
        for k in (1, 3, 5, 9):
            seq = focus.review(16530, k, "mixed")
            self.assertEqual(len(seq), 2448)
            self.assertEqual(
                sum(q.prompt[:2] == q.prompt[4:6][::-1] for q in chain.from_iterable(seq)),
                144 * 24 * k,
            )
        groups = [focus.review(16530, 3, arm) for arm in ("mixed", "front", "tail", "grouped")]
        self.assertTrue(
            all(
                Counter(chain.from_iterable(v)) == Counter(chain.from_iterable(groups[0]))
                for v in groups
            )
        )
        for mode in ("mixed", "unavailable"):
            with self.assertRaises(ValueError):
                focus.review(16530, 2 if mode == "mixed" else 3, mode)

    def test_questions_and_holdout(self):
        for marked in (True, False):
            all_q, values, eq = t.panel(16531, marked)
            self.assertEqual(len(values["train"]), 306)
            self.assertEqual(len(eq["train"]), 18)
            self.assertEqual(len(values["novel"]), 132)
            qs = t.b.questions(all_q)
            self.assertEqual(len({q.prompt for q in qs}), len(qs))
            for q in chain.from_iterable(values["novel"]):
                s = q.prompt.replace("|", "")
                self.assertEqual(q.answer, (s[2] if s[-2:] == s[:2] else s[5]) + ".")
            for q in chain.from_iterable(eq["novel"]):
                a, z = q.prompt.replace("|", "").split("?")
                self.assertEqual(q.answer, "1." if a == z else "2.")

    def test_transfer_matches_batches(self):
        seq = t.batches(16530, "warm")
        for arm in ("mixed", "joint", "late", "gradual"):
            self.assertEqual(Counter(t.batches(16530, arm)), Counter(seq))
        self.assertEqual(seq[2448:], n.batches(16530, "contrast"))

    def test_prespecified_comparisons(self):
        seed = 16668
        a = x.batches(seed, "A")
        self.assertEqual(a, t.batches(seed, "value"))
        self.assertEqual(x.batches(seed, "B"), x.batches(seed, "C")[:2448])
        for k in "CD":
            self.assertEqual(Counter(a), Counter(x.batches(seed, k)))
        for k in "EFG":
            self.assertEqual(a, x.batches(seed, k))
        self.assertEqual(x.settings(seed, "A"), t.settings(seed))
        self.assertEqual(x.settings(seed, "B"), dynamics.settings(seed, "one"))
        self.assertNotIn("--cell-gate", x.settings(seed, "G"))
        opts = x.settings(seed, "F")
        self.assertEqual(float(opts[opts.index("--writes") + 1]), 0)
