import unittest
from collections import Counter
from itertools import chain

import dialog_roles as r
import dialog_word_binding as b
import dialog_word_interactions as z
import dialog_word_names as n
import dialog_word_reversal as rev


class NewSpellingsTest(unittest.TestCase):
    def test_no_novel_name_in_training(self):
        for seed in b.SEEDS:
            source = n.names(seed, r.BALANCED)
            held = n.names(seed, r.HELD)
            self.assertTrue(set(source).isdisjoint(held))
            for arm in n.ARMS:
                groups = n.panels(seed, arm)
                rows = b.questions(groups)
                self.assertEqual(len({q.prompt for q in rows}), (18 * 17 + 12 * 11) * 8)
                for k, words in (("train", source), ("novel", held)):
                    for q in chain.from_iterable(groups[k]):
                        self.assertIn(q.prompt[:2], words)
                        self.assertIn(q.prompt.replace("|", "")[3:5], words)
                        if arm != "ordinal":
                            self.assertIn(q.prompt[-2:], words)
            part = rev.strata(n.panels(seed, "normal"), seed, "novel")
            self.assertEqual(
                {k: len(v) for k, v in part.items()},
                {"same-first": 12, "same-last": 12, "reverse": 12, "different": 96},
            )

    def test_assignments_depend_on_both_letters(self):
        for bar in ("", "|"):
            for mark in ("", "?"):
                group = n.make_group("AB", "BA", bar, mark, "bind")
                self.assertEqual(group[2].prompt, "AB1" + bar + "BA2" + mark + "AB")
                self.assertEqual(group[3].prompt, "AB1" + bar + "BA2" + mark + "BA")
                self.assertEqual((group[2].answer, group[3].answer), ("1.", "2."))
        self.assertEqual(n.relation("AB", "BC"), "different")
        self.assertEqual(n.relation("AB", "BA"), "reverse")
        with self.assertRaises(ValueError):
            n.relation("AA", "AA")

    def test_reordered_contrast_batches_have_identical_contents(self):
        self.assertEqual(
            Counter(n.batches(16530, "contrast")), Counter(n.batches(16530, "shuffled"))
        )
        base = Counter(rev.batches(16530, "early"))
        for arm in ("mixed-first", "mixed-all", "late"):
            self.assertEqual(Counter(rev.batches(16530, arm)), base)
        seq = rev.batches(16530, "early")
        for q in chain.from_iterable(seq[:612]):
            self.assertEqual(q.prompt[:2], q.prompt[4:6][::-1])
            self.assertNotEqual(q.prompt[2], q.prompt[6])


class InteractionTest(unittest.TestCase):
    def test_correct_differences_do_not_suffice_for_all_port_winners(self):
        g = b.block("bind", "A", "B")
        rows = [[".", 1, 0] if q.answer == "1." else [".", 0, 1] for q in g]
        h, d, m = z.evaluate([g], [rows])
        self.assertEqual((d, m), ([4], [1]))
        self.assertEqual((h["other"], h["all_conflict"], h["full"]), (8, 0, 0))
        for row, q in zip(rows, g, strict=True):
            row[0] = q.answer[0]
        h, d, m = z.evaluate([g], [rows])
        self.assertEqual((h["correct"], h["full"]), (8, 1))
        rows[0][0] = "2"
        with self.assertRaises(ValueError):
            z.evaluate([g], [rows])

    def test_additive_offsets_and_large_interactions(self):
        self.assertEqual(z.interaction([4, 7, 5, 8]), 0)
        self.assertEqual(z.interaction([11, 1, 1, 11]), 20)
        line = "13 " + "0 " * 6 + "2 2 0 0 0"
        self.assertEqual(z.observation(line), ["2", 2.0, 2.0])
        for bad in (line.replace("13", "12"), line + " 0", line.replace("2", "nan")):
            with self.assertRaises(ValueError):
                z.observation(bad)


if __name__ == "__main__":
    unittest.main()
