import unittest
from collections import Counter
from itertools import product

import dialog_word_turns as x


class MultiTurn(unittest.TestCase):
    def test_training_content_and_answers_are_balanced_at_every_step(self):
        src = x.d.check.v.batches(16530, "near")
        dst = x.batches(16530)
        expected = {y: 3 for y in product(("1.", "2."), repeat=2)}
        for a, b in zip(src, dst, strict=True):
            self.assertEqual(Counter(a), Counter(b))
            counts = Counter((q.answer, r.answer) for q, r in zip(b[::2], b[1::2], strict=True))
            self.assertEqual(counts, expected)
        with self.assertRaises(ValueError):
            x.pair(src[0][1:], 16530, 0)

    def test_every_prior_is_novel_and_state_is_carried_only_to_second_question(self):
        seed = 16530
        episodes = x.pairs(seed)
        self.assertEqual(len(set(episodes)), 3456)
        known = {q.prompt for q in x.b.questions({"train": x.d.e.panel(seed)["train"]})}
        lines = x.panel(seed).splitlines()
        for (a, b), first, second in zip(episodes, lines[::2], lines[1::2], strict=True):
            self.assertTrue({a.prompt, b.prompt}.isdisjoint(known))
            self.assertNotIn("carry", first)
            self.assertIn("carry", second)

    def test_conjunction_requires_success_after_each_first_reply(self):
        seed = 16530
        sets = x.d.e.panel(seed)["novel"]
        base = {q.prompt: q.answer for g in sets for q in g}
        rows = [((a, q), (a.answer, q.answer)) for a, q in x.pairs(seed)]
        stats = x.summarize(sets, base, rows)
        self.assertEqual(stats["both"], 3456)
        self.assertEqual(stats["always"], 12)
        _, (a, b) = rows[0]
        rows[0] = (rows[0][0], (a, ".."))
        stats = x.summarize(sets, base, rows)
        self.assertEqual(stats["always"], 11)
        self.assertEqual(stats["second-complete"], 287)
        self.assertEqual(stats["both"], 3455)
        rows[0] = (rows[0][0], ("..", b))
        with self.assertRaises(ValueError):
            x.summarize(sets, base, rows)
        with self.assertRaises(ValueError):
            x.summarize(sets, base, rows[1:])
