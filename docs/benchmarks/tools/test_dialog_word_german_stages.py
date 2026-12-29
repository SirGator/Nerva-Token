import unittest
from collections import Counter
from itertools import chain

import dialog_word_german_stages as s


class VerbStages(unittest.TestCase):
    def test_unrestricted_output_and_learning_stages(self):
        seed = 16530
        items = s.content(seed, "late-1")
        ref = s.training(seed, "late-1", items)
        answer = {q.prompt: q.answer for q in chain.from_iterable(items["train"])}
        for key in s.LENGTHS:
            arm = f"{key}-1"
            batches = s.training(seed, arm, items)
            self.assertEqual(batches[:2448], ref[:2448])
            self.assertEqual(len(batches), 4896)
            self.assertEqual(sum(len(q.answer) for q in chain.from_iterable(batches)), 264384)
            self.assertTrue(
                all(answer[q.prompt].startswith(q.answer) for q in chain.from_iterable(batches))
            )
            self.assertEqual(
                {q.answer for q in chain.from_iterable(s.g.panel(items)["novel"])},
                set(s.g.VERB.values()),
            )
            if key != "steps":
                self.assertEqual(Counter(batches), Counter(ref))
            if key != "late":
                self.assertNotEqual(batches, ref)
        self.assertEqual(s.settings(seed, "late-1"), s.g.settings(seed, "german"))
        self.assertEqual(s.settings(seed, "late-2"), s.g.settings(seed, "two"))
