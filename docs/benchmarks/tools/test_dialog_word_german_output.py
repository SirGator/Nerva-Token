import unittest
from collections import Counter
from itertools import chain

import dialog_word_demo as demo
import dialog_word_german as g
import dialog_word_german_output as t


class GermanOutputTest(unittest.TestCase):
    def test_choice_without_spelling_and_same_prompt_order(self):
        for seed in g.b.SEEDS:
            panels = g.content(seed, "german")
            std = g.training(seed, "german", panels)
            for mode in ("initial-1", "short-2"):
                variant = t.content(seed, mode)
                seq = t.training(seed, mode, variant)
                self.assertEqual(len(std), len(seq))
                self.assertTrue(
                    all(
                        x.prompt == y.prompt and x.answer[0] == y.answer[0]
                        for x, y in zip(
                            chain.from_iterable(std), chain.from_iterable(seq), strict=True
                        )
                    )
                )
                self.assertEqual(
                    {q.answer for q in chain.from_iterable(seq)},
                    set(t.labels(t.ARMS[mode][0]).values()),
                )

    def test_focus_changes_exposure_only_in_second_half(self):
        items = g.content(16530, "german")
        base = g.training(16530, "german", items)
        seq = t.training(16530, "focus-1", items)
        self.assertEqual(seq[:2448], base[:2448])
        counts = Counter(chain.from_iterable(seq[2448:]))
        self.assertEqual(set(counts), set(chain.from_iterable(base)))
        self.assertEqual(len(seq), len(base))
        split = t.subgroups(items["train"], 16530, g.r.BALANCED)
        for k, blocks in split.items():
            n = 50 if k in ("same-first", "same-last") else 16
            self.assertTrue(all(counts[q] == n for q in chain.from_iterable(blocks)))
        self.assertEqual(t.settings(16530, "focus-1"), g.settings(16530, "german"))
        self.assertEqual(t.settings(16530, "focus-2"), g.settings(16530, "two"))

    def test_demo_cases_are_held_out_and_archived(self):
        for mode in demo.RUNS:
            _seq, opts, panels, probes, alphabet, record = demo.prepare(mode)
            answers = g.w.decode(record["observations"][-1], g.b.questions(panels), alphabet)
            self.assertEqual(int(opts[5]) + int(opts[-1]), 3)
            self.assertTrue(all(answers[q.prompt] == q.answer for q in probes[0]))
            if mode == "german":
                self.assertEqual({answers[q.prompt] for q in probes[1][2:6]}, {"heult."})
