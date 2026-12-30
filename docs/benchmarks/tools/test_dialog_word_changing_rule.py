import unittest
from collections import Counter
from itertools import chain

import dialog_word_rule_practice as t

u, s = t.u, t.s
SEED = 16530


class ChangingRule(unittest.TestCase):
    def test_latest_cue_governs_current_and_later_answers(self):
        names = ("AA", "AB", "CD", "BD", "FA")
        worked = u.turns(names, (0, 2, 4), (0, 1, 0))
        self.assertEqual([q.prompt for q in worked], ["1AA?", "AB?", "2CD?", "BD?", "1FA?"])
        self.assertEqual([q.answer for q in worked], ["A.", "A.", "D.", "D.", "F."])
        for at in ((), (1,), (0, 0), (0, 3, 2), (0, 5)):
            with self.assertRaises(ValueError):
                u.turns(names, at, (0,) * len(at))

    def test_balanced_training_and_counterfactuals(self):
        novel = set(s.n.names(SEED, s.r.HELD))
        for mode in u.PLANS:
            seq = u.batches(SEED, mode, 30)
            self.assertEqual(len(seq), 30)
            for batch in seq:
                self.assertEqual(len(batch), 24)
                for j in range(6):
                    col = batch[j::6]
                    word = col[0].prompt[-3:-1]
                    self.assertNotIn(word, novel)
                    self.assertEqual({q.prompt[-3:-1] for q in col}, {word})
                    self.assertEqual(Counter(q.answer[0] for q in col), Counter(word * 2))
            if mode == "variable":
                self.assertEqual(
                    Counter(u.lesson(mode, j, SEED)[0][-1] for j in range(30)),
                    Counter({j: 6 for j in range(1, 6)}),
                )
        for j in range(30):
            _, choices = u.lesson("three", j, SEED)
            for a, b in ((0, 1), (1, 2), (0, 2)):
                self.assertEqual({(p[a], p[b]) for p in choices}, set(u.POLICIES))

    def test_shuffled_batches_have_same_trajectories(self):
        for tag in t.TAGS:
            n = t.width(tag)
            seq = t.batches(SEED, (tag, "mixed"), 12)
            for plan in ("hold-first", "switch-first", "alternate"):
                other = t.batches(SEED, (tag, plan), 12)
                self.assertEqual(Counter(seq), Counter(other))
                self.assertEqual(len(other), 12)
                self.assertEqual(
                    [sum(len(q.prompt) == 4 for q in row) * n // 24 for row in other],
                    {
                        "hold-first": [1] * 6 + [2] * 6,
                        "switch-first": [2] * 6 + [1] * 6,
                        "alternate": [1, 2] * 6,
                    }[plan],
                )
            for plan in t.PLANS:
                train = t.batches(SEED, (tag, plan), 12)
                self.assertEqual(len(train), 12)
                self.assertEqual({len(g) for g in train}, {24})
                self.assertEqual(
                    {q.prompt[-3:-1] for q in chain.from_iterable(train)},
                    set(s.n.names(SEED, s.r.BALANCED)),
                )
        self.assertEqual(u.batches(SEED, "once", 12), t.batches(SEED, ("short", "single"), 12))
        for a, b in zip(
            u.batches(SEED, "variable", 12), t.batches(SEED, ("short", "paired"), 12), strict=True
        ):
            self.assertEqual(
                Counter(a[i : i + 6] for i in range(0, 24, 6)),
                Counter(b[i : i + 6] for i in range(0, 24, 6)),
            )
            self.assertNotEqual(a, b)

    def test_no_teacher_or_premature_reset_and_correct_clocks(self):
        panel = list(u.cases(SEED, (0, 3)))
        self.assertEqual(
            Counter((a, b) for a, b, *_ in panel),
            Counter({("neutral", 0): 72, ("neutral", 3): 72, ("triple", 0): 36}),
        )
        clocks = iter(u.clocks(panel, 2, 1))
        lines = iter(u.requests(panel))
        for kind, _, words, at, choices in panel:
            first = None
            for p in choices:
                seq = u.turns(words, at, p)
                if kind == "neutral":
                    prefix = [q.answer for q in seq[:-1]]
                    if first is None:
                        first = prefix
                    self.assertEqual(first, prefix)
                    self.assertNotEqual(words[-1][0], words[-1][1])
                time = 0
                for j, q in enumerate(seq):
                    self.assertEqual(
                        next(lines).rstrip("\n").split("\t"),
                        ["", "0", "intact", q.prompt.encode().hex(), "generate=2"]
                        + (["carry"] if j else []),
                    )
                    time += 2 * len(q.prompt) + 1
                    self.assertEqual(next(clocks), time)
                    time += 4
        self.assertIsNone(next(lines, None))
        self.assertIsNone(next(clocks, None))

    def test_four_paths_require_the_entire_prefix_and_both_directions(self):
        kind, age, words, at, choices = next(u.cases(SEED, (3,)))
        replies = {p: [q.answer for q in u.turns(words, at, p)] for p in choices}
        panel = [(kind, age, words, at, replies)]
        self.assertEqual(u.outcomes(panel)["four", 3], 1)
        replies[1, 0][0] = ".."
        c = u.outcomes(panel)
        self.assertEqual(
            (c["four", 3], c["steady", 3], c["revised", 3], c["flip-hit", 3]), (0, 1, 0, 2)
        )
        del replies[0, 0]
        with self.assertRaises(ValueError):
            u.outcomes(panel)
