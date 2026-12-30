import unittest
from collections import Counter
from itertools import chain, product

import dialog_word_rule_combinations as x


class Combinations(unittest.TestCase):
    def test_equal_vocabulary_durations_and_targets(self):
        same = None
        for seed in x.SEEDS:
            labels = None
            for plan in x.PLANS:
                training = x.batches(seed, plan, 16)
                self.assertEqual(len(training), 16)
                self.assertEqual({len(batch) for batch in training}, {24})
                rows = list(chain.from_iterable(training))
                code, selection = x.vocabulary(training)
                self.assertEqual(len(code.vocab), 86)
                self.assertEqual(selection.splitlines(), list(map(str, range(384))))
                current = code.vocab, code.usage(training)
                if same is not None:
                    self.assertEqual(current, same)
                same = current
                if labels is not None:
                    self.assertEqual(labels, [q.answer for q in rows])
                labels = [q.answer for q in rows]
                panels = x.panel(seed)
                self.assertEqual(len({q.prompt for q in panels}), 480)
                self.assertEqual({len(code.encode(q.prompt)) for q in panels}, {13})
                self.assertEqual({len(code.encode(q.answer)) for q in panels}, {2})
                self.assertEqual(len(set(rows)), 24 * (8 + 4 * x.PLANS.index(plan)))
                practice = set(rows)
                for label, _, kind, _, _, q in x.contexts(seed):
                    self.assertEqual(
                        q in practice,
                        label == "train" and x.GROUPS.index(kind) <= x.PLANS.index(plan),
                    )

    def test_missing_combinations_have_factorized_paths(self):
        observed = set(x.instructions(16530, "cycle", 0))
        for seed in x.SEEDS:
            for plan in x.PLANS:
                lesson = list(x.instructions(seed, plan, 0)) + list(x.instructions(seed, plan, 1))
                for axis in (0, 1):
                    counts = Counter((choice[axis], sum(choice) % 2) for choice in lesson)
                    self.assertEqual(counts, Counter({p: 2 for p in product(range(4), range(2))}))
            for v, k in set(product(range(4), repeat=2)) - observed:
                paths = [
                    (a, b)
                    for a, b in product(range(4), repeat=2)
                    if {(v, b), (a, b), (a, k)} <= observed
                ]
                self.assertEqual(len(paths), 1)
                a, b = paths[0]
                self.assertEqual(((v + b) % 2) ^ ((a + b) % 2) ^ ((a + k) % 2), (v + k) % 2)

    def test_failure_on_unseen_directive_counts_only_once_per_reversal(self):
        seed = 16530
        answers = {q.prompt: q.answer for q in x.panel(seed)}
        for label, pair, kind, _, _, q in x.contexts(seed):
            if label == "novel" and kind == "test":
                answers[q.prompt] = "irrelevant"
                break
        counts = x.score(seed, answers)
        self.assertEqual(counts["novel", "test", "correct"], 47)
        self.assertEqual(counts["novel", "ready"], 12)
        self.assertEqual(counts["novel", "after-practice", 3], 1)
        self.assertEqual(counts["novel", "after-practice", 4], 11)
        self.assertEqual(counts["novel", "all"], 11)
        self.assertEqual(counts["novel", "reversal"], 5)
        self.assertEqual(counts["train", "all"], 18)
        self.assertEqual(counts["train", "reversal"], 9)
        self.assertEqual(counts["novel", "test", "opposite"], 0)

    def test_primary_uses_both_prerequisites(self):
        c = Counter({("novel", "test", "full"): 9, ("novel", "common", "full"): 9})
        by = {(s, a, x.EPOCHS): c.copy() for s in x.SEEDS for a in x.ARMS}
        for s in list(x.SEEDS)[:3]:
            by[s, "fast-cycle", x.EPOCHS]["novel", "test", "full"] = 5
        self.assertEqual(x.evaluate(by), (12, 3, 36, 36, True))
        for arm, group in (("fast-bridge", "common"), ("fast-full", "test")):
            row = by[x.SEEDS[0], arm, x.EPOCHS]
            row["novel", group, "full"] -= 1
            self.assertFalse(x.evaluate(by)[-1])
            row["novel", group, "full"] += 1
        by[x.SEEDS[0], "fast-cycle", x.EPOCHS]["novel", "test", "full"] = 9
        self.assertFalse(x.evaluate(by)[-1])
