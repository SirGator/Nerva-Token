import unittest
from collections import Counter
from itertools import chain

import dialog_word_copy as small
import dialog_word_diversity as base
import dialog_word_order as order
import dialog_word_speed as confirmation
import dialog_word_steps as w
import dialog_word_timing as timing


class WordExperience(unittest.TestCase):
    def test_exact_balance_per_character_and_position(self):
        for seed in [16542, 16545]:
            held = base.pairs(seed, "local")[1]
            for arm in base.ARMS:
                groups = base.batches(seed, arm)
                self.assertEqual(len(groups), 1620)
                base.audit(seed, arm, groups)
                self.assertEqual(base.pairs(seed, arm)[1], held)
                self.assertEqual(len(set(w.r.orientations(held))), 24)
                self.assertTrue(all(len(b) == 24 for b in groups))

    def test_same_items_in_alternative_orders(self):
        for mode in ("first", "second", "each", "each-shuffle", "singles"):
            batches = order.plan(mode, 16542)
            self.assertEqual(
                Counter(chain.from_iterable(batches)),
                Counter(chain.from_iterable(order.plan("base", 16542))),
            )
            if mode == "each":
                for b in batches:
                    for i in [0, 1]:
                        self.assertEqual(
                            set(Counter(q.prompt[i] for q in b if len(q.prompt) == 3).values()),
                            {1} if b[0].limit == 2 else {2},
                        )
        for mode in ("warm", "batches", "within"):
            self.assertEqual(
                Counter(chain.from_iterable(small.lessons(16530, mode))),
                Counter(chain.from_iterable(small.lessons(16530, "serial"))),
            )

    def test_interleaving_preserves_both_signals_and_contrasts(self):
        for i, width in enumerate([6, 2, 4, 4, 8]):
            pieces = [s[i] for s in timing.GROUPING]
            self.assertEqual(sum(pieces), 24)
            self.assertTrue(all(x % width == 0 for x in pieces))
        reference = timing.rounds(16530, "mixed")
        for name in ("inside", "round"):
            rows = timing.rounds(16530, name)
            self.assertTrue(all(len(row) == 24 for row in rows))
            self.assertEqual(
                Counter(chain.from_iterable(reference)), Counter(chain.from_iterable(rows))
            )

    def test_independent_seeds_and_predefined_threshold(self):
        self.assertTrue(
            set(confirmation.SEEDS).isdisjoint(set(order.SEEDS) | set(base.SEEDS) | set(w.SEEDS))
        )
        for arm in ["nine", "local"]:
            data = confirmation.panel(16549, arm)
            words = {q.prompt for g in data["practice"] for q in g}
            self.assertEqual(len(data["novel"]), 12)
            self.assertEqual(len(data["double"]), 12)
            self.assertFalse(
                any(q.prompt in words for k in ("double", "novel") for g in data[k] for q in g)
            )
        mock = [
            {"novel": {"complete": n}, "letters": {"exact": m}}
            for n, m in ((9, 12), (10, 12), (12, 11))
        ]
        self.assertEqual(confirmation.meets(mock), (2, 2))
