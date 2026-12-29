import unittest
from collections import Counter
from itertools import chain, permutations, product

import dialog_word_neighbors as n
import dialog_word_shortcuts as s
import dialog_word_similar as v


class NeighborsTest(unittest.TestCase):
    def test_positions(self):
        for seed in (*n.z.SEEDS, 16749):
            seen, held = n.words(seed)
            self.assertEqual(len(set(seen + held)), 120)
            self.assertEqual(len(held), 84)
            self.assertIn("Zaluko", held[:12])
            for a in seen:
                self.assertEqual(
                    Counter(n.x.distance(a, b) for b in seen if len(n.x.distance(a, b)) == 1),
                    {(0,): 1, (1,): 1, (2,): 1},
                )
        previous = n.z.names(16530, n.z.TRAIN)
        self.assertNotIn((2,), [n.x.distance(a, b) for a, b in permutations(previous, 2)])
        qs = v.probes(16530)
        self.assertEqual((len(qs), len({q.prompt for q in qs})), (168, 168))
        self.assertEqual(sum(q.answer == n.z.UNKNOWN for q in qs), 144)

    def test_rules(self):
        words = n.words(16530)[1]
        qs = n.probes(words)
        self.assertEqual(len({q.prompt for q in qs}), 2 * 84**2 + 84 + 2)
        for k in s.PATTERNS:
            y = {
                n.h.hint(a, c, animal).prompt: (
                    n.z.UNKNOWN if any(str(i + 1) in k for i in n.x.distance(a, c)) else v
                )
                for a, c, (animal, v) in product(words, words, n.z.CATEGORY.items())
            }
            d = s.distances(words, y)
            self.assertEqual([x for x in d if d[x] == 0], [k])
            y[n.h.hint(words[0], words[0], "Wolf").prompt] = "4?"
            self.assertEqual(s.distances(words, y)[k], 1)
        with self.assertRaises(ValueError):
            s.distances(["Zaluko", "Zaluko"], {})

    def test_same_exposures(self):
        ref = None
        batches = None
        for arm in n.ARMS:
            seq, _, code, idx = n.prepare(16530, arm)
            self.assertEqual(len(seq), 3780)
            self.assertEqual(len(idx.splitlines()), 72)
            self.assertTrue(all(len(batch) == 24 for batch in seq))
            self.assertEqual(
                Counter(q.answer for q in chain.from_iterable(seq)),
                dict.fromkeys(("2.", "4.", "?."), 30240),
            )
            self.assertEqual(
                sum(q.prompt.startswith("Wie") for q in chain.from_iterable(seq)), 3780
            )
            current = code.vocab, code.usage(seq)
            self.assertEqual(ref or current, current)
            ref = current
            if arm != "uniform":
                actual = Counter(seq)
                self.assertEqual(batches or actual, actual)
                batches = actual
            if arm == "late":
                for q in set(chain.from_iterable(seq[n.HALF :])):
                    if q.answer == n.z.UNKNOWN and q.prompt.startswith("Ein"):
                        self.assertEqual(
                            len(n.x.distance(q.prompt.split(" ")[1], q.prompt.split(" ")[-1][:-1])),
                            1,
                        )
