import unittest
from collections import Counter
from itertools import chain

import dialog_plain_lexicon as t
import dialog_word_foils as x


class PortTest(unittest.TestCase):
    def test_frequency_ties_and_boundaries(self):
        case = t.w.Case
        code = t.Code("ABC1? .", 9, [case("AB A1", "BC."), case("AB?A", "BC.")])
        self.assertEqual(code.vocab[-2:], ["AB", "BC"])
        self.assertEqual(code.encode("ABC"), [7, 2])
        self.assertEqual(code.decode(code.encode("BC1 AB?")), "BC1 AB?")
        for row in ([-1], [9], [True]):
            with self.assertRaises(ValueError):
                code.decode(row)
        with self.assertRaises(ValueError):
            t.Code("ABA", 1, [])
        with self.assertRaises(KeyError):
            code.encode("D")
        self.assertEqual(t.merge((1, 1, 1), (1, 1), 2), (2, 1))

    def test_sources_and_counts(self):
        a, b = t.w.Case("AB", "B"), t.w.Case("AB", "A")
        rows = [(a, b), (b, a)]
        self.assertEqual(t.selection(rows, [b, a]), "0\n1\n")
        with self.assertRaises(ValueError):
            t.selection(rows, [t.w.Case("A", "B")])
        self.assertEqual(t.Code("AB", 1, [a, b]).usage(rows), [[0, 0, 4], [2, 2, 0]])
        c = t.Code("AB", 1, [a, b])
        obs = {
            "engine_sha256": "x",
            "questions": t.fingerprint([a]),
            "options": ["raw"],
            "ids": [[2]],
        }
        self.assertEqual(t.decode(obs, c, [a], "x", 0), {"AB": "AB"})
        with self.assertRaises(ValueError):
            t.decode(obs, c, [b, b], "x", 0)
        with self.assertRaises(ValueError):
            t.decode(obs, c, [a], "x", 1)

    def test_limit_is_per_input_and_never_used_for_the_target(self):
        q = t.w.Case("AB", "AB")
        code = t.Code("AB", 1, [q])
        self.assertEqual(code.usage([(q, q)], "1\n0\n"), [[1, 1, 1], [0, 0, 2]])
        self.assertEqual(code.encode("AB", 0), [0, 1])
        self.assertEqual(code.encode("AB"), [2])
        for bad in ("1", "1\n0\n1", "1\n-1"):
            with self.assertRaises(ValueError):
                code.usage([(q, q)], bad)

    def test_coverage_without_test_words(self):
        seed = 16530
        for arm, wanted in (("double-32-t1", (72, 0, 36, 0)), ("double-75-t1", (24, 0, 26, 12))):
            seq, indices, code, cfg = x.p.prepare(seed, arm)
            subset = x.p.source(seed, "double")
            rows = list(chain.from_iterable(seq))
            self.assertEqual({rows[int(j)] for j in indices.splitlines()}, subset)
            self.assertTrue(
                all(name not in q.prompt for q in subset for name in x.z.names(seed, x.z.NEW))
            )
            self.assertEqual(x.p.coverage(seed, code, code.usage(seq)[0]), wanted)
            self.assertEqual(cfg[-2:], ["--lexicon", "vocab.txt"])

    def test_equal_budgets_and_direct_indices(self):
        letters = x.prepare(16748, "letters")
        parts = x.prepare(16748, "parts")
        self.assertEqual(parts[0], letters[0])
        self.assertEqual(parts[2].vocab[:36], letters[2].vocab[:36])
        self.assertEqual(len(letters[2].vocab), len(parts[2].vocab))
        self.assertIsNone(letters[3])
        self.assertEqual(sum(letters[2].usage(letters[0])[0][36:]), 0)
        bare = x.prepare(16748, "bare")
        self.assertEqual(bare[2].vocab, parts[2].vocab)
        self.assertEqual(x.lessons(16748, "develop"), bare[0])
        for a, b in zip(parts[0], bare[0], strict=True):
            self.assertEqual(Counter(q.answer for q in a), Counter(q.answer for q in b))
            delta = [(i, j) for i, j in zip(a, b, strict=True) if i != j]
            self.assertEqual(len(delta), 1)
            i, j = delta[0]
            self.assertEqual(i.answer, j.answer)
            self.assertEqual(j.answer, x.z.UNKNOWN)
            self.assertTrue(i.prompt.endswith(j.prompt))

    def test_exact_conjunction_over_all_foils(self):
        seed = 16748
        names = x.names(seed)
        qs = x.panel(seed, True)
        y = {q.prompt: q.answer for q in qs}
        self.assertEqual(len(y), 96 * 96 * 2 + 96 + 2)
        self.assertEqual((len(names), len(set(names))), (96, 96))
        self.assertTrue(set(x.z.names(seed, x.z.TRAIN)).isdisjoint(names))
        a = x.evaluate(names[12:], names, y)
        self.assertEqual((a["complete"], a["joint"], a["matched"]), (84, 84, 168))
        self.assertEqual(sum(a[k] for k in ("near1", "near2", "near3", "far2", "far3")), 15960)
        y[x.h.hint(names[12], names[0], "Wolf").prompt] = "4."
        b = x.evaluate(names[12:], names, y)
        self.assertEqual((b["complete"], b["joint"], b["matched"], b["copied"]), (83, 83, 168, 1))
        self.assertEqual(x.distance("Zaluko", "Zalumi"), (2,))
        self.assertEqual(x.distance("Zaluko", "Zamiko"), (1,))
