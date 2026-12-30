import unittest
from collections import Counter
from itertools import chain, product

import dialog_word_rule_german as x
import dialog_word_rule_logits as z


class GermanInstructions(unittest.TestCase):
    def test_number_of_continuous_sequences(self):
        rows = [range(24)] * 5
        self.assertEqual(x.lex.sequence_count(rows, []), 120)
        self.assertEqual(x.lex.sequence_count(rows, ["--turns", "12"]), 10)
        self.assertEqual(x.lex.sequence_count(rows, ["--turns", "1,4,12"]), 62)
        for setting in ("1", "1,1", "2,0", "1,7", "2,-1", "2,"):
            with self.assertRaises(ValueError):
                x.lex.sequence_count(rows, ["--turns", setting])

    def test_instruction_composition(self):
        self.assertEqual(
            [x.ask("FA", v ^ k, (v, k)).answer for v, k in x.DIRECTIVES],
            ["F.", "A.", "A.", "F."],
        )
        self.assertEqual(
            x.trajectory(("FA", "FA", "DC", "FA"), (0, 2), ((0, 0), (1, 0))),
            (
                x.w.Case("Gib den ersten Buchstaben aus. F A?", "F."),
                x.w.Case("F A?", "F."),
                x.w.Case("Lass den ersten Buchstaben aus. D C?", "C."),
                x.w.Case("F A?", "A."),
            ),
        )
        for at in ((), (1,), (0, 0), (0, 3)):
            with self.assertRaises(ValueError):
                x.trajectory(("FA", "BE"), at, ((0, 0),) * len(at))

    def test_durations_and_no_transfer_leakage(self):
        for seed in x.SEEDS:
            sequence = x.batches(seed, "mix", 120)
            code, _ = x.vocabulary(sequence)
            self.assertEqual(len(code.vocab), 50)
            self.assertEqual(len({tuple(code.encode(x.command(*d))) for d in x.DIRECTIVES}), 4)
            self.assertEqual({len(code.encode(x.command(*d))) for d in x.DIRECTIVES}, {11})
            train = set(x.s.n.names(seed, x.r.BALANCED))
            held = set(x.s.n.names(seed, x.r.HELD))
            words = Counter(q.prompt[-4:-1:2] for q in chain.from_iterable(sequence))
            self.assertEqual(set(words), train | {a + a for a in x.r.LETTERS})
            self.assertFalse(set(words) & held)
            self.assertEqual(set(words.values()), {120})
            for plan in ("early", "blocked"):
                self.assertEqual(Counter(x.batches(seed, plan, 120)), Counter(sequence))
            singles = x.batches(seed, "single", 120)
            self.assertEqual(
                [[q.answer for q in batch] for batch in singles],
                [[q.answer for q in batch] for batch in sequence],
            )
            self.assertEqual(x.vocabulary(singles)[0].vocab, code.vocab)

    def test_dialog_controls(self):
        panel = list(x.runs(16530))
        self.assertEqual(
            Counter((a, b) for a, b, *_ in panel),
            {("neutral", n): 72 for n in (0, 3, 15)} | {("sequence", 8): 144},
        )
        for kind, n, words, at, options in panel:
            if kind == "neutral":
                self.assertTrue(all(a == b for a, b in words[:-1]))
                self.assertEqual(len(words) - at[1] - 1, n)
                self.assertEqual(set(options), set(product(x.DIRECTIVES, repeat=2)))
        g, n, words, at, options = panel[0]
        rows = {
            branch: tuple(q.answer for q in x.trajectory(words, at, branch)) for branch in options
        }
        c = x.outcomes([(g, n, words, at, rows)])
        self.assertEqual(
            (c[g, n, "full"], c[n, "same-verb"], c[n, "changed-role"], c[n, "prior"]), (1, 8, 8, 8)
        )
        rows[options[0]] = rows[options[0]][:-1] + ("..",)
        self.assertEqual(x.outcomes([(g, n, words, at, rows)])[g, n, "full"], 0)
        rows.pop(options[-1])
        with self.assertRaises(ValueError):
            x.outcomes([(g, n, words, at, rows)])

    def test_pairwise_distance_and_binary_margin(self):
        lower = {(i, j, k): i * j + 3 * i * k - 2 * j * k + 4 * j for i, j, k in z.BITS}
        self.assertEqual(z.margins(lower)[0], 0)
        pure = {b: 3 * z.sign(b) for b in z.BITS}
        self.assertEqual(z.margins(pure), (3, 3))
        self.assertEqual(z.margins({b: 4 + v for b, v in pure.items()}), (3, -1))
        pure.pop((1, 1, 1))
        with self.assertRaises(ValueError):
            z.margins(pure)

    def test_competing_ports_and_final_punctuation(self):
        code = x.lex.Code(x.ALPHABET, x.MERGES, x.fresh(16530)["train"][0])
        outputs, replies = {}, {}
        for v, k, j in z.BITS:
            q = x.ask(("AB", "BA")[j], v ^ k, (v, k))
            vals = [0.0] * 50
            vals[code.index[q.answer[0]]] = 1
            outputs[q.prompt] = vals
            replies[q.prompt] = q.answer
        a, effect, minimum = z.cube("AB", code, outputs, replies)
        self.assertEqual(
            (a["full"], a["strict"], a["binary"], a["verb", "both"], effect, minimum),
            (1, 1, 1, 4, 1, 1),
        )
        replies[q.prompt] = q.answer[0] + "?"
        b, _, _ = z.cube("AB", code, outputs, replies)
        self.assertEqual((b["full"], b["strict"]), (0, 1))
        outputs[q.prompt][code.index["."]] = 2
        replies[q.prompt] = ".."
        c, _, _ = z.cube("AB", code, outputs, replies)
        self.assertEqual((c["full"], c["strict"], c["binary"], c["outside"]), (0, 0, 1, 1))
        with self.assertRaises(ValueError):
            z.finite([float("nan")] * 50)
        self.assertEqual(z.winner([1, 0, 1]), 2)
