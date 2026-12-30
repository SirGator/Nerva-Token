import unittest
from collections import Counter
from itertools import chain, combinations

import dialog_word_serial_selection as x


class SelectionTest(unittest.TestCase):
    def test_only_the_designated_neuron_changes(self):
        for cue, expected in (("early", "1ABC|DEF"), ("late", "ABC|DEF1")):
            g = x.block("ABC", "DEF", cue)
            self.assertEqual(g[0].prompt, expected)
            self.assertEqual([q.answer for q in g], ["ABC.", "DEF.", "DEF.", "ABC."])
            self.assertTrue(all(q.limit == 5 for q in g))
            self.assertEqual(sum(a != b for a, b in zip(g[0].prompt, g[1].prompt, strict=True)), 1)
        self.assertRaises(ValueError, x.block, "ABC", "AB", "early")
        self.assertRaises(ValueError, x.block, "ABC", "ABC", "late")

    def test_entirely_untrained_triples_and_all_word_pairs(self):
        for seed in x.SEEDS:
            p = x.parts(seed, "late")
            self.assertEqual(len(x.b.questions(x.pool(p))), 16116)
            new = {v.answer[:-1] for v in chain.from_iterable(p["copy"])}
            train = {v.answer[:-1] for v in chain.from_iterable(p["triple"])}
            self.assertFalse({frozenset(s) for s in new} & {frozenset(t) for t in train})
            for k, words in (("novel", new), ("known", train)):
                self.assertEqual(len(words), 60)
                self.assertEqual(len(p[k]), 1770)
                pairs = {frozenset(g[0].prompt[:-1].split("|")) for g in p[k]}
                self.assertEqual(pairs, set(map(frozenset, combinations(words, 2))))
                for i, j in combinations(range(3), 2):
                    self.assertEqual(set(Counter((s[i], s[j]) for s in words).values()), {2})

    def test_stages_permute_only_the_first_quarter(self):
        p = x.parts(17035, "late")
        a = x.batches(p, 17035, "stages")
        m = x.batches(p, 17035, "mixed")
        self.assertNotEqual(a[:1180], m[:1180])
        self.assertEqual(Counter(a[:1180]), Counter(m[:1180]))
        self.assertEqual(a[1180:], m[1180:])
        for plan, targets, ticks in (
            (a, 408480, 1741920),
            (x.batches(p, 17035, "direct"), 453120, 2152320),
        ):
            self.assertEqual(len(plan), 4720)
            self.assertEqual(sum(len(q.answer) for q in chain.from_iterable(plan)), targets)
            self.assertEqual(
                sum(2 * len(q.prompt) + len(q.answer) - 1 for q in chain.from_iterable(plan)), ticks
            )
            self.assertFalse(
                {v.answer for v in chain.from_iterable(plan)}
                & {v.answer for v in chain.from_iterable(p["copy"])}
            )

    def test_scoring_fails_a_constant_answer_and_missing_marker(self):
        g = x.block("ABC", "ACB", "late")
        y = {q.prompt: "ABC.B" for q in g}
        r = x.score([g], y)
        self.assertEqual((r["exact"], r["other"], r["complete"]), (2, 2, 0))
        y = {q.prompt: q.answer + "X" for q in g}
        r = x.score([g], y)
        self.assertEqual((r["complete"], r["order_complete"], r["complete", 1]), (1, 1, 1))
        y[g[0].prompt] = "ABCXX"
        self.assertEqual(x.score([g], y)["exact"], 3)
        y[g[0].prompt] = "ABC."
        self.assertRaises(ValueError, x.score, [g], y)

    def test_late_choice_diversity_uses_both_responses_and_coalesces_missing_stops(self):
        g = x.block("ABC", "ACB", "late")
        answers = {q.prompt: q.answer + "X" for q in g}
        score = x.score([g], answers)
        self.assertEqual((score["diversity"], score["both"], score["unchanged"]), (2, 2, 0))
        incomplete = {q.prompt: q.prompt[:5] for q in g}
        score = x.score([g], incomplete)
        self.assertEqual((score["diversity"], score["both"], score["unchanged"]), (1, 0, 2))
        self.assertRaises(ValueError, x.score, [g, g], answers)

    def test_minimal_changes_distinguish_influence_from_selection(self):
        groups = x.parts(17035, "late")["novel"]
        y = {q.prompt: q.answer + "X" for g in groups for q in g}
        r = x.matched(groups, y)
        for k in range(3):
            for slot in (0, 1):
                for cue in (0, 1):
                    key = (slot, cue, k)
                    self.assertEqual(r[key, "trials"], 1740)
                    self.assertEqual(r[key, "correct"], 1740)
                    self.assertEqual(r[key, "changed"], 1740 if slot == cue else 0)
                    self.assertEqual(r[key, "aligned"], 1740 if slot == cue else 0)
                    self.assertEqual(r[key, "reversed"], 0)
        self.assertRaises(ValueError, x.matched, groups[1:], y)
        self.assertRaises(ValueError, x.matched, groups + [groups[0]], y)
        y = {q.prompt: "AAA.X" for g in groups for q in g}
        a = x.score(groups, y)
        self.assertEqual(a["first_unique", 1], 3540)
        self.assertEqual(a["different_start"], 3000)
        self.assertEqual((a["changed_start"], a["selected_start"]), (0, 0))
        v = x.score(groups, {q.prompt: q.answer + "X" for g in groups for q in g})
        self.assertEqual((v["changed_start"], v["selected_start"]), (3000, 3000))
        r = x.matched(groups, y)
        self.assertFalse(any(v for (_, m), v in r.items() if m != "trials"))

    def test_cutoffs_are_per_start_and_total(self):
        self.assertTrue(x.assess([885] * 4, 5664))
        self.assertFalse(x.assess([1770, 1770, 0, 0], 5664))
        self.assertFalse(x.assess([885] * 4, 5663))
        self.assertTrue(x.effect([177] * 4, [0] * 4)[1])
        self.assertFalse(x.effect([400, 400, 0, 0], [0] * 4)[1])


if __name__ == "__main__":
    unittest.main()
