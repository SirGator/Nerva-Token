from collections import Counter
from itertools import chain
from unittest import TestCase

from recovery.schedule import BATCH, batches
from recovery.score import answers, fields, paired, panel, questions, split_panel
from recovery.tasks import ALPHABET, DOMAINS, KINDS, WORLDS, World


class WorldTaskTest(TestCase):
    def test_schedules_preserve_exposures(self):
        env = World(18001, "21")
        def counts(style, n):
            return Counter((q.prompt, q.answer) for row in batches(env, "A", n, style=style)
                           for q in row)

        self.assertEqual(counts("separate", 2), counts("contrast", 2))
        even = Counter(q.kind for row in batches(env, "A", 4, style="even") for q in row)
        self.assertEqual(even["fact"], even["rule"])
        twin = list(batches(env, "A", 8, style="twin"))
        self.assertEqual(len(twin), 8 * 256)
        self.assertTrue(all(len(row) == BATCH for row in twin))
        by_kind = {k: Counter() for k in (*KINDS, "alias-fact")}
        for q in chain.from_iterable(twin):
            by_kind[q.kind][q.key[1:]] += 1
        self.assertEqual(by_kind["rule"], by_kind["fact"])
        self.assertEqual(by_kind["alias"], by_kind["alias-fact"])
        for task in ("rule", "fact"):
            rev = batches(env, "A", 8, style="twin", reverse=task)
            for a, b in zip(chain.from_iterable(twin), chain.from_iterable(rev), strict=True):
                if a.answer != b.answer:
                    self.assertEqual(a.kind in ("fact", "alias-fact"), task == "fact")
                else:
                    self.assertNotEqual(a.kind in ("fact", "alias-fact"), task == "fact")
        for style in ("even", "twin"):
            with self.assertRaises(ValueError):
                list(batches(env, "A", 3, style=style))

    def test_raw_validation_requires_all_cases_and_both_worlds(self):
        rows = {}
        for m in WORLDS:
            w = World(18001, m)
            cases = panel(w, "A", "valid")
            correct = "".join(q.answer for q in cases)
            raw = dict(outputs=correct if m == "21" else ".." + correct[2:], questions=questions(cases))
            rows[m] = split_panel(w, "A", "valid", raw)
            for bad in (dict(raw, questions="bad"), dict(raw, outputs=correct[:-1]),
                        dict(raw, outputs=correct[1:] + "_")):
                with self.assertRaises(ValueError):
                    answers(bad, cases)
        result = paired(rows)
        self.assertEqual(result["fact"].mean(), 15/16)
        self.assertEqual(result["new-rule"].mean(), 1)
        self.assertEqual(result["fact"].mean(individual=True), 255/256)
        self.assertTrue(fields("..", "1.")["early_stop"])
        self.assertTrue(fields("1A", "1.")["missing_stop"])
        self.assertFalse(fields("1A", "1.")["correct"])
        with self.assertRaises(ValueError):
            paired({"12": rows["12"]})
        with self.assertRaises(ValueError):
            paired(dict(rows, **{"12": rows["12"] * 2}))

    def test_only_complete_names_carry_a_fact(self):
        for seed in range(18001, 18008):
            env = World(seed, "12")
            alternate = World(seed, "12", alternate=True)
            names = list(chain.from_iterable(env.rosters.values()))
            self.assertEqual(len(names), 56)
            self.assertEqual(len(set(names)), len(names))
            for roster in env.rosters.values():
                self.assertEqual(set(roster), {name[::-1] for name in roster})
            for domain in DOMAINS:
                for code in (env.facts(domain), alternate.facts(domain)):
                    self.assertEqual(Counter(code.values()), {"1": 8, "2": 8})
                    for index in (0, 1):
                        self.assertEqual(len({(x[index], y) for x, y in code.items()}), 16)
                if domain != "prior":
                    self.assertEqual(sum(env.fact(name, domain) != alternate.fact(name, domain)
                                         for name in env.names(domain)), 8)

    def test_no_test_question_in_lessons(self):
        for seed in (18001, 18002):
            env = World(seed, "12")
            used = set()
            for part in ("train", "valid", "test", "novel-valid", "novel-test", "practice"):
                cases = env.panel("A", part)
                prompts = {q.prompt for q in cases}
                self.assertEqual(len(cases), len(prompts))
                self.assertTrue(used.isdisjoint(prompts))
                self.assertLessEqual(set("".join(prompts)), set(ALPHABET))
                used.update(prompts)
            for split in ("valid", "test", "novel-test"):
                with self.assertRaises(ValueError):
                    list(batches(env, "A", 2, split=split))

    def test_two_worlds_and_minimal_pairs(self):
        for seed in (18001, 18002):
            env, other = (World(seed, w) for w in WORLDS)
            left, right = env.pairs("A", "test")[0]
            direct, rule, alias = (env.block("A", "test", left, right, k) for k in KINDS)
            for a, b, c in zip(direct, rule, alias, strict=True):
                self.assertEqual(a.prompt[:-3], b.prompt[:-3])
                self.assertEqual(a.prompt[-2:], b.prompt[-2:])
                self.assertEqual(c.answer, b.answer)
                self.assertEqual(other.solve(a.prompt, "A"), a.answer)
                self.assertNotEqual(other.solve(b.prompt, "A"), b.answer)
                self.assertNotEqual(other.solve(c.prompt, "A"), c.answer)
            # Relevant cue, irrelevant cue, then a different alias target.
            self.assertNotEqual(rule[0].answer, rule[4].answer)
            self.assertEqual(rule[0].answer, rule[2].answer)
            self.assertEqual(direct[0].answer, direct[4].answer)
            self.assertNotEqual(alias[2].answer, alias[3].answer)
            self.assertEqual(alias[2].prompt[5:], alias[3].prompt[5:])

    def test_underspecified_or_inconsistent_premises(self):
        env = World(18002, "12")
        for bad in ("ABM|CDN?EF", "ABM|ABN?AB", "EF=GH|ABM|CDN?EF", "AB=CD|ABM|CDN?AB",
                    "ABM|CDN!AA", "ABX|CDY?AB", "ABM|CDN?"):
            with self.assertRaises(ValueError):
                env.solve(bad, "A")
        novel, other = env.rosters["test"][:2]
        with self.assertRaisesRegex(ValueError, "unidentifiable fact"):
            env.solve(novel + "M|" + other + "N!" + novel, "A")

    def test_equal_fact_and_rule_exposure_with_isolated_reversals(self):
        env = World(18002, "12")
        train = list(batches(env, "A", 2))
        self.assertTrue(all(len(row) == BATCH for row in train))
        counts = Counter(q.kind for batch in train for q in batch)
        self.assertEqual(counts["rule"], counts["fact"])
        for task in ("rule", "fact"):
            changed = batches(env, "A", 2, reverse=task)
            for row, swapped in zip(train, changed, strict=True):
                for a, b in zip(row, swapped, strict=True):
                    self.assertEqual(a.prompt, b.prompt)
                    self.assertEqual(a.answer != b.answer, (a.kind == "fact") == (task == "fact"))
