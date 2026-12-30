import unittest
from collections import Counter

import dialog_identifier_prefix as x


class IdentifierPrefixTest(unittest.TestCase):
    def test_inter_output_wait_is_distinct_from_prompt_wait(self):
        plan = x.recipe(16464, 2, 0)
        self.assertNotIn("--output-wait", plan)
        self.assertEqual(x.recipe(16464, 2, 0, 1), plan + ["--output-wait", 1])
        self.assertEqual(x.physical_ticks("full", 2, 0, 1), 2 * 5805756 + 963486 - x.B * 18)
        self.assertEqual(x.physical_ticks("full", 1, 2, 2), 5805756 + 2 * 963486)

    def test_equal_input_and_supervision_budgets(self):
        rows = x.corpus().splitlines()
        self.assertEqual(len(rows), 3 * x.B)
        self.assertEqual(len(x.lengths().splitlines()), len(rows))
        for i in range(x.B):
            self.assertEqual(len(set(rows[i :: x.B])), 1)
        for arm in x.ARMS:
            rows = x.corpus(arm).splitlines()
            limits = x.lengths(arm).splitlines()
            self.assertEqual(len(rows), len(limits))
            self.assertTrue(x.base.audit.lesson_text(x.lessons(arm), len(rows)))
            exposures = Counter()
            for epoch in x.lessons(arm):
                order = [j for a, b in epoch for j in range(a, b)]
                self.assertEqual(sorted(j % x.B for j in order), list(range(x.B)))
                exposures.update(order)
            self.assertEqual(len(x.lessons(arm)), 18)
            self.assertEqual(set(exposures), set(range(len(rows))))
            n, full = x.lex.COUNTS["pair"]
            observe = Counter()
            for row, count in exposures.items():
                observe[limits[row]] += count
            goals = observe["1"] + 2 * observe["2"] + full * (observe["*"] // x.B)
            self.assertEqual(x.budget(arm), (18 * (n - full) + goals, goals))
            if arm in x.g.ARMS:
                self.assertEqual(exposures, dict.fromkeys(range(3 * x.B), 6))
                self.assertEqual(x.budget(arm), (5308584, 466314))
        self.assertEqual(x.budget("full"), (5805756, 963486))

    def test_prefix_is_independent_of_valid_stop_or_expression(self):
        cases = list(x.base.task.panel())[:2]
        rows = [
            {"key": q.key, "prompt": q.prompt, "text": q.name, "tokens": 2, "stop": "length"}
            for q in cases
        ]
        before = x.stats(cases, rows, paired=True)
        self.assertEqual((before["both_prefix"], before["both"]), (1, 0))
        for row, q in zip(rows, cases, strict=True):
            row.update(text=q.answer, tokens=6, stop="stop")
        after = x.stats(cases, rows, paired=True)
        self.assertEqual((after["both_prefix"], after["both"]), (1, 1))
        rows[1]["text"] = cases[0].answer
        self.assertEqual(x.stats(cases, rows, paired=True)["both_prefix"], 0)
        with self.assertRaises(ValueError):
            x.stats(cases[:1], rows[:1], paired=True)

    def test_long_invocations_fit_filesystem_component_limits(self):
        stem = x.base.jobs.recipe_stem
        short = x.recipe(16464, 2, 0)
        self.assertEqual(stem(short), "-".join(map(str, short)))
        long = x.recipe(16464, 1, 1)
        self.assertLessEqual(len((stem(long) + ".meta").encode()), 255)
        self.assertEqual(stem(long), stem(list(map(str, long))))
        self.assertNotEqual(stem(long), stem(long + ["extra"]))
        with self.assertRaises(ValueError):
            stem(long + ["a/b"])
