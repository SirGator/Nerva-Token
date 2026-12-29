"""Every name, cue and assignment must be represented without an extra task port."""

import unittest
from collections import Counter
from itertools import chain, permutations

import dialog_roles as r
import dialog_word_binding as b
import dialog_word_binding_check as check
import dialog_word_curriculum as c
import dialog_word_steps as w


class BindingTest(unittest.TestCase):
    def test_role_targets_and_value_targets_use_the_same_prompts(self):
        facts = b.block("bind", "A", "B")
        locate = b.block("locate", "A", "B")
        self.assertEqual([x.prompt for x in facts], [x.prompt for x in locate])
        self.assertEqual([x.answer for x in facts], [v + "." for v in "11122122"])
        self.assertEqual([x.answer for x in locate], ["1.", "2."] * 4)
        self.assertEqual(facts[4], w.Case("A2B1?A", "2."))
        for q, o in zip(facts, b.block("ordinal", "A", "B"), strict=True):
            self.assertEqual(q.prompt[:-1], o.prompt[:-1])
            self.assertEqual(q.answer, o.answer)
            self.assertEqual(o.prompt[-1], "1" if q.prompt[-1] == "A" else "2")
        with self.assertRaises(ValueError):
            b.block("missing", "A", "B")

    def test_held_pairs_cover_equal_marginals(self):
        for seed in check.SEEDS:
            panels = b.panels(seed, "bind")
            questions = b.questions(panels)
            self.assertEqual(len({q.prompt for q in questions}), 240)
            self.assertEqual(
                Counter((q.prompt[0], q.prompt[2]) for q in questions),
                Counter({p: 8 for p in permutations(r.LETTERS, 2)}),
            )
            for part, n in (("train", 3), ("novel", 2)):
                qs = list(chain.from_iterable(panels[part]))
                for i in [0, 2, 5]:
                    self.assertEqual(
                        Counter(q.prompt[i] for q in qs), Counter(dict.fromkeys(r.LETTERS, 8 * n))
                    )
                self.assertEqual(
                    Counter((q.prompt[-1], q.answer) for q in qs),
                    Counter({(x, t): 4 * n for x in r.LETTERS for t in ("1.", "2.")}),
                )

    def test_last_value_shortcut_and_reversal(self):
        groups = b.panels(16530, "bind")["novel"]
        y = {q.prompt: q.prompt[3] + "." for g in groups for q in g}
        scores = b.diagnostics(groups, y)
        self.assertEqual((scores["exact"], scores["above_six"], scores["complete"]), (72, 0, 0))
        self.assertEqual((scores["first_conflict"], scores["second_conflict"]), (0, 24))
        self.assertEqual(check.both(groups, y), 0)
        perfect = {q.prompt: q.answer for g in groups for q in g}
        self.assertEqual(check.both(groups, perfect), 6)
        perfect[groups[1][0].prompt] = "1?"
        self.assertEqual(check.both(groups, perfect), 5)
        self.assertEqual(b.diagnostics(groups, perfect)["complete"], 11)

    def test_developmental_budget_changes_only_order(self):
        early, shuffle, late, uniform = (check.batches(16568, a) for a in check.ARMS)
        self.assertEqual(early[1080:] + early[:1080], late)
        self.assertEqual(Counter(early), Counter(shuffle))
        self.assertNotEqual(early, shuffle)
        self.assertNotEqual(Counter(early), Counter(uniform))
        held = {q.prompt for g in b.panels(16568, "bind")["novel"] for q in g}
        for batches in (early, uniform):
            self.assertEqual(len(batches), 2160)
            self.assertTrue(all(len(x) == 24 for x in batches))
            self.assertTrue(held.isdisjoint(q.prompt for q in chain.from_iterable(batches)))
        for segment, n in ((early[:1080], 25920), (early[1080:], 12960), (uniform, 25920)):
            self.assertEqual(
                sum(q.prompt[1] != q.prompt[3] for q in chain.from_iterable(segment)), n
            )

    def test_pilot_short_contrast_and_reordered_exposure(self):
        cases = [Counter(c.batches(16530, mode)) for mode in ("early", "late", "mixed")]
        self.assertEqual(cases[0], cases[1])
        self.assertEqual(cases[0], cases[2])
        for batch in b.batches(16530, "contrast"):
            self.assertTrue(all(q.prompt[1] != q.prompt[3] for q in batch))

    def test_unknown_prompt_fingerprint_is_rejected(self):
        training = check.batches(16568, "first")
        groups = b.panels(16568, "bind")
        options = b.recipe(16568, "pause")
        corpus, plan = map(w.sha, w.prepare(training, b.EPOCHS))
        last = {"targets": 103680, "transitions": 362880, "update": 2160}
        obs = {
            "sha256": "model",
            "engine_sha256": "v",
            "options": ["raw", "--response-wait", "1"],
            "questions": "bad",
        }
        run = {
            "arm": "first",
            "seed": 16568,
            "settings": options,
            "curve": [last],
            "observations": [obs] * 4,
            "train": corpus,
            "plan": plan,
            "final": "model",
        }
        with self.assertRaises(AssertionError):
            b.check_run({"engine": "v"}, run, "first", 16568, training, options, b.EPOCHS, groups)

    def test_order_and_quality_are_separate(self):
        def row(n, m):
            return [{"train": {"complete": n}, "novel": {"complete": m}}]

        take = {"first": [row(17, 8)] * 15 + [row(18, 7)] * 5, "shuffle": [row(18, 0)] * 20}
        self.assertTrue(check.outcomes(take)["order"])
        self.assertFalse(check.outcomes(take)["threshold"])
        take["first"][-1] = row(17, 8)
        self.assertTrue(check.outcomes(take)["threshold"])


if __name__ == "__main__":
    unittest.main()
