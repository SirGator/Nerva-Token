import unittest

import dialog_word_delay_period as x


class Period(unittest.TestCase):
    def test_curricula_share_prompts_and_balance_supervision(self):
        groups, seq, opts = x.t.plan(16530, "outer")
        for kind, dots in [("number", 0), ("late", 1224), ("alternate", 1224)]:
            abbreviated = x.shorten(seq, kind)
            self.assertEqual(len(abbreviated), len(seq))
            self.assertEqual(sum(len(batch[0].answer) == 2 for batch in abbreviated), dots)
            for i, (src, actual) in enumerate(zip(seq, abbreviated, strict=True)):
                full = (kind == "late" and i >= 1224) or (kind == "alternate" and i % 2 == 1)
                self.assertEqual(len(src), len(actual))
                if full:
                    self.assertEqual(src, actual)
                else:
                    self.assertEqual(
                        [(q.prompt, q.answer[0]) for q in src],
                        [(q.prompt, q.answer) for q in actual],
                    )
        self.assertEqual(x.plan(16530, "outer-number"), (groups, x.shorten(seq, "number"), opts))
        with self.assertRaises(ValueError):
            x.shorten(seq[:-1], "late")
        with self.assertRaises(ValueError):
            x.shorten(seq, "other")

    def test_first_decision_can_be_correct_without_period(self):
        groups = x.d.e.panel(16530)["novel"]
        y = {q.prompt: q.answer[0] + "A" for g in groups for q in g}
        self.assertFalse(x.d.assess(groups, y)[0])
        names, stats = x.d.assess(groups, y, first_only=True)
        self.assertEqual((len(names), stats["first"], stats["complete"]), (12, 12, 0))
        self.assertEqual(stats["reciprocal"], 6)
