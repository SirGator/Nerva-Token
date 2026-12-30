import unittest
from collections import Counter

import dialog_assistant_variation as v


class VariationTest(unittest.TestCase):
    def test_only_order_changes_in_whole_groups(self):
        for arm in v.ARMS:
            old = v.t.training()
            lessons = v.changed(arm)
            counts = Counter()
            for i in range(0, len(lessons), 4):
                subset = []
                for a, c in zip(old[i : i + 4], lessons[i : i + 4], strict=True):
                    self.assertEqual((a.key, a.answer, a.task), (c.key, c.answer, c.task))
                    self.assertEqual(Counter(a.prompt), Counter(c.prompt))
                    subset.append(a != c)
                    if a != c:
                        counts[a.task] += 1
                self.assertEqual(len(set(subset)), 1)
            self.assertEqual(counts, v.COUNTS[arm])

    def test_extending_preserves_existing_changes(self):
        for a, c in zip(v.changed("simple"), v.changed("extended"), strict=True):
            if a.task != "identifier":
                self.assertEqual(a, c)
        self.assertEqual(v.settings("simple", 17034), v.trainer.recipe("all", 17034))

    def test_unseen_styles_share_the_intended_answer(self):
        fresh = v.fresh()
        seen = {q.prompt for q in v.t.panel() + v.t.training()}
        for p, q in zip(*fresh.values(), strict=True):
            self.assertEqual((p.key, p.task, p.answer), (q.key, q.task, q.answer))
            self.assertNotEqual(p.prompt, q.prompt)
            self.assertEqual(Counter(p.prompt), Counter(q.prompt))
            for z in (p, q):
                self.assertNotIn(z.prompt, seen)
                seen.add(z.prompt)

    def test_gains_need_both_tasks(self):
        def row(n, base):
            return (
                {k: [base, 0, 0, 0, 0, 0, n] for k in v.d.TASKS},
                {k: (n, n, n) for k in v.d.TASKS},
            )

        a, s, e = row(24, 60), row(48, 50), row(72, 40)
        self.assertTrue(all(v.effect(a, s, e).values()))
        s[0]["expression"][0] -= 1
        self.assertFalse(v.effect(a, s, e)["reuse"])
        s[1]["word"] = (47, 47, 47)
        self.assertFalse(v.effect(a, s, e)["new"])


if __name__ == "__main__":
    unittest.main()
