import unittest
from collections import Counter

import dialog_identifier_echo as e


class EchoTest(unittest.TestCase):
    def test_examples_are_not_extra_updates(self):
        for arm in e.ARMS:
            lessons = e.lessons(arm)
            self.assertEqual(len(lessons), 18)
            seen = Counter()
            for parts in lessons:
                indices = [j for a, b in parts for j in range(a, b)]
                self.assertEqual(sorted(j % e.B for j in indices), list(range(e.B)))
                seen.update(indices)
            self.assertEqual([seen[i] for i in range(2 * e.B)], [12] * e.B + [6] * e.B)

    def test_same_content_cue_unchanged_target(self):
        for q in e.base.task.panel():
            a = e.augment(q, "after")
            b = e.augment(q, "before")
            self.assertEqual(Counter(a.prompt), Counter(b.prompt))
            self.assertEqual((a.answer, b.answer), (q.answer, q.answer))
            self.assertEqual(a.prompt, q.prompt + " Variable: " + q.name + ".")
            self.assertEqual(b.prompt, "Variable: " + q.name + ". " + q.prompt)
        self.assertEqual(len({q.key for q in e.cases()}), 3 * e.pref.PANEL)
        with self.assertRaises(ValueError):
            e.lessons("test")
