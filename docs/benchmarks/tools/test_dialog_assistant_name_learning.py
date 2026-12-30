import unittest
from collections import Counter

import dialog_assistant_name_learning as m


class NameLearningTest(unittest.TestCase):
    def test_examples_are_exclusive_and_balanced(self):
        rows = m.t.training()[: m.COUNT]
        base = m.lessons("single")
        changed = m.lessons("varied")
        self.assertEqual(len(base), 3072)
        for q, (a, fixed), (b, many) in zip(rows, base, changed, strict=True):
            self.assertEqual(set(fixed), set(many))
            self.assertTrue(all(fixed[k] != many[k] for k in fixed))
            self.assertEqual(q.answer in fixed, q.answer in many)
            self.assertNotEqual(a.prompt, b.prompt)
            words = m.t.THINGS if q.task == "word" else m.t.NAMES
            for k, v in many.items():
                self.assertNotIn((words.index(v) - words.index(k)) % 16, (0, 4, 8, 12))
            for k, v in fixed.items():
                self.assertEqual((words.index(v) - words.index(k)) % 16, 8)
        for s in (base, changed):
            for task in m.p.TASKS:
                kinds = Counter()
                for q, (new, links) in zip(rows, s, strict=True):
                    if q.task == task:
                        kinds[len(links), q.answer != new.answer] += 1
                self.assertEqual(kinds, {(1, False): 512, (1, True): 512, (2, True): 512})

    def test_frozen_inventory_and_bad_calls(self):
        self.assertEqual(list(map(int, m.selection().splitlines())), list(range(12544)))
        self.assertEqual(m.settings("varied", 17034), m.settings("single", 17034))
        self.assertRaises(ValueError, m.extend, "bad", m.t.training()[0])
        self.assertRaises(ValueError, m.extend, "single", m.t.panel()[0])
        self.assertRaises(ValueError, m.extend, "single", m.t.training()[3072])
        self.assertRaises(ValueError, m.verify_tokens, "single", {})

    def test_thresholds(self):
        def row(target, bare, both):
            return {
                k: {"right": n}
                for k, n in zip(("target", "bare", "both"), (target, bare, both), strict=True)
            }

        fixed = {"word": row(8, 30, 8), "change": row(8, 30, 8)}
        good = {"word": row(16, 25, 24), "change": row(32, 25, 24)}
        self.assertEqual(m.effect(fixed, good), {"primary": True, "both": True})
        bad = {"word": row(15, 25, 23), "change": row(33, 25, 24)}
        self.assertEqual(m.effect(fixed, bad), {"primary": False, "both": False})
        good["word"]["bare"]["right"] -= 1
        self.assertFalse(m.effect(fixed, good)["primary"])


if __name__ == "__main__":
    unittest.main()
