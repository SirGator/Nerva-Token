import unittest

import dialog_assistant_wording as d


class WordingTest(unittest.TestCase):
    def test_exactly_one_different_input_and_a_permutation(self):
        old = [1, 2, 3, 4]
        new = [1, 8, 3, 4]
        d.validate((old, new, old[::-1], new[::-1]))
        for bad in ([4, 3, 7, 1], [4, 2, 3, 1], [4, 3, 8], [4, 2, 8, 1]):
            self.assertRaises(ValueError, d.validate, (old, new, old[::-1], bad))
        self.assertRaises(ValueError, d.validate, (old, old, old[::-1], old[::-1]))
        self.assertRaises(ValueError, d.validate, (old, new, old, new))

    def test_rewording_keeps_every_content_and_order(self):
        p = d.panels()
        for style in d.STYLES:
            content = [(q.key, q.answer) for q in p[style]]
            known = [(q.key, q.answer) for task in d.TASKS for q in d.t.cases(task, "pair")]
            self.assertEqual(known, content)
        self.assertTrue(p["source"][0].prompt.startswith("Nenne das erste Wort. "))
        self.assertTrue(p["both"][0].prompt.endswith("? Schreibe das erste Wort."))
        self.assertTrue(p["source"][96].prompt.endswith(" Nur den Python-Ausdruck."))
        self.assertTrue(p["both"][96].prompt.startswith("Nenne den Python-Ausdruck. "))

    def test_interaction_and_whole_groups(self):
        r = [True] * 8
        self.assertEqual(d.summary([r, r, r, r]), [8, 8, 8, 8, 0, 0, 8, 2])
        self.assertEqual(d.summary([r, r, [False] + r[1:], r]), [8, 8, 7, 8, 1, 1, 7, 1])
        self.assertRaises(ValueError, d.summary, [r, r, r, [True] * 7])


if __name__ == "__main__":
    unittest.main()
