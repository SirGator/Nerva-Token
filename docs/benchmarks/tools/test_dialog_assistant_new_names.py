import unittest

import dialog_assistant_new_names as m


class NovelNameTest(unittest.TestCase):
    def test_exact_credit_stays_separate(self):
        q = m.questions()[0]
        self.assertEqual(q.answer, "Zaluko")
        for text, reason, only, stopped in [
            ("Zaluko", "stop", 1, 1),
            ("Zaluko und Pefuma", "stop", 0, 0),
            ("Das Wort ist **Zaluko**.", "stop", 1, 1),
            ("Zaluko", "length", 1, 0),
        ]:
            c = m.spelling(q, {"text": text, "stop": reason})
            self.assertEqual(c["mentioned"], 1)
            self.assertEqual(c["unique"], only)
            self.assertEqual(c["finished_unique"], stopped)
            self.assertEqual(m.b.correct(q, text, reason), text == "Zaluko" and reason == "stop")
        self.assertRaises(ValueError, m.spelling, m.questions()[-1], {})

    def test_three_separate_tasks(self):
        self.assertEqual(len(m.questions()), 288)
        for t in m.t.NOVEL:
            self.assertEqual(sum(q.task == t for q in m.questions()), 96)


if __name__ == "__main__":
    unittest.main()
