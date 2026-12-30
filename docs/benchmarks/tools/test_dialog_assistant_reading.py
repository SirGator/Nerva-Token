import unittest

import dialog_assistant_reading as r


class NaturalExercises(unittest.TestCase):
    def test_article_header_removed_dates_retained(self):
        first = r.first_sentence("Beispiel\n\n== Leben ==\nAm 19. Januar kam Udo. Dann Lea.")
        self.assertEqual(first, "Am 19. Januar kam Udo.")
        self.assertIsNone(r.first_sentence("Stadt\n\n== Namen =="))
        self.assertIsNone(r.first_sentence("Titel\n" + ("ä" * 120) + "."))

    def test_annotation_must_be_in_presented_sentence(self):
        c = "Bank\n\n== Zahl ==\nEva bekommt drei Euro. Kai bekommt drei Euro."
        rows = [
            (idx, c, q, {"answer_start": [offset], "text": ["drei"]})
            for idx, q, offset in (
                (1, "Wie viel bekommt Eva?", c.index("drei")),
                (2, "Wie viel bekommt Kai?", c.rindex("drei")),
                (3, "Wer bekommt drei Euro?", c.index("drei")),
            )
        ]
        found = list(r.short_rows(rows))
        self.assertEqual(len(found), 1)
        item = found[0][-1]
        self.assertEqual(item.key, "read-1")
        self.assertEqual(item.answer, "drei")
        self.assertNotIn("Kai", item.prompt)

    def test_article_and_repeated_answer_excluded(self):
        rows = [
            (topic, str(i), str(i), r.tasks.Case(str(i), "read", str(i), answer))
            for i, (topic, answer) in enumerate(
                [("T", "eins"), ("T", "zwei"), ("R", "Eins"), ("R", "drei")]
            )
        ]
        train, dev = r.split(rows, 1, 1)
        self.assertEqual((train[0].answer, dev[0].answer), ("drei", "eins"))
        with self.assertRaises(ValueError):
            r.split(rows, 1, 2)
