import unittest
from collections import Counter

import dialog_assistant_transfer as b

t = b.t


def exact(items):
    return b.record_keys(
        [
            {
                "key": r.key,
                "prompt": r.prompt,
                "tokens": 1,
                "prompt_tokens": 2,
                "text": r.answer,
                "stop": "stop",
            }
            for r in items
        ]
    )


class Transfer(unittest.TestCase):
    def test_strict_stop_and_semantic_fields(self):
        item = next(t.cases("expression", "pair"))
        self.assertEqual(item.answer, "x + 1")
        self.assertTrue(b.correct(item, "1+x", "stop"))
        for bad in (
            "x+=1",
            "x+(1+0)",
            "x + True",
            "y + 1",
            "x + 1 #",
            "x + 2",
            "x // 1",
            "print(x+1)",
        ):
            self.assertFalse(b.correct(item, bad, "stop"))
        word = next(t.cases("word", "pair"))
        self.assertFalse(b.correct(word, word.answer, "length"))
        self.assertFalse(b.correct(word, word.answer.lower(), "stop"))
        self.assertTrue(b.correct(word, "  " + word.answer + "\n", "stop"))

    def test_duplicate_keys_and_types(self):
        item = list(t.cases("json", "pair"))[1]
        self.assertTrue(b.correct(item, '{ "nr": 1, "name": "Lina" }', "stop"))
        for bad in (
            '{"nr":false,"nr":1,"name":"Lina"}',
            '{"nr":true,"name":"Lina"}',
            '{"nr":1.0,"name":"Lina"}',
            '["Lina",1]',
            '{"nr":"1","name":"Lina"}',
            '{"nr":1,"name":"Lina","extra":null}',
            '{"nr":NaN,"name":"Lina"}',
        ):
            self.assertFalse(b.correct(item, bad, "stop"))

    def test_joint_required_not_majority(self):
        qs = t.panel()[:768]
        rows = exact(qs)
        total = sum(b.detail(qs, rows).values(), Counter())
        self.assertEqual((total["groups"], total["right"]), (192, 768))
        for row in rows[::4]:
            row["stop"] = "length"
        total = sum(b.detail(qs, rows).values(), Counter())
        self.assertEqual((total["groups"], total["right"]), (0, 576))
        with self.assertRaises(ValueError):
            b.detail(qs, rows[:-1])
        with self.assertRaises(ValueError):
            b.detail(qs[:-1], rows[:-1])
        rows[0]["prompt_sha256"] = rows[1]["prompt_sha256"]
        with self.assertRaises(ValueError):
            b.detail(qs, rows)

    def test_reading_does_not_count_arbitrary_substrings(self):
        items = [t.Case("read-0", "read", "Ein kurzes Buch.\nWie lang?", "kurz")]
        rows = exact(items)
        rows[0]["text"] = "Buch"
        score = b.detail(items, rows)["read"]
        self.assertEqual((score["contained"], score["right"]), (1, 0))
