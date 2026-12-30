import json
import unittest
from collections import Counter

import dialog_identifier_compound_reference as subject


class SameQuestions(unittest.TestCase):
    def setUp(self):
        self.items = subject.items()
        self.rows = [
            {"key": q.key, "prompt": q.prompt, "text": q.answer, "tokens": 5, "stop": "stop"}
            for q in self.items
        ]

    def test_operator_balance_and_group_boundaries(self):
        self.assertEqual(list(Counter(q.op for q in self.items).values()), [12] * 8)
        for i in range(0, len(self.items), 4):
            a, b, c, d = self.items[i : i + 4]
            self.assertEqual(a.name, "_".join(b.name.split("_")[::-1]))
            self.assertEqual((a.answer, b.answer), (c.answer, d.answer))
            self.assertEqual((a.prompt + ".", b.prompt + "."), (c.prompt, d.prompt))
        self.rows[0]["text"] = "`" + self.rows[0]["text"] + "`"
        self.rows[-1]["stop"] = "length"
        self.rows[-1]["tokens"] = 32
        c, flags = subject.measure(self.rows)
        self.assertEqual(c["strict"], 94)
        self.assertEqual(c["strict_terminal"], 47)
        self.assertEqual(c["strict_late"], 47)
        self.assertEqual(c["strict_pairs"], 22)
        self.assertEqual(c["markdown_allowed_pairs"], 23)
        self.assertFalse(flags[0])
        self.assertFalse(flags[-1])
        with self.assertRaises(ValueError):
            subject.measure(list(reversed(self.rows)))

    def test_model_and_server_profile(self):
        data = json.loads(subject.PROFILE.read_text())
        data.update(panel=subject.PANEL, records=self.rows)
        self.assertEqual(subject.audit(data)[0]["strict_pairs"], 24)
        with self.assertRaises(ValueError):
            subject.audit(dict(data, panel="changed"))
        with self.assertRaises(ValueError):
            subject.audit(dict(data, engine_sha256="changed"))
        data["options"].append("--altered")
        with self.assertRaises(ValueError):
            subject.audit(data)
        with self.assertRaises(ValueError):
            subject.student({"arm": "late"})

    def test_explicit_followup_preserves_answers_and_distinguishes_assignments(self):
        import dialog_identifier_compound_clarify as alt

        qs = alt.items()
        for q, b in zip(qs, self.items, strict=True):
            self.assertEqual((q.key, q.answer, q.prompt), (b.key, b.answer, alt.PREFIX + b.prompt))
        with self.assertRaises(ValueError):
            subject.measure(self.rows, questions=qs)
        self.rows[0]["text"] = "`preis_gesamt += 3`"
        c, flags = subject.measure(self.rows)
        self.assertEqual(c["augmented"], 1)
        self.assertFalse(flags[0])
        self.assertEqual(c["markdown_allowed"], 95)
        self.assertEqual(c["hits_+"], 11)
