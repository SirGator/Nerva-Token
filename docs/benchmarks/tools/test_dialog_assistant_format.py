import unittest

import dialog_assistant_format as f


class Formatting(unittest.TestCase):
    def grade(self, task, target, actual, stop="stop"):
        return f.credit(f.t.Case("test", task, "q", target), {"text": actual, "stop": stop})

    def test_only_complete_wrappers(self):
        for target in ("i + 2", "gesamt_preis // 3"):
            for candidate in ("`" + target + "`", "```python\n" + target + "\n```"):
                self.assertEqual(self.grade("expression", target, candidate), "markup")
                self.assertEqual(self.grade("expression", target, candidate, "length"), "length")
                self.assertEqual(self.grade("expression", target, candidate + "\nZusatz"), "other")
        self.assertEqual(self.grade("word", "Berg", "Das Wort ist **Berg**."), "other")
        self.assertEqual(self.grade("word", "Berg", "**Berg**"), "markup")
        self.assertEqual(self.grade("word", "Berg", "**BERG**"), "other")
        self.assertEqual(self.grade("json", '["Anna",1]', '```json\n["Anna",true]\n```'), "other")

    def test_binary_order_differs_from_identifiers(self):
        self.assertEqual(self.grade("order", "ja", "Ja"), "case")
        self.assertEqual(self.grade("order", "nein", "**Nein**"), "markup_case")
        self.assertEqual(self.grade("evidence", "unbekannt", "UNBEKANNT"), "case")
        self.assertEqual(self.grade("order", "ja", "Ja."), "other")
        self.assertEqual(self.grade("word", "ja", "Ja"), "other")
        self.assertEqual(self.grade("expression", "n + 4", "N + 4"), "other")
        self.assertEqual(self.grade("expression", "n + 4", "4 + n"), "strict")

    def test_aggregate_leaves_primary_failures_visible(self):
        items = list(f.t.cases("order", "pair"))[:4]
        rows = [
            {
                "text": q.answer.capitalize(),
                "key": q.key,
                "prompt_sha256": f.b.sha(q.prompt),
                "tokens": 1,
                "prompt_tokens": 2,
                "stop": "stop",
            }
            for q in items
        ]
        c = f.table(items, rows)["order"]
        self.assertEqual((c["strict"], c["case"], c["primary"], c["secondary"]), (0, 4, 0, 1))
        rows[0]["stop"] = "length"
        self.assertEqual(f.table(items, rows)["order"]["secondary"], 0)


if __name__ == "__main__":
    unittest.main()
