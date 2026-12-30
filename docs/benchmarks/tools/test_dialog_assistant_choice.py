import unittest

import dialog_assistant_choice as x


def output(q):
    return {
        "text": q.answer,
        "key": q.key,
        "prompt_sha256": x.b.sha(q.prompt),
        "stop": "stop",
        "tokens": 1,
        "prompt_tokens": 1,
    }


class InstructionPairs(unittest.TestCase):
    def test_same_score_for_sticking_to_one_answer_masks_opposite_behaviors(self):
        items = list(x.t.cases("word", "pair"))[:4]
        z = [output(q) for q in items]
        z[1]["text"] = items[0].answer
        z[2]["text"] = items[3].answer
        same = x.assess(items, z)["word"]
        self.assertEqual(
            (same["individual"], same["instruction", "left"], same["instruction", "right"]),
            (2, 1, 1),
        )
        z = [output(q) for q in items]
        z[2]["text"], z[3]["text"] = z[3]["text"], z[2]["text"]
        both = x.assess(items, z)["word"]
        self.assertEqual(
            (both["individual"], both["instruction", "both"], both["instruction", "swapped"]),
            (2, 1, 1),
        )
        z[1]["stop"] = "length"
        self.assertEqual(x.assess(items, z)["word"]["instruction", "partial_outside"], 1)

    def test_oracle_and_invariance(self):
        examples = {"pair": x.t.panel()[:768], "new": x.t.panel()[1536:]}
        obs = {k: [output(q) for q in rows] for k, rows in examples.items()}
        for (_, task), d in x.metrics(examples, obs).items():
            self.assertEqual(d["instruction", "both"], 48)
            self.assertEqual(d["quarters"], 24)
            self.assertEqual(d["invariant"], 48 if task in x.SAME else 0)
            self.assertEqual(d["content", "both"], 0 if task in x.SAME else 48)

    def test_strict_matching_without_guessing_an_answer(self):
        items = list(x.t.cases("evidence", "new"))[:4]
        z = [output(q) for q in items]
        z[0]["text"] = "unbekannt"
        z[1]["text"] = "unbekannt"
        z[2]["text"] = ""
        z[3]["text"] = "Die Antwort ist unbekannt."
        a = x.assess(items, z)["evidence"]
        self.assertEqual(
            (a["individual"], a["instruction", "right"], a["instruction", "outside"], a["empty"]),
            (1, 1, 1, 1),
        )
        for order in ((0, 1, 2), (0, 1, 3, 2)):
            with self.assertRaises(ValueError):
                x.assess([items[i] for i in order], [z[i] for i in order])
        with self.assertRaises(ValueError):
            x.classify(items[0], items[2], z[0], z[2])


if __name__ == "__main__":
    unittest.main()
