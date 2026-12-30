import unittest
from contextlib import redirect_stdout
from io import StringIO

import dialog_assistant_joint as p


class JointStudy(unittest.TestCase):
    def test_interaction_from_either_factor(self):
        data = {"fixed": 20, "oja": 12, "structure": 24, "all": 36}
        a, b, c, d, interaction = p.effects(data)
        self.assertEqual((a, b, c, d, interaction), (-8, 12, 4, 24, 20))
        self.assertEqual(interaction, d - c)
        self.assertTrue(p.gained({"eight": 20, "new4": -4, "read": -2}))
        for key in ("eight", "new4", "read"):
            gain = {"eight": 20, "new4": -4, "read": -2}
            gain[key] -= 1
            self.assertFalse(p.gained(gain))

    def test_pairing_not_only_totals(self):
        a, b = [True, False, True, False], [True, True, False, False]
        self.assertEqual(p.overlap(a, b), (1, 1, 1, 1))
        with self.assertRaises(ValueError):
            p.overlap(a, b[:-1])
        with self.assertRaises(ValueError):
            p.groups(a[:-1])
        sections = p.b.t.panel()
        by = {
            "pair": sections[:768],
            "phrase": sections[768:1536],
            "new": sections[1536:],
            "read": [p.t.Case("read", "read", "q", "a")],
        }
        answers = {
            k: [
                {
                    "key": q.key,
                    "prompt_sha256": p.b.sha(q.prompt),
                    "tokens": 1,
                    "prompt_tokens": 1,
                    "text": q.answer,
                    "stop": "stop",
                }
                for q in values
            ]
            for k, values in by.items()
        }
        answers["pair"][1]["stop"] = "length"
        answers["phrase"][2]["text"] = "wrong"
        answers["phrase"][4]["text"] = "wrong"
        with redirect_stdout(StringIO()):
            scores = p.summary("control", by, answers)
        self.assertEqual(sum(scores["both"]), 765)
        self.assertEqual(sum(scores["eight"]), 190)
        self.assertEqual(sum(scores["new4"]), 72)

    def test_match_all_four_arms(self):
        rows = {
            k: {
                "arm": k,
                "seed": p.trainer.SEED,
                "meta": {"engine_sha256": "X", "training_sha256": "Y", "device": 0},
            }
            for k in p.ARMS
        }
        p.design(rows)
        rows["oja"]["meta"]["training_sha256"] = "Z"
        with self.assertRaises(ValueError):
            p.design(rows)
        rows.pop("oja")
        with self.assertRaises(ValueError):
            p.design(rows)


if __name__ == "__main__":
    unittest.main()
