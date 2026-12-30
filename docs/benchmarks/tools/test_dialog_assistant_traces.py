import tempfile
import unittest
from pathlib import Path

import dialog_assistant_traces as t


class TraceTest(unittest.TestCase):
    def setUp(self):
        self.items = list(t.t.cases("word", "pair"))[:2]
        self.base = [
            {
                "key": q.key,
                "prompt_sha256": t.b.sha(q.prompt),
                "text": self.items[0].answer,
                "tokens": 2,
                "prompt_tokens": 7,
                "stop": "stop",
                "ids": [4, 1],
            }
            for q in self.items
        ]

    def test_equal_totals_can_hide_a_complete_switch(self):
        changed = [dict(x, text=self.items[1].answer, ids=[3, 1]) for x in self.base]
        tally = t.delta(self.items, self.base, changed, False)
        self.assertEqual(
            tally, {"n": 2, "before": 1, "now": 1, "lost": 1, "gained": 1, "changed": 2}
        )
        self.assertRaises(ValueError, t.delta, self.items, self.base, changed, True)
        changed[0]["prompt_tokens"] -= 1
        self.assertRaises(ValueError, t.delta, self.items, self.base, changed, False)

    def test_control_checks_token_sequences_even_with_the_same_score(self):
        self.assertEqual(t.delta(self.items, self.base, self.base, True)["changed"], 0)
        modified = [dict(x, ids=[8, 1]) for x in self.base]
        self.assertRaises(ValueError, t.delta, self.items, self.base, modified, True)

    def test_paired_criteria_require_two_other_graphs_and_an_intermediate_effect(self):
        losses = {k: dict.fromkeys(t.SCALES, 0) for k in t.joint.ARMS}
        losses["all"]["0"] = 32
        losses["all"]["0.325"] = 1
        losses["fixed"]["0"] = 1
        self.assertFalse(t.meets(losses))
        losses["oja"]["0"] = 1
        self.assertTrue(t.meets(losses))
        losses["all"]["0.325"] = 33
        self.assertFalse(t.meets(losses))
        losses["all"]["0.65"] = -1
        self.assertRaises(ValueError, t.meets, losses)
        self.assertRaises(ValueError, t.meets, {})

    def test_refuse_substitution_before_running_inference(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            settings = list(map(str, t.trainer.recipe("all", t.trainer.SEED)))
            checkpoint = root / (t.trainer.training.recipe_stem(settings) + ".nvt")
            checkpoint.write_bytes(b"other graph")
            meta = {"settings": settings, "sha256": "wrong", "engine_sha256": "wrong"}
            self.assertRaises(ValueError, t.capture, {"meta": meta}, {}, root, checkpoint)


if __name__ == "__main__":
    unittest.main()
