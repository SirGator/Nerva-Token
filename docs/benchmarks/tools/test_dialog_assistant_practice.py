import unittest
from collections import Counter

import dialog_assistant_practice as a

t = a.t


class Development(unittest.TestCase):
    def test_coupled_targets(self):
        totals = {"new": {"groups": 24}, "read": {"right": 8}}
        joint = Counter(dict.fromkeys(t.TASKS, 12))
        self.assertTrue(a.objective(totals, joint))
        joint["word"] -= 1
        self.assertFalse(a.objective(totals, joint))
        joint["word"] += 10
        joint["json"] = 5
        self.assertFalse(a.objective(totals, joint))
        joint["json"] = 6
        totals["new"]["groups"] = 23
        self.assertFalse(a.objective(totals, joint))
        totals["new"]["groups"] = 24
        totals["read"]["right"] = 7
        self.assertFalse(a.objective(totals, joint))

    def test_same_response_timing_during_training_and_assay(self):
        plan = a.recipe("all", a.SEED)
        self.assertEqual(a.delays(plan), {})
        self.assertEqual(
            a.delays(plan + ["--output-wait", 2, "--response-wait", "1"]),
            {"response_wait": 1, "output_wait": 2},
        )
        for opts in (
            ["--output-wait"],
            ["--response-wait", -1],
            ["--output-wait", 1, "--output-wait", 1],
        ):
            self.assertRaises(ValueError, a.delays, plan + opts)

    def test_uniform_input_spacing_precedes_answer_options(self):
        plan = a.recipe("all", a.SEED) + ["--output-wait", 3]
        option = ["--input-pauses", "uniform", 1, 1]
        self.assertEqual(
            list(a.delays(plan + option).items()), [("input_wait", 1), ("output_wait", 3)]
        )
        for bad in [
            option + option,
            option[:-1],
            ["--input-pauses", "even", 1, 1],
            ["--input-pauses", "uniform", 2, 4],
            ["--input-pauses", "uniform", 0, 1],
        ]:
            self.assertRaises(ValueError, a.delays, plan + bad)

    def test_only_plasticity_settings_change(self):
        settings = a.recipe("all", a.SEED)
        self.assertEqual(settings[8], "plastic")
        self.assertIn("--writes", settings)
        for name, value in (("oja", "oja"), ("structure", "growth,formation,pruning")):
            self.assertEqual(a.recipe(name, a.SEED), [*settings, "--plasticity", value])
        settings[8] = "fixed"
        self.assertEqual(a.recipe("fixed", a.SEED), settings)
        with self.assertRaises(ValueError):
            a.recipe("unknown", a.SEED)

    def test_same_content_both_wordings_required(self):
        rows = t.panel()
        panels = {"pair": rows[:768], "phrase": rows[768:1536]}
        obs = {
            "answers": {
                name: a.b.record_keys(
                    [
                        {
                            "key": q.key,
                            "prompt": q.prompt,
                            "prompt_tokens": 2,
                            "tokens": 2,
                            "text": q.answer,
                            "stop": "stop",
                        }
                        for q in tasks
                    ]
                )
                for name, tasks in panels.items()
            }
        }
        obs["answers"]["pair"][0]["text"] = "wrong"
        obs["answers"]["phrase"][4]["text"] = "wrong"
        _, total, joint = a.scores(obs, panels)
        self.assertEqual((total["pair"]["groups"], total["phrase"]["groups"]), (191, 191))
        self.assertEqual(sum(joint.values()), 190)
        self.assertEqual(joint["word"], 22)
