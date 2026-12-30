import unittest

import dialog_assistant_timing as x


class TimingTest(unittest.TestCase):
    def test_only_waits_change(self):
        plan = x.trainer.recipe("all", 17034)
        for arm, waits in x.CLOCKS.items():
            settings = x.settings(arm, 17034)
            self.assertEqual(settings[: len(plan)], plan)
            values = x.trainer.delays(settings)
            self.assertEqual((values.get("response_wait", 0), values.get("output_wait", 0)), waits)
        self.assertEqual(list(map(x.ticks, x.CLOCKS)), [18556416, 19651752, 20747088, 19459584])

    def test_total_and_individual(self):
        ref = dict.fromkeys(x.t.TASKS, 40)
        changed = {**ref, "json": 86, "identifier": 30, "word": 16}
        self.assertEqual(x.contrast(ref, changed), (36, -24, True))
        self.assertFalse(x.contrast(ref, {**changed, "word": 15})[2])
        self.assertFalse(x.contrast(ref, {**changed, "identifier": 29, "json": 87})[2])
        self.assertFalse(x.contrast(ref, {**changed, "json": 85})[2])


if __name__ == "__main__":
    unittest.main()
