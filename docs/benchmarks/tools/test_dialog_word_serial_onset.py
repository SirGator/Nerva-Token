import unittest

import dialog_word_serial_onset as v


class TimingTest(unittest.TestCase):
    def test_only_clock_and_gate_change(self):
        seed = v.s.SEEDS.start
        expected = v.h.batches(seed, "balanced", v.h.partitions(seed))
        for name, (gate, clock) in v.ARMS.items():
            parts, plan, args, wait = v.program(seed, name)
            self.assertEqual(wait, v.CLOCKS[clock][0])
            self.assertEqual(plan, expected * 4)
            self.assertEqual(len(plan), 6000)
            self.assertEqual("--input-pauses" in args, bool(wait))
            self.assertEqual("--response-wait" in args, bool(v.CLOCKS[clock][1]))
            self.assertNotIn("--output-wait", args)
            self.assertEqual(args[5], "1")
            start = args.index("--cell-gate") + 1
            self.assertEqual(tuple(map(float, args[start : start + 3])), v.GATES[gate])
            self.assertEqual(len(v.b.questions(v.h.pool(parts))), 612)
            if clock in ("fast", "both") and gate == "strong":
                self.assertEqual(args, v.t.settings(seed, "fast" if clock == "fast" else "input"))

    def test_distinct_clock_budgets(self):
        seed = v.s.SEEDS.start
        _, plan, _, _ = v.program(seed, "mild-both")
        costs = []
        for before, after in v.CLOCKS.values():
            costs.append(
                sum(
                    len(q.prompt) + len(q.answer) - 1 + before * (len(q.prompt) - 1) + after
                    for block in plan
                    for q in block
                )
            )
        self.assertEqual(costs, [864000, 1224000, 1008000, 1368000])


if __name__ == "__main__":
    unittest.main()
