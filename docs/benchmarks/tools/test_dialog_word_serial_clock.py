import unittest
from itertools import chain

import dialog_word_serial_clock as t


class ClockTest(unittest.TestCase):
    def test_event_budget_and_same_training_examples(self):
        seed = t.s.SEEDS.start
        for kind in t.RECIPES:
            base = next(
                r
                for r in t.r.read(t.SOURCES[kind])["runs"]
                if r["arm"] == kind and r["seed"] == seed
            )
            for clock, (d, x, y) in t.CLOCKS.items():
                g, plan, args, wait = t.program(seed, kind + "-" + clock)
                self.assertEqual(wait, x)
                self.assertEqual(int(args[5]), d)
                self.assertEqual("--input-pauses" in args, bool(x))
                self.assertEqual("--response-wait" in args, bool(x))
                self.assertEqual("--output-wait" in args, bool(y))
                self.assertEqual(t.w.sha(t.w.prepare(plan, t.s.EPOCHS)[0]), base["train"])
                self.assertEqual(
                    sum(
                        (d + x) * len(q.prompt) + (d + y) * (len(q.answer) - 1)
                        for q in chain.from_iterable(plan)
                    ),
                    t.ticks(clock),
                )
                self.assertEqual(len(t.b.questions(t.h.pool(g))), 612)
            self.assertEqual(t.ticks("held"), t.ticks("pulse"))

    def test_checkpoints_are_part_of_the_control(self):
        base = t.r.read(t.SOURCES["mixed"])["runs"][0]
        record = dict(base, arm="mixed-held")
        t.compare(record, base)
        record["final"] = "0" * 64
        with self.assertRaises(ValueError):
            t.compare(record, base)


if __name__ == "__main__":
    unittest.main()
