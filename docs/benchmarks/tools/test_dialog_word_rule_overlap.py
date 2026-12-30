import unittest
from collections import Counter
from itertools import chain, product

import dialog_word_rule_overlap as z


class Overlap(unittest.TestCase):
    def test_equal_goals_positions_and_marginals(self):
        for seed in z.SEEDS:
            control = list(chain.from_iterable(z.l.batches(seed, "bridge", 16)))
            for plan in z.PLANS:
                rows = list(chain.from_iterable(z.batches(seed, plan, 16)))
                self.assertEqual(len(set(rows)), 288)
                self.assertEqual([q.answer for q in rows], [q.answer for q in control])
                self.assertEqual(
                    [q.prompt.partition(" Wort. ")[2] for q in rows],
                    [q.prompt.partition(" Wort. ")[2] for q in control],
                )
                cues = list(chain(z.instructions(seed, plan, 0), z.instructions(seed, plan, 1)))
                for j in (0, 1):
                    self.assertEqual(
                        Counter((a[j], sum(a) % 2) for a in cues),
                        {k: 2 for k in product(range(4), range(2))},
                    )
                self.assertEqual(len(z.held(seed, plan)), 4)
                if plan == "bridge":
                    self.assertEqual(rows, control)
                else:
                    for idx in (0, 1):
                        for m in (0, 1):
                            overlap = [
                                {q[1 - idx] for q in cues if q[idx] == v} for v in (m, m + 2)
                            ]
                            self.assertEqual(len(overlap[0] & overlap[1]), 2)

    def test_same_test_commands(self):
        for s in z.SEEDS:
            split = z.groups(s, "bridge")
            self.assertEqual(split["first"] | split["second"], split["held"])
            for i, k in enumerate(z.PLANS[1:]):
                self.assertEqual(split[k], z.groups(s, k)[k])
                self.assertEqual(len(split[k]), 2)
                self.assertTrue(all((a + b) % 2 == i for a, b in z.held(s, k)))
                fresh = {q.prompt: q.answer for q in z.l.panel(s)}
                c = z.score(s, k, fresh)
                self.assertEqual(c["novel", k, "full"], 12)
                self.assertEqual(c["train", "all"], 18)

    def test_auxiliary_intervals_and_cutoffs(self):
        rows = z.batches(16530, "second", 16)
        curve = [{"update": 16, "targets": 768, "train_objective": 1, "interval_mass": 912}]
        z.weight(curve, rows, "paired")
        curve[0]["interval_mass"] += 1
        with self.assertRaises(ValueError):
            z.weight(curve, rows, "paired")
        by = {
            (s, name, z.l.EPOCHS): Counter({("novel", "seen", "full"): 9})
            for s, name in product(z.SEEDS, z.ARMS)
        }
        for s in list(z.SEEDS)[:3]:
            for k in z.PLANS[1:]:
                by[s, "plain-" + k, z.l.EPOCHS]["novel", k, "full"] = 4
        self.assertEqual(z.evaluate(by, "plain"), (0, 24, 3, 72, True))
        self.assertFalse(z.evaluate(by, "paired")[-1])
        by[z.SEEDS[0], "plain-first", z.l.EPOCHS]["novel", "seen", "full"] -= 1
        self.assertFalse(z.evaluate(by, "plain")[-1])


if __name__ == "__main__":
    unittest.main()
