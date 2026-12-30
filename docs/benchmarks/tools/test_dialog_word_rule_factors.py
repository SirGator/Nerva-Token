import unittest
from copy import deepcopy
from itertools import product

import dialog_word_rule_factors as f


class FactorTest(unittest.TestCase):
    def test_exact_seed_change_and_timetable(self):
        self.assertEqual(len(f.SEEDS), 40)
        for s in f.SEEDS:
            self.assertEqual(f.SWAP[f.SWAP[s]], s)
            self.assertEqual(abs(f.SWAP[s] - s), 20)
        for arm in f.ARMS.values():
            old = f.t.settings(f.SEEDS[0], arm)
            new = f.settings(f.SEEDS[0], arm)
            self.assertEqual(
                [i for i, (a, b) in enumerate(zip(old, new, strict=True)) if a != b], [7]
            )
            self.assertEqual(new[7], str(f.SEEDS[1]))

    def test_match_checks_training_and_assessment(self):
        old = f.r.read(f.EARLY)["runs"][0]
        new = deepcopy(old)
        new["settings"] = f.settings(old["seed"], f.ARMS[old["arm"]])
        f.check_match(old, new)
        new["stream"]["inputs"] = "changed"
        with self.assertRaises(ValueError):
            f.check_match(old, new)

    def test_corners_and_signed_terms(self):
        for a, b, c, d in product((-72, 0, 72), repeat=4):
            graph, experience, interaction = f.decompose(a, b, c, d)
            self.assertEqual(graph + experience, 2 * (a - d))
            self.assertEqual(graph - experience, 2 * (b - c))
            self.assertEqual(interaction, (a - b) - (c - d))
        same, extra = {}, {}
        for arm in f.ARMS:
            for i, s in enumerate(f.PAIRS[0]):
                same[s, arm] = {"joint": 5 + 3 * i if arm == "verb" else 2}
                extra[s, arm] = {"joint": 15 + 3 * i if arm == "verb" else 2}
        self.assertEqual(f.square(same, extra, f.PAIRS[0], "joint", "benefit"), (3, 16, 13, 6))

    def test_pure_graph_schedule_and_interaction(self):
        for row, expected in [
            ((4, 4, 0, 0), [4, 0, 0]),
            ((4, 0, 4, 0), [0, 4, 0]),
            ((2, -2, -2, 2), [0, 0, 4]),
        ]:
            summary = f.evaluate([row] * 3)
            self.assertEqual(summary["absolute"], [3 * v for v in expected])
            self.assertEqual(summary["bounds"], [summary["gap"]] * 2)
        with self.assertRaises(ValueError):
            f.evaluate([(1, 2, 3)])
