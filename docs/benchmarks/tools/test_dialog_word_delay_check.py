import unittest

import dialog_word_delay_check as x


class IndependentComparison(unittest.TestCase):
    def test_matched_design(self):
        self.assertEqual(len(x.SEEDS), 20)
        self.assertEqual(len(x.ARMS), 4)
        self.assertEqual({x.t.budget(c) for c in x.ARMS.values()}, {4 * 2448 * 24})
        design = {}
        for arm in x.ARMS:
            groups, seq, opts = x.study.plan(16808, arm)
            design[arm] = seq
            self.assertEqual(len(groups["novel"]), 12)
            self.assertEqual(
                opts[opts.index("--cell-gate") + 1], "-6" if arm.endswith("more") else "-4"
            )
            self.assertEqual(
                opts[opts.index("--input-pauses") + 2],
                "0,2:2,2:4,2:4,2:6,2:8" if arm.startswith("spread") else "2:4",
            )
        self.assertTrue(all(v == design["spread-more"] for v in design.values()))

    def test_shared_identities_only(self):
        items = {(1, "a", i, "intact"): {"AB", "BA"} if i != 7 else {"AB", "BC"} for i in range(9)}
        self.assertEqual(x.joint(items, 1, "a", range(9)), {"AB"})
        self.assertEqual(x.paired([5] * 12 + [1] * 8, [1] * 20), (48, 12))
        with self.assertRaises(ValueError):
            x.paired([], [])
