import unittest
from collections import Counter

import dialog_word_rule_axis as a


class TrialPairs(unittest.TestCase):
    def test_comparisons_change_only_pairing(self):
        for seed in a.SEEDS:
            widths = a.widths(seed, 120)
            self.assertEqual(Counter(widths), {1: 60, 2: 20, 3: 20, 6: 20})
            mapping = {a.x.command(v, k): (v, k) for v, k in a.x.DIRECTIVES}
            sets = {}
            for axis in a.AXES:
                series = a.batches(seed, axis, 120)
                sets[axis] = []
                for i, (batch, n) in enumerate(zip(series, widths, strict=True)):
                    branches = [batch[k : k + n] for k in range(0, len(batch), n)]
                    sets[axis].append(Counter(branches))
                    target = (1, 0) if axis == "verb" or (axis == "both" and i % 2 == 0) else (0, 1)
                    for left, right in zip(branches[::2], branches[1::2], strict=True):
                        for l, r in zip(left, right, strict=True):
                            self.assertEqual(l.prompt[-4:], r.prompt[-4:])
                            self.assertEqual(bool(l.prompt[:-4]), bool(r.prompt[:-4]))
                            if l.prompt[:-4]:
                                v, k = mapping[l.prompt[:-4]]
                                u, j = mapping[r.prompt[:-4]]
                                self.assertEqual((v ^ u, k ^ j), target)
                            w = l.prompt[-4:-1:2]
                            self.assertEqual(sorted([l.answer[0], r.answer[0]]), sorted(w))
                self.assertEqual(
                    sum(a.mass(b, n) for b, n in zip(series, widths, strict=True)), 1080
                )
            self.assertEqual(sets["verb"], sets["rank"])
            self.assertEqual(sets["both"], sets["rank"])

    def test_extra_weight_is_checked_per_interval(self):
        series = a.batches(16530, "verb", 120)
        lengths = a.widths(16530, 120)
        record = {
            "curve": [
                {
                    "update": "120",
                    "targets": "5760",
                    "interval_mass": "6840",
                    "train_objective": "0.4",
                }
            ]
        }
        self.assertEqual(a.verify_mass(record, "contrast", series, lengths), 1080)
        record["curve"][0]["interval_mass"] = "6839"
        with self.assertRaises(ValueError):
            a.verify_mass(record, "contrast", series, lengths)
        with self.assertRaises(ValueError):
            a.verify_mass(record, "plain", series, lengths)
        with self.assertRaises(ValueError):
            a.widths(1, 111)
