import unittest
from collections import Counter

import dialog_word_exposure as x


class ExposureTest(unittest.TestCase):
    def test_identical_data_and_model_size(self):
        ref = None
        check = {}
        for arm, plan in x.PLANS.items():
            seq, idx, code, cfg, limits = x.prepare(16530, arm)
            self.assertEqual(len(code.vocab), 109)
            current = seq, idx, code.vocab, cfg
            self.assertEqual(ref or current, current)
            ref = current
            levels = x.levels(code, x.z.names(16530, x.z.TRAIN))
            self.assertEqual(levels, {"S": 31, "M": 51, "F": 73})
            size = 24 * x.BATCHES
            self.assertEqual(
                list(map(int, limits.splitlines())), [levels[k] for k in plan for _ in range(size)]
            )
            check[arm] = code.usage(seq, limits)
        self.assertEqual(check["all"], check["grow"])
        self.assertEqual(check["short-first"], check["alternate"])
        self.assertEqual(check["short-last"], check["alternate"])
        self.assertEqual(check["whole"], code.usage(seq))
        self.assertEqual(len({tuple(x[1]) for x in check.values()}), 1)
        self.assertEqual(
            Counter(
                x.p.coverage(16530, code, check[k][0])[-1] for k in ("whole", "three", "two", "all")
            ),
            {0: 1, 4: 1, 10: 1, 12: 1},
        )
