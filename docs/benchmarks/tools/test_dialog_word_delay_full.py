import unittest

import dialog_word_delay_full as x
import dialog_word_squares_check as y


class FullDelay(unittest.TestCase):
    def test_matched_learning_budget_and_trial_grid(self):
        programs = [x.design(x.SEEDS[0], k) for k in x.ARMS]
        self.assertTrue(all(a[:2] == programs[0][:2] for a in programs))
        self.assertEqual({x.t.budget(c) for c in x.ARMS.values()}, {1292544})
        self.assertEqual(len(set(x.SPAN) - set(x.PLANS["wide"])), 55)
        self.assertEqual(set(x.SPAN), set(range(65)))
        self.assertTrue(set(x.d.DELAYS).issubset(x.SPAN))
        probes = list(x.o.requests(programs[0][0]["novel"], (0,), x.TIMES))
        self.assertEqual(len(probes), len(x.TIMES) * 144)
        self.assertEqual(len({k[-1] for k in probes}), len(probes))

    def test_thresholds_are_conjunctive(self):
        for study, args, n in ((x, (), 4), (y, (96,), 8), (y, (192,), 16)):
            zero = [0] * 20
            self.assertTrue(study.effect([n] * 12 + [0] * 8, zero, *args)[-1])
            self.assertFalse(study.effect([n - 1] * 12 + [0] * 8, zero, *args)[-1])
            self.assertFalse(study.effect([n + 2] * 11 + [0] * 9, zero, *args)[-1])
            with self.assertRaises(ValueError):
                study.effect(zero[:19], zero, *args)
