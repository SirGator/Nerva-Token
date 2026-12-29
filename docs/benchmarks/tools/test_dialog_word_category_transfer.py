import unittest

import dialog_word_category_check as c
import dialog_word_category_transfer as t
import dialog_word_rates as rates


class InteractionTest(unittest.TestCase):
    def test_intervention_preserves_answer_for_each_world(self):
        for world in t.u.WORLDS:
            expected = {
                q.prompt: q.answer for k in t.p.ROLES for q in t.p.group("AB", "DC", k, world)
            }
            keys = set()
            for q in t.p.group("AB", "DC", "K", world):
                prompts = t.square(q, world)
                self.assertEqual(len(set(prompts)), 4)
                self.assertEqual({expected[key] for key in prompts}, {q.answer})
                keys.update(prompts)
            self.assertEqual(keys, expected.keys())
        q = t.w.Case("ABX|DCY?AB", "1.")
        self.assertEqual(t.square(q, "12")[-1], "ABM|DCN?AB")
        self.assertEqual(t.square(q, "21")[-1], "ABN|DCM?AB")

    def test_remaining_ports_and_ties_are_checked_before_comparing(self):
        values = [0.0] * len(t.u.ALPHABET)
        values[t.ONE] = values[t.TWO] = 1.0
        values[t.u.ALPHABET.index(".")] = 5.0
        raw = "12 " + " ".join(map(str, values))
        row = t.RECORD.unpack(t.parse(raw))
        self.assertEqual(t.margin(row, "1", "."), 0.0)
        with self.assertRaises(ValueError):
            t.margin(row, "1", "2")
        for bad in (raw[1:], raw + " 0", raw.replace("1.0", "nan")):
            with self.assertRaises(ValueError):
                t.parse(bad)
        self.assertEqual(t.margin((1, 1, -1, 0), "1", "2"), 0)
        with self.assertRaises(ValueError):
            t.margin((1, 1, -1, 0), "1", "1")

    def test_additive_counterexample_and_residual(self):
        row, hat, delta = t.classify(3, 1, 1, -1)
        self.assertEqual((row["three"], hat, delta, row["nonpos_miss"]), (1, -1, 0, 1))
        row, hat, delta = t.classify(2, 2, 2, -1)
        self.assertEqual((hat, delta, row["pos_miss"]), (2, -3, 1))
        row, hat, delta = t.classify(2, 2, 2, 1)
        self.assertEqual((hat, delta, row["robust"]), (2, -1, 1))
        for vals in ((0, 1, 1, 1), (-1, 1, 1, 1)):
            self.assertEqual(t.classify(*vals)[0]["three"], 0)
        self.assertEqual(t.classify(1, 1, 1, 1, seen_won=False)[0]["three"], 0)

    def test_matched_lesson_order(self):
        for world in t.u.WORLDS:
            c.inspect_schedule(16728, world)
        self.assertEqual(len(c.SEEDS), 20)

    def test_nominal_rate_sums(self):
        for arm, (kind, structure, scale) in rates.ARMS.items():
            settings = rates.settings(16708, arm)
            self.assertEqual(settings[8], structure)
            self.assertEqual(float(settings[settings.index("--writes") + 1]), scale)
            a, z = map(int, settings[-2:])
            total = float(settings[6]) * (a + 0.5 * (z - a) + 0.2 * (2448 - z))
            self.assertAlmostEqual(total, 5.814 if "small" in kind else 8.262)
        self.assertTrue(set(c.SEEDS).isdisjoint(rates.SEEDS))
