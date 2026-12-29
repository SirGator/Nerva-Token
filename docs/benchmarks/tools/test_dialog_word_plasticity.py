import unittest

import dialog_word_plasticity as p


class FactorialTest(unittest.TestCase):
    def test_baseline_and_masks(self):
        self.assertEqual(len(set(map(p.name, p.MASKS))), 16)
        self.assertEqual(p.settings(16607, 0), p.b.recipe(16607, "pause"))
        for k in range(1, 16):
            opts = p.settings(16607, k)
            self.assertEqual(opts[:-2], p.b.recipe(16607, "growth"))
            self.assertEqual(opts[-2], "--plasticity")
            self.assertEqual(opts[-1].split(","), p.profile(k))

    def test_average_treatment_and_interaction(self):
        # y = 2 + 5*O - G + 4*O*F. Averaging over F adds 2 to the O effect.
        y = {m: 2 + 5 * bool(m & 1) - bool(m & 2) + 4 * ((m & 5) == 5) for m in p.MASKS}
        for flags, expected in [
            ((1,), 7),
            ((2,), -1),
            ((4,), 2),
            ((8,), 0),
            ((1, 4), 4),
            ((1, 8), 0),
            ((4, 1), 4),
        ]:
            self.assertEqual(p.effects(y, flags), expected)

    def test_trajectory_rejects_late_or_disabled_structure(self):
        def row(t, phase, births, formed):
            return {
                "update": t,
                "phase": phase,
                "neurons": 54 + births,
                "edges": 945 + 2 * births + formed,
                "born": births,
                "relays": 2 * births,
                "formed": formed,
                "pruned": 0,
                "retired": 0,
            }

        curve = [
            row(540, "Development", 1, 1),
            row(1080, "Consolidation", 1, 2),
            row(2160, "FineTuning", 1, 2),
        ]
        p.trajectory({"curve": curve}, 6)
        for mask in (0, 2, 4):
            with self.assertRaises(AssertionError):
                p.trajectory({"curve": curve}, mask)
        for end in (row(2160, "FineTuning", 1, 3), row(2160, "FineTuning", 2, 2)):
            with self.assertRaises(AssertionError):
                p.trajectory({"curve": [*curve[:2], end]}, 6)
