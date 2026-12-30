import unittest

import dialog_word_serial_rehearsal as e


class RehearsalTest(unittest.TestCase):
    def test_locked_stage_boundaries_and_budget(self):
        for arm in e.ARMS:
            args = e.settings(17035, arm)
            self.assertEqual(args[-3:], ["--phase-ends", "1180", "2360"])
            self.assertEqual(args[0], "16")
            self.assertEqual(args[3], "64" if arm == "wide" else "32")
            self.assertEqual(args[8] == "plastic", arm == "plastic")
            self.assertEqual("--contrast-prefix" in args, arm == "cue-separate")
        p, direct = e.t.direct(17035)
        self.assertEqual(len(p["novel"]), 1770)
        weights = list(map(e.roles.mass, direct)) * e.CYCLES
        total = 0
        data = []
        for i in range(1, 17):
            j = i * 1180
            data.append(
                {
                    "update": j,
                    "neurons": 54,
                    "edges": 945,
                    "phase": "Development"
                    if i == 1
                    else "Consolidation"
                    if i == 2
                    else "FineTuning",
                    "transitions": 264 * j,
                    "targets": 96 * j,
                    "born": 0,
                    "formed": 0,
                    "pruned": 0,
                    "relays": 0,
                    "retired": 0,
                    "interval_mass": 96 * 1180 + sum(weights[total:j]),
                }
            )
            total = j
        e.check_curve(data, "cue-separate", weights)
        self.assertRaises(ValueError, e.check_curve, data, "wide", weights)
        self.assertRaises(ValueError, e.check_curve, data[:-1], "cue-separate", weights)
        data[4]["phase"] = "Development"
        self.assertRaises(ValueError, e.check_curve, data, "cue-separate", weights)
        data[4]["phase"] = "FineTuning"
        data[2]["interval_mass"] -= 1
        self.assertRaises(ValueError, e.check_curve, data, "cue-separate", weights)

    def test_absolute_and_relative_margins(self):
        previous = [{"complete": 708, "known": 1500}] * 4
        after = [{"complete": 885, "known": 1416} for _ in previous]
        self.assertEqual(e.decision(after, previous), (True, [177] * 4, -336, True, True))
        after[1]["known"] -= 19
        self.assertEqual(e.decision(after, previous), (False, [177] * 4, -355, True, False))
        after[1]["complete"] -= 1
        self.assertFalse(e.decision(after, previous)[-2])
        self.assertRaises(ValueError, e.decision, after[1:], previous[1:])


if __name__ == "__main__":
    unittest.main()
