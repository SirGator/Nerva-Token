from unittest import TestCase

from recovery.metrics import Transitions, area, grouped, recovery, time_to_goal, transitions


class Metrics(TestCase):
    def test_matched_status_and_conditional_recovery(self):
        before = dict(a=True, b=True, c=False, d=False)
        after = dict(d=False, c=True, b=False, a=True)
        self.assertEqual(transitions(before, after), Transitions(1, 1, 1, 1))
        self.assertEqual(transitions(before, after).retention, 0.5)
        self.assertEqual(recovery(before, after, dict(after, b=True)), Transitions(1, 1, 1, 0))
        self.assertIsNone(transitions({"a": False}, {"a": True}).retention)
        for bad in (dict(a=False), dict(before, e=False), dict(before, a=1)):
            with self.assertRaises(ValueError):
                transitions(before, bad)
            with self.assertRaises(ValueError):
                recovery(before, after, bad)

    def test_complete_group_requires_every_id_once(self):
        entries = [("a", "pair", True), ("b", "pair", False)]
        self.assertEqual(grouped(entries, 2), {"pair": False})
        for bad in (entries[:1], entries * 2, entries + [("c", "extra", True)]):
            with self.assertRaises(ValueError):
                grouped(bad, 2)

    def test_sustained_goal_and_right_censoring(self):
        curve = [(0, 0.9), (8, 0.25), (16, 0.8), (32, 1.0)]
        self.assertEqual(time_to_goal(curve, 0.8), (16, True))
        self.assertEqual(time_to_goal(curve, 0.95), (16, False))
        self.assertEqual(time_to_goal(curve, 0.25), (0, True))
        self.assertEqual(time_to_goal(curve, 0.8, 3), (8, False))
        self.assertAlmostEqual(area([(0, 0), (1, 1), (3, 1)]), 5 / 6)
        for bad in (curve[:1], curve[::-1], curve + [(40, float("nan"))], curve + curve):
            with self.assertRaises(ValueError):
                area(bad)
            with self.assertRaises(ValueError):
                time_to_goal(bad, 0.5)
