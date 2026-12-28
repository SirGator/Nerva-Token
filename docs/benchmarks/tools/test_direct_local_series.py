"""Regression cases for free trajectories and conditional scoring."""
import unittest

from direct_local_series import audit, inspect
from direct_local_traces import trace_rows


class Trajectory(unittest.TestCase):
    def row(self, **overrides):
        row = dict(seed="15914", shift="0", arm="local", gap="0", clear="0",
                   index="0", case="0", color="0", stop="4", ticks="16",
                   logits="1,0,0,0,0", after="0,0,0,0,1", conditional="")
        return dict(row, **overrides)

    def test_counterfactual_cannot_repair_the_actual_answer(self):
        row = self.row(color="1", logits="0,1,0,0,0", stop="1", after="0,1,0,0,0",
                       conditional="0,0,0,0,1")
        self.assertEqual(inspect(row)[2][:3], (False, False, False))
        with self.assertRaises(AssertionError):
            inspect(dict(row, conditional=""))

    def test_tie_ends_stream_and_rewound_ticks_are_excluded(self):
        row = self.row(color="5", logits="1,1,0,0,0", stop="5", after="",
                       conditional="0,0,0,0,1", ticks="8")
        self.assertTrue(inspect(row)[2][-1])
        with self.assertRaises(AssertionError):
            inspect(dict(row, ticks="12"))
        with self.assertRaises(AssertionError):
            audit([row, self.row(index="1", ticks="32")], [15914], [("local", 0, 0)])

    def test_missing_trajectory_or_unexpected_trace_is_rejected(self):
        with self.assertRaises(AssertionError):
            audit([self.row()], [15914], [("local", 0, 0)], length=1)
        snapshot = ["80,0,0,0,0,1"] * 4 + ["40,0,0,0,0,1"] * 2
        self.assertEqual(len(trace_rows("|".join(snapshot), True)), 6)
        snapshot[0] = "80,0.9,0.9,1,1,1"
        with self.assertRaises(AssertionError):
            trace_rows("|".join(snapshot), True)
        snapshot[0] = "80,0.1,0.1,1,1,1"
        with self.assertRaises(AssertionError):
            trace_rows("|".join(snapshot), False)
