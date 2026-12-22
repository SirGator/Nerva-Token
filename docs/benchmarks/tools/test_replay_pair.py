"""Regression checks for optional replay timings in benchmark stderr."""

import unittest

from replay_pair import parse_phases


class ReplayPairTests(unittest.TestCase):
    def test_reads_nested_phases_and_accepts_older_binaries(self):
        log = ("preparation=0.1 accumulation=1.5 gradient_preparation=0.1 optimizer=0.2\n"
               "initial_forward=0.2 replay_forward=0.4 replay_backward=0.6\n")
        self.assertEqual(parse_phases(log, 2.0)["replay_backward"], 0.6)
        self.assertEqual(parse_phases("older binary: no timings", 2.0), {})
        with self.assertRaisesRegex(ValueError, "exceed"):
            parse_phases(log.replace("replay_backward=0.6", "replay_backward=1.0"), 2.0)
        with self.assertRaisesRegex(ValueError, "exceed"):
            parse_phases(log, 1.0)


if __name__ == "__main__":
    unittest.main()
