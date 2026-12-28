"""Audit controls for the continuous direct-port transfer."""
import unittest

from direct_local_stories import inspect, schedule


class Stories(unittest.TestCase):
    def setUp(self):
        self.order = schedule(16072, offset=930000)
        alphabet = "0123456789abcdefghijklmnopqrstuvwxyz"
        def events(k):
            noun = k % 8
            modal = 16 + (16072 + noun) % 4 if k >= 8 else 16
            return "".join(alphabet[i] for i in (noun, modal, 8 + (noun + 3) % 8, 20))
        self.row = dict(seed="16072", shift="3", order="".join(f"{n:x}" for n in self.order),
                        events="".join(map(events, self.order)), ticks="3072")

    def test_answers_are_reconstructed_from_every_live_event(self):
        good = inspect(self.row, self.order)
        self.assertEqual((good["free"], good["held"]), (128, 128))
        self.assertEqual(inspect(dict(self.row, shift="0"), self.order)["wrong_animal"], 256)
        with self.assertRaises(AssertionError):
            inspect(dict(self.row, ticks="3069"), self.order)

    def test_corrupt_prompt_and_early_tie_are_rejected(self):
        i = self.order.index(8) * 4 + 1
        events = self.row["events"]
        for replacement in ("h", "l"):
            with self.assertRaises(AssertionError):
                inspect(dict(self.row, events=events[:i]+replacement+events[i+1:]), self.order)
        tied = dict(self.row, order=self.row["order"][:1], events=events[:2]+"l", ticks="6")
        self.assertEqual(inspect(tied, self.order)["ties"], 1)
        with self.assertRaises(AssertionError):
            inspect(dict(tied, events=events[:2]+"k"), self.order)

    def test_cold_tie_ends_only_its_own_example(self):
        from direct_local_onset import cold
        row = dict(seed="16072", shift="0", order="01", events="0l--1g9k", ticks="15")
        out = cold(row, [0, 1], True)
        self.assertEqual((out["correct"], out["ties"]), (1, 1))
        for bad in ("0k--1g9k", "0l--1g9l", "0lg-1g9k"):
            with self.assertRaises(AssertionError):
                cold(dict(row, events=bad), [0, 1], True)

    def test_development_prompt_cannot_be_a_held_out_pair(self):
        row = dict(seed="16072", shift="0", order="8", events="0h8k", ticks="12")
        self.assertEqual(inspect(row, [8], False)["correct"], 1)
        with self.assertRaises(AssertionError):
            inspect(row, [8], True)

    def test_gain_controls_collapse_a_duplicate_candidate_without_dropping_factors(self):
        from direct_local_flow import ARMS, comparisons, flip
        self.assertEqual(len(set(ARMS)), 64)
        for choice in ARMS:
            baseline, arms = comparisons(choice)
            self.assertIn(baseline, arms)
            self.assertEqual(len(set(arms)), len(arms))
            self.assertEqual(arms[0], choice)
            for i in range(5):
                self.assertIn(flip(choice, i), arms)
                self.assertEqual(flip(flip(choice, i), i), choice)

    def test_pooled_observation_identity_rejects_bad_variance_and_competitor(self):
        from direct_local_exposure import analyze, EPS
        from math import sqrt
        row = dict(sign="I", source="42", cov=-0.1, var=0.25, ca=-0.1, cb=-0.1,
                   va=0.25, vb=0.25, dx=0., dy=0., score=0.1/sqrt(0.25+EPS),
                   alternative="42", centered="42", best=0.1/sqrt(0.25+EPS),
                   other=0.1/sqrt(0.25+EPS))
        self.assertEqual(analyze(row)["alternative_lost"], 0)
        for k, v in (("var", 0.1), ("va", 0.5), ("ca", 0.3), ("other", 0.01), ("sign", "E")):
            with self.assertRaises(AssertionError):
                analyze(dict(row, **{k: v}))
