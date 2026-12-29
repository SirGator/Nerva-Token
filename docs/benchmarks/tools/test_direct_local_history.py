"""Causal effects use aligned prefixes, natural targets and the original graphs."""
from unittest import TestCase

import direct_local_history as trial


class TestProseExchange(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = [r for r in trial.read(trial.ROOT/"results.tsv") if r["seed"] == "16418"]
        cls.reference = trial.previous()

    def check(self, rows):
        return trial.validate(rows, self.reference, [16418])

    def test_components_reconstruct_total_without_double_counting_joint_effect(self):
        for scores in [(1., 2., 4., 7.), (3., 1., 4., 2.), (2., 2., 2., 2.)]:
            o,t,r,a = scores
            e = trial.effects(*scores)
            self.assertEqual(e["all"], a-o)
            self.assertEqual(e["trace"] + e["rest"], a-o)
            self.assertEqual(e["interaction"], (a-r)-(t-o))
        self.assertEqual(trial.effects(2.,2.,3.,3.)["trace"],0.)

    def test_interventions_checked_against_native_projection(self):
        self.assertEqual(len(self.check(self.rows)[0]), 576)
        for key in ["O", "T", "A"]:
            bad = [dict(r, nll="1") if r["arm"] == key and r["keep"] == "0" else r for r in self.rows]
            with self.assertRaises(ValueError):
                self.check(bad)

    def test_missing_duplicate_nonfinite_or_wrong_model(self):
        for rows in [self.rows[1:], self.rows+self.rows[:1],
                     [dict(self.rows[0], sha256="00"*32), *self.rows[1:]],
                     [dict(self.rows[0], kl="nan"), *self.rows[1:]]]:
            with self.assertRaises(ValueError):
                self.check(rows)
