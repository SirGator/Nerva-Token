"""The factor comparisons must keep each history, target and graph fixed."""
from unittest import TestCase

import direct_local_interaction as trial


class TestProseInteractions(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = trial.read(trial.ROOT/"results.tsv")
        cls.hashes = trial.checkpoints()

    def test_exact_grid_and_identity(self):
        results = trial.checked(self.rows, self.hashes)
        self.assertEqual(len(results), 9)
        for key in trial.CONDITIONS:
            self.assertEqual(trial.summarize(results[key])["scored"], 8*2304)

    def test_incomplete_or_wrong_interventions(self):
        first = self.rows[0]
        for rows in [self.rows[1:], self.rows+self.rows[:1],
                     [dict(first, group="other"), *self.rows[1:]],
                     [dict(first, mode="off"), *self.rows[1:]],
                     [dict(first, sha256="00"*32), *self.rows[1:]],
                     [dict(first, residual="nan"), *self.rows[1:]]]:
            with self.assertRaises(ValueError):
                trial.checked(rows, self.hashes)

    def test_effect_is_computed_from_true_pairs_and_pooled_variation(self):
        r = dict(self.rows[0], scored="2", nll="1", additive_nll="2", hits="2",
                 additive_hits="0", changed="2", kl=".5", variation="2", residual="1")
        q = dict(r, nll="3", additive_nll="2", changed="0", hits="0", variation="8")
        summary = trial.summarize([r,q])
        self.assertEqual(summary["extra"],0.)
        self.assertEqual(summary["share"],.2)
        self.assertEqual((summary["scored"],summary["hits"],summary["changed"]),(4,2,2))
