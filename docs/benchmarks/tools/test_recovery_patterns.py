from unittest import TestCase

from recovery.patterns import matched_groups, pair_scores, partners
from recovery.score import Scores
from recovery.tasks import WORLDS, World


def cases(counts):
    flags = {(m,k,k+100,i): i+8*j < n for k,n in enumerate(counts)
             for j,m in enumerate(WORLDS) for i in range(8)}
    return Scores(flags, {(k,k+100):n==16 for k,n in enumerate(counts)})


class Patterns(TestCase):
    def test_exact_extremes_from_group_retention_proof(self):
        before = cases([16]*56)
        for counts, complete in (([15]*56, 0), ([16]*52 + [2]*4, 52)):
            row = matched_groups(before, cases(counts))
            self.assertEqual((row["items"], row["low"], row["high"]), (840,0,52))
            self.assertEqual(row["complete"], complete)
            self.assertEqual(sum(row["distribution"]), 56)

    def test_both_measures_condition_on_the_same_groups(self):
        row = matched_groups(cases([15,16,16]), cases([16,16,0]))
        self.assertEqual((row["items"], row["n"], row["rate"]), (16,2,.5))
        self.assertIsNone(matched_groups(cases([12]), cases([16]))["item_rate"])
        inconsistent = cases([15])
        inconsistent.groups[0,100] = True
        with self.assertRaises(ValueError):
            matched_groups(inconsistent, cases([16]))

    def test_counterfactual_lookup_matches_the_generated_targets(self):
        for seed in (18001, 18002):
            cases = {(m,q.left,q.right,q.index):q for m in WORLDS
                     for q in World(seed,m).panel("A","novel-valid",("rule",))}
            for key, q in cases.items():
                for label, other in partners(key).items():
                    self.assertEqual(partners(other)[label], key)
                    r = cases[other]
                    self.assertEqual(q.answer == r.answer, label in ("irrelevant","constant","order"))
                    if label == "assignment":
                        self.assertEqual(q.prompt, r.prompt)
            full = pair_scores(Scores(dict.fromkeys(cases, True), {}))
            self.assertEqual(len(full["switch"]), 224)
            self.assertEqual(len(full["relevant"]), 448)
            self.assertEqual(len(full["order"]), 448)
            with self.assertRaises(ValueError):
                cases.popitem()
                pair_scores(Scores(dict.fromkeys(cases, True), {}))
