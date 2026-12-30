from unittest import TestCase

from recovery.patterns import components, matched_groups, pair_scores, partners
from recovery.confirmation import TARGETS
from recovery.score import Scores
from recovery.tasks import WORLDS, World
from recovery_patterns import report


def cases(counts):
    flags = {(m,k,k+100,i): i+8*j < n for k,n in enumerate(counts)
             for j,m in enumerate(WORLDS) for i in range(8)}
    return Scores(flags, {(k,k+100):n==16 for k,n in enumerate(counts)})


class Patterns(TestCase):
    def test_exact_contrast_partitions_and_requires_all_starts(self):
        baseline = {i:("1.","1.") for i in range(16)}
        sample = []
        for task in TARGETS:
            later = dict(baseline)
            later[0] = ("1.", "11" if task=="rule" else "2.")
            sample.append(dict(seed=10, task=task, stage="AB", components=components(baseline,later),
                               **matched_groups(cases([16]), cases([15]))))
        tables = list(report(sample, [10], ["AB"]))
        self.assertEqual(tables[0]["totals"]["complete"], 0)
        self.assertEqual(tables[0]["distribution"][15], 1)
        gap = tables[-1]
        self.assertEqual(gap["task"], "rule-minus-fact")
        self.assertEqual(gap["exact_rate"]["mean"], 0)
        self.assertEqual(gap["stop_loss"]["mean"], 1/16)
        self.assertEqual(gap["first_given_full"]["mean"], 1/16)
        self.assertIsNone(gap["first_given_full"]["interval"])
        for rows,seeds in ((sample, [10,11]), (sample[:-1],[10]), (sample*2,[10])):
            with self.assertRaises(ValueError):
                list(report(rows, seeds, ["AB"]))

    def test_correct_value_with_missing_period_is_not_a_value_error(self):
        baseline = {i:("2.", "2.") for i in range(5)}
        baseline[5] = ("2.", "22")
        later = {i:("2.", y) for i, y in enumerate(("2.", "22", "1.", ".M", "AM", "2."))}
        result = components(baseline, later)
        for k in ("retained","stop_only","wrong_digit","early_point","other_first"):
            self.assertEqual(result[k], 1)
        self.assertEqual(result["wrong_both"], 2)
        self.assertEqual(result["first_given_full"], 2/5)
        self.assertEqual(result["first_given_first"], 3/6)
        later[3] = ("2.", "..")
        self.assertEqual(components(baseline, later)["wrong_both"], 1)
        self.assertIsNone(components({}, {})["stop_loss"])
        later[0] = ("1.", "1.")
        with self.assertRaises(ValueError):
            components(baseline, later)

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
