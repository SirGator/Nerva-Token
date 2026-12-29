from copy import deepcopy
from pathlib import Path
from unittest import TestCase

from recovery.confirmation import SHORT_ARMS
from recovery.estimates import d1, d2, savings, short_outcomes
from recovery.records import read, series
from recovery.score import Scores


def score(*flags):
    return Scores(dict(enumerate(map(bool, flags))), {0: all(flags)})


class Estimates(TestCase):
    def setUp(self):
        self.a = dict(fact=score(1,1,1,1,1), rule=score(1,1,1,1,0))
        self.b = dict(fact=score(1,0,1,0,0), rule=score(1,1,0,1,1))
        self.margins = {"fact": dict.fromkeys(range(5), 1.0),
                        "rule": dict(enumerate([0, 0.5, 1.5, 1.51, 2]))}

    def test_matched_risk_sets_include_both_boundaries_and_discard_gains(self):
        r = d1(self.a, self.b, self.a, self.margins)
        self.assertAlmostEqual(r["items"], 3/4 - 2/5)
        self.assertAlmostEqual(r["items_joint"], 3/4 - 2/4)
        self.assertIsNone(r["groups"])
        self.assertIsNone(r["groups_joint"])
        self.assertEqual(r["strata"]["within_half"], dict(n=2, fact=1, rule=1, difference=0))
        self.assertEqual(r["strata"]["higher_rule"]["difference"], 1)
        self.assertEqual(r["strata"]["higher_fact"]["difference"], 0)

    def test_identical_replay_and_aligned_margins_required(self):
        with self.assertRaises(ValueError):
            d1(self.a, self.b, self.b, self.margins)
        for bad in (float("inf"), float("nan")):
            with self.assertRaises(ValueError):
                self.margins["rule"][0] = bad
                d1(self.a, self.b, self.a, self.margins)
        del self.margins["rule"][0]
        with self.assertRaises(ValueError):
            d1(self.a, self.b, self.a, self.margins)

    def test_relative_savings_require_observed_positive_reference(self):
        long = dict(horizon=20, examples=20, observed=True)
        short = dict(long, examples=5)
        self.assertEqual(savings(long, short)["relative"], 0.75)
        self.assertEqual(savings(short, long)["relative"], -3)
        self.assertIsNone(savings(dict(long, examples=0), short)["relative"])
        self.assertIsNone(savings(long, dict(short, observed=False))["relative"])
        self.assertEqual(savings(dict(long, observed=False), short)["saved"], 15)
        with self.assertRaises(ValueError):
            savings(long, dict(short, horizon=10))

    def test_double_contrast_requires_both_starting_balances(self):
        trace = dict(examples=10, observed=True, horizon=20, start=0.5, group_start=0.1,
                     exposures=[0,5,10,20,30], gain=0.2, group_gain=0.3,
                     sensitivity={k:dict(examples=20) for k in ("items","groups")})
        curves = {(s,t): deepcopy(trace) for s in ("fresh","AB","priorB","onlyB")
                  for t in ("unseen","untrained")}
        curves["AB","unseen"].update(start=0.55, examples=0)
        curves["priorB","unseen"].update(start=0.45, examples=5)
        self.assertTrue(d2(curves)["matched"]["start"])
        curves["priorB","unseen"]["start"] = 0.44
        curves["AB","unseen"]["sensitivity"]["groups"]["examples"] = 5
        result = d2(curves)
        self.assertEqual(result["wait"], 5)
        self.assertEqual(result["groups"], 15)
        self.assertFalse(result["matched"]["start"])
        self.assertTrue(result["matched"]["group_start"])

    def test_development_archives_reproduce_previous_clock(self):
        root = Path(__file__).resolve().parents[1] / "recovery"
        _, table = read(sorted(root.glob("life-a*.json.gz")), seeds=[18001])
        row = table[18001]
        tracks = {name: series(row[name], "new/valid" if name.endswith("untrained") else "A/valid")
                  for name in SHORT_ARMS}
        result, duration = short_outcomes(row, tracks)
        self.assertEqual(result["wait"], 4608)
        observed = duration["AB"]["unseen"]
        self.assertEqual(observed["examples"], 768)
        self.assertEqual(observed["exposures"][observed["first_epoch"]], 768)
        self.assertEqual(observed["saved"], 9216 - 768)
        self.assertIsNone(observed["relative"])
        self.assertAlmostEqual(observed["auc"] - observed["start"], observed["gain"])
