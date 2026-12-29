from copy import deepcopy
from pathlib import Path
from unittest import TestCase

from recovery.compile import compare, totals
from recovery.confirmation import SEEDS, SOURCES, TARGETS
from recovery.score import Scores
from recovery_compile import joined
from recovery_repeat import comparable, compare_world
from recovery_results import aligned, fraction, principal


def unit(i):
    flags = dict(acquired=i < 20, learned_b=i < 18, lost=i < 8, transfer=i >= 8)
    status = {k:dict(start=True, end=False, loss=True, test=False) for k in TARGETS}
    strata = {k:dict(n=5, difference=None if i == 0 else .2)
              for k in ("within_half", "higher_rule", "higher_fact")}
    d1 = dict(items=.25, groups=None, items_joint=.125, groups_joint=None, strata=strata)
    by_source = {k:dict(wait=2000 if k=="AB" else 0) for k in SOURCES}
    d2 = dict(wait=2000, items=0, groups=-20, start=.15, group_start=.25, gain=.1, group_gain=.05,
              matched=dict(start=i == 0, group_start=i == 1), by_source=by_source)
    short = {src: {k:dict(examples=768) for k in ("unseen", "untrained")} for src in SOURCES}
    return dict(eligible=flags, statuses=status, d1=d1, d2=d2, short=short)


class ConfirmationReport(TestCase):
    def test_denominators_and_margins(self):
        rows = {s:unit(i) for i,s in enumerate(SEEDS)}
        report = principal(rows)
        self.assertEqual(report["n"], 24)
        self.assertEqual(report["acquired"], 20)
        self.assertEqual(report["both_acquired"], 18)
        self.assertEqual(report["acquired_lost_and_b"], 8)
        self.assertEqual(report["retained_and_b"], 10)
        self.assertFalse(report["above_half"])
        self.assertEqual(report["d1"]["coverage"], .975)
        self.assertEqual(report["d2"]["relevance"], "positive")
        extra = report["sensitivity"]
        self.assertEqual(extra["matched_start"]["wait"]["n"], 1)
        self.assertIsNone(extra["matched_both"]["wait"]["mean"])
        self.assertEqual(extra["strata"]["within_half"]["effect"]["n"], 23)
        self.assertEqual(extra["groups"]["missing"], 24)
        self.assertEqual(extra["d2_groups"]["coverage"], .95)
        rows.pop(SEEDS[0])
        with self.assertRaises(ValueError):
            principal(rows)

    def test_group_by_labels_independent_of_order_but_not_omissions(self):
        x, y = dict(kind="x", number=3), dict(kind="y", number=4)
        rows = {1:dict(data=[x,y]), 2:dict(data=[y,x])}
        tables = list(aligned(rows, "data", ["kind"]))
        self.assertEqual(tables[0], (dict(kind="x"), {1:x, 2:x}))
        rows[1]["data"].pop()
        with self.assertRaises(ValueError):
            list(aligned(rows, "data", ["kind"]))
        rows[1]["data"].extend([y,y])
        with self.assertRaises(ValueError):
            list(aligned(rows, "data", ["kind"]))

    def test_rates_weight_starts_once_and_preserve_undefined_risks(self):
        sample = {1:dict(a=1,n=1), 2:dict(a=0,n=100), 3:dict(a=0,n=0)}
        result = fraction(sample, "a", "n")
        self.assertEqual((result["n"], result["mean"]), (2, .5))
        s = dict(task=Scores({"a":True, "b":False}, {"all":False}))
        self.assertEqual(totals(s)["task"], [1,2,0,1])
        self.assertIsNone(compare(s, s)["task"]["groups"]["rate"])

    def test_reject_duplicate_and_unregistered_starts_before_reading(self):
        for starts in ([], [SEEDS[0]]*2, [18001]):
            with self.assertRaises(ValueError):
                joined(Path("."), starts=starts)

    def test_repeat_verifies_models_and_answers_while_allowing_different_costs(self):
        trial = dict(name="A", arm={}, train="x", plan="p", exports=["initial","end"],
                     world={}, exposure={}, settings={},
                     observations={"A/test":[dict(epoch=0, sha256="initial", questions="q",
                                                  options=[], outputs="1.2.", cpu_s=15)]})
        replica = deepcopy(trial)
        observation = replica["observations"]["A/test"][0]
        observation["cpu_s"] = 20
        self.assertEqual(compare_world(trial, replica), (2,1,2))
        self.assertEqual(comparable(trial), comparable(replica))
        observation["outputs"] = "1.1."
        self.assertNotEqual(comparable(trial), comparable(replica))
        with self.assertRaises(ValueError):
            compare_world(trial, replica)
        observation["outputs"] = "1.2."
        replica["exports"][0] = "different"
        with self.assertRaises(ValueError):
            compare_world(trial, replica)
