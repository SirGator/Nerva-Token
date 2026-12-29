from pathlib import Path
from unittest import TestCase

from recovery.confirmation import (BRANCHES, PLAN, SEEDS, SHORT_ARMS, acquired, b_learned,
                                   difference, learn, lost, specificity)
from recovery.history import arms
from recovery.records import read, series
from recovery_speed import speed


class Protocol(TestCase):
    def test_graphs_precede_children_and_treatments_are_counterbalanced(self):
        self.assertEqual(len(set(BRANCHES)),29)
        self.assertEqual(len(SHORT_ARMS),12)
        completed={None}
        for name in BRANCHES:
            self.assertIn(arms(PLAN)[name].parent,completed)
            completed.add(name)
        self.assertEqual(len(set(SEEDS)),24)
        self.assertFalse(set(SEEDS) & {18001,18002,18003})
        self.assertEqual([sum(s % 4 == i for s in SEEDS) for i in range(4)], [6]*4)

    def test_development_reanalysis_confirmed_goals_and_right_censoring(self):
        folder=Path(__file__).resolve().parents[1] / "recovery"
        files=sorted(folder.glob("life-a*.json.gz"))
        plan,rows=read(files,seeds=[18001])
        row=rows[18001]
        outcomes=speed(row)
        self.assertEqual(specificity(outcomes),4608)
        self.assertEqual(outcomes["AB","unseen"].examples,768)
        self.assertTrue(outcomes["AB","unseen"].observed)
        self.assertEqual(outcomes["fresh","unseen"].examples,9216)
        self.assertFalse(outcomes["fresh","unseen"].observed)
        a=series(row["AB"],"A/valid")
        b=series(row["AB"],"B/valid")
        self.assertTrue(acquired(a[0]))
        self.assertTrue(b_learned(b[plan.epochs]))
        self.assertTrue(lost(a[0]["new-rule"],a[plan.epochs]["new-rule"]))
        self.assertAlmostEqual(difference(a[0],a[plan.epochs]),142/238-104/245)
        self.assertEqual(difference(a[0],a[plan.epochs],"groups"),0.0)
        self.assertIsNone(difference(a[plan.epochs],a[0],"groups"))
        self.assertEqual(learn(row["A"],"new-rule").horizon,184320)
