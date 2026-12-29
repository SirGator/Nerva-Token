from pathlib import Path
from unittest import TestCase
import numpy as np

from recovery.assessment import read_diagnostics
from recovery.diagnostic_scores import curve, dose_curves, final_scores, signals
from recovery.doses import compare_units, contact_ids, interventions
from recovery.signals import margins, ridge


class Probes(TestCase):
    def test_recorded_dose_zero_and_external_readout_are_distinct(self):
        root=Path(__file__).resolve().parents[1] / "recovery"
        row=read_diagnostics([root/"dose-development.json.gz",root/"signals-development.json.gz"])[18001]
        curves=list(dose_curves(row["robustness"]))
        self.assertEqual(len(curves),240)
        for r in curves:
            if r["initial"]:
                self.assertEqual(r["values"][0],1.)
                self.assertTrue(0<=r["auc"]<=1)
            else:
                self.assertIsNone(r["auc"])
        z=curve([0,2,4],[1.,0.8,0.6])
        self.assertEqual(z["below"],4)
        self.assertAlmostEqual(z["auc"],0.8)
        values={r["method"]:r for r in signals(row["signals"]) if r["task"]=="new-rule"}
        self.assertEqual(values["AB-AB"]["native"],529)
        self.assertEqual(values["A-AB"]["probe"],448)
        self.assertEqual(values["AB-AB"]["probe"],785)
        self.assertEqual(values["AB-AB"]["groups"],0)
        self.assertEqual(values["C0-C0"]["probe"],682)
        held=final_scores(row["final"],"AB-early-unseen")["new-rule"]
        self.assertEqual((sum(held.groups.values()),sum(held.items.values())),(0,685))

    def test_strongest_false_port_including_ties(self):
        z=np.array([[4.,7.,6.],[6.,6.,2.],[3.,5.,8.]])
        targets=[1,0,0]
        np.testing.assert_array_equal(margins(z,targets),[1.,0.,-5.])
        np.testing.assert_array_equal(z[:,0],[4.,6.,3.])
        with self.assertRaises(ValueError):
            margins(z,[1,-1,1])

    def test_readout_does_not_penalize_the_intercept(self):
        x=np.array([[-1.],[1.]])
        y=np.array([[-1.,2.],[1.,2.]])
        slopes,offset=ridge(x,y)
        np.testing.assert_allclose(slopes,[[2/3,0]])
        np.testing.assert_allclose(offset,[0.,2.])
        a,b=ridge(x+3,y)
        np.testing.assert_allclose(a,slopes)
        np.testing.assert_allclose((x+3)@a+b,x@slopes+offset)

    def test_frozen_graph_targets_are_disjoint_and_nested(self):
        root=Path(__file__).resolve().parents[1] / "recovery"
        pair=read_diagnostics([root/"dose-development.json.gz"])[18001]["robustness"]
        for rec in pair.values():
            controls=rec["calibration"]
            g={k:{int(i):v for i,v in m.items()} for k,m in rec["graph_a"].items() if k!="gate"}
            top=controls["top"]
            info={int(i):v for i,v in controls["info"].items()}
            self.assertEqual(len(info),32)
            self.assertEqual(top,sorted(info,key=lambda i:(-info[i]["rank_value"],i))[:4])
            for i,cells in enumerate(controls["matched"]):
                self.assertEqual(len(set(cells)),4)
                self.assertTrue(set(cells).isdisjoint(top))
                self.assertEqual(cells,compare_units(info,top,18001,i))
            self.assertLess(set(contact_ids(g,top[:1])),set(contact_ids(g,top)))
            plan=list(interventions(g,controls,18001))
            for stage in rec["results"].values():
                rows=stage["observations"]
                self.assertEqual(stage["release"]["outputs"],rows[0]["outputs"])
                for spec,r in zip(plan,rows,strict=True):
                    self.assertEqual(spec,(r["kind"],r["draw"],r["dose"],r["opts"]))
                    if r["dose"]==0:
                        self.assertEqual(r["outputs"],rows[0]["outputs"])
