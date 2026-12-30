from copy import deepcopy
from pathlib import Path
from unittest import TestCase

import numpy as np

import dialog_roles
from hemisphere_paths import parse, propagation, results
from hemisphere_relay import locate, report


class ImpulseResponses(TestCase):
    @classmethod
    def setUpClass(cls):
        p = Path(__file__).resolve().parents[1]/"hemispheres"
        cls.graphs = dialog_roles.read(p/"graphs-19080.json.gz")
        cls.data = dialog_roles.read(p/"paths-19080.json.gz")
        cls.relay = dialog_roles.read(p/"relay-19080.json.gz")
        cls.ring,cls.base = locate(cls.graphs,cls.data)

    def test_exact_early_arrival_and_isolation(self):
        rows = list(results(self.graphs,self.data))
        self.assertEqual(len(rows),86)
        for r in rows:
            self.assertEqual(r["changed"][0],0)
            self.assertTrue(all(x<=y for x,y in zip(r["above"],r["changed"],strict=True)))
            if r["kind"]=="without-both" or (r["b"]==0 and r["kind"]=="without-feedback"):
                self.assertFalse(any(r["changed"]))
            if r["h"]==16 and r["b"]==0 and r["kind"]=="intact":
                self.assertEqual((r["possible"][2],r["changed"][2],r["above"][2]),(239,238,236))

    def test_corrupted_pairing_or_activity(self):
        bad = deepcopy(self.base)
        bad["active"].reverse()
        with self.assertRaises(ValueError):
            propagation(self.ring,"intact",bad)
        with self.assertRaises(ValueError):
            parse(self.base["base"].replace("tick","skip",1))
        with self.assertRaises(ValueError):
            propagation(self.ring,"intact",dict(self.base,removed=[555]))

    def test_both_links_and_the_exact_port_are_required(self):
        rows = list(report(self.relay,self.ring,self.base))
        x = {(p,d,tuple(mask)):change for p,d,mask,_,_,change in rows}
        effect = x[23,.05,()]
        self.assertLess(effect,-1e-6)
        self.assertEqual(x[23,.05,(553,)],effect)
        self.assertEqual(x[23,.05,(555,)],0)
        self.assertEqual(x[23,.05,(4025,)],0)
        self.assertEqual(x[24,.05,()],0)
        self.assertEqual(x[23,0.,()],0)
        self.assertTrue(np.isfinite(list(x.values())).all())
