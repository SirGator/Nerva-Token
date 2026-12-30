from copy import deepcopy
from pathlib import Path
from unittest import TestCase

import dialog_roles
from hemisphere_audit import audit, fixed_slots, parse_graph, verify


class ExportedHemispheres(TestCase):
    @classmethod
    def setUpClass(cls):
        p = Path(__file__).resolve().parents[1]/"hemispheres"/"graphs-19080.json.gz"
        cls.data = dialog_roles.read(p)
        cls.base = cls.data["records"][0]["graph"]

    def test_exact_direction_and_feedback_even_without_bridges(self):
        rows = verify(self.data)
        self.assertEqual(len(rows),75)
        isolated = next(r for r in rows if r["h"]==16 and r["b"]==0 and r["mode"]=="ring")
        self.assertEqual((isolated["bridges"],isolated["feedback_pairs"]),(0,239))
        self.assertEqual(rows[-1]["bridges"],1440)
        self.assertEqual(rows[-1]["direct"],16)

    def test_duplicate_edge_missing_port_bad_cell_and_unmatched_weights(self):
        graph = deepcopy(self.base)
        graph["edges"][1] = graph["edges"][0]
        with self.assertRaises(ValueError):
            audit(graph,1,0,"ring")
        graph = deepcopy(self.base)
        graph["edges"] = [e for e in graph["edges"] if e[0]!=0]
        with self.assertRaises(ValueError):
            audit(graph,1,0,"ring")
        graph = deepcopy(self.base)
        graph["cells"][3][0] = "out"
        with self.assertRaises(ValueError):
            audit(graph,1,0,"ring")
        graph = deepcopy(self.base)
        graph["edges"][1][-1] += .01
        with self.assertRaises(ValueError):
            fixed_slots(self.base,graph)
        with self.assertRaises(ValueError):
            parse_graph("edge 2 20 278 0.1")

    def test_reverse_a_regular_ring_keeps_degrees_but_fails_direction(self):
        graph = deepcopy(next(x["graph"] for x in self.data["records"]
                              if x["h"]==6 and x["b"]==3 and x["mode"]=="ring"))
        for e in graph["edges"]:
            if min(e[:2])>=46:
                e[0],e[1] = e[1],e[0]
        with self.assertRaisesRegex(ValueError,"wrong group direction"):
            audit(graph,6,3,"ring")

    def test_wrong_response_after_labeling_invalidates_the_sham(self):
        labels = [dict(x) for x in self.data["labels"]]
        labels[1]["states"] = "different"
        with self.assertRaisesRegex(ValueError,"label changed"):
            verify(dict(self.data,labels=labels))
