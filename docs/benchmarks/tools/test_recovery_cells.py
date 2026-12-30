from copy import deepcopy
from pathlib import Path
from unittest import TestCase

import dialog_roles
from recovery.assignment_study import PRACTICE, SEEDS, Block
from recovery.assessment import read_diagnostics
from recovery.paired_cells import CONFIRM, activity, audit, choose, masks, selection
from recovery_assignment_cells import block_data, report as assignment_report
from recovery_cases import select
from recovery_cells import KIND
from recovery_cells_check import compile_one, contrast, report
from recovery_cell_details import anatomy, comparison, describe, responses


class AssignmentCells(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.path = Path(__file__).resolve().parents[1]/"recovery"/"assignments"/"practice"
        cls.block = Block(PRACTICE)
        cls.data = dialog_roles.read(cls.block.file(cls.path,"cells"))

    def test_strict_separation_of_grammars_and_pilot(self):
        records, engine = block_data(self.path,self.block)
        self.assertEqual(engine, self.data["engine"])
        self.assertEqual(list(records), [PRACTICE])
        for stage in records[PRACTICE]["stages"].values():
            self.assertEqual(stage["native"], stage["release"])
            self.assertEqual(stage["native"]["B-new-rule"]["transitions"]["items"]["total"],896)
        for rows in (records, dict.fromkeys(CONFIRM), dict.fromkeys(SEEDS[1:])):
            with self.assertRaises(ValueError):
                assignment_report(rows)

    def test_shared_targets_and_assignment_plan(self):
        for row in self.data["rows"]:
            probe = row["probe"]
            ids,groups = selection(probe,plan=self.block.plan)
            self.assertEqual(ids, row["cells"]["ids"])
            def targets(role):
                return {probe["graph_a"]["edges"][str(i)][1] for i in groups["common-"+role]}
            self.assertEqual(targets("r"),targets("f"))
            self.assertEqual(len(targets("r")),len(groups["common-r"]))
            with self.assertRaises(ValueError):
                selection(probe)
            with self.assertRaises(ValueError):
                selection(probe,plan=Block(SEEDS[0]).plan)
            wrong = deepcopy(row["cells"])
            wrong["observations"]["AB"]["release"]["outputs"] = ""
            with self.assertRaises(ValueError):
                audit(probe,wrong,plan=self.block.plan)


class CellPairs(TestCase):
    @classmethod
    def setUpClass(cls):
        p = Path(__file__).resolve().parents[1] / "recovery" / "confirmation"
        cls.row = read_diagnostics([p/f"{k}-18440.json.gz" for k in ("cells","probes")])[18440]
        cls.probe = cls.row["robustness"]["12"]
        cls.data = cls.row[KIND]["12"]

    def test_ties_polarity_and_nonshared_targets(self):
        cells = {i:dict(rank_value=v, sign=s) for i,v,s in
                 [(4,9,-1),(3,-1,1),(2,2,1),(1,2,1),(5,8,-1)]}
        self.assertEqual(choose(cells), (1,3))
        graph = dict(cells={str(i):["core",1] for i in range(1,5)},
                     edges={"5":[1,3,1.], "6":[2,4,0.]})
        selected = masks(graph,1,2)
        self.assertEqual(selected["common-both"],[])
        self.assertEqual(selected["all-r"],[5])
        graph["edges"]["7"] = [2,3,.1]
        self.assertEqual(masks(graph,1,2)["common-both"],[5,7])
        graph["cells"]["1"][1] = -1
        with self.assertRaises(ValueError):
            masks(graph,1,2)
        with self.assertRaises(ValueError):
            masks(graph,2,2)

    def test_held_out_starts_and_signs(self):
        self.assertEqual(CONFIRM,tuple(range(18448,18464)))
        for s in ({18440:None},dict.fromkeys(CONFIRM[:-1])):
            with self.assertRaises(ValueError):
                report(s)
        a = compile_one(self.row)
        self.assertEqual(a["calls"],48)
        y = a["stages"]["A"]
        self.assertEqual(y["native"],y["release"])
        self.assertEqual(y["common-r"]["new-rule"]["transitions"]["items"]["after"],748)
        self.assertAlmostEqual(contrast(y,"common","new-rule"),-124/896)
        self.assertAlmostEqual(contrast(y,"common","fact"),269/512)
        self.assertGreater(y["common-f"]["fact"]["first"],y["common-f"]["fact"]["exact"])

    def test_equal_edges_and_physical_inputs(self):
        ids, groups = selection(self.probe)
        self.assertEqual(ids,{"r":74,"f":48})
        edges = self.probe["graph_a"]["edges"]
        a,b = ({edges[str(i)][1] for i in groups["common-"+role]} for role in ("r","f"))
        self.assertEqual(a,b)
        self.assertEqual(len(a),19)
        self.assertEqual(len(groups["common-both"]),38)
        self.assertEqual(len(groups["core-f"]),5)
        for label,n,d in (("check-r",576,32),("common-r",3328,19),("release",3328,0)):
            cases,_,obs,_ = select(self.data,"A",label)
            self.assertEqual((len(cases),obs["dose"]),(n,d))

    def test_detailed_accounting_keeps_worlds_within_the_same_start(self):
        trial = compile_one(self.row)
        rows = {18440:trial}
        with self.assertRaises(ValueError):
            describe(rows)
        summary = anatomy(rows)
        self.assertEqual(len(summary["pairs"]), 2)
        self.assertEqual(summary["estimates"]["r_minus_f"]["inner"]["mean"], 0)
        self.assertEqual(summary["estimates"]["r"]["common"]["n"], 1)
        first = summary["pairs"][0]
        self.assertEqual(first["f"]["common"], 19)
        self.assertEqual(first["r"]["remaining"], 13)
        outcomes = responses(rows, "A", "common-f", "fact")
        self.assertGreater(outcomes["wrong_stop_only"]["mean"], 0)
        self.assertEqual(outcomes["items_changes"]["total"], 512)
        contrasts = comparison(rows, "A", "fact")
        self.assertNotIn("common/exact", contrasts)
        self.assertIn("common/first", contrasts)
        self.assertIsNone(contrasts["exact_minus_first"]["interval"])
        trial["cells"]["12"]["weights"]["core-r"]["n"] += 1
        with self.assertRaises(ValueError):
            anatomy(rows)

    def test_broken_validation_or_test_cannot_change_selection(self):
        for field in ("rank_value","drop_fact","drop_rule"):
            probe = deepcopy(self.probe)
            probe["calibration"]["info"]["46"][field] += .2
            with self.assertRaises(ValueError):
                selection(probe)
        for label,field in (("release","outputs"),("common-f","opts"),("all-r","requests")):
            data = deepcopy(self.data)
            data["observations"]["AB"][label][field] = ""
            with self.assertRaises(ValueError):
                audit(self.probe,data)
        data = deepcopy(self.data)
        data["signals"]["columns"]["A"]["f"].pop()
        with self.assertRaises(ValueError):
            activity(data,self.row["signals"]["12"])
