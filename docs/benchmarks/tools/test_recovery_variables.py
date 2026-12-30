from dataclasses import asdict, replace
from pathlib import Path
from unittest import TestCase

from recovery.confirmation import PLAN as reference, SEEDS
from recovery.history import audit, grid
from recovery.records import expand
from recovery.schedule import batches
from recovery.tasks import ALPHABET, WORLDS
from recovery.variables import Program, VariablePlan
from recovery.variable_records import read_block
from recovery_variables import ARMS, DEVELOPMENT, PLAN
from recovery_variables_check import validation
from recovery_variables_dose import DOSES, PILOT, joined, selection, summarize


class Assignments(TestCase):
    def test_longer_interference_reuses_exactly_the_same_acquisition(self):
        root = Path(__file__).resolve().parents[1]/"recovery"
        parents = read_block(root/PILOT,PLAN,DEVELOPMENT,ARMS,test=False)
        reports = [summarize(parents,8)]
        for n in DOSES:
            path = root/f"variables-b{n}.json.gz"
            plan = replace(PLAN,b_passes=n)
            data = joined(path,plan,root/PILOT,parents)
            for seed in DEVELOPMENT:
                self.assertIs(data[seed]["A"],parents[seed]["A"])
            reports.append(summarize(data,n))
            with self.assertRaises(ValueError):
                read_block(path,plan,DEVELOPMENT,("AB",),test=False)
        self.assertEqual([x["joint"] for x in reports],[1,2,3])
        self.assertEqual(selection(reports),16)
        with self.assertRaises(ValueError):
            selection(reports[1:])

    def test_pilot_never_uses_held_out_data(self):
        path = Path(__file__).resolve().parents[1]/"recovery"/"variables-development.json.gz"
        data = read_block(path,PLAN,DEVELOPMENT,ARMS,test=False)
        with self.assertRaises(ValueError):
            read_block(path,PLAN,DEVELOPMENT,ARMS,test=True)
        with self.assertRaises(ValueError):
            read_block(path,PLAN,DEVELOPMENT[::-1],ARMS,test=False)
        v = validation(data[18700])
        self.assertEqual(v["before"]["new-rule"],[862,896,48,56])
        self.assertEqual(v["after"]["new-rule"],[620,896,0,56])
        self.assertFalse(validation(data[18703])["loss"])
        cases = expand(data[18701]["AB"]["21"],experiment="development",revision="pilot",
                       world_type=Program)
        first = next(cases)
        self.assertEqual(first["learning_phase"],"initial")
        self.assertEqual(first["split"],"valid")
        self.assertIn("=",first["prompt"])
        self.assertEqual(first["target"],PLAN.world(18701,"21").solve(first["prompt"],first["domain"]))

    def test_world_and_codebook_use_only_explicit_prior_assignments(self):
        for m in WORLDS:
            w = Program(18700, m)
            self.assertEqual(w.solve("AB=M|CD=N|AB?", "A"), m[0] + ".")
            self.assertEqual(w.solve("AB=M|CD=N|EF=CD|EF?", "A"), m[1] + ".")
            self.assertEqual(w.solve("CD=N|AB=M|EF=CD|EF?", "A"), m[1] + ".")
            self.assertEqual(w.solve("AB=M|CD=N|EF=AB|EF?", "A"), m[0] + ".")
            for bad in ("AB=M|CD=N|EF?", "AB=X|CD=N|AB?", "AB=M|CD=N|?AB",
                        "AB=M|CD=N|EF=AB|CD?", "AB=M|AB=N|AB?", "AB=M|CD=AB|CD?",
                        "AB=M|CD=N|AB=CD|AB?", "AB=M|CD=N|EF=GH|EF?", "AB=M|CD=N|1."):
                with self.assertRaises(ValueError):
                    w.solve(bad, "A")

    def test_same_counterfactuals_different_surface_and_disjoint_names(self):
        self.assertFalse(set(DEVELOPMENT) & set(SEEDS))
        self.assertEqual(VariablePlan(**asdict(PLAN)), PLAN)
        for seed in DEVELOPMENT:
            w = PLAN.world(seed, "12")
            self.assertEqual(Program(**asdict(w)), w)
            self.assertEqual(w.original, reference.world(seed, "12"))
            seen = set()
            for domain in ("A", "B", "new", "prior"):
                for split in ("train", "valid", "novel-valid", "practice"):
                    cases = w.panel(domain, split)
                    base = w.original.panel(domain, split)
                    self.assertEqual([(x.key,x.answer) for x in cases], [(x.key,x.answer) for x in base])
                    self.assertEqual(len(set(x.prompt for x in cases)), len(cases))
                    for q, orig in zip(cases, base, strict=True):
                        self.assertTrue(set(q.prompt) <= set(ALPHABET) - set("12."))
                        self.assertEqual(len(q.prompt), len(orig.prompt) + 3)
                        self.assertNotEqual(q.prompt, orig.prompt)
                    if domain == "A":
                        self.assertFalse(seen.intersection(q.prompt for q in cases))
                        seen.update(q.prompt for q in cases)
            with self.assertRaises(ValueError):
                replace(w, syntax="unknown")

    def test_curriculum_and_rehearsal_exposure_do_not_change(self):
        w = PLAN.world(DEVELOPMENT[0], "21")
        counts = []
        for v in (w, w.original):
            rows = list(batches(v, "A", 8, style="late"))
            counts.append(audit(v, rows))
            self.assertEqual(grid("A", len(rows), 16)[-1], 2048)
        delta = counts[0].pop("ticks") - counts[1].pop("ticks")
        self.assertEqual(delta, 2048*24*3)
        self.assertEqual(counts[0], counts[1])
