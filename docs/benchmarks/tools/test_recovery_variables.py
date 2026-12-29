from dataclasses import asdict, replace
from unittest import TestCase

from recovery.confirmation import PLAN as reference, SEEDS
from recovery.history import audit, grid
from recovery.schedule import batches
from recovery.tasks import ALPHABET, WORLDS
from recovery.variables import Program, VariablePlan
from recovery_variables import DEVELOPMENT, PLAN


class Assignments(TestCase):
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
