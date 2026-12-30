"""Engineering data and generated cases only. The independent study stays unopened."""
from dataclasses import replace
from pathlib import Path
from unittest import TestCase

from recovery.assignment_probes import FINAL, Probe, domain, instructions, prelude, verify
from recovery.assignment_study import BRANCHES, FIRST, PRACTICE, SEEDS, Block, verify_pair
from recovery.behavior import COMPLETE
from recovery.confirmation import SEEDS as first_study, SHORT_ARMS
from recovery.contrasts import final_names
from recovery.history import arms, audit, sequence
from recovery.score import questions
from recovery.tasks import WORLDS
from recovery_assignment_compile import joined
from recovery_assignment_results import cases as exported, report
from recovery_raw_audit import check
from recovery_results import principal
from recovery_variables import DEVELOPMENT
from test_recovery_results import unit


class VariableBlocks(TestCase):
    def test_isolated_engineering_archive(self):
        root = Path(__file__).resolve().parents[1]/"recovery"/"assignments"/"practice"
        self.assertEqual(check(root, root, PRACTICE, variables=True), [PRACTICE])
        row = next(exported(root, PRACTICE, "AB", "12", "drive/AB16"))
        self.assertEqual(row["arm"], "A")
        self.assertEqual(row["driven_examples"], 98304)
        self.assertEqual(row["prompt"], "HA=M|EG=M|HA!")
        self.assertEqual(row["update"], 2048)
        self.assertEqual(row["target"], Block(PRACTICE).plan.world(PRACTICE, "12").solve(row["prompt"], "A"))
        values = joined(root, raw=root, starts=(PRACTICE,))
        self.assertEqual(values[PRACTICE]["costs"]["probe_runs"], 130)
        with self.assertRaises(ValueError):
            report(values)

    def test_summary_rejects_mixed_starts_and_preserves_conditional_denominators(self):
        for keys in ((), (PRACTICE, FIRST[0]), (FIRST[0], FIRST[0]), (first_study[0],)):
            with self.assertRaises(ValueError):
                joined(Path("."), starts=keys)
        rows = {s:dict(unit(i), longer=unit(i)) for i, s in enumerate(SEEDS)}
        with self.assertRaises(ValueError):
            principal(rows)
        with self.assertRaises(ValueError):
            report(dict(zip(first_study, rows.values(), strict=True)))
        rows[SEEDS[0]]["longer"]["d1"]["items"] = None
        out = report(rows)
        self.assertEqual(out["eight"]["acquired"], 20)
        self.assertEqual(out["eight"]["d1"]["coverage"], .975)
        self.assertEqual(out["sixteen"]["d1"]["coverage"], .95)
        self.assertEqual(out["sixteen"]["learned"]["n"], 17)
        self.assertEqual(out["sixteen_minus_eight"]["n"], 23)
        self.assertEqual(out["sixteen_minus_eight"]["mean"], 0)
        self.assertNotIn("d2", out["sixteen"])

    def test_complete_disjoint_starts_and_parents(self):
        starts = [s for first in FIRST for s in Block(first).seeds]
        self.assertEqual(starts, list(SEEDS))
        self.assertEqual(len(set(starts)), 24)
        self.assertFalse(set(SEEDS).intersection((*DEVELOPMENT, PRACTICE, *first_study)))
        self.assertEqual([sum(s % 4 == i for s in SEEDS) for i in range(4)], [6]*4)
        self.assertEqual(Block(PRACTICE).plan.passes, 8)
        self.assertEqual(Block(FIRST[0]).plan.passes, 48)
        self.assertEqual(Block(FIRST[0]).longer.b_passes, 16)
        with self.assertRaises(ValueError):
            Block(DEVELOPMENT[0])
        with self.assertRaises(ValueError):
            Block(FIRST[0]+1)
        self.assertTrue(set(SHORT_ARMS).issubset(BRANCHES))
        done = {None}
        for name in BRANCHES:
            self.assertIn(arms(Block(PRACTICE).plan)[name].parent, done)
            done.add(name)
        self.assertEqual(set(FINAL), set(BRANCHES) - {"prior"} | {"AB16"})

    def test_initial_continuity_for_both_doses(self):
        item = dict(epoch=0, sha256="before", questions="A", outputs="1.")
        stage = {"observations":{"A/test":[item]}, "source":"last-A", "engine":"CPU"}
        row = {PRACTICE:{"AB":dict.fromkeys(WORLDS, stage)}}
        verify_pair(row, row)
        for key in ("outputs", "questions", "sha256", "epoch"):
            bad = dict(stage, observations={"A/test":[dict(item, **{key: "x"})]})
            with self.assertRaises(ValueError):
                verify_pair(row, {PRACTICE:{"AB":{"12":stage, "21":bad}}})

    def test_doubled_names_parse_as_programs_and_have_no_training_names(self):
        w = Block(PRACTICE).plan.world(PRACTICE, "21")
        for task in ("new", "A"):
            cases = final_names(w, task, "test")
            self.assertEqual(len(cases), 896)
            for q in cases:
                self.assertEqual(q.answer, w.solve(q.prompt, task))
                self.assertEqual(q.left[0], q.left[1])
                self.assertEqual(q.right[0], q.right[1])
                self.assertNotIn(q.left, w.rosters["practice"])
        self.assertEqual(domain("fresh-early-untrained"), "new")
        self.assertEqual(domain("priorB-early-unseen"), "A")
        self.assertEqual(domain("prior"), "prior")

    def test_controls_preserve_schedule_and_are_distinct(self):
        block = Block(PRACTICE)
        w = block.plan.world(PRACTICE, "12")
        models = {}
        for name, plan in (("AB", block.plan), ("AB16", block.longer)):
            rows = sequence(w, plan, arms(plan)["AB"])
            models[name] = dict(exposure=audit(w, rows))
            text = prelude(w, plan, models[name])
            self.assertEqual(text.count("drive\t"), plan.b_passes*256*24)
            self.assertNotIn("new\t", text)
        with self.assertRaises(ValueError):
            prelude(w, block.plan, models["AB16"])
        probes = list(instructions(block, w, models))
        by_name = {p.name:p for p in probes}
        self.assertEqual(len(probes), len(by_name))
        self.assertEqual(by_name["AB/"+COMPLETE].native, "A")
        self.assertEqual(by_name["AB16/released"].native, "AB16")
        self.assertNotEqual(by_name["drive/AB"].fingerprint(w), by_name["drive/AB16"].fingerprint(w))
        self.assertNotEqual(by_name["AB/pause4"].fingerprint(w), by_name["AB"].fingerprint(w))
        with self.assertRaises(ValueError):
            verify({}, "missing", block, w, models)

    def test_margins_and_neutral_outputs_are_not_interchangeable(self):
        w = Block(PRACTICE).plan.world(PRACTICE, "12")
        cases = w.panel("A", "test")[:3]
        p = Probe("A", "A", cases, states=True, native="A")
        raw = "".join(q.answer for q in cases)
        record = dict(sha256="model", questions=questions(cases), outputs=raw,
                      requests=p.fingerprint(w), margin=[0., 1., 2.], opts=[], engine="binary")
        models = {"A":dict(final="model", observations={"A/test":[record]})}
        p.check(record, "binary", w, models)
        for wrong in (dict(margin=[0., 1., -2.]), dict(margin=[0., float("nan"), 2.]),
                      dict(margin=[1.]), dict(sha256="other"), dict(outputs="......"),
                      dict(opts=["--no-read"]), dict(engine="wrong"), dict(donor="other")):
            with self.assertRaises(ValueError):
                p.check(dict(record, **wrong), "binary", w, models)
        with self.assertRaises(ValueError):
            replace(p, timing="wait3").check(record, "binary", w, models)
