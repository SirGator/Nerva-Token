from unittest import TestCase

from recovery.assignment_study import PRACTICE, Block
from recovery.confirmation import PLAN
from recovery.contrasts import final_names
from recovery.score import panel, questions
from recovery.tasks import WORLDS
from recovery.transfer import (ASSIGNMENT_ARMS, MAIN_ARMS, by_name, compare_times,
                               crossed, domain, series, validate_pair)
from recovery_transfer import verify_observations


class MixedSpelling(TestCase):
    def test_disjoint_prompts_and_opposite_worlds_in_both_grammars(self):
        for plan in (PLAN, Block(PRACTICE).plan):
            for topic in ("A", "new"):
                x, y = [plan.world(PRACTICE, m) for m in WORLDS]
                data = crossed(x, topic)
                other = crossed(y, topic)
                seen = {q.prompt for split in ("train", "valid", "test", "practice")
                        for q in x.panel(topic, split)}
                seen.update(q.prompt for q in panel(x, topic, "test"))
                seen.update(q.prompt for q in final_names(x, topic, "test"))
                self.assertEqual(len(data), 1024)
                self.assertFalse(seen.intersection(q.prompt for q in data))
                for q, peer in zip(data, other, strict=True):
                    self.assertEqual(q.prompt, peer.prompt)
                    self.assertNotEqual(q.answer, peer.answer)
                    self.assertEqual(q.answer, x.solve(q.prompt, topic))
                    self.assertNotEqual(q.left[0] == q.left[1], q.right[0] == q.right[1])
                with self.assertRaises(ValueError):
                    crossed(x, "prior")

    def test_group_alignment_and_output_dose(self):
        worlds = {m:PLAN.world(PRACTICE, m) for m in WORLDS}
        raw = {}
        for m, w in worlds.items():
            qs = crossed(w, "A")
            text = "".join(q.answer for q in qs)
            raw[m] = [dict(questions=questions(qs), outputs=text, epoch=0)]
        good = series(worlds, raw, "A")[0]["new-rule"]
        self.assertEqual(sum(good.groups.values()), 128)
        self.assertEqual(list(by_name(good).values()), [[512,512]]*4)
        one = raw["12"][0]
        one["outputs"] = ".." + one["outputs"][2:]
        miss = series(worlds, raw, "A")[0]["new-rule"]
        self.assertEqual(sum(miss.groups.values()), 127)
        self.assertEqual(sum(miss.items.values()), 2047)
        one.update(sha256="model", engine_sha256="engine", options=["raw","--response-wait","2"])
        model = dict(exports=["model"], engine="engine")
        cases = crossed(worlds["12"], "A")
        verify_observations([one], model, cases)
        for alt in (dict(epoch=1), dict(sha256="changed"), dict(options=["raw"]),
                    dict(questions="wrong"), dict(engine_sha256="other")):
            with self.assertRaises(ValueError):
                verify_observations([dict(one, **alt)], model, cases)

    def test_no_posthoc_search_for_a_better_transfer_time(self):
        v = dict(exposures=[0,24,48,96], observed=True, examples=0, first_epoch=0)
        t = dict(exposures=v["exposures"], hits=[False, True, True, True])
        self.assertFalse(validate_pair(v,t)["both"])
        self.assertFalse(validate_pair(v,t)["durable"])
        t["hits"] = [True, True, True, False]
        self.assertTrue(validate_pair(v,t)["both"])
        self.assertFalse(validate_pair(v,t)["durable"])
        late = dict(v, observed=False, examples=48, first_epoch=None)
        self.assertIsNone(validate_pair(late,t)["both"])
        with self.assertRaises(ValueError):
            validate_pair(dict(v, first_epoch=1),t)
        with self.assertRaises(ValueError):
            validate_pair(v,dict(t, exposures=[0,24,48]))

    def test_mixed_history_difference_uses_all_four_sources(self):
        self.assertEqual(len(MAIN_ARMS), 19)
        self.assertEqual(len(ASSIGNMENT_ARMS), 15)
        self.assertEqual(domain("fresh-early-untrained"), "new")
        self.assertEqual(domain("priorB-A"), "A")
        data = {k:dict(examples=48, exposures=[0,48,96]) for k in ASSIGNMENT_ARMS}
        data["AB-early-unseen"]["examples"] = 0
        data["priorB-early-untrained"]["examples"] = 0
        self.assertEqual(compare_times(data)["wait"], 96)
        data["fresh-early-unseen"]["exposures"] = [0,96]
        with self.assertRaises(ValueError):
            compare_times(data)
