from collections import Counter
from itertools import chain
from unittest import TestCase

from recovery.history import Plan, arms, audit, sequence
from recovery.tasks import WORLDS


class LearningHistory(TestCase):
    def test_old_and_new_ports_counterbalanced_and_identical_grammars(self):
        plan = Plan(passes=8)
        seen = Counter()
        for seed in range(18004, 18008):
            for m in WORLDS:
                w = plan.world(seed, m)
                seen[w.cues("A"), w.marks] += 1
                self.assertEqual(len(set("".join(w.cues(k) for k in ("A", "B", "prior", "new")))), 8)
                for k, other in [("A", "new"), ("prior", "new")]:
                    a, b = [w.panel(d, "valid") for d in (k, other)]
                    translation = str.maketrans(w.cues(k), w.cues(other))
                    for x, y in zip(a, b, strict=True):
                        self.assertEqual(x.prompt.translate(translation), y.prompt)
                        self.assertEqual(x.key, y.key)
                        if k == "A" or x.kind != "fact":
                            self.assertEqual(x.answer, y.answer)
        self.assertEqual(len(seen), 4)
        self.assertEqual(set(seen.values()), {2})

    def test_interference_doses_and_direct_refresh(self):
        for style in ("twin", "late"):
            plan = Plan(passes=8, style=style)
            w = plan.world(18002, "21")
            treatment = arms(plan)
            totals = {}
            n = 8 * 256 * 24
            for name in ("AB", "AA", "refresh", "outside", "flipR", "flipF", "prior", "fresh-new"):
                rows = sequence(w, plan, treatment[name])
                self.assertEqual(len(rows), n // 24)
                if name == "outside":
                    alphabet = set("".join(q.prompt for q in chain.from_iterable(rows)))
                    self.assertTrue(all(alphabet.isdisjoint(q.prompt) for q in w.panel("A", "train")))
                totals[name] = audit(w, rows)
            self.assertEqual(len({t["ticks"] for t in totals.values()}), 1)
            for k, t in totals.items():
                self.assertEqual(t.get("same", 0) + t.get("opposed", 0),
                                 {"AA": n, "refresh": n//8, "flipF": n, "flipR": n}.get(k, 0))
            for k in ("AB", "outside"):
                for forbidden in ("cue", "name", "same", "opposed"):
                    self.assertNotIn(forbidden, totals[k])
            self.assertEqual(totals["prior"]["fact_correct"], n//4)
            self.assertEqual(totals["fresh-new"]["fact_correct"], n//2)
            for k in ("flipF", "flipR"):
                self.assertEqual(totals[k]["opposed"], n//2)
            self.assertEqual(totals["AB"]["rule"], totals["AB"]["fact"])
            self.assertEqual(totals["AB"]["alias"], totals["AB"]["alias-fact"])

    def test_no_training_on_practice_or_test_names_in_first_acquisition(self):
        plan = Plan(passes=8)
        w = plan.world(18001, "21")
        conditions = arms(plan)
        teaching = sequence(w, plan, conditions["A"])
        practice = sequence(w, plan, conditions["AB-practice"])
        self.assertEqual(len(teaching), len(practice))
        reserved = {q.prompt for split in ("valid", "novel-valid", "test", "novel-test")
                    for q in w.panel("A", split)}
        used = set()
        for lessons in (teaching, practice):
            prompts = {q.prompt for q in chain.from_iterable(lessons)}
            self.assertTrue(prompts.isdisjoint(reserved | used))
            used.update(prompts)
        self.assertEqual(Counter(q.kind for q in chain.from_iterable(practice)),
                         {"rule": 24576, "alias": 24576})
        self.assertEqual(conditions["AB-A"].mode, "reset")
        self.assertEqual(conditions["continueA"].mode, "continue")
        self.assertEqual(conditions["otherMode"].mode, "continue")
