from collections import Counter
from itertools import chain
from unittest import TestCase

import dialog_word_steps as steps
from recovery.history import EARLY_GRID, SHORT, SHORT_UPDATES, Plan, arms, audit, grid, sequence
from recovery.tasks import WORLDS


class LearningHistory(TestCase):
    def test_checkpoint_density_changes_only_measurement_times(self):
        plan = Plan()
        w = plan.world(18002, "21")
        for task in SHORT:
            normal = sequence(w, plan, arms(plan)["AB-" + task])
            dense = sequence(w, plan, arms(plan)["AB-early-" + task])
            self.assertEqual(normal, dense)
            corpus, uniform = steps.prepare(normal, 16)
            early, schedule = steps.prepare(dense, 16, checkpoints=EARLY_GRID)
            self.assertEqual(corpus, early)
            self.assertNotEqual(uniform, schedule)
            self.assertTrue(schedule.startswith("0..48\n48..96\n"))
            self.assertTrue(schedule.endswith("9216..12288\n"))
            self.assertEqual(grid("early-" + task, len(dense), 16), EARLY_GRID)
            self.assertEqual((corpus, uniform),
                             steps.prepare(normal, 16, checkpoints=grid(task, len(normal), 16)))
        for bad in ([1, 200, 512], [0, 0, 512], [0, 1, 511], [0, 128.5, 512]):
            with self.assertRaises(ValueError):
                steps.prepare(normal, 2, checkpoints=bad)

    def test_six_part_schedule_matches_every_category_within_each_name_pair(self):
        plan = Plan(style="paired", passes=6, b_passes=6)
        w = plan.world(18001, "21")
        rows = sequence(w, plan, arms(plan)["A"])
        counts = {k: Counter() for k in ("fact", "rule", "alias", "alias-fact")}
        for q in chain.from_iterable(rows):
            counts[q.kind][q.key[1:]] += 1
        self.assertEqual(len(rows), 1536)
        self.assertEqual(counts["rule"], counts["fact"])
        self.assertEqual(counts["alias"], counts["alias-fact"])

    def test_isolate_familiar_associations_from_general_warm_up(self):
        plan = Plan()
        w = plan.world(18002, "21")
        design = arms(plan)
        old, unseen, untrained = [sequence(w, plan, design["AB-" + k]) for k in SHORT]
        translation = str.maketrans(w.cues("A"), w.cues("new"))
        for lesson in SHORT:
            baseline = sequence(w, plan, design["fresh-" + lesson])
            self.assertEqual(len(baseline), SHORT_UPDATES)
            for start in ("onlyB", "priorB", "AB"):
                self.assertEqual(baseline, sequence(w, plan, design[start + "-" + lesson]))
        for a,b in zip(chain.from_iterable(unseen), chain.from_iterable(untrained), strict=True):
            self.assertEqual(a.prompt.translate(translation), b.prompt)
            self.assertEqual((a.key, a.answer), (b.key, b.answer))
        self.assertEqual(audit(w, old)["same"], SHORT_UPDATES * 24)
        for task in (unseen, untrained):
            self.assertNotIn("same",audit(w,task))
            self.assertNotIn("name",audit(w,task))

    def test_spacing_only_moves_identical_batches_within_a_rate_phase(self):
        plan = Plan(style="late", passes=8)
        w = plan.world(18001, "21")
        design = arms(plan)
        a, b, mixed, distributed, blocked = [
            sequence(w, plan, design[k])
            for k in ("AA", "AB", "mixB", "refresh", "refreshBlock")
        ]
        self.assertEqual(Counter(mixed), Counter(b))
        self.assertNotEqual(b, mixed)
        origin = set(a)
        self.assertTrue(origin.isdisjoint(b))
        for start, end in [(0, 512), (512, 1024), (1024, 2048)]:
            x, y = distributed[start:end], blocked[start:end]
            self.assertNotEqual(x, y)
            for pick in (True, False):
                self.assertEqual([r for r in x if (r in origin) == pick],
                                 [r for r in y if (r in origin) == pick])
            last = [max(i for i, row in enumerate(s) if row in origin) for s in (x, y)]
            self.assertEqual(last[0], last[1])
            self.assertEqual(x[last[0]:], y[last[1]:])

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
