from collections import Counter
import itertools
from pathlib import Path
import unittest

import dialog_roles as task


class RoleTests(unittest.TestCase):
    def test_symmetric_split_without_reverse_leakage(self):
        train = set(task.orientations(task.BALANCED))
        test = set(task.orientations(task.HELD))
        self.assertEqual(len(train), 18)
        self.assertEqual(len(test), 12)
        self.assertTrue(train.isdisjoint(test))
        self.assertEqual(train | test, set(map("".join, itertools.permutations(task.LETTERS, 2))))
        for pairs, n in [(train, 3), (test, 2)]:
            for index in (0, 1):
                self.assertEqual(Counter(q[index] for q in pairs), Counter({x:n for x in task.LETTERS}))
        self.assertEqual(len(set(task.slots(task.STEPS))), 864)

    def test_strict_four_ways_over_the_entire_alphabet(self):
        z = {q: [float(k == q[int(q[-1])-1]) for k in task.SYMBOLS]
             for q in task.queries() if len(q) == 3}
        self.assertEqual(task.evaluate(z)["complete"], 6)
        self.assertEqual(task.evaluate(z)["mean_J"], 4)
        z["FA1"][6] = 1.0  # equal logit of a non-content port
        tally = task.evaluate(z)
        self.assertEqual((tally["strict"], tally["both"], tally["complete"]), (23, 11, 5))
        self.assertEqual(tally["pair_only"], 6)
        z["FA1"][6] = 2.0
        self.assertEqual(task.evaluate(z), tally)

    def test_one_fixed_role_never_solves_a_pair(self):
        z = {q: [float(k == q[0]) for k in task.SYMBOLS] for q in task.queries()}
        tally = task.evaluate(z)
        self.assertEqual((tally["first"], tally["second"], tally["both"]), (12, 0, 0))
        self.assertEqual((tally["same"], tally["mean_J"], tally["complete"]), (12, 0, 0))

    def test_frozen_archive_has_all_branches_and_training_phases(self):
        data = task.read(Path(__file__).resolve().parents[1] / "dialog-roles/trial.json.gz")
        task.validate(data)
        tables = [task.index(r) for r in task.group(data["runs"], "balanced", "full")]
        tallies = task.combine([task.evaluate(t[480, "intact"]) for t in tables])
        self.assertEqual((tallies["strict"], tallies["same"], tallies["complete"]), (62, 57, 0))


    def test_long_runs_match_the_frozen_branches(self):
        import dialog_role_order as order
        root = Path(__file__).resolve().parents[1] / "dialog-roles"
        order.validate(task.read(root / "order.json.gz"), task.read(root / "trial.json.gz"))

    def test_exact_intervals_for_both_orientations_and_ties(self):
        import dialog_role_regions as regions
        z = {q: [float(k == q[int(q[-1])-1]) for k in task.SYMBOLS]
             for q in task.queries() if len(q) == 3}
        self.assertEqual(regions.diagnostic(z), (6, True, -6.0, 6.0))
        for scores in z.values():
            scores[0] += 3
        self.assertEqual(regions.shift_interval(z, "AF"), (-4, -2))
        self.assertEqual(regions.shift_interval(z, "FA"), (2, 4))
        self.assertEqual(regions.diagnostic(z), (6, True, -6.0, 6.0))
        z["AF1"][0] -= 2
        self.assertEqual(regions.shift_interval(z, "AF"), (-2, -2))
        self.assertEqual(regions.diagnostic(z)[0], 5)

    def test_region_reference_replays_unchanged(self):
        import dialog_role_regions as regions
        root = Path(__file__).resolve().parents[1] / "dialog-roles"
        regions.validate(task.read(root / "regions.json.gz"), task.read(root / "order.json.gz"))

    def test_replication_is_strictly_paired_and_independent(self):
        import dialog_role_replication as replication
        root = Path(__file__).resolve().parents[1] / "dialog-roles"
        replication.validate(task.read(root / "replication.json.gz"))
        self.assertEqual(replication.compare([0]*10, [2]*8+[0]*2), (8, 16, True))
        self.assertEqual(replication.compare([0]*10, [2]*7+[0]*3), (7, 14, False))
        self.assertEqual(replication.compare([0]*10, [1]*10), (10, 10, False))

    def test_timing_grid_checks_every_record_and_selects_by_pairs(self):
        import dialog_role_timing as timing
        root = Path(__file__).resolve().parents[1] / "dialog-roles"
        data = task.read(root / "timing.json.gz")
        rows = list(timing.rows(data))
        self.assertEqual(len(rows), 36)
        self.assertEqual(max(rows, key=timing.rank)["config"], (4,0.3,"positive"))
        self.assertTrue(all(x["complete"] == 0 for x in rows if x["config"][0] == 2))

    def test_timing_check_uses_the_same_renaming_in_all_seven_arms(self):
        import dialog_role_check as check
        root = Path(__file__).resolve().parents[1] / "dialog-roles"
        results = check.verify(task.read(root / "time-check.json.gz"))
        self.assertEqual(len(results), 7)
        for key, n in [((3,0.65,"full"),10), ((4,0.3,"full"),23), ((4,0.3,"trace"),3)]:
            self.assertEqual(sum(r["held"]["complete"] for r in results[key]), n)

    def test_sweep_reports_and_coverage_repetition(self):
        import dialog_role_density as density
        import dialog_role_sweeps as search
        root = Path(__file__).resolve().parents[1] / "dialog-roles"
        for study, count in (("gate",30), ("size",22)):
            tables = list(search.timing.rows(task.read(root/(study+".json.gz")),
                          search.STUDIES[study], recipe=search.settings(study)))
            self.assertEqual(len(tables), count)
        results = density.verify(task.read(root/"density.json.gz"))
        self.assertEqual(density.compare(results["A"],results["B"]), (17,45,True,True))
        self.assertEqual(sum(r["held"]["strict"] for r in results["B"]), 470)
        self.assertEqual(sum(r["cuts"]["wait24"]["complete"] for r in results["B"]), 0)
