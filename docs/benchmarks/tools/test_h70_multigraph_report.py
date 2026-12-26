"""Synthetic controls for H70-H and the exact recovery and benefit margins."""

import csv
import io
from itertools import product
from types import SimpleNamespace
import unittest

import h70_multigraph_report as report
import h70_multigraph_cross as cross


def sample():
    for seeds, fillers in report.COHORTS.values():
        for s, f, d, arm in product(seeds, fillers, report.DELAYS, report.ARMS):
            paired = 0 if arm == "Erased" else 208
            hits = {"Multi": 148 if d == 64 else 52, "Erased": 0}
            yield dict(seed=s, filler_seed=f, delay=d, arm=arm, trials=960,
                       before_all=710, unchanged_correct=4512, update_correct=2 * paired,
                       old_recalled=300, paired_update=paired, paired_preserved=500,
                       paired_all=paired, before_and_after=hits.get(arm, 100))


def read(rows):
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=report.HEADER, delimiter="\t")
    writer.writeheader()
    writer.writerows(rows)
    return report.read([SimpleNamespace(open=lambda **kwargs: io.StringIO(buffer.getvalue()))])


class MultigraphTests(unittest.TestCase):
    def test_crossover_matches_primary_at_zero_delay_and_after_erasure(self):
        extra = cross.PRIMARY.with_name("h70-multigraph-cross.tsv")
        rows, keys = cross.load([extra])
        self.assertEqual(len(keys), 600)
        self.assertEqual(len(rows), 1200)
        for arm in ("OpenRead", "Multi"):
            totals = [(group, hits) for name, group, _, hits, _ in cross.totals(rows) if name == arm]
            self.assertEqual(sum(n for g, n in totals if g == "all"),
                             sum(n for g, n in totals if g != "all"))
        with extra.open(newline="") as stream:
            changed = list(csv.DictReader(stream, delimiter="\t"))
        for arm, delay in (("OpenRead", "0"), ("Erased", "64")):
            original = next(row for row in changed if row["arm"] == arm and row["delay"] == delay)
            saved = original["old_recalled"]
            original["old_recalled"] = "0" if int(saved) else "1"
            buffer = io.StringIO()
            writer = csv.DictWriter(buffer, fieldnames=report.HEADER, delimiter="\t")
            writer.writeheader()
            writer.writerows(changed)
            with self.assertRaisesRegex(ValueError, "erased or zero-delay"):
                cross.load([SimpleNamespace(open=lambda **kwargs: io.StringIO(buffer.getvalue()))])
            original["old_recalled"] = saved

    def test_exact_thresholds_and_one_extra_control_hit(self):
        rows = read(sample())
        self.assertEqual(len(rows), 600)
        fillers = (1601, 1603)
        for delay, control, marginal_hits, failed in (
            (0, "OpenRead", 100, {"recovery", "benefit"}),
            (16, "OpenRead", 100, {"recovery", "benefit"}),
            (64, "Pair", 100, {"recovery"}),
            (64, "Static", 100, {"benefit"}),
            (64, "OpenRead", 100, {"benefit"}),
            (64, "OpenRead", 196, {"recovery"}),
        ):
            with self.subTest(delay=delay, control=control, hits=marginal_hits):
                for f in fillers:
                    rows[1501, f, delay, control]["before_and_after"] = marginal_hits
                before = report.decisions(rows, 1501, fillers)
                rows[1501, fillers[1], delay, control]["before_and_after"] += 1
                after = report.decisions(rows, 1501, fillers)
                self.assertEqual({name for name in before if before[name] and not after[name]}, failed)
                for f in fillers:
                    rows[1501, f, delay, control]["before_and_after"] = 100

    def test_rejects_mixed_cohorts_and_invalid_controls(self):
        cells = read(sample())
        for key, field, value, message in (
            ((1501, 1601, 0, "Multi"), "filler_seed", 1609, "unmatched"),
            ((1530, 1607, 16, "Pair"), "seed", 1510, "unmatched"),
            ((1510, 1603, 64, "Static"), "trials", 961, "trial counts"),
            ((1521, 1609, 0, "OpenRead"), "before_all", 711, "zero-delay"),
            ((1501, 1603, 64, "Erased"), "old_recalled", 2, "erased"),
        ):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, message):
                changed = cells.copy()
                changed[key] = dict(cells[key], **{field: value})
                read(changed.values())
        rows = list(cells.values())
        with self.assertRaisesRegex(ValueError, "duplicate"):
            read(rows + rows[:1])
        with self.assertRaisesRegex(ValueError, "unmatched"):
            read(rows[:-1])
