"""Cross-check the independent reader on development and synthetic cases only."""
from fractions import Fraction
from unittest import TestCase

from recovery.history import Plan
from recovery.score import panel, questions
from recovery.tasks import WORLDS
from recovery.variables import VariablePlan
from recovery_raw_audit import (GRID, build, complete, decode, eligibility, enough, programs,
                                retention, successes, time)


class IndependentAudit(TestCase):
    def test_wire_and_targets_against_both_generators(self):
        for seed in range(18704, 18708):
            for variables, plan in ((False, Plan()), (True, VariablePlan())):
                for domain, split in (("A", "test"), ("A", "valid"), ("B", "valid"), ("new", "valid")):
                    key = build(seed, domain, split, variables)
                    raw = list(programs(seed, domain, split, variables))
                    for j, m in enumerate(WORLDS):
                        cases = panel(plan.world(seed, m), domain, split)
                        self.assertEqual(key.digest, questions(cases))
                        self.assertEqual(len(cases)*2, key.width)
                        self.assertEqual([q.answer for q in cases], [d[j]+"." for _, _, d in raw])
                    self.assertEqual(len(key.targets["T"]), 448)
                    self.assertEqual(len(key.targets["F"]), 256 if split == "test" else 128)

    def test_only_exact_answers_count_and_both_worlds_are_required(self):
        target = [(0,"12"), (1,"21")]
        self.assertEqual(successes(["1.2.", "2.1."], target), 15)
        self.assertEqual(successes(["1.22", "2.1."], target), 11)
        self.assertEqual(complete(65535), 1)
        self.assertEqual(complete((65535 << 32) + 65534), 1)
        self.assertEqual(complete(0), 0)
        key = build(18704, "A", "test", True)
        fake = dict(epoch=0, questions=key.digest, outputs="."*key.width)
        self.assertEqual(decode(key, [fake, fake], 0), dict(F=0, R=0, T=0))
        for sample in ([fake], [fake, dict(fake, epoch=16)], [fake, dict(fake, questions="bad")]):
            with self.assertRaises(ValueError):
                decode(key, sample, 0)

    def test_last_single_point_and_last_pair_are_different(self):
        y = (1 << 896)-1
        self.assertEqual(time([y]*len(GRID)), (0, True))
        self.assertEqual(time([0]*15+[y]*2), (9216, True))
        self.assertEqual(time([0]*16+[y]), (9216, False))
        self.assertEqual(time([y, 0, y, y]+[0]*13), (96, True))
        with self.assertRaises(ValueError):
            time([y, y])

    def test_exact_rational_rates_and_empty_set(self):
        self.assertEqual(retention(dict(R=7, F=3), dict(R=6, F=1)), Fraction(1,6))
        self.assertIsNone(retention(dict(R=0, F=3), dict(R=6, F=1)))
        # Every group misses one out of sixteen. A high item count is insufficient.
        gaps = sum(65534 << (16*j) for j in range(56))
        self.assertFalse(enough(gaps, 896))
        before = dict(F=(1<<256)-1, R=(1<<256)-1, T=(1<<896)-1)
        after = dict(before, T=gaps)
        flags = eligibility(before, after, before, after)
        self.assertEqual(flags, dict(acquired=True, learned_b=True, lost=True, transfer=False))
