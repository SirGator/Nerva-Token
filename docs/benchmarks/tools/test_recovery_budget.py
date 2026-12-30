"""Execution counts are additive except for peak RSS. Short arms must have matched costs."""
from collections import Counter
from copy import deepcopy
from unittest import TestCase

from recovery.confirmation import SOURCES
from recovery_budget import count, matched, merge, verify


def timing(cpu, peak):
    return dict(cpu_s=cpu, elapsed_s=cpu+1, peak_rss_kib=peak)


def sample():
    arms = dict(refresh=Counter(cue=1), refreshBlock=Counter(cue=1))
    for src in SOURCES:
        spec = Counter(examples=2, rule=1, alias=1, ticks=32)
        arms[src+"-early-old"] = spec + Counter(cue=2, name=2, same=2)
        arms[src+"-early-unseen"] = spec + Counter(cue=2)
        arms[src+"-early-untrained"] = spec.copy()
    return arms


class BudgetTests(TestCase):
    def test_merge_process_counters(self):
        learn = count([timing(3, 5), timing(1, 7)], answers=False)
        score = count([dict(**timing(2, 4), outputs="1.22")], answers=True)
        self.assertEqual(merge((learn,score)), dict(calls=3, answers=2, elapsed_s=9, cpu_s=6, peak_rss_kib=7))

    def test_malformed_observations(self):
        for calls in ([], [dict(**timing(1, 2), outputs="1")],
                      [dict(**timing(float("nan"), 2), outputs="1.")],
                      [dict(**timing(1, -2), outputs="1.")]):
            with self.assertRaises(ValueError):
                count(calls, answers=True)

    def test_matching_exposures(self):
        original = sample()
        matched(original)
        for k, field in (("refresh", "cue"), ("AB-early-unseen","ticks"),
                         ("priorB-early-unseen","name"), ("fresh-early-untrained","cue"),
                         ("onlyB-early-old","alias")):
            changed = deepcopy(original)
            changed[k][field] += 1
            with self.assertRaises(ValueError):
                matched(changed)

    def test_reconcile_training_and_measurement(self):
        work = {k:count([timing(i, i)], answers=False)
                for i,k in enumerate(("train","export","score","frozen"),1)}
        expected = dict(targets=48, update=1, transitions=72)
        total = dict(**expected, training_runs=1, measurements=1, probe_runs=1, peak=4,
                     cpu=6, cpu_training=1, cpu_probes=4)
        verify([total], work, expected)
        for k in total:
            with self.assertRaises(ValueError):
                verify([{**total, k:total[k]+1}], work, expected)
