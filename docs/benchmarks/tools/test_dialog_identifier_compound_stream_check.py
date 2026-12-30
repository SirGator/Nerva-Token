import unittest
from collections import Counter
from itertools import product
from pathlib import Path
from unittest.mock import patch

import dialog_identifier_compound_stream_check as t


class Transfer(unittest.TestCase):
    def test_new_question_operators_labels_and_held_names(self):
        t.fresh.check_split()
        items = t.fresh.items()
        self.assertEqual(Counter(q.op for q in items), {op: 12 for op in t.x.p.OPS})
        self.assertEqual({q.name for q in items}, {q.name for q in t.h.ref.items()})
        self.assertEqual(len({q.answer for q in items}), 48)
        for j in range(0, 96, 4):
            a, b, c, d = items[j : j + 4]
            self.assertEqual(a.name, "_".join(reversed(b.name.split("_"))))
            self.assertEqual((a.answer, b.answer), (c.answer, d.answer))
            self.assertNotEqual(a.prompt, c.prompt)
            for q in (a, b, c, d):
                self.assertIn(q.name, q.prompt)
                self.assertEqual(t.x.p.parts(q.answer), (q.name, q.op, q.n))
        self.assertEqual(len({q.prompt for q in t.panel()}), 576)

    def test_continuous_comparison_reorders_identical_prompts(self):
        turns = t.conversations()
        self.assertCountEqual(t.h.ref.items(), turns)
        for i in range(0, 96, 8):
            self.assertEqual({q.op for q in turns[i : i + 8]}, set(t.x.p.OPS))
        self.assertEqual(
            t.x.p.fingerprint(turns),
            "acf003da68674c179cbe06e6c5910900dc7443c259a057df5b6bb3f3ee8f077d",
        )

    def test_pilot_audit_excludes_new_graphs_and_repetition_decision(self):
        directory = Path(__file__).resolve().parents[1] / "dialog-lexicon"
        with patch("builtins.print"), patch.object(t, "decision", side_effect=AssertionError):
            results = t.compare(directory, pilot_only=True)
        self.assertEqual(set(results), {(t.PILOT, arm) for arm in t.ARMS})
        for arm, expected in zip(t.ARMS, (8, 65), strict=True):
            self.assertEqual(results[t.PILOT, arm]["series"], expected)
            self.assertEqual(results[t.PILOT, arm]["new_strict"], 0)

    def test_matched_learning(self):
        for seed in t.SEEDS:
            single, dual = (t.x.recipe(k, seed=seed) for k in t.ARMS)
            self.assertEqual(dual, single + ["--turns", 2])
            self.assertEqual(int(single[7]), seed)
        self.assertEqual(t.x.budget("stream"), (6252246, 999270))
        self.assertEqual(t.x.budget("mix"), (6179670, 999270))

    def test_thresholds_and_reliability(self):
        values = {}
        for seed, arm in product(t.SEEDS, t.ARMS):
            base = arm == "mix"
            values[seed, arm] = Counter(
                shared=694 if base else 591, joint=24 if base else 40, groups=72, baseline=50
            )
        self.assertTrue(all(t.decision(values)[2].values()))
        for s in t.SEEDS[:2]:
            values[s, "mix"]["joint"] = 40
        for s in t.SEEDS[2:4]:
            values[s, "mix"]["joint"] = 8
        _, wins, checks = t.decision(values)
        self.assertTrue(checks["gain"])
        self.assertEqual(wins, 4)
        self.assertFalse(checks["wins"])

    def test_verifier_rejects_text_without_its_output_ids(self):
        base = t.r.read(t.b.file(Path(__file__).resolve().parents[1] / "dialog-lexicon", "mix"))
        payload = base["final"]
        t.verify_eval(base["meta"], payload, 1)
        payload["records"][0]["text"] = "x + 1"
        with self.assertRaises(ValueError):
            t.verify_eval(base["meta"], payload, 1)
