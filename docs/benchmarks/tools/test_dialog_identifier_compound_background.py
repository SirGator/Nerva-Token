import tempfile
import unittest
from pathlib import Path

import dialog_identifier_compound_background as t


class PrefixLearning(unittest.TestCase):
    def test_matched_time_not_transition_count(self):
        for arm in t.EXTRA:
            tokens = 6179670 if arm == "quiet" else 7268310
            self.assertEqual(t.budget(arm), (tokens, 999270, 2177280))
            self.assertEqual(t.recipe(arm)[:-3], t.recipe("mix"))
        self.assertEqual(t.recipe("spaces"), t.recipe("prose"))
        self.assertEqual(t.recipe("quiet")[-2], "0,0,0,0,8,16,32,64")
        self.assertEqual(t.budget("stream"), (6252246, 999270, 0))
        with self.assertRaises(ValueError):
            t.budget("plain")

    def test_reject_swapped_background(self):
        self.assertIsNone(t.stimulus("quiet", None))
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "test"
            p.write_text(t.stimulus("spaces", None))
            self.assertEqual(t.h.engines.digest(p), t.CONTENT["spaces"])
            with self.assertRaises(ValueError):
                t.stimulus("prose", p)
        with self.assertRaisesRegex(ValueError, "background"):
            t.verify(
                {"arm": "spaces", "meta": {"background_sha256": t.CONTENT["prose"]}, "curve": []}
            )

    def test_shared_hits_are_on_the_same_items(self):
        hits = {label: [True] * 96 for label in t.CONTEXTS}
        for i, row in enumerate(hits.values()):
            row[i * 4] = False
        self.assertEqual(t.intersection(hits), (91, 19))
        hits["baseline"].pop()
        with self.assertRaises(ValueError):
            t.intersection(hits)
        hits.pop("baseline")
        with self.assertRaises(ValueError):
            t.intersection(hits)

    def test_joint_decision_has_six_required_conditions(self):
        base = {
            "mix": (24, 0, 61, 86, 694),
            "spaces": (32, 0, 60, 78, 705),
            "prose": (40, 0, 50, 72, 591),
        }
        self.assertTrue(all(t.primary(base).values()))
        for arm, i, change in (
            ("mix", 0, 1),
            ("spaces", 0, 1),
            ("prose", 0, -1),
            ("prose", 2, -1),
            ("prose", 3, -1),
            ("prose", 4, -1),
        ):
            values = list(base[arm])
            values[i] += change
            self.assertFalse(all(t.primary({**base, arm: values}).values()))

    def test_prose_can_improve_prefix_robustness_and_lose_shared_answers(self):
        root = Path(__file__).resolve().parents[1] / "dialog-lexicon"
        questions = t.x.base.prompts()
        prior, prose = [
            t.shared_hits(t.r.read(t.file(root, a)), questions) for a in ("mix", "prose")
        ]
        self.assertEqual(sum(a and not b for a, b in zip(prior, prose, strict=True)), 256)
        self.assertEqual(sum(b and not a for a, b in zip(prior, prose, strict=True)), 106)
        prefixes = t.r.read(t.file(root, "prose", True))
        hits = {
            k: t.h.ref.measure(values)[1]
            for (k, mode, _), values in t.h.parse(prefixes, t.h.ref.items())
            if mode == "intact" and k in t.CONTEXTS
        }
        self.assertEqual(t.intersection(hits), (64, 11))

    def test_previous_graph_does_not_change_with_replay(self):
        root = Path(__file__).resolve().parents[1] / "dialog-lexicon"

        def saved(panel):
            return t.r.read(t.file(root, "mix", panel))

        original = saved(False)
        prefix = saved(True)
        self.assertEqual(prefix["model"], original["meta"]["sha256"])
        self.assertEqual(prefix["engine"], original["meta"]["engine_sha256"])
        hits = {
            k: t.h.ref.measure(values)[1]
            for (k, mode, n), values in t.h.parse(prefix, t.h.ref.items())
            if mode == "intact" and k in t.CONTEXTS
        }
        self.assertEqual(t.intersection(hits), (9, 0))
