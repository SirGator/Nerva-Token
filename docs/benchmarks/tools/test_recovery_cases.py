from copy import deepcopy
from pathlib import Path
from unittest import TestCase

from recovery.assessment import read_diagnostics
from recovery.records import read
from recovery_cases import expand, select


class Cases(TestCase):
    @classmethod
    def setUpClass(cls):
        p = Path(__file__).resolve().parents[1] / "recovery" / "confirmation"
        cls.row = read([p/"study-18440.json.gz"], seeds=[18440])[1][18440]
        cls.instruments = read_diagnostics([p/"checks-18440.json.gz",p/"probes-18440.json.gz"])[18440]

    def first(self, tag, stage, condition, **kwargs):
        return next(expand(self.row, self.instruments[tag]["12"], stage, condition, **kwargs))

    def test_timing_and_current_have_distinct_units(self):
        row = self.first("retrieval", "AB", "pause4")
        self.assertEqual(row["dose"], 4)
        self.assertEqual(row["supplied"]["pause"], 4)
        self.assertEqual(row["supplied"]["prefix"]+row["supplied"]["suffix"], row["prompt"])
        self.assertEqual(row["examples"], 49152)
        sample = self.first("robustness", "AB", "pulse", dose=.1, draw=1)
        self.assertEqual(sample["options"][0],"--pulse")
        self.assertEqual(sample["id"], row["id"])
        with self.assertRaises(ValueError):
            self.first("robustness", "AB", "pulse", dose=.1)
        cal = self.first("robustness", "A", "calibration", draw=46)
        self.assertEqual((cal["split"], cal["dose"]), ("valid",1))

    def test_incomplete_premises_never_become_scored_answers(self):
        for condition in ("no-link", "unrelated", "contradiction"):
            row = self.first("reconstruction", "AB", condition)
            self.assertIsNone(row["target"])
            self.assertNotIn("correct", row)
            self.assertIn(row["reference"], ("1.", "2."))
        self.assertIn("correct", self.first("reconstruction", "AB", "chain"))

    def test_signal_fields_are_diagnostic_only(self):
        obs = self.first("signals","AB","evaluation")
        self.assertEqual(set(obs["decoder"]), {"A-AB", "AB-AB"})
        self.assertEqual(len(obs["raw"]), 2)
        doubled = self.first("final", "AB-early-untrained", "doubled")
        self.assertEqual((doubled["split"], doubled["domain"]), ("doubled-test","new"))

    def test_reject_different_drive_even_if_reference_questions_are_the_same(self):
        r = deepcopy(self.instruments["retrieval"]["12"])
        x = r["observations"]["AB"]
        x["matching"]["requests"] = x["native"]["requests"]
        with self.assertRaises(ValueError):
            select(r, "AB", "matching")
