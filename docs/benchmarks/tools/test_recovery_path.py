from copy import deepcopy
from pathlib import Path
from unittest import TestCase

import dialog_roles
from recovery.assessment import read_diagnostics
from recovery.records import read
from recovery_path import SEED, parse, verify


class Trace(TestCase):
    @classmethod
    def setUpClass(cls):
        p = Path(__file__).resolve().parents[1] / "recovery" / "confirmation"
        cls.row = read([p/f"study-{SEED}.json.gz"], seeds=[SEED])[1][SEED]
        cls.instruments = read_diagnostics([p/f"probes-{SEED}.json.gz"])[SEED]
        cls.data = dialog_roles.read(p/f"path-{SEED}.json.gz")

    def test_selects_first_failure_and_retains_the_correct_domain(self):
        verify(self.data, self.row, self.instruments)
        self.assertEqual(self.data["example"], ["12","EC","BD",3])
        actual = {t["world"]: t["questions"][1] for t in self.data["traces"]
                  if t["stage"]=="AB" and t["intervention"]=="native"}
        self.assertEqual((actual["12"]["answer"],actual["21"]["answer"]), ("22","2."))
        self.assertGreater(actual["12"]["margin"],0)
        self.assertLess(actual["21"]["margin"],0)
        for obj in actual.values():
            self.assertEqual(obj["case"]["prompt"],"ECM|BDN?BD")
            self.assertEqual(obj["trajectory"][-1]["drive"],obj["answer"][0])

    def test_reject_edited_decision_or_incomplete_trajectory(self):
        for field in ("shorter","response","distance"):
            x = deepcopy(self.data)
            record = x["traces"][0]
            match field:
                case "shorter":
                    record["questions"][0]["trajectory"].pop()
                case "response":
                    record["questions"][0]["answer"] = "2."
                case "distance":
                    record["separation"][-1] += .01
            with self.assertRaises(ValueError):
                verify(x,self.row,self.instruments)

    def test_reject_wrong_trace_width(self):
        with self.assertRaises(ValueError):
            parse(b"tick 1 0 0\ntick 2 0 0\ntick 3 0 0\ntick 4 0 0\n4 0 0\n", "A")
