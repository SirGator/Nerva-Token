from copy import deepcopy
from pathlib import Path
from unittest import TestCase

import dialog_roles
from recovery.history import EARLY_GRID
from recovery_grid import audit, audit_curve


class TrainingGrid(TestCase):
    @classmethod
    def setUpClass(cls):
        p = Path(__file__).resolve().parents[1]/"recovery"/"confirmation"
        cls.path = p/"study-18440.json.gz"
        cls.graph = dialog_roles.read(cls.path)["runs"][0]

    def test_equal_step_logging_and_irregular_saves(self):
        r = self.graph["AB-early-unseen"]
        self.assertEqual(audit_curve(r),EARLY_GRID)
        self.assertEqual(r["curve"][0]["update"],"32")
        self.assertEqual(r["curve"][0]["epoch"],"7")
        summary = audit(self.path)
        self.assertEqual((summary["stages"],summary["points"],summary["irregular"]),(174,2958,1224))
        self.assertIsNone(summary["states_sha256"])

    def test_interior_dose_and_learning_phase_fail_independently_of_endpoint(self):
        for arm,key,bad in (("continueA","phase","Development"),("AB","update",17),
                            ("A","edges","1556"),("AB-early-unseen","epoch",1),
                            ("A","gate_input","nan"),("AB","targets","0")):
            r = deepcopy(self.graph[arm])
            r["curve"][0][key] = bad
            with self.assertRaises(ValueError):
                audit_curve(r)
